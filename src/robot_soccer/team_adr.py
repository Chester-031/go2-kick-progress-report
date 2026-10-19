"""Where 2v2 episodes start, and automatic domain randomization (ADR) over
those starts against the current best policy.

Four robots play in every environment: robots 0 and 1 are the red team,
2 and 3 the blue team.  Environments come in three kinds of slot, fixed
for the whole run, in this order:

- self-play slots (the first ``num_envs - num_versus_best_envs -
  num_eval_envs``): the learning policy plays all four robots.  Every
  episode is a ``selfplay`` episode drawn from the current ADR ranges, with
  one team, chosen at random, as the attacking team the ranges describe.
- versus-best slots (the next ``num_versus_best_envs``): the learning
  policy plays red and the current best policy (``league.BestPolicyGate``)
  plays blue.  Each episode is either a ``probe`` (red attacks, one knob
  pinned at one edge of its range, success = red scores) or a ``match`` (a
  symmetric random start, scored win/draw/loss).  Matches decide when the
  learner replaces the best policy; probes move the ADR ranges.
- evaluation slots (the last ``num_eval_envs``): the learning policy plays
  red and a reference opponent plays blue, always from a symmetric match
  start (``eval`` episodes); the score there is the measure of progress.
  The reference is the learner's own snapshot from a fixed number of
  iterations earlier, or, for hyperparameter tuning, a frozen checkpoint
  (the trainer chooses; ADR never sees these episodes).

The knobs are the five knobs of the single-robot ADR (``adr.PARAMETERS``,
same limits, start values and steps), which place the ball and one lead
attacker exactly as a single-robot start (``adr.reset_geometry``), plus one
team knob:

- ``others_ball_distance_m``: how close to the ball the other three
  robots (the lead attacker's teammate and both defenders) may start: each
  stands anywhere on the field at least that far from the ball, or as far
  as the field allows when nowhere is that far (a ball in the middle has
  nothing 6 m away).  It starts at 6 m, so the easiest start is the
  single-robot start with everyone else out of the way.

The other robots face anywhere.  The lead attacker is either robot of the
attacking team.

ADR moves the ranges as in the single-robot ADR (``adr``; OpenAI arXiv
1910.07113, Section 5): every range starts as its start point, training
(self-play) episodes draw each knob uniformly from its range, and a probe
pins one knob at one edge.  Once that edge has ``buffer_size`` probe
results, a success rate at or above ``high_threshold`` moves it one step
outward and one at or below ``low_threshold`` one step inward, with steps
that grow away from the start (``ADRParameter.step_at``).  There is no
fixed-difficulty evaluation: matches take its place.

The knobs open in stages (``lead_stages``), extending the single-robot
ADR's lead knob: first the robot's distance from the ball alone, until its
upper edge reaches 4 m, then the ball's distance from the goal alone, until
4 m, then every knob.  During a stage only its knob is probed; knobs opened
in earlier stages are drawn from their ranges and every other knob, the
team knob included, stays at its start value in training and probe
episodes.  So the early stages are the single-robot task with everyone
else 6 m away.  Without the stages the knobs couple: with no lead, the
angles and the team knob opened first and the distance knobs stalled at
2-3.5 m; with only the robot-ball lead, the other robots closed in from 6
to 0.6 m right after it (while the ball still sat by the goal, where any
crowd loses) and the ball-goal distance then stalled at 1.5-2 m.  Once
every stage has opened they stay open.

Starts that do not fit (robots off the field, closer than
``ROBOT_SEPARATION_M`` to each other or closer than
``ROBOT_BALL_CLEARANCE_M`` to the ball) are redrawn, except a probe's
pinned value.  A probe still unplaceable after that becomes a match; any
other start that does not fit takes a match start.

Every start carries tags that come back in the finished-episode records:
``kind``, ``advantaged_team`` (the attacking team: 0 red, 1 blue, -1 none),
``probe_knob`` and ``probe_edge`` (-1 if not a probe), ``knob_values`` (the
lead attacker's five single-robot values and the other robots' minimum
distance to the ball; NaN for match starts) and ``opponent`` (which blue
policy the episode started against: the best policy's generation in
versus-best slots, the reference's id in evaluation slots; results against
an earlier opponent are ignored).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

import torch

from .adr import LOWER, PARAMETERS as SINGLE_ROBOT_PARAMETERS, UPPER, ADRParameter, reset_geometry

KINDS = ("selfplay", "probe", "match", "eval")
SELFPLAY, PROBE, MATCH, EVAL = range(len(KINDS))
RED, BLUE = 0, 1
NUM_ROBOTS = 4
# Team of each robot slot.
ROBOT_TEAM = (RED, RED, BLUE, BLUE)

PARAMETERS = (
    *SINGLE_ROBOT_PARAMETERS,
    # The lead attacker's teammate and the defenders, base to ball (0.6 m:
    # the closest four robots 0.8 m apart fit around the ball; 8 m: across
    # the field).
    ADRParameter("others_ball_distance_m", 0.6, 8.0, 6.0, 0.1, 0.5),
)
PARAMETER_INDEX = {parameter.name: index for index, parameter in enumerate(PARAMETERS)}
OTHERS = PARAMETER_INDEX["others_ball_distance_m"]

# A start is on the field when |x| and |y| are within these (metres).
ROBOT_FIELD_LIMIT_XY = (3.65, 2.15)
BALL_FIELD_LIMIT_XY = (3.97, 2.15)
# Base-to-base distance every pair of robots starts apart (the Go2 is about
# 0.7 m long), and base-to-ball distance every robot starts clear of the ball.
ROBOT_SEPARATION_M = 0.8
ROBOT_BALL_CLEARANCE_M = 0.4
# Spots drawn per other robot and whole starts drawn per episode before a
# start counts as unplaceable, and redraws of a match start before it falls
# back.
_OTHER_CANDIDATES = 32
_START_CANDIDATES = 32
_PLACEMENT_RETRIES = 64


@dataclass
class TeamStart:
    """Where a batch of 2v2 episodes starts, in env-local field coordinates:
    ``robot_xy`` ``[n,4,2]`` m, ``robot_yaw`` ``[n,4]`` rad, ``ball_xy``
    ``[n,2]`` m and ``red_goal_side`` ``[n]`` (+1 or -1: the goal red
    attacks; blue attacks the other).  ``tags`` holds per-episode values
    returned in the finished-episode records."""

    robot_xy: torch.Tensor
    robot_yaw: torch.Tensor
    ball_xy: torch.Tensor
    red_goal_side: torch.Tensor
    tags: dict[str, torch.Tensor] = field(default_factory=dict)


def _uniform(shape: tuple[int, ...], low: Any, high: Any, generator: torch.Generator) -> torch.Tensor:
    return low + (high - low) * torch.rand(shape, generator=generator, dtype=torch.float64)


def start_is_legal(robot_xy: torch.Tensor, ball_xy: torch.Tensor) -> torch.Tensor:
    """``[n]`` whether each start fits: every robot and the ball on the
    field, robots apart from each other and clear of the ball."""

    robot_on = (robot_xy[..., 0].abs() <= ROBOT_FIELD_LIMIT_XY[0]) & (robot_xy[..., 1].abs() <= ROBOT_FIELD_LIMIT_XY[1])
    ball_on = (ball_xy[:, 0].abs() <= BALL_FIELD_LIMIT_XY[0]) & (ball_xy[:, 1].abs() <= BALL_FIELD_LIMIT_XY[1])
    pair = torch.cdist(robot_xy, robot_xy) + torch.eye(NUM_ROBOTS, dtype=robot_xy.dtype) * 1.0e6
    apart = pair.flatten(1).amin(dim=1) >= ROBOT_SEPARATION_M
    clear = torch.linalg.vector_norm(robot_xy - ball_xy[:, None], dim=-1).amin(dim=1) >= ROBOT_BALL_CLEARANCE_M
    return robot_on.all(dim=1) & ball_on & apart & clear


def team_starts(
    values: torch.Tensor,
    lead: torch.Tensor,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Starts whose ball and lead attacker (robot slot ``lead``, ``[n]``)
    realize the single-robot knobs (``values[:, :5]``), with every other
    robot anywhere on the field at least ``values[:, OTHERS]`` from the
    ball: of ``_OTHER_CANDIDATES`` spots drawn uniformly over the field, the
    first that is that far and clear of the robots already placed, or, when
    none is that far (a central ball has nothing 6 m away), the farthest
    clear one.  Returns robot xy ``[n,4,2]``, yaw ``[n,4]``, ball xy
    ``[n,2]``, red's goal side ``[n]`` and ``[n]`` whether everything
    fitted."""

    count = values.shape[0]
    single, legal = reset_geometry(values[:, :OTHERS], generator)
    rows = torch.arange(count)
    ball = single.ball_xy.double()
    robot = torch.zeros(count, NUM_ROBOTS, 2, dtype=torch.float64)
    yaw = _uniform((count, NUM_ROBOTS), -math.pi, math.pi, generator)
    robot[rows, lead] = single.robot_xy.double()
    yaw[rows, lead] = single.robot_yaw.double()
    placed = torch.zeros(count, NUM_ROBOTS, dtype=torch.bool)
    placed[rows, lead] = True
    minimum = values[:, OTHERS].double()
    limit = torch.tensor(ROBOT_FIELD_LIMIT_XY, dtype=torch.float64)
    for slot in range(NUM_ROBOTS):
        candidate = _uniform((count, _OTHER_CANDIDATES, 2), -limit, limit, generator)
        to_ball = torch.linalg.vector_norm(candidate - ball[:, None], dim=-1)
        gap = torch.linalg.vector_norm(robot[:, None] - candidate[:, :, None], dim=-1)
        gap = torch.where(placed[:, None], gap, torch.full_like(gap, math.inf))
        clear = (gap.amin(dim=2) >= ROBOT_SEPARATION_M) & (to_ball >= ROBOT_BALL_CLEARANCE_M)
        far_enough = clear & (to_ball >= minimum[:, None])
        # The first spot far enough, else the farthest clear one.
        farthest = torch.where(clear, to_ball, torch.full_like(to_ball, -1.0)).argmax(dim=1)
        choice = torch.where(far_enough.any(dim=1), far_enough.to(torch.uint8).argmax(dim=1), farthest)
        free = ~placed[:, slot]
        found = clear.any(dim=1) & free
        robot[found, slot] = candidate[found, choice[found]]
        placed[found, slot] = True
        legal &= found | ~free
    lead_red = torch.tensor(ROBOT_TEAM)[lead] == RED
    red_side = torch.where(lead_red, single.goal_side, -single.goal_side)
    return robot, yaw, ball, red_side, legal & start_is_legal(robot, ball)


def match_starts(count: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetric random starts: ball and robots uniform over the field,
    uniform headings, a random goal for red.  Redrawn until they fit; after
    ``_PLACEMENT_RETRIES`` the rest take a fixed mirrored layout."""

    def draw(n: int) -> tuple[torch.Tensor, torch.Tensor]:
        limit = torch.tensor(ROBOT_FIELD_LIMIT_XY, dtype=torch.float64)
        robot = _uniform((n, NUM_ROBOTS, 2), -limit, limit, generator)
        ball_limit = torch.tensor(BALL_FIELD_LIMIT_XY, dtype=torch.float64) - 0.3
        ball = _uniform((n, 2), -ball_limit, ball_limit, generator)
        return robot, ball

    robot, ball = draw(count)
    legal = start_is_legal(robot, ball)
    for _ in range(_PLACEMENT_RETRIES):
        if bool(legal.all()):
            break
        redo = torch.nonzero(~legal).flatten()
        robot[redo], ball[redo] = draw(int(redo.numel()))
        legal[redo] = start_is_legal(robot[redo], ball[redo])
    stuck = ~legal
    if bool(stuck.any()):
        robot[stuck] = torch.tensor([[-1.5, 1.0], [-1.5, -1.0], [1.5, 1.0], [1.5, -1.0]], dtype=torch.float64)
        ball[stuck] = 0.0
    yaw = _uniform((count, NUM_ROBOTS), -math.pi, math.pi, generator)
    side = torch.randint(0, 2, (count,), generator=generator) * 2 - 1
    return robot, yaw, ball, side


class TeamADR:
    """The knob ranges, how starts sample them, and how probe results move
    them.  Call it with the env ids being reset to get a ``TeamStart``;
    ``record`` reads the probe results back."""

    def __init__(
        self,
        *,
        num_envs: int,
        num_versus_best_envs: int,
        num_eval_envs: int = 0,
        probe_share: float = 0.5,
        buffer_size: int = 64,
        low_threshold: float = 0.2,
        high_threshold: float = 0.4,
        seed: int = 0,
        lead_stages: Sequence[tuple[str, float]] = (("robot_ball_distance_m", 4.0), ("ball_goal_distance_m", 4.0)),
        eval_difficulties: Sequence[float] = (0.25, 0.5, 1.0),
    ) -> None:
        if min(num_versus_best_envs, num_eval_envs) < 0 or num_versus_best_envs + num_eval_envs > num_envs:
            raise ValueError("versus-best and evaluation slots must fit in num_envs")
        if not 0.0 <= probe_share <= 1.0:
            raise ValueError("probe_share must be in [0, 1]")
        if not 0.0 <= low_threshold < high_threshold <= 1.0:
            raise ValueError("need 0 <= low_threshold < high_threshold <= 1")
        if buffer_size < 1:
            raise ValueError("buffer_size must be positive")
        if any(name not in PARAMETER_INDEX for name, _ in lead_stages):
            raise ValueError(f"unknown knob in lead stages {lead_stages}")
        if not eval_difficulties or any(not 0.0 <= value <= 1.0 for value in eval_difficulties):
            raise ValueError("evaluation difficulties must be in [0, 1]")
        # (knob index, the upper edge that ends its stage), and the current
        # stage (len(lead_stages): every knob open).
        self.lead_stages = tuple((PARAMETER_INDEX[name], float(until)) for name, until in lead_stages)
        self.lead_stage = 0
        self.eval_difficulties = tuple(float(value) for value in eval_difficulties)
        self.first_versus_best_env = num_envs - num_versus_best_envs - num_eval_envs
        self.first_eval_env = num_envs - num_eval_envs
        self.probe_share = float(probe_share)
        self.buffer_size = int(buffer_size)
        self.low_threshold = float(low_threshold)
        self.high_threshold = float(high_threshold)
        self.generator = torch.Generator().manual_seed(int(seed))
        # Which best policy versus-best episodes start against, and the id
        # of the reference evaluation episodes start against (both set by
        # the trainer).
        self.opponent_generation = 0
        self.eval_opponent = 0
        self._ranges = torch.tensor([[p.start, p.start] for p in PARAMETERS], dtype=torch.float64)
        shape = (len(PARAMETERS), 2)
        self._buffer_count = torch.zeros(shape, dtype=torch.long)
        self._buffer_successes = torch.zeros(shape, dtype=torch.long)
        self._period_results = torch.zeros(shape, dtype=torch.long)
        self._period_successes = torch.zeros(shape, dtype=torch.long)
        self._period_moves = torch.zeros(shape, dtype=torch.long)
        self._period_unplaced = torch.zeros(shape, dtype=torch.long)

    def ranges(self) -> torch.Tensor:
        """A copy of the current ``[low, high]`` per knob, in PARAMETERS order."""

        return self._ranges.clone()

    def set_range(self, name: str, low: float, high: float) -> None:
        """Set one range directly (tests and restarts), clamped to its limits."""

        parameter = PARAMETERS[PARAMETER_INDEX[name]]
        low, high = max(parameter.minimum, float(low)), min(parameter.maximum, float(high))
        if low > high:
            raise ValueError("low must not exceed high")
        self._ranges[PARAMETER_INDEX[name]] = torch.tensor([low, high], dtype=torch.float64)

    @staticmethod
    def difficulty_ranges(difficulty: float) -> torch.Tensor:
        """``[6,2]`` fixed ranges of evaluation difficulty ``difficulty``:
        each knob from its start value ``difficulty`` of the way to each
        limit (0: the start point, 1: the full limits), as in the
        single-robot ADR.  They depend on the difficulty alone, so scores
        there compare across runs."""

        if not 0.0 <= difficulty <= 1.0:
            raise ValueError("difficulty must be in [0, 1]")
        return torch.tensor(
            [
                [p.start - difficulty * (p.start - p.minimum), p.start + difficulty * (p.maximum - p.start)]
                for p in PARAMETERS
            ],
            dtype=torch.float64,
        )

    @property
    def lead_done(self) -> bool:
        """Whether every lead stage has opened (all knobs probed and drawn)."""

        return self.lead_stage >= len(self.lead_stages)

    def _open_gate_if_due(self) -> None:
        while not self.lead_done:
            index, until = self.lead_stages[self.lead_stage]
            if float(self._ranges[index, UPPER]) < until:
                break
            self.lead_stage += 1

    def __call__(self, env_ids: torch.Tensor) -> TeamStart:
        """Starts for new episodes in ``env_ids``, in that order."""

        self._open_gate_if_due()
        ids = env_ids.detach().cpu().long()
        count = int(ids.numel())
        generator = self.generator
        evaluation = ids >= self.first_eval_env
        versus_best = (ids >= self.first_versus_best_env) & ~evaluation
        kind = torch.full((count,), SELFPLAY, dtype=torch.long)
        probe_draw = torch.rand(count, generator=generator, dtype=torch.float64) < self.probe_share
        kind[versus_best] = MATCH
        kind[versus_best & probe_draw] = PROBE
        kind[evaluation] = EVAL
        opponent = torch.full((count,), -1, dtype=torch.long)
        opponent[versus_best] = self.opponent_generation
        opponent[evaluation] = self.eval_opponent
        advantaged = torch.randint(0, 2, (count,), generator=generator)
        advantaged[kind == PROBE] = RED
        lead = 2 * advantaged + torch.randint(0, 2, (count,), generator=generator)

        low = self._ranges[:, 0].expand(count, -1).clone()
        high = self._ranges[:, 1].expand(count, -1).clone()
        knob = torch.randint(0, len(PARAMETERS), (count,), generator=generator)
        edge = torch.randint(0, 2, (count,), generator=generator)
        if not self.lead_done:
            # Only the stage's knob is probed; knobs of earlier stages keep
            # their ranges and every other knob stays at its start.
            knob[:] = self.lead_stages[self.lead_stage][0]
            starts = torch.tensor([p.start for p in PARAMETERS], dtype=torch.float64)
            held = torch.ones(len(PARAMETERS), dtype=torch.bool)
            for index, _ in self.lead_stages[: self.lead_stage + 1]:
                held[index] = False
            low[:, held] = starts[held]
            high[:, held] = starts[held]
        # Evaluation episodes: a fixed difficulty's ranges, either team attacking.
        difficulty = torch.full((count,), -1.0, dtype=torch.float64)
        eval_rows = torch.nonzero(kind == EVAL).flatten()
        if eval_rows.numel():
            choice = torch.randint(0, len(self.eval_difficulties), (int(eval_rows.numel()),), generator=generator)
            difficulty[eval_rows] = torch.tensor(self.eval_difficulties, dtype=torch.float64)[choice]
            fixed = torch.stack([self.difficulty_ranges(float(value)) for value in difficulty[eval_rows]])
            low[eval_rows] = fixed[:, :, 0]
            high[eval_rows] = fixed[:, :, 1]
        probe_rows = torch.nonzero(kind == PROBE).flatten()
        pinned = self._ranges[knob[probe_rows], edge[probe_rows]]
        low[probe_rows, knob[probe_rows]] = pinned
        high[probe_rows, knob[probe_rows]] = pinned

        # Every row draws _START_CANDIDATES whole starts at once (each with
        # its own values, the pinned one kept) and keeps the first that fits.
        copies = _START_CANDIDATES
        draw_low, draw_high = low.repeat_interleave(copies, 0), high.repeat_interleave(copies, 0)
        drawn = _uniform((count * copies, len(PARAMETERS)), draw_low, draw_high, generator)
        robot, yaw, ball, red_side, fits = team_starts(drawn, lead.repeat_interleave(copies), generator)
        fits = fits.view(count, copies)
        symmetric_kind = kind == MATCH
        legal = fits.any(dim=1) | symmetric_kind
        chosen = torch.arange(count) * copies + fits.to(torch.uint8).argmax(dim=1)
        values, robot, yaw, ball, red_side = drawn[chosen], robot[chosen], yaw[chosen], ball[chosen], red_side[chosen]
        stuck_probe = ~legal & (kind == PROBE)
        for index, side in zip(knob[stuck_probe].tolist(), edge[stuck_probe].tolist()):
            self._period_unplaced[index, side] += 1
        # Unplaceable starts and matches take a symmetric random start.
        symmetric = ~legal | symmetric_kind
        kind[stuck_probe] = MATCH
        rows = torch.nonzero(symmetric).flatten()
        if rows.numel():
            robot[rows], yaw[rows], ball[rows], red_side[rows] = match_starts(int(rows.numel()), generator)
            values[rows] = float("nan")
            advantaged[rows] = -1
            lead[rows] = -1
        knob[kind != PROBE] = -1
        edge[kind != PROBE] = -1
        return TeamStart(
            robot_xy=robot.float(),
            robot_yaw=torch.atan2(torch.sin(yaw), torch.cos(yaw)).float(),
            ball_xy=ball.float(),
            red_goal_side=red_side.long(),
            tags={
                "kind": kind,
                "advantaged_team": advantaged,
                "lead_robot": lead,
                "probe_knob": knob,
                "probe_edge": edge,
                "knob_values": values.float(),
                "opponent": opponent,
                "eval_difficulty": difficulty.float(),
            },
        )

    def record(self, episodes: Mapping[str, torch.Tensor]) -> int:
        """Add the probe results among finished ``episodes`` (success = red
        scored; probes against an older best policy are ignored) and move
        every edge whose buffer fills.  Returns the number of edge moves."""

        if not episodes:
            return 0
        current = (episodes["kind"] == PROBE) & (episodes["opponent"] == self.opponent_generation)
        moves = 0
        for index, edge, success in zip(
            episodes["probe_knob"][current].tolist(),
            episodes["probe_edge"][current].tolist(),
            episodes["red_goal"][current].tolist(),
        ):
            self._period_results[index, edge] += 1
            self._period_successes[index, edge] += int(success)
            self._buffer_count[index, edge] += 1
            self._buffer_successes[index, edge] += int(success)
            if int(self._buffer_count[index, edge]) < self.buffer_size:
                continue
            rate = int(self._buffer_successes[index, edge]) / int(self._buffer_count[index, edge])
            self._buffer_count[index, edge] = 0
            self._buffer_successes[index, edge] = 0
            if rate >= self.high_threshold:
                direction = 1
            elif rate <= self.low_threshold:
                direction = -1
            else:
                continue
            if self._move(index, edge, direction):
                self._period_moves[index, edge] += direction
                moves += 1
                self._open_gate_if_due()
        return moves

    def _move(self, index: int, edge: int, direction: int) -> bool:
        """Move one edge one step outward (+1) or inward (-1), as in the
        single-robot ADR."""

        parameter = PARAMETERS[index]
        low, high = self._ranges[index].tolist()
        if edge == UPPER:
            step = parameter.step_at(high)
            high = min(parameter.maximum, high + step) if direction > 0 else max(low, high - step)
        else:
            step = parameter.step_at(low)
            low = max(parameter.minimum, low - step) if direction > 0 else min(high, low + step)
        moved = [low, high] != self._ranges[index].tolist()
        self._ranges[index] = torch.tensor([low, high], dtype=torch.float64)
        return moved

    def new_opponent(self, generation: int) -> None:
        """The best policy was replaced: later starts are tagged with
        ``generation`` and half-filled probe buffers are dropped."""

        self.opponent_generation = int(generation)
        self._buffer_count.zero_()
        self._buffer_successes.zero_()

    def take_period_metrics(self) -> dict[str, Any]:
        """Ranges now, plus probe results, edge moves and unplaceable probes
        since the last call (one call per training iteration)."""

        knobs = {}
        for index, parameter in enumerate(PARAMETERS):
            low, high = self._ranges[index].tolist()
            knob: dict[str, Any] = {"low": low, "high": high}
            for edge, edge_name in ((LOWER, "low_edge"), (UPPER, "high_edge")):
                results = int(self._period_results[index, edge])
                knob[edge_name] = {
                    "probe_results": results,
                    "probe_success_rate": int(self._period_successes[index, edge]) / results if results else None,
                    "moves": int(self._period_moves[index, edge]),
                    "buffered": int(self._buffer_count[index, edge]),
                    "unplaced_probes": int(self._period_unplaced[index, edge]),
                }
            knobs[parameter.name] = knob
        for tensor in (self._period_results, self._period_successes, self._period_moves, self._period_unplaced):
            tensor.zero_()
        return {"opponent_generation": self.opponent_generation, "lead_stage": self.lead_stage, "knobs": knobs}

    def state_dict(self) -> dict[str, Any]:
        return {
            "parameter_names": [parameter.name for parameter in PARAMETERS],
            "ranges": self._ranges.tolist(),
            "buffer_count": self._buffer_count.tolist(),
            "buffer_successes": self._buffer_successes.tolist(),
            "opponent_generation": self.opponent_generation,
            "eval_opponent": self.eval_opponent,
            "lead_stage": self.lead_stage,
            "generator_state": self.generator.get_state(),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if list(state["parameter_names"]) != [parameter.name for parameter in PARAMETERS]:
            raise ValueError("checkpoint ADR knobs differ from PARAMETERS")
        self._ranges = torch.tensor(state["ranges"], dtype=torch.float64)
        self._buffer_count = torch.tensor(state["buffer_count"], dtype=torch.long)
        self._buffer_successes = torch.tensor(state["buffer_successes"], dtype=torch.long)
        self.opponent_generation = int(state["opponent_generation"])
        self.eval_opponent = int(state["eval_opponent"])
        self.lead_stage = int(state["lead_stage"])
        self.generator.set_state(state["generator_state"])
