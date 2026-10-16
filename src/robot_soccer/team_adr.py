"""Where 2v2 episodes start, and automatic domain randomization (ADR) over
those starts against the current best policy.

Four robots play in every environment: robots 0 and 1 are the red team,
2 and 3 the blue team.  Environments come in two kinds of slot, fixed for
the whole run:

- self-play slots (the first ``num_envs - num_versus_best_envs``): the
  learning policy plays all four robots.  Every episode is a ``selfplay``
  episode drawn from the current ADR ranges, with one team, chosen at
  random, as the advantaged team ("attackers") the ranges describe.
- versus-best slots (the last ``num_versus_best_envs``): the learning
  policy plays red and the current best policy (``league.BestPolicyGate``)
  plays blue.  Each episode is either a ``probe`` (red attacks, one knob
  pinned at its frontier, success = red scores) or a ``match`` (a
  symmetric random start, scored win/draw/loss).  Matches decide when the
  learner replaces the best policy; probes move the ADR frontiers.

ADR here is a simplified, one-sided version of OpenAI's (arXiv 1910.07113,
Section 5) and of the Puffer football ADR: each knob runs from its easy end
to a frontier.  Self-play episodes draw every knob uniformly between the
two, so easy starts stay in the mix.  Probe episodes pin one knob at its
frontier; once that frontier has ``buffer_size`` probe results, a success
rate at or above ``high_threshold`` moves it one step toward the hard end
and one at or below ``low_threshold`` one step back toward the easy end.
The three knobs follow the football ADR's ball distance, fetch distance and
defender head start:

- ``ball_goal_distance_m``: the ball's distance from the centre of the goal
  the attackers attack (easy 0.25 m, hard 8.3 m: the far corners);
- ``attacker_ball_distance_m``: each attacker's distance from the ball;
- ``defender_ball_distance_m``: each defender's distance from the ball
  (easy 8 m: the defenders start far away; hard 0.45 m).

Each robot draws its own distance from its team's range (a probe pins both
at the frontier); the recorded values are the nearest attacker's and the
nearest defender's.

All other start choices are uniform: the ball's angle off the goal's
centre line within +-80 degrees, where each robot stands around the ball,
every robot's heading, and which goal the attackers attack.  Starts that do
not fit (robots off the field, closer than ``ROBOT_SEPARATION_M`` to each
other or closer than ``ROBOT_BALL_CLEARANCE_M`` to the ball) are redrawn,
except a probe's pinned value.  A probe still unplaceable after that
becomes a match; any other start that does not fit falls back to a match
start.

Every start carries tags that come back in the finished-episode records:
``kind``, ``advantaged_team`` (0 red, 1 blue, -1 none), ``probe_knob``
(-1 if not a probe), ``knob_values`` and ``opponent_generation`` (which
best policy blue played; results from an older one are ignored).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping

import torch

from .task_limits import GOAL_CENTER_X_M

KINDS = ("selfplay", "probe", "match")
SELFPLAY, PROBE, MATCH = range(len(KINDS))
RED, BLUE = 0, 1
NUM_ROBOTS = 4
# Team of each robot slot.
ROBOT_TEAM = (RED, RED, BLUE, BLUE)

# A start is on the field when |x| and |y| are within these (metres).
ROBOT_FIELD_LIMIT_XY = (3.65, 2.15)
BALL_FIELD_LIMIT_XY = (3.97, 2.15)
# Base-to-base distance every pair of robots starts apart (the Go2 is about
# 0.7 m long), and base-to-ball distance every robot starts clear of the ball.
ROBOT_SEPARATION_M = 0.8
ROBOT_BALL_CLEARANCE_M = 0.4
# The ball's angle off the goal's centre line, seen from the goal centre.
MAX_BALL_ANGLE_RAD = math.radians(80.0)
_PLACEMENT_ROUNDS = 64
# Whole-start redraws (each with its own per-entity rounds) before falling back.
_PLACEMENT_RETRIES = 8


@dataclass(frozen=True)
class TeamKnob:
    """One knob: its easy end, its hard end, where its frontier starts and
    how far the frontier moves per decision."""

    name: str
    easy: float
    hard: float
    start: float
    step: float

    def clamp(self, value: float) -> float:
        low, high = sorted((self.easy, self.hard))
        return min(high, max(low, value))


KNOBS = (
    TeamKnob("ball_goal_distance_m", easy=0.25, hard=8.3, start=1.0, step=0.25),
    TeamKnob("attacker_ball_distance_m", easy=0.45, hard=7.0, start=1.0, step=0.25),
    TeamKnob("defender_ball_distance_m", easy=8.0, hard=0.45, start=6.0, step=0.25),
)
KNOB_INDEX = {knob.name: index for index, knob in enumerate(KNOBS)}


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


def _sign(count: int, generator: torch.Generator) -> torch.Tensor:
    return torch.randint(0, 2, (count,), generator=generator, dtype=torch.float64) * 2.0 - 1.0


def _uniform(shape: tuple[int, ...], low: Any, high: Any, generator: torch.Generator) -> torch.Tensor:
    return low + (high - low) * torch.rand(shape, generator=generator, dtype=torch.float64)


def start_is_legal(robot_xy: torch.Tensor, ball_xy: torch.Tensor) -> torch.Tensor:
    """``[n]`` whether each start fits: every robot and the ball on the
    field, robots apart from each other and clear of the ball."""

    robot_on = (robot_xy[..., 0].abs() <= ROBOT_FIELD_LIMIT_XY[0]) & (robot_xy[..., 1].abs() <= ROBOT_FIELD_LIMIT_XY[1])
    ball_on = (ball_xy[:, 0].abs() <= BALL_FIELD_LIMIT_XY[0]) & (ball_xy[:, 1].abs() <= BALL_FIELD_LIMIT_XY[1])
    pair = torch.cdist(robot_xy, robot_xy)
    pair = pair + torch.eye(NUM_ROBOTS, dtype=pair.dtype) * 1.0e6
    apart = pair.flatten(1).amin(dim=1) >= ROBOT_SEPARATION_M
    clear = torch.linalg.vector_norm(robot_xy - ball_xy[:, None], dim=-1).amin(dim=1) >= ROBOT_BALL_CLEARANCE_M
    return robot_on.all(dim=1) & ball_on & apart & clear


def knob_starts(
    low: torch.Tensor, high: torch.Tensor, advantaged_team: torch.Tensor, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Starts with ``advantaged_team`` (``[n]``, RED or BLUE) attacking and
    every knob drawn uniformly from ``[low, high]`` (``[n,3]`` in KNOBS
    order; a probe's pinned knob has low = high).  The ball is placed
    first, then each robot in turn, each redrawn (its angle around the goal
    or the ball, and its distance) until it fits.  Each robot draws its own
    distance from its team's knob range.

    Returns the realized knob values ``[n,3]`` (ball-goal distance, nearest
    attacker's and nearest defender's distance to the ball), robot xy
    ``[n,4,2]``, yaw ``[n,4]``, ball xy ``[n,2]``, red's goal side ``[n]``
    and ``[n]`` whether everything fitted.
    """

    count = low.shape[0]
    low, high = low.double(), high.double()
    attack_side = _sign(count, generator)
    distance = _uniform((count,), low[:, 0], high[:, 0], generator)

    def ball_at(angle: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            (
                attack_side[rows] * (GOAL_CENTER_X_M - distance[rows] * torch.cos(angle)),
                distance[rows] * torch.sin(angle),
            ),
            dim=1,
        )

    def ball_fits(ball: torch.Tensor) -> torch.Tensor:
        return (ball[:, 0].abs() <= BALL_FIELD_LIMIT_XY[0]) & (ball[:, 1].abs() <= BALL_FIELD_LIMIT_XY[1])

    ball = ball_at(_uniform((count,), -MAX_BALL_ANGLE_RAD, MAX_BALL_ANGLE_RAD, generator), torch.arange(count))
    for _ in range(_PLACEMENT_ROUNDS):
        rows = torch.nonzero(~ball_fits(ball)).flatten()
        if rows.numel() == 0:
            break
        angle = _uniform((int(rows.numel()),), -MAX_BALL_ANGLE_RAD, MAX_BALL_ANGLE_RAD, generator)
        ball[rows] = ball_at(angle, rows)
    legal = ball_fits(ball)

    # Robot slots on the attacking team draw from the attacker range.
    on_attack = (torch.tensor(ROBOT_TEAM)[None, :] == RED) == (advantaged_team == RED)[:, None]
    radius_low = torch.where(on_attack, low[:, 1, None], low[:, 2, None])
    radius_high = torch.where(on_attack, high[:, 1, None], high[:, 2, None])
    robot = torch.zeros(count, NUM_ROBOTS, 2, dtype=torch.float64)
    for slot in range(NUM_ROBOTS):
        placed = torch.zeros(count, dtype=torch.bool)
        for _ in range(_PLACEMENT_ROUNDS):
            rows = torch.nonzero(~placed).flatten()
            if rows.numel() == 0:
                break
            size = (int(rows.numel()),)
            radius = _uniform(size, radius_low[rows, slot], radius_high[rows, slot], generator)
            around = _uniform(size, -math.pi, math.pi, generator)
            candidate = ball[rows] + radius[:, None] * torch.stack((torch.cos(around), torch.sin(around)), dim=1)
            fits = (candidate[:, 0].abs() <= ROBOT_FIELD_LIMIT_XY[0]) & (
                candidate[:, 1].abs() <= ROBOT_FIELD_LIMIT_XY[1]
            )
            if slot:
                nearest = torch.linalg.vector_norm(robot[rows, :slot] - candidate[:, None], dim=-1).amin(dim=1)
                fits &= nearest >= ROBOT_SEPARATION_M
            robot[rows[fits], slot] = candidate[fits]
            placed[rows[fits]] = True
        legal &= placed
    yaw = _uniform((count, NUM_ROBOTS), -math.pi, math.pi, generator)
    red_side = torch.where(advantaged_team == RED, attack_side, -attack_side)
    to_ball = torch.linalg.vector_norm(robot - ball[:, None], dim=-1)
    inf = torch.full_like(to_ball, math.inf)
    values = torch.stack(
        (
            distance,
            torch.where(on_attack, to_ball, inf).amin(dim=1),
            torch.where(on_attack, inf, to_ball).amin(dim=1),
        ),
        dim=1,
    )
    return values, robot, yaw, ball, red_side, legal


def match_starts(count: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetric random starts: ball and robots uniform over the field,
    uniform headings, a random goal for red.  Redrawn until they fit; after
    ``_PLACEMENT_ROUNDS`` the rest take a fixed mirrored layout."""

    def draw(n: int) -> tuple[torch.Tensor, torch.Tensor]:
        limit = torch.tensor(ROBOT_FIELD_LIMIT_XY, dtype=torch.float64)
        robot = _uniform((n, NUM_ROBOTS, 2), -limit, limit, generator)
        ball_limit = torch.tensor(BALL_FIELD_LIMIT_XY, dtype=torch.float64) - 0.3
        ball = _uniform((n, 2), -ball_limit, ball_limit, generator)
        return robot, ball

    robot, ball = draw(count)
    legal = start_is_legal(robot, ball)
    for _ in range(_PLACEMENT_ROUNDS):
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
    return robot, yaw, ball, _sign(count, generator)


class TeamADR:
    """The knob frontiers, how starts sample them, and how probe results
    move them.  Call it with the env ids being reset to get a
    ``TeamStart``; ``record`` reads the probe results back."""

    def __init__(
        self,
        *,
        num_envs: int,
        num_versus_best_envs: int,
        probe_share: float = 0.5,
        buffer_size: int = 64,
        low_threshold: float = 0.2,
        high_threshold: float = 0.4,
        seed: int = 0,
    ) -> None:
        if not 0 <= num_versus_best_envs <= num_envs:
            raise ValueError("num_versus_best_envs must be within [0, num_envs]")
        if not 0.0 <= probe_share <= 1.0:
            raise ValueError("probe_share must be in [0, 1]")
        if not 0.0 <= low_threshold < high_threshold <= 1.0:
            raise ValueError("need 0 <= low_threshold < high_threshold <= 1")
        if buffer_size < 1:
            raise ValueError("buffer_size must be positive")
        self.first_versus_best_env = num_envs - num_versus_best_envs
        self.probe_share = float(probe_share)
        self.buffer_size = int(buffer_size)
        self.low_threshold = float(low_threshold)
        self.high_threshold = float(high_threshold)
        self.generator = torch.Generator().manual_seed(int(seed))
        # Which best policy versus-best episodes started against.
        self.opponent_generation = 0
        self.frontiers = torch.tensor([knob.start for knob in KNOBS], dtype=torch.float64)
        self._buffer_count = torch.zeros(len(KNOBS), dtype=torch.long)
        self._buffer_successes = torch.zeros(len(KNOBS), dtype=torch.long)
        self._period_results = torch.zeros(len(KNOBS), dtype=torch.long)
        self._period_successes = torch.zeros(len(KNOBS), dtype=torch.long)
        self._period_moves = torch.zeros(len(KNOBS), dtype=torch.long)
        self._period_unplaced = torch.zeros(len(KNOBS), dtype=torch.long)

    def ranges(self) -> torch.Tensor:
        """``[3,2]`` current (low, high) of each knob, in KNOBS order."""

        easy = torch.tensor([knob.easy for knob in KNOBS], dtype=torch.float64)
        return torch.stack((torch.minimum(easy, self.frontiers), torch.maximum(easy, self.frontiers)), dim=1)

    def __call__(self, env_ids: torch.Tensor) -> TeamStart:
        """Starts for new episodes in ``env_ids``, in that order."""

        ids = env_ids.detach().cpu().long()
        count = int(ids.numel())
        generator = self.generator
        versus_best = ids >= self.first_versus_best_env
        kind = torch.full((count,), SELFPLAY, dtype=torch.long)
        probe_draw = torch.rand(count, generator=generator, dtype=torch.float64) < self.probe_share
        kind[versus_best] = MATCH
        kind[versus_best & probe_draw] = PROBE
        advantaged = torch.randint(0, 2, (count,), generator=generator)
        advantaged[kind == PROBE] = RED

        ranges = self.ranges()
        low = ranges[:, 0].expand(count, -1).clone()
        high = ranges[:, 1].expand(count, -1).clone()
        knob = torch.randint(0, len(KNOBS), (count,), generator=generator)
        probe_rows = torch.nonzero(kind == PROBE).flatten()
        pinned = self.frontiers[knob[probe_rows]]
        low[probe_rows, knob[probe_rows]] = pinned
        high[probe_rows, knob[probe_rows]] = pinned

        values, robot, yaw, ball, red_side, legal = knob_starts(low, high, advantaged, generator)
        legal |= kind == MATCH
        for _ in range(_PLACEMENT_RETRIES):
            redo = torch.nonzero(~legal).flatten()
            if redo.numel() == 0:
                break
            values[redo], robot[redo], yaw[redo], ball[redo], red_side[redo], legal[redo] = knob_starts(
                low[redo], high[redo], advantaged[redo], generator
            )
        for index in knob[~legal & (kind == PROBE)].tolist():
            self._period_unplaced[index] += 1
        # Unplaceable starts and matches take a symmetric random start.
        symmetric = ~legal | (kind == MATCH)
        kind[~legal & (kind == PROBE)] = MATCH
        rows = torch.nonzero(symmetric).flatten()
        if rows.numel():
            robot[rows], yaw[rows], ball[rows], red_side[rows] = match_starts(int(rows.numel()), generator)
            values[rows] = float("nan")
            advantaged[rows] = -1
        knob[kind != PROBE] = -1
        return TeamStart(
            robot_xy=robot.float(),
            robot_yaw=torch.atan2(torch.sin(yaw), torch.cos(yaw)).float(),
            ball_xy=ball.float(),
            red_goal_side=red_side.long(),
            tags={
                "kind": kind,
                "advantaged_team": advantaged,
                "probe_knob": knob,
                "knob_values": values.float(),
                "opponent_generation": torch.full((count,), self.opponent_generation, dtype=torch.long),
            },
        )

    def record(self, episodes: Mapping[str, torch.Tensor]) -> int:
        """Add the probe results among finished ``episodes`` (success = red
        scored; probes against an older best policy are ignored) and move
        every frontier whose buffer fills.  Returns the number of moves."""

        if not episodes:
            return 0
        current = (episodes["kind"] == PROBE) & (episodes["opponent_generation"] == self.opponent_generation)
        moves = 0
        for index, success in zip(episodes["probe_knob"][current].tolist(), episodes["red_goal"][current].tolist()):
            self._period_results[index] += 1
            self._period_successes[index] += int(success)
            self._buffer_count[index] += 1
            self._buffer_successes[index] += int(success)
            if int(self._buffer_count[index]) < self.buffer_size:
                continue
            rate = int(self._buffer_successes[index]) / int(self._buffer_count[index])
            self._buffer_count[index] = 0
            self._buffer_successes[index] = 0
            if rate >= self.high_threshold:
                direction = 1
            elif rate <= self.low_threshold:
                direction = -1
            else:
                continue
            knob = KNOBS[index]
            toward_hard = math.copysign(1.0, knob.hard - knob.easy)
            before = float(self.frontiers[index])
            after = knob.clamp(before + direction * toward_hard * knob.step)
            if after != before:
                self.frontiers[index] = after
                self._period_moves[index] += direction
                moves += 1
        return moves

    def new_opponent(self, generation: int) -> None:
        """The best policy was replaced: later starts are tagged with
        ``generation`` and half-filled probe buffers are dropped."""

        self.opponent_generation = int(generation)
        self._buffer_count.zero_()
        self._buffer_successes.zero_()

    def take_period_metrics(self) -> dict[str, Any]:
        """Frontiers, ranges and probe results since the last call."""

        knobs = {}
        ranges = self.ranges()
        for index, knob in enumerate(KNOBS):
            results = int(self._period_results[index])
            knobs[knob.name] = {
                "frontier": float(self.frontiers[index]),
                "low": float(ranges[index, 0]),
                "high": float(ranges[index, 1]),
                "probe_results": results,
                "probe_success_rate": int(self._period_successes[index]) / results if results else None,
                "moves": int(self._period_moves[index]),
                "buffered": int(self._buffer_count[index]),
                "unplaced_probes": int(self._period_unplaced[index]),
            }
        for tensor in (self._period_results, self._period_successes, self._period_moves, self._period_unplaced):
            tensor.zero_()
        return {"opponent_generation": self.opponent_generation, "knobs": knobs}

    def state_dict(self) -> dict[str, Any]:
        return {
            "knob_names": [knob.name for knob in KNOBS],
            "frontiers": self.frontiers.tolist(),
            "buffer_count": self._buffer_count.tolist(),
            "buffer_successes": self._buffer_successes.tolist(),
            "opponent_generation": self.opponent_generation,
            "generator_state": self.generator.get_state(),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if list(state["knob_names"]) != [knob.name for knob in KNOBS]:
            raise ValueError("checkpoint ADR knobs differ from KNOBS")
        self.frontiers = torch.tensor(state["frontiers"], dtype=torch.float64)
        self._buffer_count = torch.tensor(state["buffer_count"], dtype=torch.long)
        self._buffer_successes = torch.tensor(state["buffer_successes"], dtype=torch.long)
        self.opponent_generation = int(state["opponent_generation"])
        self.generator.set_state(state["generator_state"])
