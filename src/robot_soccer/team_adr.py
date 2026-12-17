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
that grow away from the start (``ADRParameter.step_at``).  Every edge has a
revision that counts its moves, and a probe carries the revision of the
edge it pinned (``probe_revision``): a result counts only while that edge
is still where the probe was played.  Thousands of probes are in flight at
once, so without it a cohort of 128 probes pinned at one value moved its
edge twice, the second time on 64 results from a value the edge had
already left (stale results are dropped and counted, ``stale_dropped``).
A probe whose
start does not fit on the field counts as a failure: in the 2026-11-07
study the robot-ball range grew to its 8 m limit, where no start fits, and
stayed there untested while the attacker came to score only from 0.45 m.  There is no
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

Defense episodes (``defense_share`` of self-play episodes, 0 by default)
train the defenders.  The defenders are idle in ordinary episodes because
they start too far away to stop a goal; here they start near the goal they
defend, each ``defender_spot_distance_m`` from its block spot on the line
from that goal's centre to the ball (``DEFENDER_SPOTS_M``: a keeper 0.7 m
out and a second defender 1.6 m out), so at the knob's start value of 0
standing still blocks the shot, and as the knob widens they must move to
get in its way.  The ball and the lead attacker come from the attacker's
scoring band (``scoring_band_high``: from each knob's start value out to
where self-play attack episodes stop scoring at least half the time), not
the whole ADR range, whose edges sit where it scores 20-40% of the time,
with the ball at least ``DEFENSE_MIN_BALL_GOAL_M`` from goal to leave room
for the defenders; so the attacker alone would usually score from there.
Defense episodes only start once every attack stage has opened and the
ball-goal band reaches ``defense_trigger_m`` (``DEFENSE_TRIGGER_BALL_GOAL_M``
by default; ``defense_active``).  The band is measured in self-play, so as
the policy learns to defend it narrows: on 2026-11-26 it never reached 2.5 m
in two of three seeds over 16,000 updates and those seeds played no defense
episodes at all.  A lower trigger (0: as soon as the stages have opened)
starts them anyway, the ball then drawn out to at least
``DEFENSE_TRIGGER_BALL_GOAL_M`` from goal even where the band ends nearer.
A ``probe_share`` of them probe the defense knob, in self-play: the
learner attacks itself, so success = the attack did not score measures
defense against an attacker that can score (a versus-best probe would
pit it against the best policy, which may be the untrained first one).
The same shared policy plays both sides, so the attacker also learns to
beat defenders.

Starts that do not fit (robots off the field, closer than
``ROBOT_SEPARATION_M`` to each other or closer than
``ROBOT_BALL_CLEARANCE_M`` to the ball) are redrawn, except a probe's
pinned value.  A probe still unplaceable after that counts as a failure at
its edge (attack probes in versus-best slots and defense probes in
self-play alike) and becomes a match; any other start that does not fit
takes a match start.  With ``placement_retries`` (0 by default) a
self-play, probe or defense start that does not fit among its
``_START_CANDIDATES`` draws gets up to that many more rounds of as many
draws first, the pinned value kept.  Far robot-ball values fit only with
the ball near a corner of the attacked half: on 2026-11-25 the robot-ball
edge stalled at 5.5-6.5 m of 8 m with about two thirds of its probes
unplaced after 32 draws (counted as failures) while 87-94% of the placed
ones scored, so the edge measured the sampler, not the attacker.

Every start carries tags that come back in the finished-episode records:
``kind``, ``defense`` (a defense episode), ``advantaged_team`` (the
attacking team: 0 red, 1 blue, -1 none),
``probe_knob``, ``probe_edge`` and ``probe_revision`` (-1 if not a probe),
``knob_values`` (the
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
from .task_limits import GOAL_CENTER_X_M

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
    # Defense episodes only: how far each defender starts from its block
    # spot (DEFENDER_SPOTS_M; 0: standing in the shot's path; 4 m: about
    # anywhere in the defended half).
    ADRParameter("defender_spot_distance_m", 0.0, 4.0, 0.0, 0.05, 0.5),
)
PARAMETER_INDEX = {parameter.name: index for index, parameter in enumerate(PARAMETERS)}
OTHERS = PARAMETER_INDEX["others_ball_distance_m"]
DEFENSE = PARAMETER_INDEX["defender_spot_distance_m"]

# A start is on the field when |x| and |y| are within these (metres).
ROBOT_FIELD_LIMIT_XY = (3.65, 2.15)
BALL_FIELD_LIMIT_XY = (3.97, 2.15)
# How episodes start (``TeamADR(design=...)``): the knobs each design uses,
# and how it places the robots other than the ball (``team_starts``).
DESIGNS = {
    # Every knob; the others at least the team knob's distance from the ball.
    "staged": (tuple(range(6)), "minimum"),
    # Arm A: the single-robot knobs; every robot drawn from the robot-ball range.
    "shared": (tuple(range(5)), "shared"),
    # Arm B: only the ball's place; all four robots anywhere on the field.
    "ball": ((0, 4), "uniform"),
}
# Arm A: the other robots start at least this far from the ball (four robots
# 0.8 m apart around a ball need room), and until the robot-ball range
# reaches LANE_GUARD_UNTIL_M no defender starts nearer the attacked goal than
# the ball, so that the lead attacker can score from the earliest starts.
OTHER_FLOOR_M = 1.0
# ... and their band reaches at least this far, so that three robots fit
# next to the lead attacker even at the start (robot-ball range a point at
# 0.45 m, ball 0.25 m from the goal).
OTHER_BAND_M = 2.0
LANE_GUARD_UNTIL_M = 2.0
# Defense episodes: the block spots of the two defenders, this far from the
# centre of the goal they defend along the line to the ball (a keeper
# 0.7 m out, the first robot the field allows there, and a second robot
# 0.9 m in front of it); the ball then starts at least this far from that
# goal, so both spots fit between it and the goal clear of the ball.
DEFENDER_SPOTS_M = (0.7, 1.6)
DEFENSE_MIN_BALL_GOAL_M = 2.0
# The attacker's scoring band (``TeamADR.scoring_band_high``): each attack
# knob's limits split into SCORING_BINS bins, a bin counting once it holds
# SCORING_MIN_EPISODES self-play attack episodes of which SCORING_RATE
# scored; results fade over about SCORING_WINDOW episodes.  Defense
# episodes start once the ball-goal band reaches DEFENSE_TRIGGER_BALL_GOAL_M,
# so balls from DEFENSE_MIN_BALL_GOAL_M out to there are ones it scores from.
SCORING_BINS = 32
SCORING_MIN_EPISODES = 30
SCORING_RATE = 0.5
SCORING_WINDOW = 20000
DEFENSE_TRIGGER_BALL_GOAL_M = 2.5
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


# The lead stages as team_train's --lead-stages takes them: knob:upper-edge
# pairs, comma separated, in order.
DEFAULT_LEAD_STAGES = "robot_ball_distance_m:4,ball_goal_distance_m:4"


def parse_lead_stages(text: str) -> tuple[tuple[str, float], ...]:
    """``knob:until,knob:until`` -> ((knob, until), ...); empty: no stages."""

    stages = []
    for part in (piece.strip() for piece in text.split(",")):
        if not part:
            continue
        name, _, until = part.partition(":")
        if name not in PARAMETER_INDEX or not until:
            raise ValueError(f"bad lead stage {part!r}: want knob:upper-edge")
        stages.append((name, float(until)))
    return tuple(stages)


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
    *,
    placement: str = "minimum",
    shared_range: torch.Tensor | None = None,
    lane_guard: bool = False,
    defense: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Starts whose ball realizes the single-robot ball knobs of ``values``
    (``[n,6]`` in PARAMETERS order) for the team of robot slot ``lead``
    (``[n]``), and whose robots are placed by ``placement``:

    - ``"minimum"``: the lead attacker by the single-robot knobs, every
      other robot anywhere on the field at least ``values[:, OTHERS]`` from
      the ball, or as far as the field allows (of ``_OTHER_CANDIDATES``
      spots drawn uniformly over the field, the first that far and clear of
      the robots already placed, else the farthest clear one);
    - ``"shared"``: the lead attacker by the single-robot knobs, every other
      robot at a distance from the ball drawn from ``shared_range`` (``[n,2]``,
      the robot-ball knob's range), widened to at least
      ``[OTHER_FLOOR_M, OTHER_BAND_M]``, around the ball at random; with
      ``lane_guard`` no defender stands nearer the attacked goal than the
      ball;
    - ``"uniform"``: all four robots anywhere on the field, clear of the
      ball and of each other (``lead`` only says which team attacks).

    In rows where ``defense`` (``[n]`` bool) is set, the two defenders are
    placed before anyone else but the lead attacker, each
    ``values[:, DEFENSE]`` from its block spot (``DEFENDER_SPOTS_M`` along
    the line from the attacked goal's centre to the ball, kept on the
    field) in a random direction, so at 0 they stand in the shot's path.

    Returns robot xy ``[n,4,2]``, yaw ``[n,4]``, ball xy ``[n,2]``, red's
    goal side ``[n]`` and ``[n]`` whether everything fitted."""

    count = values.shape[0]
    single, legal = reset_geometry(values[:, :OTHERS], generator)
    rows = torch.arange(count)
    ball = single.ball_xy.double()
    robot = torch.zeros(count, NUM_ROBOTS, 2, dtype=torch.float64)
    yaw = _uniform((count, NUM_ROBOTS), -math.pi, math.pi, generator)
    placed = torch.zeros(count, NUM_ROBOTS, dtype=torch.bool)
    if placement == "uniform":
        # Only the ball has to fit; the single-robot robot placement is unused.
        legal = (ball[:, 0].abs() <= BALL_FIELD_LIMIT_XY[0]) & (ball[:, 1].abs() <= BALL_FIELD_LIMIT_XY[1])
    else:
        robot[rows, lead] = single.robot_xy.double()
        yaw[rows, lead] = single.robot_yaw.double()
        placed[rows, lead] = True
    lead_team = torch.tensor(ROBOT_TEAM)[lead]
    attack_side = single.goal_side.double()
    limit = torch.tensor(ROBOT_FIELD_LIMIT_XY, dtype=torch.float64)
    if defense is not None and bool(defense.any()):
        goal = torch.stack((attack_side * GOAL_CENTER_X_M, torch.zeros_like(attack_side)), dim=1)
        unit = (ball - goal) / torch.linalg.vector_norm(ball - goal, dim=1, keepdim=True).clamp(min=1.0e-9)
        defending_team = 1 - lead_team
        radius = values[:, DEFENSE].double()
        for order, along in enumerate(DEFENDER_SPOTS_M):
            slot_of_row = 2 * defending_team + order
            spot = torch.maximum(torch.minimum(goal + along * unit, limit), -limit)
            around = _uniform((count, _OTHER_CANDIDATES), -math.pi, math.pi, generator)
            candidate = spot[:, None] + radius[:, None, None] * torch.stack((torch.cos(around), torch.sin(around)), -1)
            on_field = (candidate[..., 0].abs() <= limit[0]) & (candidate[..., 1].abs() <= limit[1])
            to_ball = torch.linalg.vector_norm(candidate - ball[:, None], dim=-1)
            gap = torch.linalg.vector_norm(robot[:, None] - candidate[:, :, None], dim=-1)
            gap = torch.where(placed[:, None], gap, torch.full_like(gap, math.inf))
            clear = (
                defense[:, None]
                & on_field
                & (gap.amin(dim=2) >= ROBOT_SEPARATION_M)
                & (to_ball >= ROBOT_BALL_CLEARANCE_M)
            )
            choice = clear.to(torch.uint8).argmax(dim=1)
            found = clear.any(dim=1)
            robot[rows[found], slot_of_row[found]] = candidate[found, choice[found]]
            placed[rows[found], slot_of_row[found]] = True
            legal &= found | ~defense
    for slot in range(NUM_ROBOTS):
        shape = (count, _OTHER_CANDIDATES)
        if placement == "shared":
            assert shared_range is not None
            low = shared_range[:, 0].clamp(min=OTHER_FLOOR_M)
            high = shared_range[:, 1].clamp(min=OTHER_BAND_M)
            radius = _uniform(shape, low[:, None], high[:, None], generator)
            around = _uniform(shape, -math.pi, math.pi, generator)
            candidate = ball[:, None] + radius[..., None] * torch.stack((torch.cos(around), torch.sin(around)), dim=-1)
            on_field = (candidate[..., 0].abs() <= limit[0]) & (candidate[..., 1].abs() <= limit[1])
        else:
            candidate = _uniform((count, _OTHER_CANDIDATES, 2), -limit, limit, generator)
            on_field = torch.ones(shape, dtype=torch.bool)
        to_ball = torch.linalg.vector_norm(candidate - ball[:, None], dim=-1)
        gap = torch.linalg.vector_norm(robot[:, None] - candidate[:, :, None], dim=-1)
        gap = torch.where(placed[:, None], gap, torch.full_like(gap, math.inf))
        clear = on_field & (gap.amin(dim=2) >= ROBOT_SEPARATION_M) & (to_ball >= ROBOT_BALL_CLEARANCE_M)
        if placement == "minimum":
            far_enough = clear & (to_ball >= values[:, OTHERS, None].double())
            farthest = torch.where(clear, to_ball, torch.full_like(to_ball, -1.0)).argmax(dim=1)
            choice = torch.where(far_enough.any(dim=1), far_enough.to(torch.uint8).argmax(dim=1), farthest)
        else:
            if lane_guard:
                defender = ROBOT_TEAM[slot] != lead_team
                ahead = (candidate[..., 0] - ball[:, None, 0]) * attack_side[:, None] > 0
                clear &= ~(defender[:, None] & ahead)
            choice = clear.to(torch.uint8).argmax(dim=1)
        free = ~placed[:, slot]
        found = clear.any(dim=1) & free
        robot[found, slot] = candidate[found, choice[found]]
        placed[found, slot] = True
        legal &= found | ~free
    lead_red = lead_team == RED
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
        design: str = "shared",
        defense_share: float = 0.0,
        placement_retries: int = 0,
        defense_trigger_m: float = DEFENSE_TRIGGER_BALL_GOAL_M,
    ) -> None:
        if min(num_versus_best_envs, num_eval_envs) < 0 or num_versus_best_envs + num_eval_envs > num_envs:
            raise ValueError("versus-best and evaluation slots must fit in num_envs")
        if not 0.0 <= probe_share <= 1.0:
            raise ValueError("probe_share must be in [0, 1]")
        if not 0.0 <= low_threshold < high_threshold <= 1.0:
            raise ValueError("need 0 <= low_threshold < high_threshold <= 1")
        if buffer_size < 1:
            raise ValueError("buffer_size must be positive")
        if design not in DESIGNS:
            raise ValueError(f"design must be one of {tuple(DESIGNS)}")
        if not 0.0 <= defense_share <= 1.0:
            raise ValueError("defense_share must be in [0, 1]")
        if placement_retries < 0:
            raise ValueError("placement_retries must not be negative")
        self.placement_retries = int(placement_retries)
        if not defense_trigger_m >= 0.0:
            raise ValueError("defense_trigger_m must not be negative")
        self.defense_trigger_m = float(defense_trigger_m)
        if defense_share > 0.0 and design == "ball":
            raise ValueError("defense episodes need a lead attacker: not with the ball design")
        self.defense_share = float(defense_share)
        self.design = design
        self.active_knobs, self.placement = DESIGNS[design]
        if design == "ball":
            # Two knobs, both about the ball: no stages.
            lead_stages = ()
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
        # How many times each edge has moved (its revision; probes carry the
        # one they pinned), and results dropped this period because their
        # edge had moved since they started.
        self._revision = torch.zeros(shape, dtype=torch.long)
        self._period_stale = torch.zeros(shape, dtype=torch.long)
        # Self-play attack episodes and how many of them scored, per knob and
        # bin of its value (faded; ``scoring_band_high``).
        self._attempts = torch.zeros(len(PARAMETERS), SCORING_BINS, dtype=torch.float64)
        self._scored = torch.zeros(len(PARAMETERS), SCORING_BINS, dtype=torch.float64)

    def ranges(self) -> torch.Tensor:
        """A copy of the current ``[low, high]`` per knob, in PARAMETERS order."""

        return self._ranges.clone()

    def set_range(self, name: str, low: float, high: float) -> None:
        """Set one range directly (tests and restarts), clamped to its limits."""

        index = PARAMETER_INDEX[name]
        parameter = PARAMETERS[index]
        low, high = max(parameter.minimum, float(low)), min(parameter.maximum, float(high))
        if low > high:
            raise ValueError("low must not exceed high")
        new = torch.tensor([low, high], dtype=torch.float64)
        # An edge set somewhere else is a new edge: results from probes of
        # the old value are stale.
        changed = new != self._ranges[index]
        self._revision[index, changed] += 1
        self._buffer_count[index, changed] = 0
        self._buffer_successes[index, changed] = 0
        self._ranges[index] = new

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

    def scoring_band_high(self) -> torch.Tensor:
        """``[knobs]`` the upper end of the band each knob's value scores in:
        from its start value outward, every bin (``SCORING_BINS``) with at
        least ``SCORING_MIN_EPISODES`` recent self-play attack episodes of
        which at least ``SCORING_RATE`` scored, up to the first bin that
        falls short or lacks episodes, and never past the knob's range.
        The start value itself when even its own bin falls short.  Unlike
        the ADR range, whose edges sit where the attacker scores 20-40% of
        the time, this is where it scores most of the time; defense
        episodes draw the attack from it."""

        high = torch.tensor([parameter.start for parameter in PARAMETERS], dtype=torch.float64)
        for index, parameter in enumerate(PARAMETERS):
            width = (parameter.maximum - parameter.minimum) / SCORING_BINS
            first = min(int((parameter.start - parameter.minimum) / width), SCORING_BINS - 1)
            for bin_index in range(first, SCORING_BINS):
                attempts = float(self._attempts[index, bin_index])
                if attempts < SCORING_MIN_EPISODES or float(self._scored[index, bin_index]) < SCORING_RATE * attempts:
                    break
                high[index] = parameter.minimum + (bin_index + 1) * width
        return torch.minimum(high, self._ranges[:, UPPER])

    @property
    def defense_active(self) -> bool:
        """Whether defense episodes are being played: they are asked for
        (``defense_share``), every attack stage has opened, and the attacker
        scores from a ball ``defense_trigger_m`` from goal
        (``scoring_band_high``; DEFENSE_TRIGGER_BALL_GOAL_M by default, far
        enough out for defenders to fit; 0: no condition on the band)."""

        if not (self.defense_share > 0.0 and self.lead_done):
            return False
        if self.defense_trigger_m <= 0.0:
            return True
        return float(self.scoring_band_high()[PARAMETER_INDEX["ball_goal_distance_m"]]) >= self.defense_trigger_m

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
        active = torch.tensor(self.active_knobs)
        knob = active[torch.randint(0, len(active), (count,), generator=generator)]
        edge = torch.randint(0, 2, (count,), generator=generator)
        # Defense episodes: a share of self-play once defense is active, a
        # ``probe_share`` of them probing the defense knob (the learner
        # attacks itself from its scoring band, so success = no goal
        # measures defense against an attacker that can score).
        defense = torch.zeros(count, dtype=torch.bool)
        defense_probe = torch.zeros(count, dtype=torch.bool)
        if self.defense_active:
            share_draw = torch.rand(count, generator=generator, dtype=torch.float64) < self.defense_share
            defense = (kind == SELFPLAY) & share_draw
            probe_draw = torch.rand(count, generator=generator, dtype=torch.float64) < self.probe_share
            defense_probe = defense & probe_draw
            knob[defense_probe] = DEFENSE
        advantaged = torch.randint(0, 2, (count,), generator=generator)
        advantaged[kind == PROBE] = RED
        lead = 2 * advantaged + torch.randint(0, 2, (count,), generator=generator)

        low = self._ranges[:, 0].expand(count, -1).clone()
        high = self._ranges[:, 1].expand(count, -1).clone()
        starts = torch.tensor([p.start for p in PARAMETERS], dtype=torch.float64)
        unused = torch.ones(len(PARAMETERS), dtype=torch.bool)
        unused[active] = False
        low[:, unused] = starts[unused]
        high[:, unused] = starts[unused]
        if not self.lead_done:
            # Only the stage's knob is probed; knobs of earlier stages keep
            # their ranges and every other knob stays at its start.
            knob[:] = self.lead_stages[self.lead_stage][0]
            held = torch.ones(len(PARAMETERS), dtype=torch.bool)
            for index, _ in self.lead_stages[: self.lead_stage + 1]:
                held[index] = False
            low[:, held] = starts[held]
            high[:, held] = starts[held]
        # Defense episodes draw the defense knob from its range, every attack
        # knob from its scoring band, and the ball at least
        # DEFENSE_MIN_BALL_GOAL_M out (the band reaches past that).
        if bool(defense.any()):
            low[defense, DEFENSE] = self._ranges[DEFENSE, LOWER]
            high[defense, DEFENSE] = self._ranges[DEFENSE, UPPER]
            band = self.scoring_band_high()
            high[defense[:, None] & ~unused[None, :]] = torch.maximum(
                torch.minimum(high, band[None, :]), low
            )[defense[:, None] & ~unused[None, :]]
            ball_goal = PARAMETER_INDEX["ball_goal_distance_m"]
            low[defense, ball_goal] = low[defense, ball_goal].clamp(min=DEFENSE_MIN_BALL_GOAL_M)
            # A lowered trigger can start defense while the band ends short of
            # DEFENSE_MIN_BALL_GOAL_M: the ball still goes out to at least
            # DEFENSE_TRIGGER_BALL_GOAL_M (with the default trigger the band
            # already reaches it, so this changes nothing).
            high[defense, ball_goal] = high[defense, ball_goal].clamp(min=DEFENSE_TRIGGER_BALL_GOAL_M)
        # Evaluation episodes: a fixed difficulty's ranges, either team attacking.
        difficulty = torch.full((count,), -1.0, dtype=torch.float64)
        eval_rows = torch.nonzero(kind == EVAL).flatten()
        if eval_rows.numel():
            choice = torch.randint(0, len(self.eval_difficulties), (int(eval_rows.numel()),), generator=generator)
            difficulty[eval_rows] = torch.tensor(self.eval_difficulties, dtype=torch.float64)[choice]
            fixed = torch.stack([self.difficulty_ranges(float(value)) for value in difficulty[eval_rows]])
            low[eval_rows] = fixed[:, :, 0]
            high[eval_rows] = fixed[:, :, 1]
        probe_rows = torch.nonzero((kind == PROBE) | defense_probe).flatten()
        pinned = self._ranges[knob[probe_rows], edge[probe_rows]]
        low[probe_rows, knob[probe_rows]] = pinned
        high[probe_rows, knob[probe_rows]] = pinned
        # Each probe remembers which position of its edge it tests.
        revision = torch.full((count,), -1, dtype=torch.long)
        revision[probe_rows] = self._revision[knob[probe_rows], edge[probe_rows]]

        # Every row draws _START_CANDIDATES whole starts at once (each with
        # its own values, the pinned one kept) and keeps the first that fits.
        # Evaluation rows use the reference placement whatever the design,
        # so that every design is scored on the same starts.
        copies = _START_CANDIDATES
        draw_low, draw_high = low.repeat_interleave(copies, 0), high.repeat_interleave(copies, 0)
        drawn = _uniform((count * copies, len(PARAMETERS)), draw_low, draw_high, generator)
        values = torch.zeros(count, len(PARAMETERS), dtype=torch.float64)
        robot = torch.zeros(count, NUM_ROBOTS, 2, dtype=torch.float64)
        yaw = torch.zeros(count, NUM_ROBOTS, dtype=torch.float64)
        ball = torch.zeros(count, 2, dtype=torch.float64)
        red_side = torch.ones(count, dtype=torch.long)
        fits = torch.zeros(count, dtype=torch.bool)
        robot_ball = PARAMETER_INDEX["robot_ball_distance_m"]
        for rows_mask, placement in ((kind == EVAL, "minimum"), (kind != EVAL, self.placement)):
            rows = torch.nonzero(rows_mask).flatten()
            if rows.numel() == 0:
                continue
            copied = (rows[:, None] * copies + torch.arange(copies)[None, :]).flatten()
            placed = team_starts(
                drawn[copied],
                lead[rows].repeat_interleave(copies),
                generator,
                placement=placement,
                shared_range=torch.stack((draw_low[copied, robot_ball], draw_high[copied, robot_ball]), dim=1),
                lane_guard=bool(self._ranges[robot_ball, UPPER] < LANE_GUARD_UNTIL_M),
                defense=defense[rows].repeat_interleave(copies),
            )
            row_fits = placed[4].view(-1, copies)
            pick = (torch.arange(rows.numel()) * copies + row_fits.to(torch.uint8).argmax(dim=1))
            values[rows] = drawn[copied][pick]
            robot[rows], yaw[rows], ball[rows], red_side[rows] = (part[pick] for part in placed[:4])
            fits[rows] = row_fits.any(dim=1)
        # More rounds of draws for ADR starts that did not fit (only when
        # asked, so runs without retries keep their random sequence).
        retry = ~fits & ((kind == SELFPLAY) | (kind == PROBE))
        for _ in range(self.placement_retries):
            rows = torch.nonzero(retry).flatten()
            if rows.numel() == 0:
                break
            again_low, again_high = low[rows].repeat_interleave(copies, 0), high[rows].repeat_interleave(copies, 0)
            again = _uniform((int(rows.numel()) * copies, len(PARAMETERS)), again_low, again_high, generator)
            placed = team_starts(
                again,
                lead[rows].repeat_interleave(copies),
                generator,
                placement=self.placement,
                shared_range=torch.stack((again_low[:, robot_ball], again_high[:, robot_ball]), dim=1),
                lane_guard=bool(self._ranges[robot_ball, UPPER] < LANE_GUARD_UNTIL_M),
                defense=defense[rows].repeat_interleave(copies),
            )
            row_fits = placed[4].view(-1, copies)
            found = row_fits.any(dim=1)
            pick = (torch.arange(rows.numel()) * copies + row_fits.to(torch.uint8).argmax(dim=1))[found]
            done = rows[found]
            values[done] = again[pick]
            robot[done], yaw[done], ball[done], red_side[done] = (part[pick] for part in placed[:4])
            fits[done] = True
            retry[done] = False
        # Knobs the design does not use have no value (evaluation starts use
        # them all); the defense knob has one in defense episodes.
        no_value = (kind != EVAL)[:, None] & unused[None, :]
        no_value[defense, DEFENSE] = False
        values[no_value] = float("nan")
        symmetric_kind = kind == MATCH
        legal = fits | symmetric_kind
        stuck_probe = ~legal & (kind == PROBE)
        # A defense probe that does not fit fails at its defense edge too,
        # before the fallback start below clears its flags (otherwise an
        # edge where defenders cannot be placed never hears back).
        stuck = stuck_probe | (~legal & defense_probe)
        for index, side, pinned_revision in zip(
            knob[stuck].tolist(), edge[stuck].tolist(), revision[stuck].tolist()
        ):
            self._period_unplaced[index, side] += 1
            # Earlier failures of this batch may already have moved the edge.
            if self._is_current(index, side, pinned_revision):
                self._add_probe_result(index, side, success=False)
        # Unplaceable starts and matches take a symmetric random start.
        symmetric = ~legal | symmetric_kind
        kind[stuck_probe] = MATCH
        defense &= ~symmetric
        defense_probe &= ~symmetric
        rows = torch.nonzero(symmetric).flatten()
        if rows.numel():
            robot[rows], yaw[rows], ball[rows], red_side[rows] = match_starts(int(rows.numel()), generator)
            values[rows] = float("nan")
            advantaged[rows] = -1
            lead[rows] = -1
        knob[(kind != PROBE) & ~defense_probe] = -1
        edge[(kind != PROBE) & ~defense_probe] = -1
        revision[(kind != PROBE) & ~defense_probe] = -1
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
                "probe_revision": revision,
                "knob_values": values.float(),
                "opponent": opponent,
                "eval_difficulty": difficulty.float(),
                "defense": defense,
            },
        )

    def record(self, episodes: Mapping[str, torch.Tensor]) -> int:
        """Read finished ``episodes``: self-play attack episodes go into the
        scoring band (``scoring_band_high``); probe results go into their
        edge's buffer (success = red scored in a versus-best probe, the
        attack did not score in a self-play defense probe; probes against an
        older best policy are ignored, and so are probes of an edge that has
        moved since they started: ``probe_revision``, counted as
        ``stale_dropped``) and every edge whose buffer fills moves.  Records
        without ``probe_revision`` (from before revisions) count as current.
        Returns the number of edge moves."""

        if not episodes:
            return 0
        kind = episodes["kind"]
        advantaged = episodes["advantaged_team"]
        attack_scored = torch.where(advantaged == RED, episodes["red_goal"], episodes["blue_goal"])
        attack = (kind == SELFPLAY) & ~episodes["defense"] & (advantaged >= 0)
        if bool(attack.any()):
            fade = (1.0 - 1.0 / SCORING_WINDOW) ** int(attack.sum())
            self._attempts *= fade
            self._scored *= fade
            values = episodes["knob_values"][attack].double()
            for index, parameter in enumerate(PARAMETERS):
                known = ~values[:, index].isnan()
                if not bool(known.any()):
                    continue
                width = (parameter.maximum - parameter.minimum) / SCORING_BINS
                bins = ((values[known, index] - parameter.minimum) / width).long().clamp(0, SCORING_BINS - 1)
                self._attempts[index].index_add_(0, bins, torch.ones_like(bins, dtype=torch.float64))
                self._scored[index].index_add_(0, bins, attack_scored[attack][known].double())
        current = ((kind == PROBE) & (episodes["opponent"] == self.opponent_generation)) | (
            (kind == SELFPLAY) & (episodes["probe_knob"] == DEFENSE)
        )
        success_column = torch.where(episodes["probe_knob"] == DEFENSE, ~attack_scored, episodes["red_goal"])
        revision_column = episodes.get("probe_revision")
        revisions = (
            [None] * int(current.sum()) if revision_column is None else revision_column[current].tolist()
        )
        moves = 0
        for index, edge, success, pinned_revision in zip(
            episodes["probe_knob"][current].tolist(),
            episodes["probe_edge"][current].tolist(),
            success_column[current].tolist(),
            revisions,
        ):
            if not self._is_current(index, edge, pinned_revision):
                continue
            self._period_results[index, edge] += 1
            self._period_successes[index, edge] += int(success)
            moves += int(self._add_probe_result(index, edge, bool(success)))
        return moves

    def _is_current(self, index: int, edge: int, pinned_revision: int | None) -> bool:
        """Whether a probe of ``edge`` of knob ``index`` that started at
        ``pinned_revision`` still tests that edge (None: untagged, taken as
        current); a stale one is counted in ``stale_dropped``."""

        if pinned_revision is None or int(pinned_revision) == int(self._revision[index, edge]):
            return True
        self._period_stale[index, edge] += 1
        return False

    def _add_probe_result(self, index: int, edge: int, success: bool) -> bool:
        """Put one probe result into its edge's buffer; once the buffer is
        full, move the edge outward or inward by its success rate and empty
        the buffer.  Played probes come from ``record``; a probe whose start
        does not fit on the field comes from ``__call__`` as a failure, so
        that an edge grown where no start fits (the robot-ball knob at its
        8 m limit) narrows back to starts that can be played and tested
        instead of staying there untested.  Returns whether the edge moved."""

        self._buffer_count[index, edge] += 1
        self._buffer_successes[index, edge] += int(success)
        if int(self._buffer_count[index, edge]) < self.buffer_size:
            return False
        rate = int(self._buffer_successes[index, edge]) / int(self._buffer_count[index, edge])
        self._buffer_count[index, edge] = 0
        self._buffer_successes[index, edge] = 0
        if rate >= self.high_threshold:
            direction = 1
        elif rate <= self.low_threshold:
            direction = -1
        else:
            return False
        if not self._move(index, edge, direction):
            return False
        self._period_moves[index, edge] += direction
        self._open_gate_if_due()
        return True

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
        if moved:
            self._revision[index, edge] += 1
        return moved

    def new_opponent(self, generation: int) -> None:
        """The best policy was replaced: later starts are tagged with
        ``generation`` and half-filled probe buffers are dropped."""

        self.opponent_generation = int(generation)
        self._buffer_count.zero_()
        self._buffer_successes.zero_()

    def take_period_metrics(self) -> dict[str, Any]:
        """Ranges and scoring bands now, plus probe results, edge moves and
        unplaceable probes since the last call (one call per training
        iteration)."""

        knobs = {}
        band = self.scoring_band_high().tolist()
        for index, parameter in enumerate(PARAMETERS):
            low, high = self._ranges[index].tolist()
            knob: dict[str, Any] = {"low": low, "high": high, "scoring_band_high": band[index]}
            for edge, edge_name in ((LOWER, "low_edge"), (UPPER, "high_edge")):
                results = int(self._period_results[index, edge])
                knob[edge_name] = {
                    "probe_results": results,
                    "probe_success_rate": int(self._period_successes[index, edge]) / results if results else None,
                    "moves": int(self._period_moves[index, edge]),
                    "buffered": int(self._buffer_count[index, edge]),
                    "unplaced_probes": int(self._period_unplaced[index, edge]),
                    # Results of probes started before the edge last moved.
                    "stale_dropped": int(self._period_stale[index, edge]),
                    "revision": int(self._revision[index, edge]),
                }
            knobs[parameter.name] = knob
        for tensor in (
            self._period_results,
            self._period_successes,
            self._period_moves,
            self._period_unplaced,
            self._period_stale,
        ):
            tensor.zero_()
        return {
            "design": self.design,
            "opponent_generation": self.opponent_generation,
            "lead_stage": self.lead_stage,
            "defense_active": self.defense_active,
            "knobs": knobs,
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "parameter_names": [parameter.name for parameter in PARAMETERS],
            "design": self.design,
            "ranges": self._ranges.tolist(),
            "buffer_count": self._buffer_count.tolist(),
            "buffer_successes": self._buffer_successes.tolist(),
            "revisions": self._revision.tolist(),
            "opponent_generation": self.opponent_generation,
            "eval_opponent": self.eval_opponent,
            "lead_stage": self.lead_stage,
            "scoring_attempts": self._attempts.tolist(),
            "scoring_scored": self._scored.tolist(),
            "generator_state": self.generator.get_state(),
        }

    @classmethod
    def training_sampler(
        cls, adr_state: Mapping[str, Any], run_info: Mapping[str, Any], *, num_envs: int, seed: int
    ) -> "TeamADR":
        """The start sampler a ``team_train`` run used in its self-play
        slots, rebuilt for ``num_envs`` self-play slots: the run's design,
        defense share, probe share and ADR settings (its ``run_info.json``)
        and the checkpoint's ranges, lead stage, scoring bands and edge
        revisions (``adr_state``), so evaluating on "the checkpoint's own
        ADR" plays the starts it trained on: shared placement, defense
        episodes from the scoring band, and only the stages it had opened.
        The generator is seeded with ``seed``, not restored, so evaluation
        draws starts of its own."""

        arguments = run_info.get("arguments", {})

        def setting(name: str, default: Any) -> Any:
            return run_info.get(name, arguments.get(name, default))

        sampler = cls(
            num_envs=num_envs,
            num_versus_best_envs=0,
            num_eval_envs=0,
            design=str(adr_state.get("design", setting("adr_design", "staged"))),
            defense_share=float(setting("defense_share", 0.0)),
            probe_share=float(setting("adr_probe_share", 0.5)),
            buffer_size=int(setting("adr_buffer_size", 64)),
            low_threshold=float(setting("adr_low_threshold", 0.2)),
            high_threshold=float(setting("adr_high_threshold", 0.4)),
            seed=seed,
            lead_stages=parse_lead_stages(str(setting("lead_stages", DEFAULT_LEAD_STAGES))),
            placement_retries=int(setting("placement_retries", 0)),
            defense_trigger_m=float(setting("defense_trigger_m", DEFENSE_TRIGGER_BALL_GOAL_M)),
        )
        sampler.load_state_dict(adr_state)
        sampler.generator.manual_seed(int(seed))
        return sampler

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if list(state["parameter_names"]) != [parameter.name for parameter in PARAMETERS]:
            raise ValueError("checkpoint ADR knobs differ from PARAMETERS")
        if state.get("design", "staged") != self.design:
            raise ValueError(f"checkpoint ADR design {state.get('design', 'staged')} differs from {self.design}")
        self._ranges = torch.tensor(state["ranges"], dtype=torch.float64)
        self._buffer_count = torch.tensor(state["buffer_count"], dtype=torch.long)
        self._buffer_successes = torch.tensor(state["buffer_successes"], dtype=torch.long)
        # Checkpoints from before edge revisions start them at 0.
        self._revision = torch.tensor(
            state.get("revisions", [[0, 0] for _ in PARAMETERS]), dtype=torch.long
        )
        self.opponent_generation = int(state["opponent_generation"])
        self.eval_opponent = int(state["eval_opponent"])
        self.lead_stage = int(state["lead_stage"])
        # Checkpoints from before the scoring band start it empty.
        if "scoring_attempts" in state:
            self._attempts = torch.tensor(state["scoring_attempts"], dtype=torch.float64)
            self._scored = torch.tensor(state["scoring_scored"], dtype=torch.float64)
        self.generator.set_state(state["generator_state"])
