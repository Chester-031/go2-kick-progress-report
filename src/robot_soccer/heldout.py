"""Held-out evaluation of 2v2 checkpoints against a frozen opponent.

The ``eval`` score ``team_train`` logs is a practice score: its evaluation
slots play the learner (red) against the reference (blue), and red's
transitions there train PPO, so the learner trains on the very opponent and
start distribution it is scored on.  This module scores frozen checkpoints
on matches nothing trained on (``scripts/heldout_eval.py`` runs it in
Isaac):

- red plays each checkpoint, ``mean`` (its mean action) or ``sampled`` (its
  mean plus its own Gaussian noise, as in training, from a seeded
  generator so every checkpoint gets the same noise); blue plays the frozen
  opponent's mean action every tick (a single-robot checkpoint sees its 70
  features with the opponent slot zeroed, as in ``team_train``);
- starts come from a fixed held-out bank (``heldout_bank``): for each
  condition, ``starts`` base starts drawn with seeds from
  ``HELDOUT_SEED_BASE`` (990000; training draws from its ``--seed``, 83001
  by default): the fixed difficulties 0.25, 0.5 and 1 exactly as training's
  evaluation slots draw them (``TeamADR.difficulty_ranges``, minimum
  placement), red attacking, and ``field``, the symmetric whole-field match
  starts; and on request (``DEFENSE_CONDITIONS``) ``defX``: difficulty-0.5
  attacks with the ball at least ``DEFENSE_MIN_BALL_GOAL_M`` from goal and
  both defenders X m from their block spots (``team_adr``'s defense-episode
  placement), red attacking as drawn and defending swapped.  In the
  difficulty conditions the defenders start at least the team knob's
  distance from the ball (3.3 m at d0.5), too far to stop a frozen striker
  that starts within about 2.3 m of a ball about 2.3 m from goal, so red's
  "defending" score there is about 0 whatever the checkpoint; ``defX``
  measures defense;
- every base start is played twice, as drawn and with the teams swapped
  (``swap_teams``: red takes blue's robots, goal and role), so in the
  difficulty conditions red attacks in one and defends the same position
  in the other, and comparisons between checkpoints can be paired by start;
- each environment slot plays its bank row once (its first episode), and a
  slot keeps its physics randomization for every checkpoint and mode.

``summarize_rows`` gives, per condition and red mode: episodes, wins, draws,
losses, score ((W + D/2) / N), timeouts, mean goal time, falls, floor share
and contact shares (pooled over robot-seconds); ``per_start`` the outcome of
every start for paired comparisons.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Sequence

import torch

from .config import POLICY_OBSERVATION_DIM
from .team_adr import (
    _START_CANDIDATES,
    BLUE,
    DEFENSE,
    DEFENSE_MIN_BALL_GOAL_M,
    EVAL,
    LOWER,
    MATCH,
    NUM_ROBOTS,
    PARAMETER_INDEX,
    PARAMETERS,
    RED,
    TeamADR,
    TeamStart,
    _uniform,
    match_starts,
    team_starts,
)
from .team_env import SINGLE_ROBOT_OPPONENT_COLUMNS

HELDOUT_SEED_BASE = 990000
CONDITIONS = ("d0.25", "d0.5", "d1", "field")
# Defense conditions (``defense_condition_starts``): the defenders this many
# metres from their block spots; run them after CONDITIONS so that those
# keep their seeds (condition i draws with seed base + i).
DEFENSE_CONDITIONS = ("def0.5", "def1", "def2")
DEFENSE_ATTACK_DIFFICULTY = 0.5
# Rounds of _START_CANDIDATES draws a defense start gets before it gives up.
_DEFENSE_DRAW_ROUNDS = 16
RED_MODES = ("sampled", "mean")
# Robot slots after swapping the teams: red takes blue's robots and back.
SWAPPED_SLOTS = (2, 3, 0, 1)


def swap_teams(start: TeamStart) -> TeamStart:
    """The same starts with the teams' places exchanged: red's robots stand
    where blue's stood and attack the goal blue attacked, and the reverse;
    the attacking team and lead robot follow their robots."""

    order = list(SWAPPED_SLOTS)
    tags = dict(start.tags)
    if "advantaged_team" in tags:
        advantaged = tags["advantaged_team"]
        tags["advantaged_team"] = torch.where(advantaged >= 0, 1 - advantaged, advantaged)
    if "lead_robot" in tags:
        lead = tags["lead_robot"]
        tags["lead_robot"] = torch.where(lead >= 0, lead ^ 2, lead)
    return TeamStart(
        robot_xy=start.robot_xy[:, order].clone(),
        robot_yaw=start.robot_yaw[:, order].clone(),
        ball_xy=start.ball_xy.clone(),
        red_goal_side=-start.red_goal_side,
        tags=tags,
    )


def _select(start: TeamStart, rows: torch.Tensor) -> TeamStart:
    return TeamStart(
        robot_xy=start.robot_xy[rows],
        robot_yaw=start.robot_yaw[rows],
        ball_xy=start.ball_xy[rows],
        red_goal_side=start.red_goal_side[rows],
        tags={name: value[rows] for name, value in start.tags.items()},
    )


def _cat(parts: Sequence[TeamStart]) -> TeamStart:
    return TeamStart(
        robot_xy=torch.cat([part.robot_xy for part in parts]),
        robot_yaw=torch.cat([part.robot_yaw for part in parts]),
        ball_xy=torch.cat([part.ball_xy for part in parts]),
        red_goal_side=torch.cat([part.red_goal_side for part in parts]),
        tags={name: torch.cat([part.tags[name] for part in parts]) for name in parts[0].tags},
    )


def condition_starts(condition: str, starts: int, seed: int) -> TeamStart:
    """``starts`` base starts of one condition, deterministic in ``seed``:
    ``dX`` draws training's evaluation-slot starts at fixed difficulty X
    and turns each so that red attacks (a start that does not fit falls
    back to a match start there too, with no attacker); ``field`` draws
    match starts; ``defX`` draws ``defense_condition_starts(X)``."""

    if condition.startswith("def"):
        return defense_condition_starts(float(condition[3:]), starts, seed)
    if condition == "field":
        generator = torch.Generator().manual_seed(int(seed))
        robot, yaw, ball, side = match_starts(starts, generator)
        none = torch.full((starts,), -1, dtype=torch.long)
        return TeamStart(
            robot_xy=robot.float(),
            robot_yaw=torch.atan2(torch.sin(yaw), torch.cos(yaw)).float(),
            ball_xy=ball.float(),
            red_goal_side=side.long(),
            tags={
                "kind": torch.full((starts,), MATCH, dtype=torch.long),
                "advantaged_team": none,
                "lead_robot": none.clone(),
                "eval_difficulty": torch.full((starts,), -1.0),
            },
        )
    if not condition.startswith("d"):
        raise ValueError(f"unknown held-out condition {condition}")
    difficulty = float(condition[1:])
    sampler = TeamADR(
        num_envs=starts, num_versus_best_envs=0, num_eval_envs=starts, eval_difficulties=(difficulty,), seed=seed
    )
    drawn = sampler(torch.arange(starts))
    tags = drawn.tags
    base = TeamStart(
        robot_xy=drawn.robot_xy,
        robot_yaw=drawn.robot_yaw,
        ball_xy=drawn.ball_xy,
        red_goal_side=drawn.red_goal_side,
        tags={
            "kind": tags["kind"],
            "advantaged_team": tags["advantaged_team"],
            "lead_robot": tags["lead_robot"],
            "eval_difficulty": tags["eval_difficulty"],
        },
    )
    blue_attacks = torch.nonzero(base.tags["advantaged_team"] == BLUE).flatten()
    if blue_attacks.numel():
        turned = swap_teams(_select(base, blue_attacks))
        for name in ("robot_xy", "robot_yaw", "ball_xy", "red_goal_side"):
            getattr(base, name)[blue_attacks] = getattr(turned, name)
        for name, value in turned.tags.items():
            base.tags[name][blue_attacks] = value
    return base


def defense_condition_starts(spot_distance: float, starts: int, seed: int) -> TeamStart:
    """``starts`` defense starts, deterministic in ``seed``: red's lead
    attacker and the ball from the fixed difficulty
    ``DEFENSE_ATTACK_DIFFICULTY`` ranges with the ball at least
    ``DEFENSE_MIN_BALL_GOAL_M`` from the goal red attacks, blue's two robots
    ``spot_distance`` m from their block spots in a random direction
    (``team_starts`` with ``defense``: a keeper spot 0.7 m and a second spot
    1.6 m out on the line from that goal's centre to the ball), red's other
    robot at least the team knob's distance from the ball (minimum
    placement).  Swapped (``heldout_bank``), the blue striker attacks the
    same ball and red's robots stand at the block spots."""

    if not 0.0 <= spot_distance <= PARAMETERS[DEFENSE].maximum:
        raise ValueError(f"defender spot distance {spot_distance} outside [0, {PARAMETERS[DEFENSE].maximum}]")
    generator = torch.Generator().manual_seed(int(seed))
    ranges = TeamADR.difficulty_ranges(DEFENSE_ATTACK_DIFFICULTY)
    ball_goal = PARAMETER_INDEX["ball_goal_distance_m"]
    ranges[ball_goal, LOWER] = max(float(ranges[ball_goal, LOWER]), DEFENSE_MIN_BALL_GOAL_M)
    ranges[DEFENSE] = float(spot_distance)
    lead = torch.randint(0, 2, (starts,), generator=generator)
    values = torch.zeros(starts, len(PARAMETERS), dtype=torch.float64)
    robot = torch.zeros(starts, NUM_ROBOTS, 2, dtype=torch.float64)
    yaw = torch.zeros(starts, NUM_ROBOTS, dtype=torch.float64)
    ball = torch.zeros(starts, 2, dtype=torch.float64)
    red_side = torch.ones(starts, dtype=torch.long)
    todo = torch.arange(starts)
    copies = _START_CANDIDATES
    for _ in range(_DEFENSE_DRAW_ROUNDS):
        if todo.numel() == 0:
            break
        count = int(todo.numel())
        drawn = _uniform(
            (count * copies, len(PARAMETERS)), ranges[:, 0].expand(count * copies, -1),
            ranges[:, 1].expand(count * copies, -1), generator,
        )
        placed = team_starts(
            drawn, lead[todo].repeat_interleave(copies), generator, placement="minimum",
            defense=torch.ones(count * copies, dtype=torch.bool),
        )
        row_fits = placed[4].view(count, copies)
        found = row_fits.any(dim=1)
        pick = (torch.arange(count) * copies + row_fits.to(torch.uint8).argmax(dim=1))[found]
        done = todo[found]
        values[done] = drawn[pick]
        robot[done], yaw[done], ball[done], red_side[done] = (part[pick] for part in placed[:4])
        todo = todo[~found]
    if todo.numel():
        raise RuntimeError(f"{int(todo.numel())} defense starts at {spot_distance} m did not fit")
    return TeamStart(
        robot_xy=robot.float(),
        robot_yaw=torch.atan2(torch.sin(yaw), torch.cos(yaw)).float(),
        ball_xy=ball.float(),
        red_goal_side=red_side.long(),
        tags={
            "kind": torch.full((starts,), EVAL, dtype=torch.long),
            "advantaged_team": torch.full((starts,), RED, dtype=torch.long),
            "lead_robot": lead.long(),
            "eval_difficulty": torch.full((starts,), DEFENSE_ATTACK_DIFFICULTY),
        },
    )


def heldout_bank(
    conditions: Sequence[str] = CONDITIONS, starts: int = 128, seed_base: int = HELDOUT_SEED_BASE
) -> TeamStart:
    """The held-out bank: for each condition (in order) its ``starts`` base
    starts as drawn, then the same starts with the teams swapped.  Condition
    ``i`` draws with seed ``seed_base + i``.  Tags: ``condition`` (index into
    ``conditions``), ``start`` (base start index), ``swapped``, plus the
    attacking team, lead robot and difficulty."""

    parts = []
    for index, condition in enumerate(conditions):
        base = condition_starts(condition, starts, seed_base + index)
        swapped = swap_teams(base)
        for part, flag in ((base, False), (swapped, True)):
            part.tags["condition"] = torch.full((starts,), index, dtype=torch.long)
            part.tags["start"] = torch.arange(starts)
            part.tags["swapped"] = torch.full((starts,), flag)
            parts.append(part)
    return _cat(parts)


class BankSampler:
    """A ``TeamSoccerEnv`` reset sampler that starts environment ``i`` from
    bank row ``i`` (every time it resets)."""

    def __init__(self, bank: TeamStart) -> None:
        self.bank = bank

    def __call__(self, env_ids: torch.Tensor) -> TeamStart:
        return _select(self.bank, env_ids.detach().cpu().long())


class TeamPolicy:
    """A frozen policy for one team's two robots: its mean action, plus
    ``std``-scaled Gaussian noise from ``generator`` when sampling.  An
    actor reading the 70 single-robot features sees its opponent slot
    zeroed, as in its own training."""

    def __init__(
        self,
        actor: Callable[[torch.Tensor], torch.Tensor],
        inputs: int,
        std: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> None:
        self.actor = actor
        self.inputs = int(inputs)
        self.std = std
        self.generator = generator

    def __call__(self, observation: torch.Tensor) -> torch.Tensor:
        count = observation.shape[0]
        flat = observation[..., : self.inputs].reshape(-1, self.inputs)
        if self.inputs == POLICY_OBSERVATION_DIM:
            flat = flat.clone()
            flat[:, SINGLE_ROBOT_OPPONENT_COLUMNS] = 0.0
        action = self.actor(flat)
        if self.std is not None:
            noise = torch.randn(action.shape, generator=self.generator, device=action.device, dtype=action.dtype)
            action = action + self.std * noise
        return action.reshape(count, 2, -1)


def checkpoint_std(path: Any, device: str) -> torch.Tensor:
    """The action noise of a policy checkpoint (RSL-RL ``std`` or ``log_std``)."""

    state = torch.load(path, map_location=device, weights_only=True)["model_state_dict"]
    if "std" in state:
        return state["std"]
    if "log_std" in state:
        return state["log_std"].exp()
    raise ValueError(f"{path} has no action std")


def play(
    env: Any,
    sampler: BankSampler,
    red: Callable[[torch.Tensor], torch.Tensor],
    blue: Callable[[torch.Tensor], torch.Tensor],
    *,
    red_ticks: int = 1,
    max_ticks: int | None = None,
) -> dict[str, torch.Tensor]:
    """Play every bank row once: reset every environment to its row, red
    acting every ``red_ticks`` ticks (holding its action between) and blue
    every tick, until each environment has finished an episode.  Returns
    the finished-episode record of each environment's first episode
    (``TeamSoccerEnv.step``'s columns, one row per environment)."""

    count = env.num_envs
    if sampler.bank.robot_xy.shape[0] != count:
        raise ValueError("the bank must have one row per environment")
    ids = torch.arange(count, device=env.device)
    env.reset_sampler = sampler
    env._reset_idx(ids)
    observation = env.observation = env._observe()
    limit = max_ticks if max_ticks is not None else env.max_episode_length + 1
    action = torch.zeros(count, NUM_ROBOTS, 12, device=env.device)
    finished = torch.zeros(count, dtype=torch.bool)
    columns: dict[str, torch.Tensor] = {}
    tick = 0
    with torch.inference_mode():
        while not bool(finished.all()):
            if tick >= limit:
                raise RuntimeError(f"{int((~finished).sum())} environments did not finish in {limit} ticks")
            if tick % red_ticks == 0:
                action[:, :2] = red(observation[:, :2])
            action[:, 2:] = blue(observation[:, 2:])
            observation, _, done, extras = env.step(action)
            tick += 1
            episodes = extras["episodes"]
            if not episodes:
                continue
            slots = torch.nonzero(done).flatten().cpu()
            first = ~finished[slots]
            for name, value in episodes.items():
                if name not in columns:
                    columns[name] = torch.zeros((count, *value.shape[1:]), dtype=value.dtype)
                columns[name][slots[first]] = value[first]
            finished[slots[first]] = True
    return columns


def summarize_rows(records: Mapping[str, torch.Tensor], rows: torch.Tensor, step_dt: float) -> dict[str, Any]:
    """Red's results over episodes ``rows`` of ``records`` (``play``):
    wins, draws (timeouts and balls out), losses and score (W + D/2) / N;
    timeouts; mean seconds to a goal (either team's) and to a red goal;
    red's falls per robot; red's floor share and both contact shares pooled
    over red's robot-seconds; blue's floor share, pooled the same way; and
    the contact shares of all four robots."""

    rows = rows.flatten()
    count = int(rows.numel())
    if count == 0:
        return {"episodes": 0}
    red_goal = records["red_goal"][rows].bool()
    blue_goal = records["blue_goal"][rows].bool()
    wins, losses = int(red_goal.sum()), int(blue_goal.sum())
    draws = count - wins - losses
    seconds = records["episode_steps"][rows].double().clamp(min=1.0) * step_dt
    goal = red_goal | blue_goal

    def mean_or_none(values: torch.Tensor) -> float | None:
        return float(values.mean()) if values.numel() else None

    red_seconds = float(seconds.sum()) * 2
    all_seconds = float(seconds.sum()) * NUM_ROBOTS

    def pooled(column: str, robots: slice, total: float) -> float:
        return float(records[column][rows][:, robots].double().sum()) / total

    score = (wins + 0.5 * draws) / count
    return {
        "episodes": count,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "score": score,
        "score_halfwidth_95": score_halfwidth(score, count),
        "timeouts": int(records["timeout"][rows].sum()),
        "boundaries": int(records["boundary"][rows].sum()),
        "mean_goal_seconds": mean_or_none(seconds[goal]),
        "mean_red_goal_seconds": mean_or_none(seconds[red_goal]),
        "mean_seconds": float(seconds.mean()),
        "falls_per_red_robot": float(records["falls"][rows][:, :2].double().mean()),
        "red_floor_share": pooled("floor_seconds", slice(0, 2), red_seconds),
        # The opponent's too: a frozen team down on the floor is a weaker test.
        "blue_floor_share": pooled("floor_seconds", slice(2, NUM_ROBOTS), red_seconds),
        "red_teammate_contact_share": pooled("teammate_contact_seconds", slice(0, 2), red_seconds),
        "red_opponent_contact_share": pooled("opponent_contact_seconds", slice(0, 2), red_seconds),
        "teammate_contact_share": pooled("teammate_contact_seconds", slice(0, NUM_ROBOTS), all_seconds),
        "opponent_contact_share": pooled("opponent_contact_seconds", slice(0, NUM_ROBOTS), all_seconds),
        "robot_seconds": all_seconds,
    }


def red_scores(records: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Red's score in every row: 1 win, 0.5 draw, 0 loss."""

    return 0.5 + 0.5 * records["red_goal"].double() - 0.5 * records["blue_goal"].double()


def summarize_condition(
    records: Mapping[str, torch.Tensor], bank: TeamStart, condition: int, step_dt: float
) -> dict[str, Any]:
    """One condition's results: all its episodes, those red attacked, those
    blue attacked, as drawn and swapped, and ``per_start``: for every base
    start, red's score and the episode seconds as drawn and swapped, and
    which team attacked as drawn (paired comparisons between checkpoints
    use these, start by start)."""

    tags = bank.tags
    mine = tags["condition"] == condition
    attacking = tags["advantaged_team"]
    swapped = tags["swapped"]
    result: dict[str, Any] = {}
    for label, keep in (
        ("all", mine),
        ("red_attacks", mine & (attacking == RED)),
        ("blue_attacks", mine & (attacking == BLUE)),
        ("no_attacker", mine & (attacking < 0)),
        ("as_drawn", mine & ~swapped),
        ("swapped", mine & swapped),
    ):
        if bool(keep.any()):
            result[label] = summarize_rows(records, torch.nonzero(keep).flatten(), step_dt)
    score = red_scores(records)
    seconds = records["episode_steps"].double() * step_dt
    starts = int(tags["start"][mine].max()) + 1
    drawn = torch.zeros(starts, dtype=torch.long)
    turned = torch.zeros(starts, dtype=torch.long)
    drawn[tags["start"][mine & ~swapped]] = torch.nonzero(mine & ~swapped).flatten()
    turned[tags["start"][mine & swapped]] = torch.nonzero(mine & swapped).flatten()
    result["per_start"] = {
        "score_as_drawn": score[drawn].tolist(),
        "score_swapped": score[turned].tolist(),
        "seconds_as_drawn": seconds[drawn].tolist(),
        "seconds_swapped": seconds[turned].tolist(),
        "attacking_team_as_drawn": attacking[drawn].tolist(),
    }
    return result


def score_halfwidth(score: float, count: int) -> float:
    """A rough 95% half-width for a mean score over ``count`` independent
    episodes (normal approximation, score variance at most s(1 - s));
    paired comparisons should use ``per_start`` instead."""

    if count <= 0:
        return math.nan
    return 1.96 * math.sqrt(max(score * (1.0 - score), 0.0) / count)
