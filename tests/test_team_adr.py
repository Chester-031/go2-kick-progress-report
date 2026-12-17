"""2v2 starts, ADR against the best policy, and the best-policy gate."""

from __future__ import annotations

import math
import unittest
from unittest import mock

import torch

from robot_soccer import team_adr
from robot_soccer.adr import LOWER, UPPER
from robot_soccer.league import BestPolicyGate, MatchRecord, match_scores
from robot_soccer.metrics import initial_geometry
from robot_soccer.team_adr import (
    BLUE,
    EVAL,
    MATCH,
    OTHERS,
    PARAMETER_INDEX,
    PARAMETERS,
    PROBE,
    RED,
    ROBOT_TEAM,
    SELFPLAY,
    DEFENDER_SPOTS_M,
    DEFENSE,
    DEFENSE_MIN_BALL_GOAL_M,
    TeamADR,
    start_is_legal,
)
from robot_soccer.task_limits import GOAL_CENTER_X_M

MEASURED = ("ball_goal_m", "robot_ball_m", "facing_deg", "bearing_deg", "ball_angle_deg")


def probe_episodes(knob: str, edge: int, successes: list[bool], generation: int = 0) -> dict[str, torch.Tensor]:
    count = len(successes)
    return {
        "kind": torch.full((count,), PROBE),
        "advantaged_team": torch.full((count,), RED),
        "defense": torch.zeros(count, dtype=torch.bool),
        "knob_values": torch.full((count, len(PARAMETERS)), float("nan")),
        "probe_knob": torch.full((count,), PARAMETER_INDEX[knob]),
        "probe_edge": torch.full((count,), edge),
        "red_goal": torch.tensor(successes),
        "blue_goal": torch.zeros(count, dtype=torch.bool),
        "opponent": torch.full((count,), generation),
    }


def match_episodes(red: list[bool], blue: list[bool], generation: int = 0, kind: int = MATCH) -> dict[str, torch.Tensor]:
    count = len(red)
    return {
        "kind": torch.full((count,), kind),
        "red_goal": torch.tensor(red),
        "blue_goal": torch.tensor(blue),
        "opponent": torch.full((count,), generation),
    }


def widened(adr: TeamADR) -> TeamADR:
    """Ranges part-way open, where every knob matters and most starts fit
    (every lead stage already open)."""

    adr.lead_stage = len(adr.lead_stages)
    for name, low, high in (
        ("ball_goal_distance_m", 0.5, 4.0),
        ("robot_ball_distance_m", 0.45, 2.5),
        ("facing_error_deg", 0.0, 90.0),
        ("robot_bearing_deg", 0.0, 120.0),
        ("ball_angle_deg", 0.0, 40.0),
        ("others_ball_distance_m", 1.5, 6.0),
    ):
        adr.set_range(name, low, high)
    return adr


class TeamStartTest(unittest.TestCase):
    def test_slots_choose_the_episode_kind(self) -> None:
        start = TeamADR(design="staged", num_envs=400, num_versus_best_envs=200, seed=3)(torch.arange(400))
        kind = start.tags["kind"]
        self.assertTrue(bool((kind[:200] == SELFPLAY).all()))
        self.assertGreater(int((kind[200:] == PROBE).sum()), 70)
        self.assertGreater(int((kind[200:] == MATCH).sum()), 70)
        self.assertTrue(bool((start.tags["advantaged_team"][kind == PROBE] == RED).all()))

    def test_evaluation_slots_play_fixed_difficulties_against_the_reference(self) -> None:
        adr = TeamADR(design="staged", num_envs=1000, num_versus_best_envs=100, num_eval_envs=700, seed=3)
        adr.opponent_generation, adr.eval_opponent = 2, 450
        start = adr(torch.arange(1000))
        kind, opponent = start.tags["kind"], start.tags["opponent"]
        self.assertTrue(bool((kind[:200] == SELFPLAY).all() and (opponent[:200] == -1).all()))
        self.assertTrue(bool(((kind[200:300] == PROBE) | (kind[200:300] == MATCH)).all()))
        self.assertTrue(bool((opponent[200:300] == 2).all()))
        self.assertTrue(bool((kind[300:] == EVAL).all() and (opponent[300:] == 450).all()))
        self.assertTrue(bool((start.tags["eval_difficulty"][:300] == -1).all()))
        self.assertTrue(bool(start_is_legal(start.robot_xy[300:].double(), start.ball_xy[300:].double()).all()))
        # ADR-style starts inside each difficulty's fixed ranges, either team
        # attacking (the gate being closed does not narrow them).
        difficulty = start.tags["eval_difficulty"][300:].double()
        advantaged = start.tags["advantaged_team"][300:]
        values = start.tags["knob_values"][300:].double()
        for level in (0.25, 0.5, 1.0):
            rows = (difficulty == level) & (advantaged >= 0)
            self.assertGreater(int(rows.sum()), 150, level)
            ranges = TeamADR.difficulty_ranges(level)
            inside = (values[rows] >= ranges[:, 0] - 1e-4) & (values[rows] <= ranges[:, 1] + 1e-4)
            self.assertTrue(bool(inside.all()), level)
        self.assertGreater(int((advantaged == RED).sum()), 250)
        self.assertGreater(int((advantaged == BLUE).sum()), 250)
        self.assertGreater(float(values[:, PARAMETER_INDEX["ball_goal_distance_m"]].nan_to_num(0.0).max()), 4.0)

    def test_the_knobs_open_in_stages(self) -> None:
        robot_ball, ball_goal = PARAMETER_INDEX["robot_ball_distance_m"], PARAMETER_INDEX["ball_goal_distance_m"]
        facing = PARAMETER_INDEX["facing_error_deg"]
        adr = TeamADR(design="staged", num_envs=400, num_versus_best_envs=200, seed=11)
        adr.set_range("facing_error_deg", 0.0, 90.0)
        adr.set_range("ball_goal_distance_m", 0.15, 3.0)

        def draw() -> tuple[torch.Tensor, torch.Tensor]:
            start = adr(torch.arange(400))
            probe = start.tags["kind"] == PROBE
            return start.tags["probe_knob"][probe], start.tags["knob_values"][start.tags["advantaged_team"] >= 0].double()

        def at_start(values: torch.Tensor, index: int) -> bool:
            return bool(((values[:, index] - PARAMETERS[index].start).abs() < 1e-4).all())

        # Stage 1: the robot's distance from the ball alone; every other knob,
        # the team knob included, at its start.
        adr.set_range("robot_ball_distance_m", 0.4, 2.0)
        probed, values = draw()
        self.assertEqual(set(probed.tolist()), {robot_ball})
        self.assertTrue(at_start(values, ball_goal) and at_start(values, facing) and at_start(values, OTHERS))
        self.assertGreater(float(values[:, robot_ball].max()), 1.5)
        # Stage 2 once it reaches 4 m: the ball's distance from the goal alone,
        # the robot's distance drawn from its range, the rest still at their starts.
        adr.set_range("robot_ball_distance_m", 0.4, 4.0)
        probed, values = draw()
        self.assertEqual(set(probed.tolist()), {ball_goal})
        self.assertGreater(float(values[:, robot_ball].max()), 3.0)
        self.assertGreater(float(values[:, ball_goal].max()), 2.0)
        self.assertTrue(at_start(values, facing) and at_start(values, OTHERS))
        self.assertFalse(adr.lead_done)
        # Once the ball's distance reaches 4 m every knob opens, for good.
        adr.set_range("ball_goal_distance_m", 0.15, 4.0)
        probed, values = draw()
        self.assertTrue(adr.lead_done)
        self.assertGreater(len(set(probed.tolist())), 4)
        self.assertGreater(float(values[:, facing].max()), 10.0)
        adr.set_range("robot_ball_distance_m", 0.4, 1.0)
        draw()
        self.assertTrue(adr.lead_done)

    def test_the_start_point_is_the_single_robot_start_with_everyone_else_far(self) -> None:
        start = TeamADR(design="staged", num_envs=200, num_versus_best_envs=0, seed=4)(torch.arange(200))
        self.assertTrue(bool((start.tags["advantaged_team"] >= 0).all()), "every start-point start fits")
        values = start.tags["knob_values"].double()
        expected = torch.tensor([p.start for p in PARAMETERS[:OTHERS]], dtype=torch.float64)
        torch.testing.assert_close(values[:, :OTHERS], expected.expand(200, -1), atol=1e-5, rtol=0)
        lead = start.tags["lead_robot"]
        distance = torch.linalg.vector_norm(start.robot_xy - start.ball_xy[:, None], dim=-1)
        others = torch.ones(200, 4, dtype=torch.bool)
        others[torch.arange(200), lead] = False
        # At least 6 m from the ball (the ball is by the goal, so there is room).
        self.assertGreater(float((distance[others] >= 6.0 - 1e-4).float().mean()), 0.99)

    def test_the_other_robots_stay_as_far_as_the_field_allows(self) -> None:
        # The team knob at its start (6 m) with the ball in the middle of the
        # field: nowhere is 6 m away, so the others take the farthest spots.
        adr = TeamADR(design="staged", num_envs=300, num_versus_best_envs=0, seed=12)
        adr.lead_stage = len(adr.lead_stages)
        adr.set_range("ball_goal_distance_m", 4.0, 4.2)
        start = adr(torch.arange(300))
        rows = start.tags["advantaged_team"] >= 0
        self.assertGreater(int(rows.sum()), 280)
        lead = start.tags["lead_robot"][rows]
        distance = torch.linalg.vector_norm(start.robot_xy[rows] - start.ball_xy[rows, None], dim=-1)
        others = torch.ones_like(distance, dtype=torch.bool)
        others[torch.arange(int(rows.sum())), lead] = False
        self.assertGreater(float(distance[others].mean()), 3.0)
        torch.testing.assert_close(start.tags["knob_values"][rows, OTHERS].double(),
                                   torch.full((int(rows.sum()),), 6.0, dtype=torch.float64))

    def test_every_start_fits(self) -> None:
        adr = widened(TeamADR(design="staged", num_envs=400, num_versus_best_envs=200, seed=5))
        for _ in range(3):
            start = adr(torch.arange(400))
            self.assertEqual(tuple(start.robot_xy.shape), (400, 4, 2))
            self.assertTrue(bool(start_is_legal(start.robot_xy.double(), start.ball_xy.double()).all()))

    def test_the_lead_attacker_realizes_the_single_robot_knobs(self) -> None:
        adr = widened(TeamADR(design="staged", num_envs=400, num_versus_best_envs=200, seed=6))
        start = adr(torch.arange(400))
        rows = torch.nonzero(start.tags["kind"] != MATCH).flatten()
        rows = rows[start.tags["advantaged_team"][rows] >= 0]
        self.assertGreater(int(rows.numel()), 250)
        lead = start.tags["lead_robot"][rows]
        attacking_red = torch.tensor(ROBOT_TEAM)[lead] == RED
        self.assertTrue(bool((attacking_red == (start.tags["advantaged_team"][rows] == RED)).all()))
        red_side = start.red_goal_side[rows]
        measured = initial_geometry(
            {
                "reset_robot_xy_m": start.robot_xy[rows, lead],
                "reset_ball_xy_m": start.ball_xy[rows],
                "reset_robot_yaw_rad": start.robot_yaw[rows, lead],
                "goal_side": torch.where(attacking_red, red_side, -red_side),
            }
        )
        values = start.tags["knob_values"][rows].double()
        for index, name in enumerate(MEASURED):
            torch.testing.assert_close(measured[name].double(), values[:, index], atol=1e-3, rtol=0, msg=name)
        # The other robots: at least the drawn distance from the ball wherever
        # the field has room for that (always when it is at most 3 m).
        distance = torch.linalg.vector_norm(start.robot_xy[rows] - start.ball_xy[rows, None], dim=-1).double()
        others = torch.ones_like(distance, dtype=torch.bool)
        others[torch.arange(rows.numel()), lead] = False
        nearest = torch.where(others, distance, torch.full_like(distance, math.inf)).amin(dim=1)
        low, high = adr.ranges()[OTHERS].tolist()
        self.assertTrue(bool(((values[:, OTHERS] >= low - 1e-4) & (values[:, OTHERS] <= high + 1e-4)).all()))
        roomy = values[:, OTHERS] <= 3.0
        self.assertGreater(int(roomy.sum()), 50)
        self.assertTrue(bool((nearest[roomy] >= values[roomy, OTHERS] - 1e-4).all()))

    def test_probes_pin_one_edge(self) -> None:
        adr = widened(TeamADR(design="staged", num_envs=400, num_versus_best_envs=400, seed=7))
        start = adr(torch.arange(400))
        probe = start.tags["kind"] == PROBE
        knob, edge = start.tags["probe_knob"][probe], start.tags["probe_edge"][probe]
        pinned = start.tags["knob_values"][probe].gather(1, knob[:, None])[:, 0].double()
        expected = adr.ranges()[knob, edge]
        # The others knob records the nearest robot, which the pin sets for all three.
        torch.testing.assert_close(pinned, expected, atol=1e-4, rtol=0)
        self.assertTrue(bool((start.tags["probe_knob"][~probe] == -1).all()))

    def test_selfplay_attacks_with_either_team(self) -> None:
        advantaged = TeamADR(design="staged", num_envs=200, num_versus_best_envs=0, seed=8)(torch.arange(200)).tags["advantaged_team"]
        self.assertGreater(int((advantaged == RED).sum()), 60)
        self.assertGreater(int((advantaged == BLUE).sum()), 60)


class StartDesignTest(unittest.TestCase):
    """The ADR designs being compared (arms A and B); evaluation starts are
    the same for every design."""

    @staticmethod
    def distances(start, rows):
        return torch.linalg.vector_norm(start.robot_xy[rows] - start.ball_xy[rows, None], dim=-1).double()

    def test_shared_design_spawns_every_robot_from_the_robot_ball_range(self) -> None:
        adr = TeamADR(num_envs=400, num_versus_best_envs=0, seed=21, design="shared")
        adr.lead_stage = len(adr.lead_stages)
        adr.set_range("robot_ball_distance_m", 0.45, 3.0)
        start = adr(torch.arange(400))
        rows = torch.nonzero(start.tags["advantaged_team"] >= 0).flatten()
        self.assertGreater(int(rows.numel()), 380)
        lead = start.tags["lead_robot"][rows]
        distance = self.distances(start, rows)
        others = torch.ones_like(distance, dtype=torch.bool)
        others[torch.arange(rows.numel()), lead] = False
        # Same range as the lead attacker, but never closer than the floor.
        self.assertGreaterEqual(float(distance[others].min()), 1.0 - 1e-4)
        self.assertLessEqual(float(distance[others].max()), 3.0 + 1e-4)
        self.assertGreater(float(distance[others].max()), 2.5)
        # The team knob is not used: no recorded value, never probed.
        self.assertTrue(bool(start.tags["knob_values"][rows, OTHERS].isnan().all()))
        probes = TeamADR(num_envs=400, num_versus_best_envs=400, seed=22, design="shared")
        probes.lead_stage = len(probes.lead_stages)
        knobs = probes(torch.arange(400)).tags["probe_knob"]
        self.assertNotIn(OTHERS, set(knobs.tolist()))

    def test_shared_design_keeps_defenders_out_of_the_shooting_lane_early(self) -> None:
        def goal_side_defenders(high: float) -> int:
            adr = TeamADR(num_envs=400, num_versus_best_envs=0, seed=23, design="shared")
            adr.lead_stage = len(adr.lead_stages)
            adr.set_range("robot_ball_distance_m", 0.45, high)
            # The ball away from the goal, where a defender could stand goal-side.
            adr.set_range("ball_goal_distance_m", 2.0, 3.0)
            start = adr(torch.arange(400))
            rows = torch.nonzero(start.tags["advantaged_team"] >= 0).flatten()
            attacking = start.tags["advantaged_team"][rows]
            red_side = start.red_goal_side[rows].double()
            attack_side = torch.where(attacking == RED, red_side, -red_side)
            team = torch.tensor(ROBOT_TEAM)[None, :].expand(rows.numel(), -1)
            defender = team != attacking[:, None]
            ahead = (start.robot_xy[rows, :, 0].double() - start.ball_xy[rows, None, 0].double()) * attack_side[:, None] > 0
            return int((defender & ahead).sum())

        self.assertEqual(goal_side_defenders(1.5), 0)
        self.assertGreater(goal_side_defenders(3.0), 50)

    def test_ball_design_has_only_ball_knobs_and_random_robots(self) -> None:
        adr = TeamADR(num_envs=400, num_versus_best_envs=200, seed=24, design="ball")
        self.assertTrue(adr.lead_done)
        start = adr(torch.arange(400))
        probe = start.tags["kind"] == PROBE
        ball_knobs = {PARAMETER_INDEX["ball_goal_distance_m"], PARAMETER_INDEX["ball_angle_deg"]}
        self.assertTrue(set(start.tags["probe_knob"][probe].tolist()) <= ball_knobs)
        rows = torch.nonzero(start.tags["advantaged_team"] >= 0).flatten()
        values = start.tags["knob_values"][rows].double()
        for index in range(len(PARAMETERS)):
            if index not in ball_knobs:
                self.assertTrue(bool(values[:, index].isnan().all()), index)
        # The ball still starts at the start point; the robots anywhere.
        torch.testing.assert_close(values[:, PARAMETER_INDEX["ball_goal_distance_m"]],
                                   torch.full((rows.numel(),), 0.25, dtype=torch.float64), atol=1e-4, rtol=0)
        distance = self.distances(start, rows)
        self.assertGreater(float(distance.max()), 5.0)
        self.assertGreater(float((distance < 1.5).float().mean()), 0.01)
        self.assertTrue(bool(start_is_legal(start.robot_xy[rows].double(), start.ball_xy[rows].double()).all()))

    def test_evaluation_starts_do_not_depend_on_the_design(self) -> None:
        for design in ("staged", "shared", "ball"):
            adr = TeamADR(num_envs=600, num_versus_best_envs=0, num_eval_envs=600, seed=25, design=design,
                          eval_difficulties=(0.5,))
            start = adr(torch.arange(600))
            rows = start.tags["advantaged_team"] >= 0
            values = start.tags["knob_values"][rows].double()
            ranges = TeamADR.difficulty_ranges(0.5)
            self.assertFalse(bool(values.isnan().any()), design)
            inside = (values >= ranges[:, 0] - 1e-4) & (values <= ranges[:, 1] + 1e-4)
            self.assertTrue(bool(inside.all()), design)


    def test_shared_design_start_point_fits(self) -> None:
        start = TeamADR(num_envs=300, num_versus_best_envs=150, seed=26, design="shared")(torch.arange(300))
        knob_starts = start.tags["kind"] != MATCH
        self.assertGreater(float((start.tags["advantaged_team"][knob_starts] >= 0).float().mean()), 0.97)
        self.assertGreater(int((start.tags["kind"] == PROBE).sum()), 50)



def attack_results(adr: TeamADR, scores_up_to_m: float, count: int = 6000, seed: int = 0) -> dict[str, torch.Tensor]:
    """Self-play attack episodes as the trainer records them: knob values
    drawn uniformly over the current ranges, and the attacker scoring 90% of
    the time from a ball at most ``scores_up_to_m`` from goal, 10% beyond."""

    generator = torch.Generator().manual_seed(seed)
    ranges = adr.ranges()
    values = ranges[:, 0] + (ranges[:, 1] - ranges[:, 0]) * torch.rand(
        count, len(PARAMETERS), generator=generator, dtype=torch.float64
    )
    values[:, OTHERS] = float("nan")
    values[:, DEFENSE] = float("nan")
    ball_goal = values[:, PARAMETER_INDEX["ball_goal_distance_m"]]
    rate = torch.where(ball_goal <= scores_up_to_m, 0.9, 0.1)
    scored = torch.rand(count, generator=generator, dtype=torch.float64) < rate
    none = torch.full((count,), -1)
    return {
        "kind": torch.full((count,), SELFPLAY),
        "advantaged_team": torch.full((count,), RED),
        "defense": torch.zeros(count, dtype=torch.bool),
        "probe_knob": none,
        "probe_edge": none,
        "opponent": none,
        "red_goal": scored,
        "blue_goal": torch.zeros(count, dtype=torch.bool),
        "knob_values": values.float(),
    }


def defense_ready(adr: TeamADR, scores_up_to_m: float = 2.8) -> TeamADR:
    """Every attack stage open, ranges part-way open, and the attacker's
    record so far: it scores (90%) from a ball up to ``scores_up_to_m``
    from goal and rarely beyond, out to the 3.5 m edge of its range."""

    adr.lead_stage = len(adr.lead_stages)
    adr.set_range("ball_goal_distance_m", 0.25, 3.5)
    adr.set_range("robot_ball_distance_m", 0.45, 2.0)
    adr.set_range("ball_angle_deg", 0.0, 20.0)
    adr.record(attack_results(adr, scores_up_to_m))
    return adr


def line_distance(point: torch.Tensor, start: torch.Tensor, end: torch.Tensor) -> torch.Tensor:
    """Distance of each ``[n,2]`` point from the segment start-end."""

    along = end - start
    t = (((point - start) * along).sum(-1) / (along * along).sum(-1)).clamp(0.0, 1.0)
    return torch.linalg.vector_norm(start + t[:, None] * along - point, dim=-1)


class DefenseStartTest(unittest.TestCase):
    """Defense episodes: a share of self-play where the defenders start near
    the goal they defend, between it and a ball the attacker can score from."""

    @staticmethod
    def geometry(start, rows):
        """Defending robots ``[m,2,2]``, the attacked goal centre and the ball."""

        lead = start.tags["lead_robot"][rows]
        defending_team = 1 - torch.tensor(ROBOT_TEAM)[lead]
        slots = torch.stack((2 * defending_team, 2 * defending_team + 1), dim=1)
        defenders = start.robot_xy[rows][torch.arange(rows.numel())[:, None], slots].double()
        red_side = start.red_goal_side[rows].double()
        side = torch.where(defending_team == 1, red_side, -red_side)
        goal = torch.stack((side * GOAL_CENTER_X_M, torch.zeros_like(side)), dim=1)
        return defenders, goal, start.ball_xy[rows].double()

    def test_no_defense_until_the_attacker_scores_from_2_5_m(self) -> None:
        """Defense waits until the policy can score from a ball far enough
        out for the defenders to fit in front of goal."""

        adr = TeamADR(num_envs=200, num_versus_best_envs=0, seed=4, defense_share=1.0)
        self.assertFalse(bool(adr(torch.arange(200)).tags["defense"].any()))
        # Stages open, but it only scores from up to 2.3 m: still none.
        adr = defense_ready(TeamADR(num_envs=200, num_versus_best_envs=0, seed=4, defense_share=1.0), 2.3)
        self.assertFalse(bool(adr(torch.arange(200)).tags["defense"].any()))
        adr = defense_ready(TeamADR(num_envs=200, num_versus_best_envs=0, seed=4, defense_share=1.0), 2.8)
        self.assertTrue(bool(adr(torch.arange(200)).tags["defense"].any()))
        band = adr.take_period_metrics()["knobs"]["ball_goal_distance_m"]["scoring_band_high"]
        self.assertGreater(band, 2.5)
        self.assertLessEqual(band, 2.8)

    def test_a_share_of_selfplay_defends(self) -> None:
        adr = defense_ready(TeamADR(num_envs=1000, num_versus_best_envs=0, seed=5, defense_share=0.25))
        share = float(adr(torch.arange(1000)).tags["defense"].float().mean())
        self.assertGreater(share, 0.18)
        self.assertLess(share, 0.32)
        off = defense_ready(TeamADR(num_envs=200, num_versus_best_envs=0, seed=5))
        self.assertFalse(bool(off(torch.arange(200)).tags["defense"].any()))

    def test_the_attacker_starts_where_it_scores(self) -> None:
        """Defense episodes draw the attack from the band the attacker
        scores in (here the ball up to 2.8 m from goal), not the whole range
        (out to 3.5 m), which ordinary self-play still uses."""

        adr = defense_ready(TeamADR(num_envs=1000, num_versus_best_envs=0, seed=9, defense_share=0.5))
        start = adr(torch.arange(1000))
        ball_goal = start.tags["knob_values"][:, PARAMETER_INDEX["ball_goal_distance_m"]]
        defense = start.tags["defense"]
        attack = ~defense & (start.tags["advantaged_team"] >= 0)
        self.assertGreater(int(defense.sum()), 300)
        self.assertGreaterEqual(float(ball_goal[defense].min()), DEFENSE_MIN_BALL_GOAL_M - 1e-4)
        self.assertLessEqual(float(ball_goal[defense].max()), 2.8)
        self.assertGreater(float(ball_goal[attack].max()), 3.0)

    def test_defenders_start_in_the_shot_path_near_goal(self) -> None:
        adr = defense_ready(TeamADR(num_envs=400, num_versus_best_envs=0, seed=6, defense_share=1.0))
        start = adr(torch.arange(400))
        rows = torch.nonzero(start.tags["defense"]).flatten()
        self.assertGreater(int(rows.numel()), 360)
        defenders, goal, ball = self.geometry(start, rows)
        for index in range(2):
            self.assertLess(float(line_distance(defenders[:, index], goal, ball).max()), 1e-3)
        to_goal = torch.linalg.vector_norm(defenders - goal[:, None], dim=-1)
        torch.testing.assert_close(to_goal[:, 0], torch.full_like(to_goal[:, 0], DEFENDER_SPOTS_M[0]))
        torch.testing.assert_close(to_goal[:, 1], torch.full_like(to_goal[:, 1], DEFENDER_SPOTS_M[1]))
        ball_goal = torch.linalg.vector_norm(ball - goal, dim=-1)
        self.assertGreaterEqual(float(ball_goal.min()), DEFENSE_MIN_BALL_GOAL_M - 1e-4)
        self.assertTrue(bool(start_is_legal(start.robot_xy[rows].double(), ball).all()))

    def test_the_defense_knob_moves_defenders_off_their_spots(self) -> None:
        adr = defense_ready(TeamADR(num_envs=400, num_versus_best_envs=0, seed=7, defense_share=1.0))
        adr.set_range("defender_spot_distance_m", 1.0, 1.0)
        start = adr(torch.arange(400))
        rows = torch.nonzero(start.tags["defense"]).flatten()
        self.assertGreater(int(rows.numel()), 300)
        defenders, goal, ball = self.geometry(start, rows)
        unit = (ball - goal) / torch.linalg.vector_norm(ball - goal, dim=-1, keepdim=True)
        for index, along in enumerate(DEFENDER_SPOTS_M):
            spot = goal + along * unit
            distance = torch.linalg.vector_norm(defenders[:, index] - spot, dim=-1)
            torch.testing.assert_close(distance, torch.ones_like(distance), atol=1e-4, rtol=0.0)
        knob = PARAMETER_INDEX["defender_spot_distance_m"]
        torch.testing.assert_close(start.tags["knob_values"][rows, knob], torch.ones(rows.numel()))

    def test_defense_is_probed_in_selfplay(self) -> None:
        """The learner attacks itself from its scoring band, so a defense
        probe measures defense against an attacker that can score; versus-best
        probes keep to the attack knobs."""

        adr = defense_ready(TeamADR(num_envs=1600, num_versus_best_envs=600, seed=8, defense_share=0.5))
        adr.set_range("defender_spot_distance_m", 0.0, 0.6)
        start = adr(torch.arange(1600))
        kind, knob, defense = start.tags["kind"], start.tags["probe_knob"], start.tags["defense"]
        self.assertNotIn(DEFENSE, set(knob[kind == PROBE].tolist()))
        probe = defense & (knob == DEFENSE)
        self.assertTrue(bool((kind[probe] == SELFPLAY).all()))
        share = float(probe.sum()) / float(defense.sum())
        self.assertGreater(share, 0.35)
        self.assertLess(share, 0.65)
        pinned = start.tags["knob_values"][probe, DEFENSE]
        edge = start.tags["probe_edge"][probe]
        torch.testing.assert_close(pinned[edge == UPPER], torch.full_like(pinned[edge == UPPER], 0.6))
        torch.testing.assert_close(pinned[edge == LOWER], torch.zeros_like(pinned[edge == LOWER]))

    def test_a_defense_probe_that_cannot_be_placed_fails_at_its_edge(self) -> None:
        """Like an attack probe: a defense probe whose defenders do not fit
        counts as a failure (and an unplaced probe) at its defense edge
        before it falls back to a plain start, instead of vanishing."""

        def ready() -> TeamADR:
            adr = TeamADR(num_envs=1000, num_versus_best_envs=0, seed=12, defense_share=1.0, buffer_size=10**6)
            defense_ready(adr)
            adr.set_range("defender_spot_distance_m", 0.0, 0.6)
            return adr

        def defense_edges(adr: TeamADR) -> dict:
            return adr.take_period_metrics()["knobs"]["defender_spot_distance_m"]

        # Same seed, defenders placed as usual: how many defense probes are drawn.
        twin = ready()
        drawn = twin(torch.arange(1000))
        twin_edges = defense_edges(twin)
        attempted = int((drawn.tags["probe_knob"] == DEFENSE).sum()) + sum(
            twin_edges[name]["unplaced_probes"] for name in ("low_edge", "high_edge")
        )
        self.assertGreater(attempted, 300)

        real = team_adr.team_starts

        def defenders_never_fit(*args, **kwargs):
            *placed, legal = real(*args, **kwargs)
            defense = kwargs.get("defense")
            return (*placed, legal if defense is None else legal & ~defense)

        adr = ready()
        with mock.patch.object(team_adr, "team_starts", defenders_never_fit):
            start = adr(torch.arange(1000))
        self.assertFalse(bool(start.tags["defense"].any()))
        self.assertFalse(bool((start.tags["probe_knob"] == DEFENSE).any()))
        edges = defense_edges(adr)
        self.assertEqual(sum(edges[name]["unplaced_probes"] for name in ("low_edge", "high_edge")), attempted)
        self.assertEqual(sum(edges[name]["buffered"] for name in ("low_edge", "high_edge")), attempted)
        self.assertEqual(int(adr._buffer_successes[DEFENSE].sum()), 0)

    def test_unplaceable_defense_probes_narrow_their_edge(self) -> None:
        adr = TeamADR(num_envs=1000, num_versus_best_envs=0, seed=13, defense_share=1.0, buffer_size=8)
        defense_ready(adr)
        adr.set_range("defender_spot_distance_m", 0.0, 0.6)
        real = team_adr.team_starts

        def defenders_never_fit(*args, **kwargs):
            *placed, legal = real(*args, **kwargs)
            defense = kwargs.get("defense")
            return (*placed, legal if defense is None else legal & ~defense)

        with mock.patch.object(team_adr, "team_starts", defenders_never_fit):
            adr(torch.arange(1000))
        self.assertLess(adr.ranges()[DEFENSE, UPPER].item(), 0.6)
        self.assertEqual(adr.take_period_metrics()["knobs"]["defender_spot_distance_m"]["high_edge"]["moves"], -1)


class TeamADRTest(unittest.TestCase):
    def test_success_widens_and_failure_narrows_an_edge(self) -> None:
        adr = TeamADR(design="staged", num_envs=4, num_versus_best_envs=2, buffer_size=4)
        others = PARAMETERS[OTHERS]
        self.assertEqual(adr.record(probe_episodes("others_ball_distance_m", LOWER, [True, True, False, True])), 1)
        self.assertAlmostEqual(adr.ranges()[OTHERS, LOWER].item(), others.start - others.min_step)
        adr.record(probe_episodes("others_ball_distance_m", LOWER, [False] * 4))
        self.assertAlmostEqual(adr.ranges()[OTHERS, LOWER].item(), others.start)
        ball = PARAMETER_INDEX["ball_goal_distance_m"]
        adr.record(probe_episodes("ball_goal_distance_m", UPPER, [True] * 4))
        self.assertGreater(adr.ranges()[ball, UPPER].item(), PARAMETERS[ball].start)

    def test_an_edge_whose_probes_cannot_be_placed_narrows(self) -> None:
        # Trial 2 of the 2026-11-07 study: the robot-ball range had grown to
        # its 8 m limit, where no start fits on the field, so the edge was
        # never tested again and every self-play start kept drawing from it.
        adr = TeamADR(num_envs=64, num_versus_best_envs=64, buffer_size=4, seed=3, design="shared")
        adr.lead_stage = len(adr.lead_stages)
        robot_ball = PARAMETER_INDEX["robot_ball_distance_m"]
        adr.set_range("robot_ball_distance_m", 0.45, PARAMETERS[robot_ball].maximum)
        adr.set_range("ball_goal_distance_m", 0.15, 2.9)
        for _ in range(20):
            adr(torch.arange(64))
        self.assertLess(adr.ranges()[robot_ball, UPPER].item(), PARAMETERS[robot_ball].maximum)

    def test_a_cohort_pinned_at_one_value_moves_its_edge_once(self) -> None:
        """The audit's case: 128 probes all started at the 0.45 m upper
        robot-ball edge and all scored.  The first 64 move the edge; the
        other 64 tested a value the edge has left, so they are dropped
        instead of moving it a second time."""

        robot_ball = PARAMETER_INDEX["robot_ball_distance_m"]
        once = TeamADR(num_envs=128, num_versus_best_envs=128)
        once._move(robot_ball, UPPER, 1)
        adr = TeamADR(num_envs=128, num_versus_best_envs=128)
        self.assertEqual(adr.buffer_size, 64)
        cohort = probe_episodes("robot_ball_distance_m", UPPER, [True] * 128)
        cohort["probe_revision"] = torch.zeros(128, dtype=torch.long)
        self.assertEqual(adr.record(cohort), 1)
        self.assertEqual(adr.ranges()[robot_ball, UPPER].item(), once.ranges()[robot_ball, UPPER].item())
        edge = adr.take_period_metrics()["knobs"]["robot_ball_distance_m"]["high_edge"]
        self.assertEqual((edge["probe_results"], edge["stale_dropped"], edge["moves"]), (64, 64, 1))
        self.assertEqual(edge["revision"], 1)
        # Probes started at the new position count.
        fresh = probe_episodes("robot_ball_distance_m", UPPER, [True] * 64)
        fresh["probe_revision"] = torch.ones(64, dtype=torch.long)
        self.assertEqual(adr.record(fresh), 1)
        # Records without revisions (written before them) count as current:
        # the old behaviour, two moves.
        legacy = TeamADR(num_envs=128, num_versus_best_envs=128)
        self.assertEqual(legacy.record(probe_episodes("robot_ball_distance_m", UPPER, [True] * 128)), 2)

    def test_probes_carry_the_revision_of_the_edge_they_pin(self) -> None:
        adr = widened(TeamADR(num_envs=400, num_versus_best_envs=400, probe_share=1.0, buffer_size=10**6, seed=2))
        robot_ball = PARAMETER_INDEX["robot_ball_distance_m"]
        adr._move(robot_ball, UPPER, 1)
        revisions = adr._revision.clone()
        self.assertEqual(int(revisions[robot_ball, UPPER]), 2)  # set_range, then the move
        start = adr(torch.arange(400))
        kind, knob, edge = start.tags["kind"], start.tags["probe_knob"], start.tags["probe_edge"]
        revision = start.tags["probe_revision"]
        probe = kind == PROBE
        self.assertGreater(int(probe.sum()), 200)
        self.assertTrue(torch.equal(revision[probe], revisions[knob[probe], edge[probe]]))
        self.assertTrue(bool((revision[~probe] == -1).all()))
        # An edge that was set or moved since a probe started drops its result.
        stale = {name: value[probe] for name, value in start.tags.items()}
        stale.update(red_goal=torch.ones(int(probe.sum()), dtype=torch.bool),
                     blue_goal=torch.zeros(int(probe.sum()), dtype=torch.bool))
        adr.set_range("robot_ball_distance_m", 0.45, 3.0)
        adr.record(stale)
        edge_metrics = adr.take_period_metrics()["knobs"]["robot_ball_distance_m"]["high_edge"]
        self.assertEqual(edge_metrics["stale_dropped"], int((probe & (knob == robot_ball) & (edge == UPPER)).sum()))
        self.assertEqual(edge_metrics["probe_results"], 0)

    def test_unplaceable_probes_of_an_edge_that_just_moved_are_dropped(self) -> None:
        """Probes drawn in one batch pin the same value; once enough of them
        failed to fit to move the edge, the rest no longer test it."""

        adr = TeamADR(num_envs=400, num_versus_best_envs=400, buffer_size=4, seed=3, design="shared")
        adr.lead_stage = len(adr.lead_stages)
        robot_ball = PARAMETER_INDEX["robot_ball_distance_m"]
        adr.set_range("robot_ball_distance_m", 0.45, PARAMETERS[robot_ball].maximum)
        adr.set_range("ball_goal_distance_m", 0.15, 2.9)
        adr(torch.arange(400))
        edge = adr.take_period_metrics()["knobs"]["robot_ball_distance_m"]["high_edge"]
        self.assertGreater(edge["unplaced_probes"], 8)
        self.assertEqual(edge["moves"], -1)
        self.assertEqual(edge["stale_dropped"], edge["unplaced_probes"] - 4)

    def test_the_hold_band_holds(self) -> None:
        adr = TeamADR(design="staged", num_envs=4, num_versus_best_envs=2, buffer_size=10)
        before = adr.ranges()
        adr.record(probe_episodes("facing_error_deg", UPPER, [True] * 3 + [False] * 7))
        self.assertTrue(torch.equal(adr.ranges(), before))

    def test_a_defense_probe_succeeds_when_the_attack_does_not_score(self) -> None:
        adr = TeamADR(num_envs=1, num_versus_best_envs=0, buffer_size=4, defense_share=0.25)

        def defense_probes(scored: bool) -> dict[str, torch.Tensor]:
            episodes = probe_episodes("defender_spot_distance_m", UPPER, [False] * 4)
            episodes["kind"] = torch.full((4,), SELFPLAY)
            episodes["opponent"] = torch.full((4,), -1)
            episodes["defense"] = torch.ones(4, dtype=torch.bool)
            # Blue attacks in two episodes, red in the other two.
            episodes["advantaged_team"] = torch.tensor([BLUE, BLUE, RED, RED])
            episodes["blue_goal"] = torch.tensor([scored, scored, False, False])
            episodes["red_goal"] = torch.tensor([False, False, scored, scored])
            return episodes

        adr.record(defense_probes(scored=False))
        widened_to = adr.ranges()[DEFENSE, UPPER].item()
        self.assertGreater(widened_to, 0.0)
        adr.record(defense_probes(scored=True))
        self.assertLess(adr.ranges()[DEFENSE, UPPER].item(), widened_to)

    def test_probes_against_an_older_best_are_ignored(self) -> None:
        adr = TeamADR(design="staged", num_envs=4, num_versus_best_envs=2, buffer_size=4)
        adr.record(probe_episodes("ball_goal_distance_m", UPPER, [True] * 3))
        adr.new_opponent(1)
        self.assertEqual(adr.record(probe_episodes("ball_goal_distance_m", UPPER, [True] * 4, generation=0)), 0)
        self.assertEqual(adr.record(probe_episodes("ball_goal_distance_m", UPPER, [True] * 3, generation=1)), 0)
        self.assertEqual(adr.record(probe_episodes("ball_goal_distance_m", UPPER, [True], generation=1)), 1)

    def test_state_round_trip(self) -> None:
        adr = TeamADR(design="staged", num_envs=8, num_versus_best_envs=4, buffer_size=4, seed=5)
        adr.record(probe_episodes("ball_goal_distance_m", UPPER, [True] * 6))
        other = TeamADR(design="staged", num_envs=8, num_versus_best_envs=4, buffer_size=4, seed=9)
        adr.lead_stage = len(adr.lead_stages)
        other.load_state_dict(adr.state_dict())
        self.assertTrue(other.lead_done)
        self.assertTrue(torch.equal(adr.ranges(), other.ranges()))
        self.assertTrue(torch.equal(adr._revision, other._revision))
        self.assertTrue(torch.equal(adr(torch.arange(8)).robot_xy, other(torch.arange(8)).robot_xy))


class TrainingSamplerTest(unittest.TestCase):
    """``scripts/eval_team.py``'s ``adr`` condition plays the starts the
    checkpoint trained on, not the staged sampler with its ranges."""

    @staticmethod
    def trained() -> tuple[TeamADR, dict]:
        adr = TeamADR(
            num_envs=64, num_versus_best_envs=16, num_eval_envs=16, design="shared", defense_share=0.3,
            probe_share=0.4, seed=21,
        )
        defense_ready(adr)
        adr.set_range("defender_spot_distance_m", 0.0, 0.5)
        run_info = {
            "adr_design": "shared",
            "defense_share": 0.3,
            "arguments": {"adr_probe_share": "0.4", "adr_buffer_size": "32", "adr_low_threshold": "0.25",
                          "adr_high_threshold": "0.45"},
        }
        return adr, run_info

    def test_rebuilds_the_run_sampler_from_its_checkpoint(self) -> None:
        trained, run_info = self.trained()
        sampler = TeamADR.training_sampler(trained.state_dict(), run_info, num_envs=500, seed=990001)
        self.assertEqual((sampler.design, sampler.placement), ("shared", "shared"))
        self.assertAlmostEqual(sampler.defense_share, 0.3)
        self.assertAlmostEqual(sampler.probe_share, 0.4)
        self.assertEqual((sampler.buffer_size, sampler.low_threshold, sampler.high_threshold), (32, 0.25, 0.45))
        self.assertEqual(sampler.lead_stage, trained.lead_stage)
        self.assertTrue(torch.equal(sampler.ranges(), trained.ranges()))
        self.assertTrue(torch.equal(sampler.scoring_band_high(), trained.scoring_band_high()))
        self.assertTrue(sampler.defense_active)
        start = sampler(torch.arange(500))
        self.assertTrue(bool((start.tags["kind"] == SELFPLAY).all()))
        share = float(start.tags["defense"].float().mean())
        self.assertGreater(share, 0.2)
        self.assertLess(share, 0.4)
        # The evaluation's own seed, not the checkpoint's generator.
        self.assertFalse(torch.equal(sampler.generator.get_state(), trained.generator.get_state()))
        again = TeamADR.training_sampler(trained.state_dict(), run_info, num_envs=500, seed=990001)
        self.assertTrue(torch.equal(again(torch.arange(500)).robot_xy, start.robot_xy))

    def test_older_runs_fall_back_to_their_checkpoint_design(self) -> None:
        staged = TeamADR(num_envs=8, num_versus_best_envs=0, design="staged", seed=3)
        sampler = TeamADR.training_sampler(staged.state_dict(), {}, num_envs=8, seed=4)
        self.assertEqual(sampler.design, "staged")
        self.assertEqual(sampler.defense_share, 0.0)
        self.assertFalse(sampler.lead_done)


class BestPolicyGateTest(unittest.TestCase):
    def test_scores(self) -> None:
        episodes = match_episodes([True, False, False], [False, True, False])
        self.assertEqual(match_scores(episodes, MATCH, 0), [1.0, 0.0, 0.5])
        self.assertEqual(match_scores(episodes, MATCH, 1), [])
        self.assertEqual(match_scores(episodes, EVAL, 0), [])
        self.assertEqual(match_scores(probe_episodes("ball_goal_distance_m", UPPER, [True]), MATCH, 0), [])

    def test_promotes_only_on_a_full_winning_window(self) -> None:
        gate = BestPolicyGate(window=20, threshold=0.55)
        gate.record(match_episodes([True] * 19, [False] * 19))
        self.assertFalse(gate.ready())
        gate.record(match_episodes([False], [False]))
        self.assertTrue(gate.ready())
        self.assertEqual(gate.promote(), 1)
        self.assertFalse(gate.ready())
        gate.record(match_episodes([True] * 20, [False] * 20, generation=0))
        self.assertFalse(gate.ready())

    def test_an_even_record_does_not_promote(self) -> None:
        gate = BestPolicyGate(window=20, threshold=0.55)
        gate.record(match_episodes([True] * 10 + [False] * 10, [False] * 10 + [True] * 10))
        self.assertFalse(gate.ready())
        self.assertTrue(math.isclose(gate.mean() or 0.0, 0.5))
        metrics = gate.take_period_metrics()
        self.assertEqual((metrics["wins"], metrics["losses"], metrics["draws"]), (10, 10, 0))


class EvaluationRecordTest(unittest.TestCase):
    def test_the_window_carries_over_when_the_snapshot_advances(self) -> None:
        lag = MatchRecord(kind=EVAL, window=10, current_opponent_only=False)
        lag.set_opponent(0, clear=True)
        lag.record(match_episodes([True] * 5, [False] * 5, generation=0, kind=EVAL))
        # Matches against the best policy are not evaluation matches.
        lag.record(match_episodes([False] * 4, [True] * 4, generation=0, kind=MATCH))
        self.assertEqual(lag.mean(), 1.0)
        lag.set_opponent(50, clear=False)
        # Matches that started against the previous snapshot still count
        # (dropping them would drop the long ones).
        lag.record(match_episodes([False] * 2, [True] * 2, generation=0, kind=EVAL))
        lag.record(match_episodes([False] * 3, [False] * 3, generation=50, kind=EVAL))
        self.assertAlmostEqual(lag.mean() or 0.0, (5 + 1.5) / 10)
        self.assertEqual(lag.take_period_metrics()["matches"], 10)


class PlacementRetryTest(unittest.TestCase):
    @staticmethod
    def far(retries: int) -> TeamADR:
        """Robot-ball range out to 7 m: far values fit only with the ball in
        a corner of the attacked half (2026-11-25: about two thirds of the
        6-6.5 m probes found no fit in 32 draws)."""

        adr = TeamADR(
            num_envs=256, num_versus_best_envs=256, buffer_size=10**6, seed=5, design="shared",
            placement_retries=retries,
        )
        adr.lead_stage = len(adr.lead_stages)
        adr.set_range("robot_ball_distance_m", 0.45, 7.0)
        adr.set_range("ball_goal_distance_m", 0.15, 4.0)
        adr.set_range("ball_angle_deg", 0.0, 80.0)
        adr.set_range("facing_error_deg", 0.0, 180.0)
        adr.set_range("robot_bearing_deg", 0.0, 180.0)
        return adr

    def test_retries_place_far_probes_that_fit_somewhere(self) -> None:
        robot_ball = PARAMETER_INDEX["robot_ball_distance_m"]
        unplaced = {}
        for retries in (0, 8):
            adr = self.far(retries)
            for _ in range(8):
                start = adr(torch.arange(256))
                placed = start.tags["kind"] != MATCH
                self.assertTrue(bool(start_is_legal(start.robot_xy[placed].double(), start.ball_xy[placed].double()).all()))
                pinned = placed & (start.tags["probe_knob"] == robot_ball) & (start.tags["probe_edge"] == UPPER)
                # The pinned value is kept.
                kept = start.tags["knob_values"][pinned, robot_ball].double()
                self.assertTrue(bool(torch.allclose(kept, torch.full_like(kept, 7.0), atol=1e-4)))
            unplaced[retries] = adr.take_period_metrics()["knobs"]["robot_ball_distance_m"]["high_edge"]["unplaced_probes"]
        self.assertGreater(unplaced[0], 20)
        self.assertLess(unplaced[8], unplaced[0] / 4)

    def test_retries_draw_nothing_when_every_start_fits(self) -> None:
        # Start ranges: everything fits in the first round, so a run with
        # retries plays exactly the starts of one without.
        plain = TeamADR(num_envs=64, num_versus_best_envs=32, seed=9, design="shared")
        retrying = TeamADR(num_envs=64, num_versus_best_envs=32, seed=9, design="shared", placement_retries=4)
        for _ in range(3):
            a, b = plain(torch.arange(64)), retrying(torch.arange(64))
            self.assertTrue(torch.equal(a.robot_xy, b.robot_xy))
            self.assertTrue(torch.equal(a.ball_xy, b.ball_xy))
        with self.assertRaises(ValueError):
            TeamADR(num_envs=4, num_versus_best_envs=2, placement_retries=-1)

    def test_lead_stages_parse(self) -> None:
        self.assertEqual(
            team_adr.parse_lead_stages(team_adr.DEFAULT_LEAD_STAGES),
            (("robot_ball_distance_m", 4.0), ("ball_goal_distance_m", 4.0)),
        )
        self.assertEqual(
            team_adr.parse_lead_stages("robot_ball_distance_m:4, ball_goal_distance_m:6"),
            (("robot_ball_distance_m", 4.0), ("ball_goal_distance_m", 6.0)),
        )
        self.assertEqual(team_adr.parse_lead_stages(""), ())
        for bad in ("ball_goal_distance_m", "nope:3"):
            with self.assertRaises(ValueError):
                team_adr.parse_lead_stages(bad)
        adr = TeamADR(
            num_envs=8, num_versus_best_envs=4, design="shared",
            lead_stages=team_adr.parse_lead_stages("robot_ball_distance_m:4,ball_goal_distance_m:6"),
        )
        ball_goal = PARAMETER_INDEX["ball_goal_distance_m"]
        adr.lead_stage = 1
        adr.set_range("ball_goal_distance_m", 0.15, 5.0)
        adr(torch.arange(8))
        self.assertEqual(adr.lead_stage, 1)
        adr.set_range("ball_goal_distance_m", 0.15, 6.0)
        adr(torch.arange(8))
        self.assertTrue(adr.lead_done)
        self.assertEqual(ball_goal, adr.lead_stages[1][0])


class DefenseTriggerTest(unittest.TestCase):
    """``defense_trigger_m``: the ball-goal scoring band defense episodes wait
    for (2026-11-26: it never reached 2.5 m in two of three seeds in 16,000
    updates, so those seeds never defended)."""

    def test_a_zero_trigger_defends_once_the_stages_open_whatever_the_band(self) -> None:
        waiting = TeamADR(num_envs=400, num_versus_best_envs=0, seed=4, defense_share=1.0, defense_trigger_m=0.0)
        self.assertFalse(waiting.defense_active)
        self.assertFalse(bool(waiting(torch.arange(400)).tags["defense"].any()))
        # The attacker only scores from up to 1.5 m: the default trigger waits.
        default = defense_ready(TeamADR(num_envs=400, num_versus_best_envs=0, seed=4, defense_share=1.0), 1.5)
        self.assertFalse(default.defense_active)
        eager = defense_ready(
            TeamADR(num_envs=400, num_versus_best_envs=0, seed=4, defense_share=1.0, defense_trigger_m=0.0), 1.5
        )
        self.assertTrue(eager.defense_active)
        band = float(eager.scoring_band_high()[PARAMETER_INDEX["ball_goal_distance_m"]])
        self.assertLess(band, DEFENSE_MIN_BALL_GOAL_M)
        start = eager(torch.arange(400))
        defense = start.tags["defense"]
        self.assertGreater(int(defense.sum()), 300)
        # The band ends short of where defenders fit: the ball goes out to
        # DEFENSE_MIN_BALL_GOAL_M .. DEFENSE_TRIGGER_BALL_GOAL_M instead.
        ball_goal = start.tags["knob_values"][defense, PARAMETER_INDEX["ball_goal_distance_m"]]
        self.assertGreaterEqual(float(ball_goal.min()), DEFENSE_MIN_BALL_GOAL_M - 1e-4)
        self.assertLessEqual(float(ball_goal.max()), team_adr.DEFENSE_TRIGGER_BALL_GOAL_M + 1e-4)
        self.assertGreater(float(ball_goal.max()), DEFENSE_MIN_BALL_GOAL_M + 0.2)
        rows = torch.nonzero(defense).flatten()
        self.assertTrue(bool(start_is_legal(start.robot_xy[rows].double(), start.ball_xy[rows].double()).all()))

    def test_a_trigger_between_waits_for_its_band(self) -> None:
        low = defense_ready(
            TeamADR(num_envs=200, num_versus_best_envs=0, seed=4, defense_share=1.0, defense_trigger_m=2.0), 2.3
        )
        self.assertTrue(low.defense_active)
        high = defense_ready(
            TeamADR(num_envs=200, num_versus_best_envs=0, seed=4, defense_share=1.0, defense_trigger_m=3.0), 2.8
        )
        self.assertFalse(high.defense_active)

    def test_the_trigger_must_not_be_negative(self) -> None:
        with self.assertRaises(ValueError):
            TeamADR(num_envs=8, num_versus_best_envs=0, defense_trigger_m=-1.0)

    def test_the_training_sampler_keeps_the_run_trigger(self) -> None:
        adr = defense_ready(
            TeamADR(num_envs=64, num_versus_best_envs=0, design="shared", defense_share=0.5, defense_trigger_m=0.0,
                    seed=3), 1.5,
        )
        run_info = {"adr_design": "shared", "defense_share": 0.5, "arguments": {"defense_trigger_m": "0.0"}}
        sampler = TeamADR.training_sampler(adr.state_dict(), run_info, num_envs=64, seed=5)
        self.assertEqual(sampler.defense_trigger_m, 0.0)
        self.assertTrue(sampler.defense_active)
        older = TeamADR.training_sampler(adr.state_dict(), {"adr_design": "shared", "defense_share": 0.5},
                                         num_envs=64, seed=5)
        self.assertEqual(older.defense_trigger_m, team_adr.DEFENSE_TRIGGER_BALL_GOAL_M)
        self.assertFalse(older.defense_active)


if __name__ == "__main__":
    unittest.main()
