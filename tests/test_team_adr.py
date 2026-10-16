"""2v2 starts, one-sided ADR against the best policy, and the best-policy gate."""

from __future__ import annotations

import math
import unittest

import torch

from robot_soccer.league import BestPolicyGate, match_scores
from robot_soccer.task_limits import GOAL_CENTER_X_M
from robot_soccer.team_adr import (
    BLUE,
    KINDS,
    KNOB_INDEX,
    KNOBS,
    MATCH,
    PROBE,
    RED,
    ROBOT_SEPARATION_M,
    SELFPLAY,
    TeamADR,
    start_is_legal,
)


def probe_episodes(knob: str, successes: list[bool], generation: int = 0) -> dict[str, torch.Tensor]:
    count = len(successes)
    return {
        "kind": torch.full((count,), PROBE),
        "probe_knob": torch.full((count,), KNOB_INDEX[knob]),
        "red_goal": torch.tensor(successes),
        "blue_goal": torch.zeros(count, dtype=torch.bool),
        "opponent_generation": torch.full((count,), generation),
    }


def match_episodes(red: list[bool], blue: list[bool], generation: int = 0) -> dict[str, torch.Tensor]:
    count = len(red)
    return {
        "kind": torch.full((count,), MATCH),
        "probe_knob": torch.full((count,), -1),
        "red_goal": torch.tensor(red),
        "blue_goal": torch.tensor(blue),
        "opponent_generation": torch.full((count,), generation),
    }


class TeamStartTest(unittest.TestCase):
    def setUp(self) -> None:
        self.adr = TeamADR(num_envs=400, num_versus_best_envs=200, seed=3)

    def test_slots_choose_the_episode_kind(self) -> None:
        start = self.adr(torch.arange(400))
        kind = start.tags["kind"]
        self.assertTrue(bool((kind[:200] == SELFPLAY).all()))
        self.assertTrue(bool(((kind[200:] == PROBE) | (kind[200:] == MATCH)).all()))
        self.assertGreater(int((kind[200:] == PROBE).sum()), 50)
        self.assertGreater(int((kind[200:] == MATCH).sum()), 50)
        self.assertEqual(len(KINDS), 3)

    def test_every_start_fits(self) -> None:
        for _ in range(5):
            start = self.adr(torch.arange(400))
            self.assertEqual(tuple(start.robot_xy.shape), (400, 4, 2))
            self.assertTrue(bool(start_is_legal(start.robot_xy.double(), start.ball_xy.double()).all()))
            pair = torch.cdist(start.robot_xy, start.robot_xy) + torch.eye(4) * 100
            self.assertGreaterEqual(float(pair.min()), ROBOT_SEPARATION_M - 1e-4)

    def test_starts_realize_the_knobs(self) -> None:
        start = self.adr(torch.arange(400))
        rows = start.tags["kind"] != MATCH
        values = start.tags["knob_values"][rows].double()
        advantaged = start.tags["advantaged_team"][rows]
        red_side = start.red_goal_side[rows].double()
        attack_side = torch.where(advantaged == RED, red_side, -red_side)
        ball = start.ball_xy[rows].double()
        goal = torch.stack((attack_side * GOAL_CENTER_X_M, torch.zeros_like(attack_side)), dim=1)
        torch.testing.assert_close(
            torch.linalg.vector_norm(ball - goal, dim=1), values[:, KNOB_INDEX["ball_goal_distance_m"]], atol=1e-4, rtol=0
        )
        distance = torch.linalg.vector_norm(start.robot_xy[rows].double() - ball[:, None], dim=-1)
        red_attacks = (advantaged == RED)[:, None]
        attacker_distance = torch.where(red_attacks, distance[:, :2], distance[:, 2:])
        defender_distance = torch.where(red_attacks, distance[:, 2:], distance[:, :2])
        # The tags record the nearest attacker and the nearest defender.
        torch.testing.assert_close(
            attacker_distance.amin(dim=1), values[:, KNOB_INDEX["attacker_ball_distance_m"]], atol=1e-4, rtol=0
        )
        torch.testing.assert_close(
            defender_distance.amin(dim=1), values[:, KNOB_INDEX["defender_ball_distance_m"]], atol=1e-4, rtol=0
        )
        ranges = self.adr.ranges()
        for team_distance, name in ((attacker_distance, "attacker_ball_distance_m"), (defender_distance, "defender_ball_distance_m")):
            low, high = ranges[KNOB_INDEX[name]].tolist()
            self.assertTrue(bool(((team_distance >= low - 1e-4) & (team_distance <= high + 1e-4)).all()))

    def test_probes_pin_the_frontier_with_red_attacking(self) -> None:
        start = self.adr(torch.arange(400))
        probe = start.tags["kind"] == PROBE
        self.assertTrue(bool((start.tags["advantaged_team"][probe] == RED).all()))
        knob = start.tags["probe_knob"][probe]
        pinned = start.tags["knob_values"][probe].gather(1, knob[:, None])[:, 0]
        torch.testing.assert_close(pinned.double(), self.adr.frontiers[knob].float().double(), atol=1e-6, rtol=0)
        self.assertTrue(bool((start.tags["probe_knob"][~probe] == -1).all()))

    def test_selfplay_advantages_either_team(self) -> None:
        start = self.adr(torch.arange(200))
        advantaged = start.tags["advantaged_team"]
        self.assertGreater(int((advantaged == RED).sum()), 50)
        self.assertGreater(int((advantaged == BLUE).sum()), 50)

    def test_values_stay_inside_the_ranges(self) -> None:
        self.adr.frontiers = torch.tensor([3.0, 2.5, 2.0], dtype=torch.float64)
        start = self.adr(torch.arange(400))
        values = start.tags["knob_values"][start.tags["kind"] != MATCH].double()
        ranges = self.adr.ranges()
        self.assertTrue(bool((values >= ranges[:, 0] - 1e-5).all() and (values <= ranges[:, 1] + 1e-5).all()))


class TeamADRTest(unittest.TestCase):
    def test_success_moves_the_frontier_toward_the_hard_end(self) -> None:
        adr = TeamADR(num_envs=4, num_versus_best_envs=2, buffer_size=4)
        self.assertEqual(adr.record(probe_episodes("defender_ball_distance_m", [True, True, False, True])), 1)
        knob = KNOBS[KNOB_INDEX["defender_ball_distance_m"]]
        self.assertAlmostEqual(float(adr.frontiers[KNOB_INDEX["defender_ball_distance_m"]]), knob.start - knob.step)
        adr.record(probe_episodes("ball_goal_distance_m", [True] * 4))
        self.assertAlmostEqual(float(adr.frontiers[KNOB_INDEX["ball_goal_distance_m"]]), 1.25)

    def test_failure_moves_back_and_the_hold_band_holds(self) -> None:
        adr = TeamADR(num_envs=4, num_versus_best_envs=2, buffer_size=10)
        adr.record(probe_episodes("attacker_ball_distance_m", [True] * 3 + [False] * 7))
        self.assertAlmostEqual(float(adr.frontiers[KNOB_INDEX["attacker_ball_distance_m"]]), 1.0)
        adr.record(probe_episodes("attacker_ball_distance_m", [False] * 10))
        self.assertAlmostEqual(float(adr.frontiers[KNOB_INDEX["attacker_ball_distance_m"]]), 0.75)
        for _ in range(5):
            adr.record(probe_episodes("attacker_ball_distance_m", [False] * 10))
        self.assertAlmostEqual(float(adr.frontiers[KNOB_INDEX["attacker_ball_distance_m"]]), 0.45)

    def test_probes_against_an_older_best_are_ignored(self) -> None:
        adr = TeamADR(num_envs=4, num_versus_best_envs=2, buffer_size=4)
        adr.record(probe_episodes("ball_goal_distance_m", [True] * 3))
        adr.new_opponent(1)
        self.assertEqual(adr.record(probe_episodes("ball_goal_distance_m", [True] * 4, generation=0)), 0)
        self.assertEqual(adr.record(probe_episodes("ball_goal_distance_m", [True] * 3, generation=1)), 0)
        self.assertEqual(adr.record(probe_episodes("ball_goal_distance_m", [True], generation=1)), 1)

    def test_state_round_trip(self) -> None:
        adr = TeamADR(num_envs=8, num_versus_best_envs=4, buffer_size=4, seed=5)
        adr.record(probe_episodes("ball_goal_distance_m", [True] * 6))
        other = TeamADR(num_envs=8, num_versus_best_envs=4, buffer_size=4, seed=9)
        other.load_state_dict(adr.state_dict())
        self.assertTrue(torch.equal(adr.frontiers, other.frontiers))
        first, second = adr(torch.arange(8)), other(torch.arange(8))
        self.assertTrue(torch.equal(first.robot_xy, second.robot_xy))


class BestPolicyGateTest(unittest.TestCase):
    def test_scores(self) -> None:
        episodes = match_episodes([True, False, False], [False, True, False])
        self.assertEqual(match_scores(episodes, 0), [1.0, 0.0, 0.5])
        self.assertEqual(match_scores(episodes, 1), [])
        mixed = probe_episodes("ball_goal_distance_m", [True])
        self.assertEqual(match_scores(mixed, 0), [])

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


if __name__ == "__main__":
    unittest.main()
