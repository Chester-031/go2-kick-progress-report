"""The held-out evaluation (``robot_soccer.heldout``): its start bank, its
match loop on the fake four-robot scene, and its summaries."""

from __future__ import annotations

import unittest

import torch
from torch import nn

from robot_soccer.config import POLICY_OBSERVATION_DIM
from robot_soccer.heldout import (
    CONDITIONS,
    DEFENSE_CONDITIONS,
    HELDOUT_SEED_BASE,
    BankSampler,
    TeamPolicy,
    defense_condition_starts,
    heldout_bank,
    play,
    red_scores,
    summarize_condition,
    summarize_rows,
    swap_teams,
)
from robot_soccer.shaping import PotentialShaping, ShapingWeights
from robot_soccer.task_limits import GOAL_CENTER_X_M, TERMINAL_GOAL_HALF_WIDTH_M
from robot_soccer.team_adr import (
    BLUE,
    DEFENDER_SPOTS_M,
    DEFENSE_MIN_BALL_GOAL_M,
    PARAMETER_INDEX,
    RED,
    ROBOT_FIELD_LIMIT_XY,
    TeamADR,
    start_is_legal,
)
from robot_soccer.team_env import TEAM_OBSERVATION_DIM, TeamSoccerEnv
from tests.fake_team_scene import FakeTeamScene


class BankTest(unittest.TestCase):
    def test_the_bank_is_fixed_and_seeded_away_from_training(self) -> None:
        bank = heldout_bank(starts=32)
        again = heldout_bank(starts=32)
        self.assertEqual(HELDOUT_SEED_BASE, 990000)
        for name in ("robot_xy", "robot_yaw", "ball_xy", "red_goal_side"):
            self.assertTrue(torch.equal(getattr(bank, name), getattr(again, name)), name)
        training_seed = heldout_bank(starts=32, seed_base=83001)
        self.assertFalse(torch.equal(bank.ball_xy, training_seed.ball_xy))

    def test_every_start_is_played_as_drawn_and_with_the_teams_swapped(self) -> None:
        starts = 64
        bank = heldout_bank(starts=starts)
        tags = bank.tags
        self.assertEqual(bank.robot_xy.shape[0], len(CONDITIONS) * 2 * starts)
        for index in range(len(CONDITIONS)):
            drawn = (tags["condition"] == index) & ~tags["swapped"]
            turned = (tags["condition"] == index) & tags["swapped"]
            self.assertTrue(torch.equal(bank.robot_xy[turned], bank.robot_xy[drawn][:, [2, 3, 0, 1]]))
            self.assertTrue(torch.equal(bank.ball_xy[turned], bank.ball_xy[drawn]))
            self.assertTrue(torch.equal(bank.red_goal_side[turned], -bank.red_goal_side[drawn]))
            self.assertTrue(torch.equal(tags["start"][drawn], torch.arange(starts)))
            self.assertTrue(torch.equal(tags["start"][turned], torch.arange(starts)))
        self.assertTrue(bool(start_is_legal(bank.robot_xy.double(), bank.ball_xy.double()).all()))
        field = tags["condition"] == CONDITIONS.index("field")
        self.assertTrue(bool((tags["advantaged_team"][field] == -1).all()))

    def test_red_attacks_the_drawn_difficulty_starts_and_defends_them_swapped(self) -> None:
        bank = heldout_bank(("d0.25",), starts=200)
        tags = bank.tags
        attacking, swapped = tags["advantaged_team"], tags["swapped"]
        self.assertTrue(bool((attacking[~swapped] != BLUE).all()))
        self.assertGreater(float((attacking[~swapped] == RED).float().mean()), 0.9)
        attacked = attacking[~swapped] == RED
        self.assertTrue(bool((attacking[swapped][attacked] == BLUE).all()))
        self.assertTrue(bool((tags["eval_difficulty"] == 0.25).all()))
        # The ball starts at a difficulty-0.25 distance from the goal the
        # attacking team attacks, and the lead attacker is on that team.
        rows = torch.nonzero(attacking >= 0).flatten()
        side = torch.where(attacking[rows] == RED, bank.red_goal_side[rows], -bank.red_goal_side[rows]).float()
        goal = torch.stack((side * GOAL_CENTER_X_M, torch.zeros_like(side)), dim=1)
        distance = torch.linalg.vector_norm(bank.ball_xy[rows] - goal, dim=1)
        ball_goal = TeamADR.difficulty_ranges(0.25)[PARAMETER_INDEX["ball_goal_distance_m"]]
        self.assertLessEqual(float(distance.max()), float(ball_goal[1]) + 1e-4)
        self.assertGreaterEqual(float(distance.min()), float(ball_goal[0]) - 1e-4)
        self.assertTrue(bool((tags["lead_robot"][rows] // 2 == attacking[rows]).all()))

    def test_swapping_twice_is_the_identity(self) -> None:
        bank = heldout_bank(("d1",), starts=16)
        twice = swap_teams(swap_teams(bank))
        for name in ("robot_xy", "robot_yaw", "ball_xy", "red_goal_side"):
            self.assertTrue(torch.equal(getattr(twice, name), getattr(bank, name)), name)
        for name in ("advantaged_team", "lead_robot"):
            self.assertTrue(torch.equal(twice.tags[name], bank.tags[name]), name)


class DefenseConditionTest(unittest.TestCase):
    """``defX``: the defenders X m from their block spots between the goal
    and a ball at least 2 m out; red attacks as drawn and defends swapped."""

    def test_appending_defense_keeps_the_other_conditions(self) -> None:
        plain = heldout_bank(CONDITIONS, starts=16)
        both = heldout_bank(CONDITIONS + DEFENSE_CONDITIONS, starts=16)
        rows = both.tags["condition"] < len(CONDITIONS)
        for name in ("robot_xy", "robot_yaw", "ball_xy", "red_goal_side"):
            self.assertTrue(torch.equal(getattr(both, name)[rows], getattr(plain, name)), name)
        self.assertEqual(int((~rows).sum()), len(DEFENSE_CONDITIONS) * 2 * 16)

    def test_defenders_start_off_their_spots_in_front_of_a_far_ball(self) -> None:
        starts = 96
        bank = heldout_bank(DEFENSE_CONDITIONS, starts=starts)
        tags = bank.tags
        self.assertTrue(bool(start_is_legal(bank.robot_xy.double(), bank.ball_xy.double()).all()))
        self.assertTrue(bool((tags["advantaged_team"][~tags["swapped"]] == RED).all()))
        self.assertTrue(bool((tags["advantaged_team"][tags["swapped"]] == BLUE).all()))
        self.assertTrue(bool((tags["lead_robot"] // 2 == tags["advantaged_team"]).all()))
        for index, condition in enumerate(DEFENSE_CONDITIONS):
            radius = float(condition[3:])
            mine = tags["condition"] == index
            rows = torch.nonzero(mine).flatten()
            attacking = tags["advantaged_team"][rows]
            side = torch.where(attacking == RED, bank.red_goal_side[rows], -bank.red_goal_side[rows]).double()
            goal = torch.stack((side * GOAL_CENTER_X_M, torch.zeros_like(side)), dim=1)
            ball = bank.ball_xy[rows].double()
            self.assertGreaterEqual(float(torch.linalg.vector_norm(ball - goal, dim=1).min()), DEFENSE_MIN_BALL_GOAL_M - 1e-4)
            unit = (ball - goal) / torch.linalg.vector_norm(ball - goal, dim=1, keepdim=True)
            defending = 1 - attacking
            limit = torch.tensor(ROBOT_FIELD_LIMIT_XY, dtype=torch.float64)
            for order, along in enumerate(DEFENDER_SPOTS_M):
                slot = 2 * defending + order
                defender = bank.robot_xy[rows, slot].double()
                spot = torch.maximum(torch.minimum(goal + along * unit, limit), -limit)
                distance = torch.linalg.vector_norm(defender - spot, dim=1)
                torch.testing.assert_close(distance, torch.full_like(distance, radius), atol=1e-4, rtol=0.0)
        again = heldout_bank(DEFENSE_CONDITIONS, starts=starts)
        self.assertTrue(torch.equal(again.robot_xy, bank.robot_xy))

    def test_out_of_range_spot_distances_are_refused(self) -> None:
        with self.assertRaises(ValueError):
            defense_condition_starts(5.0, 4, 1)


class PlayTest(unittest.TestCase):
    def test_every_row_plays_once_and_paired_rows_mirror(self) -> None:
        """No physics in the fake scene: every ball rolls toward +x after its
        reset, into the +x goal when it is in line with the mouth (a goal
        for the team attacking that goal), else out (a draw).  Swapping the
        teams swaps who that goal belongs to."""

        starts = 24
        bank = heldout_bank(("d0.5", "field"), starts=starts)
        count = int(bank.robot_xy.shape[0])
        scene = FakeTeamScene(count)
        scene.ball.data.default_root_state[:, 7] = 5.0
        sampler = BankSampler(bank)
        env = TeamSoccerEnv(scene=scene, reset_sampler=sampler, shaping=PotentialShaping(ShapingWeights(), gamma=0.99))
        torch.manual_seed(0)
        red = TeamPolicy(
            nn.Linear(TEAM_OBSERVATION_DIM, 12), TEAM_OBSERVATION_DIM, std=torch.full((12,), 0.3),
            generator=torch.Generator().manual_seed(1),
        )
        blue = TeamPolicy(nn.Linear(POLICY_OBSERVATION_DIM, 12), POLICY_OBSERVATION_DIM)
        records = play(env, sampler, red, blue, red_ticks=5)

        in_mouth = bank.ball_xy[:, 1].abs() <= TERMINAL_GOAL_HALF_WIDTH_M
        self.assertTrue(bool(in_mouth.any()) and not bool(in_mouth.all()))
        self.assertTrue(torch.equal(records["red_goal"], in_mouth & (bank.red_goal_side == 1)))
        self.assertTrue(torch.equal(records["blue_goal"], in_mouth & (bank.red_goal_side == -1)))
        self.assertTrue(torch.equal(records["boundary"], ~in_mouth))
        self.assertTrue(torch.equal(records["start"], bank.tags["start"]))
        score = red_scores(records)
        tags = bank.tags
        for index in range(2):
            drawn = score[(tags["condition"] == index) & ~tags["swapped"]]
            turned = score[(tags["condition"] == index) & tags["swapped"]]
            self.assertTrue(torch.equal(drawn + turned, torch.ones_like(drawn)))

        summary = summarize_condition(records, bank, 0, env.step_dt)
        everything = summary["all"]
        self.assertEqual(everything["episodes"], 2 * starts)
        self.assertEqual(everything["wins"], everything["losses"])
        self.assertAlmostEqual(everything["score"], 0.5)
        self.assertEqual(everything["timeouts"], 0)
        red_attacks, blue_attacks = summary["red_attacks"], summary["blue_attacks"]
        self.assertEqual(red_attacks["episodes"] + blue_attacks["episodes"] + summary.get("no_attacker", {}).get(
            "episodes", 0), 2 * starts)
        per_start = summary["per_start"]
        self.assertEqual(len(per_start["score_as_drawn"]), starts)
        self.assertEqual([a + b for a, b in zip(per_start["score_as_drawn"], per_start["score_swapped"])], [1.0] * starts)

    def test_a_single_robot_opponent_sees_no_opponent(self) -> None:
        seen = []

        def actor(flat: torch.Tensor) -> torch.Tensor:
            seen.append(flat.clone())
            return torch.zeros(flat.shape[0], 12)

        policy = TeamPolicy(actor, POLICY_OBSERVATION_DIM)
        action = policy(torch.ones(3, 2, TEAM_OBSERVATION_DIM))
        self.assertEqual(tuple(action.shape), (3, 2, 12))
        self.assertEqual(tuple(seen[0].shape), (6, POLICY_OBSERVATION_DIM))
        self.assertTrue(bool((seen[0][:, 60:65] == 0).all()))
        self.assertTrue(bool((seen[0][:, :60] == 1).all()))


class SummaryTest(unittest.TestCase):
    def test_counts_outcomes_and_pools_robot_seconds(self) -> None:
        # A 1 s red goal, a 20 s timeout with 0.4 s of teammate contact and
        # 2 s on the floor per robot, and a 2 s blue goal.
        records = {
            "red_goal": torch.tensor([True, False, False]),
            "blue_goal": torch.tensor([False, False, True]),
            "timeout": torch.tensor([False, True, False]),
            "boundary": torch.tensor([False, False, False]),
            "episode_steps": torch.tensor([50, 1000, 100]),
            "falls": torch.tensor([[1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]]),
            "floor_seconds": torch.tensor([[0.0] * 4, [2.0] * 4, [0.0] * 4]),
            "teammate_contact_seconds": torch.tensor([[0.0] * 4, [0.4] * 4, [0.0] * 4]),
            "opponent_contact_seconds": torch.zeros(3, 4),
        }
        summary = summarize_rows(records, torch.arange(3), 0.02)
        self.assertEqual((summary["wins"], summary["draws"], summary["losses"]), (1, 1, 1))
        self.assertAlmostEqual(summary["score"], 0.5)
        self.assertEqual(summary["timeouts"], 1)
        self.assertAlmostEqual(summary["mean_goal_seconds"], 1.5)
        self.assertAlmostEqual(summary["mean_red_goal_seconds"], 1.0)
        self.assertAlmostEqual(summary["falls_per_red_robot"], 2 / 6)
        self.assertAlmostEqual(summary["red_floor_share"], 4.0 / (2 * 23.0))
        self.assertAlmostEqual(summary["blue_floor_share"], 4.0 / (2 * 23.0))
        # Blue down longer than red: each team's share counts only its robots.
        uneven = {**records, "floor_seconds": torch.tensor([[0.0] * 4, [2.0, 2.0, 5.0, 5.0], [0.0, 0.0, 1.0, 1.0]])}
        uneven_summary = summarize_rows(uneven, torch.arange(3), 0.02)
        self.assertAlmostEqual(uneven_summary["red_floor_share"], 4.0 / (2 * 23.0))
        self.assertAlmostEqual(uneven_summary["blue_floor_share"], 12.0 / (2 * 23.0))
        self.assertAlmostEqual(summary["teammate_contact_share"], 1.6 / (4 * 23.0))
        self.assertAlmostEqual(summary["red_teammate_contact_share"], 0.8 / (2 * 23.0))
        self.assertIsNone(summarize_rows({**records, "red_goal": torch.zeros(3, dtype=torch.bool)},
                                         torch.tensor([1]), 0.02)["mean_red_goal_seconds"])


if __name__ == "__main__":
    unittest.main()
