"""The Ataraxos KL penalties of the 2v2 PPO."""

from __future__ import annotations

import unittest

import torch
from torch.distributions import Normal, kl_divergence

from robot_soccer.regularized_ppo import gaussian_kl, magnet_coefficient, magnet_kl


class GaussianKLTest(unittest.TestCase):
    def test_matches_torch_reverse_kl(self) -> None:
        torch.manual_seed(0)
        mean, other_mean = torch.randn(5, 12), torch.randn(5, 12)
        std, other_std = torch.rand(5, 12) + 0.1, torch.rand(5, 12) + 0.1
        expected = kl_divergence(Normal(mean, std), Normal(other_mean, other_std)).sum(dim=-1)
        torch.testing.assert_close(gaussian_kl(mean, std, other_mean, other_std), expected)

    def test_zero_only_at_the_reference(self) -> None:
        mean, std = torch.zeros(3, 12), torch.ones(3, 12)
        torch.testing.assert_close(gaussian_kl(mean, std, mean, std), torch.zeros(3))
        # A narrow policy is far from the wide magnet: the penalty grows as
        # the std shrinks, which is what keeps exploration alive.
        narrow = gaussian_kl(mean, 0.15 * std, mean, std)
        wide = gaussian_kl(mean, 0.5 * std, mean, std)
        self.assertTrue(bool((narrow > wide).all() and (wide > 0).all()))

    def test_the_magnet_only_widens_the_noise(self) -> None:
        """The magnet is the policy's own mean with wide noise: it keeps
        exploration alive without pulling the mean action toward 0 (the
        standing pose), which froze the 2v2 robots in place."""

        std = torch.full((4, 12), 0.3, requires_grad=True)
        mean = torch.randn(4, 12, requires_grad=True)
        value = magnet_kl(mean, std, 1.0)
        torch.testing.assert_close(value, gaussian_kl(mean.detach(), std.detach(), mean.detach(), torch.ones(4, 12)))
        value.sum().backward()
        self.assertTrue(mean.grad is None or bool((mean.grad == 0).all()))
        # Narrower noise is farther from the magnet: the gradient widens it.
        self.assertTrue(bool((std.grad < 0).all()))
        far = magnet_kl(mean.detach() + 10.0, std.detach(), 1.0)
        torch.testing.assert_close(far, value.detach())

    def test_magnet_weight_anneals_as_in_ataraxos(self) -> None:
        self.assertAlmostEqual(magnet_coefficient(1, 0.05, 0.3), 0.05)
        self.assertAlmostEqual(magnet_coefficient(1000, 0.05, 0.3), 0.05 / 1000**0.3)
        self.assertAlmostEqual(magnet_coefficient(0, 0.05, 0.3), 0.05)



def contact_episodes(steps: list[int], teammate_seconds: list[float]) -> dict[str, torch.Tensor]:
    """Self-play episodes of ``steps`` ticks (0.02 s) in which every robot
    touched its teammate for ``teammate_seconds`` and nothing else
    happened."""

    from robot_soccer.team_adr import SELFPLAY

    count = len(steps)
    zeros = torch.zeros(count, 4)
    return {
        "kind": torch.full((count,), SELFPLAY),
        "advantaged_team": torch.full((count,), -1),
        "red_goal": torch.zeros(count, dtype=torch.bool),
        "blue_goal": torch.zeros(count, dtype=torch.bool),
        "boundary": torch.zeros(count, dtype=torch.bool),
        "timeout": torch.ones(count, dtype=torch.bool),
        "episode_steps": torch.tensor(steps),
        "falls": torch.zeros(count, 4, dtype=torch.long),
        "touched": torch.zeros(count, 4, dtype=torch.bool),
        "shaping_return": zeros,
        "travel_m": zeros,
        "lead_robot": torch.full((count,), -1),
        "defense": torch.zeros(count, dtype=torch.bool),
        "probe_knob": torch.full((count,), -1),
        "motion_cost": zeros,
        "floor_seconds": zeros,
        "floor_touchdowns": torch.zeros(count, 4, dtype=torch.long),
        "teammate_contact_seconds": torch.tensor(teammate_seconds)[:, None].expand(count, 4).clone(),
        "opponent_contact_seconds": zeros,
        "robot_touches": torch.zeros(count, 4, dtype=torch.long),
    }


def summarize(episodes: dict[str, torch.Tensor], step_dt: float) -> dict:
    from robot_soccer.team_train import summarize as team_summarize

    return team_summarize(episodes, step_dt)


class SummaryTest(unittest.TestCase):
    def test_reports_how_fast_the_slowest_robot_moves(self) -> None:
        from robot_soccer.team_adr import SELFPLAY

        episodes = {
            "kind": torch.tensor([SELFPLAY, SELFPLAY]),
            "advantaged_team": torch.tensor([-1, -1]),
            "red_goal": torch.tensor([True, False]),
            "blue_goal": torch.tensor([False, False]),
            "boundary": torch.tensor([False, False]),
            "timeout": torch.tensor([False, True]),
            "episode_steps": torch.tensor([50, 100]),
            "falls": torch.zeros(2, 4, dtype=torch.long),
            "touched": torch.zeros(2, 4, dtype=torch.bool),
            "shaping_return": torch.zeros(2, 4),
            # 1 s and 2 s possessions: robot speeds 2, 1, 0, 1 and 1, 1, 1, 0.5 m/s.
            "travel_m": torch.tensor([[2.0, 1.0, 0.0, 1.0], [2.0, 2.0, 2.0, 1.0]]),
            "lead_robot": torch.tensor([-1, -1]),
            "defense": torch.tensor([False, False]),
            "probe_knob": torch.tensor([-1, -1]),
            # What the motion penalties would have charged: 0.5 and 1.0 per robot.
            "motion_cost": torch.tensor([[0.5] * 4, [1.0] * 4]),
            # Half of the 1 s episode on the floor after one touchdown; never in the other.
            "floor_seconds": torch.tensor([[0.5] * 4, [0.0] * 4]),
            "floor_touchdowns": torch.tensor([[1] * 4, [0] * 4]),
            # Touching a teammate for half of the 1 s episode, an opponent
            # for all of the 2 s one; two touches per robot in all.
            "teammate_contact_seconds": torch.tensor([[0.5] * 4, [0.0] * 4]),
            "opponent_contact_seconds": torch.tensor([[0.0] * 4, [2.0] * 4]),
            "robot_touches": torch.tensor([[1] * 4, [1] * 4]),
        }

        part = summarize(episodes, step_dt=0.02)["selfplay"]

        self.assertAlmostEqual(part["speed_per_robot"], 0.9375)
        self.assertAlmostEqual(part["slowest_robot_speed"], 0.25)
        # Per robot-second: 0.5 over 1 s and 1.0 over 2 s.
        self.assertAlmostEqual(part["motion_cost_per_second"], 0.5)
        self.assertAlmostEqual(part["floor_share"], 0.25)
        self.assertAlmostEqual(part["floor_touchdowns_per_robot"], 0.5)
        # Pooled over robot-seconds (4 x 1 s + 4 x 2 s): 2 s with a teammate
        # and 8 s with an opponent; the old per-episode means were 0.25 and 0.5.
        self.assertAlmostEqual(part["robot_seconds"], 12.0)
        self.assertAlmostEqual(part["teammate_contact_robot_seconds"], 2.0)
        self.assertAlmostEqual(part["opponent_contact_robot_seconds"], 8.0)
        self.assertAlmostEqual(part["teammate_contact_share"], 2.0 / 12.0)
        self.assertAlmostEqual(part["opponent_contact_share"], 8.0 / 12.0)
        self.assertAlmostEqual(part["teammate_contact_share_episode_mean"], 0.25)
        self.assertAlmostEqual(part["opponent_contact_share_episode_mean"], 0.5)
        self.assertAlmostEqual(part["robot_touches_per_robot"], 1.0)

    def test_the_ledger_sums_each_role_in_attack_and_defense(self) -> None:
        """Self-play summaries add up each role's discounted goal reward,
        shaping and charges, apart for attack and defense episodes."""

        from robot_soccer.team_adr import BLUE, RED
        from robot_soccer.team_env import LEDGER

        episodes = contact_episodes([50, 50, 50], [0.0, 0.0, 0.0])
        # An attack episode (red, lead 0), another (blue, lead 3), and a
        # defense episode (blue attacks with lead 2).
        episodes["advantaged_team"] = torch.tensor([RED, BLUE, BLUE])
        episodes["lead_robot"] = torch.tensor([0, 3, 2])
        episodes["defense"] = torch.tensor([False, False, True])
        robots = torch.tensor([1.0, 2.0, 3.0, 4.0])
        for scale, name in enumerate(LEDGER, start=1):
            episodes[f"ledger_{name}"] = scale * robots.repeat(3, 1)

        ledger = summarize(episodes, step_dt=0.02)["selfplay"]["ledger"]
        attack, defense = ledger["attack"], ledger["defense"]
        self.assertEqual((attack["episodes"], defense["episodes"]), (2, 1))
        # Goal (scale 1): attack leads 1 + 4, teammates 2 + 3, defenders
        # (3 + 4) + (1 + 2); defense lead 3, teammate 4, defenders 1 + 2.
        self.assertEqual(
            [attack[role]["goal"] for role in ("lead", "teammate", "defenders")], [5.0, 5.0, 10.0]
        )
        self.assertEqual(
            [defense[role]["goal"] for role in ("lead", "teammate", "defenders")], [3.0, 4.0, 3.0]
        )
        self.assertEqual(defense["defenders"]["contact_charge"], 5 * 3.0)
        # net = goal + shaping - the three charges = (1 + 2 - 3 - 4 - 5) x the robots' value.
        self.assertEqual(defense["defenders"]["net"], -9 * 3.0)
        self.assertNotIn("ledger", summarize(contact_episodes([50], [0.0]), step_dt=0.02)["selfplay"])

    def test_contact_share_pools_robot_seconds(self) -> None:
        """The audit's example: a 1 s episode without contact and a 20 s
        one with 0.4 s of contact per robot.  The robots touched for 1.90%
        of their time; the mean of the two episodes' shares says 1.00%."""

        part = summarize(contact_episodes([50, 1000], [0.0, 0.4]), step_dt=0.02)["selfplay"]
        self.assertAlmostEqual(part["teammate_contact_share"], 0.4 / 21.0)
        self.assertAlmostEqual(round(100 * part["teammate_contact_share"], 2), 1.90)
        self.assertAlmostEqual(part["teammate_contact_share_episode_mean"], 0.01)
        self.assertAlmostEqual(part["robot_seconds"], 4 * 21.0)
        self.assertAlmostEqual(part["teammate_contact_robot_seconds"], 4 * 0.4)
        self.assertAlmostEqual(part["opponent_contact_share"], 0.0)

    def test_splits_defense_episodes_and_speeds_by_role(self) -> None:
        from robot_soccer.team_adr import BLUE, DEFENSE, PROBE, RED, SELFPLAY
        from robot_soccer.team_train import summarize

        # Self-play: an attack episode (red attacks, lead robot 0) and three
        # defense episodes (blue attacks with lead 3; red attacks with lead
        # 1, and scores; a defense probe, blue attacking with lead 2, held).
        # Then a versus-best attack probe.
        kind = torch.tensor([SELFPLAY, SELFPLAY, SELFPLAY, SELFPLAY, PROBE])
        episodes = {
            "kind": kind,
            "advantaged_team": torch.tensor([RED, BLUE, RED, BLUE, RED]),
            "lead_robot": torch.tensor([0, 3, 1, 2, 0]),
            "defense": torch.tensor([False, True, True, True, False]),  # row 3 probes defense
            "probe_knob": torch.tensor([-1, -1, -1, DEFENSE, 0]),
            "red_goal": torch.tensor([True, False, True, False, True]),
            "blue_goal": torch.tensor([False, False, False, False, False]),
            "boundary": torch.zeros(5, dtype=torch.bool),
            "timeout": torch.tensor([False, True, False, True, False]),
            "episode_steps": torch.full((5,), 50),
            "falls": torch.zeros(5, 4, dtype=torch.long),
            "touched": torch.zeros(5, 4, dtype=torch.bool),
            "shaping_return": torch.zeros(5, 4),
            "motion_cost": torch.zeros(5, 4),
            "floor_seconds": torch.zeros(5, 4),
            "floor_touchdowns": torch.zeros(5, 4, dtype=torch.long),
            "teammate_contact_seconds": torch.zeros(5, 4),
            "opponent_contact_seconds": torch.zeros(5, 4),
            "robot_touches": torch.zeros(5, 4, dtype=torch.long),
            # 1 s episodes, so travel is speed.
            "travel_m": torch.tensor(
                [
                    [2.0, 0.0, 0.0, 0.2],  # lead (0) 2, teammate (1) 0, defenders 0 and 0.2
                    [1.0, 0.6, 0.0, 3.0],  # lead (3) 3, teammate (2) 0, defenders 1 and 0.6
                    [0.4, 2.0, 0.0, 0.0],  # lead (1) 2, teammate (0) 0.4, defenders 0 and 0
                    [0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                ]
            ),
        }

        summary = summarize(episodes, step_dt=0.02)

        selfplay = summary["selfplay"]
        self.assertAlmostEqual(selfplay["defense_share"], 3 / 4)
        self.assertAlmostEqual(selfplay["advantaged_goal"], 1.0)
        self.assertAlmostEqual(selfplay["defense_conceded"], 1 / 3)
        self.assertAlmostEqual(selfplay["defense_probe_success"], 1.0)
        self.assertEqual(
            {name: round(value, 4) for name, value in selfplay["speed_by_role"].items()},
            {"lead": 2.0, "teammate": 0.0, "defenders": 0.1},
        )
        self.assertEqual(
            {name: round(value, 4) for name, value in selfplay["defense_speed_by_role"].items()},
            {"lead": 1.6667, "teammate": 0.1333, "defenders": 0.2667},
        )
        self.assertAlmostEqual(summary["probe"]["success"], 1.0)

class GpuHeartbeatTest(unittest.TestCase):
    """Torch cancels A100 jobs under 50% GPU utilization; 2v2 training
    keeps a heartbeat kernel running unless told not to."""

    def test_on_by_default(self) -> None:
        from robot_soccer.team_train import _parser

        self.assertTrue(_parser().parse_args(["--output-dir", "run"]).gpu_heartbeat)
        self.assertFalse(_parser().parse_args(["--output-dir", "run", "--no-gpu-heartbeat"]).gpu_heartbeat)

    def test_starts_only_on_cuda_when_enabled(self) -> None:
        from unittest import mock

        from robot_soccer import gpu_heartbeat

        with mock.patch.object(gpu_heartbeat, "GpuHeartbeat") as heartbeat:
            self.assertIsNone(gpu_heartbeat.start_if_wanted(True, "cpu"))
            self.assertIsNone(gpu_heartbeat.start_if_wanted(False, "cuda:0"))
            heartbeat.assert_not_called()
            started = gpu_heartbeat.start_if_wanted(True, "cuda:0")
        heartbeat.assert_called_once_with("cuda:0")
        heartbeat.return_value.start.assert_called_once_with()
        self.assertIs(started, heartbeat.return_value.start.return_value)


class FrozenActorTest(unittest.TestCase):
    def test_reproduces_the_single_robot_policy_mean_action(self) -> None:
        from pathlib import Path

        from rsl_rl.modules import ActorCritic
        from tensordict import TensorDict

        from robot_soccer.team_train import frozen_actor

        checkpoint = Path(__file__).resolve().parents[1] / "checkpoints/go2_soccer_position_it16800.pt"
        actor, inputs = frozen_actor(checkpoint, "cpu")
        self.assertEqual(inputs, 70)
        observation = TensorDict({"policy": torch.randn(16, 70)}, batch_size=[16])
        reference = ActorCritic(
            observation,
            {"policy": ["policy"], "critic": ["policy"]},
            12,
            actor_hidden_dims=[512, 256, 128],
            critic_hidden_dims=[512, 256, 128],
            activation="elu",
        )
        reference.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model_state_dict"])
        with torch.no_grad():
            torch.testing.assert_close(actor(observation["policy"]), reference.act_inference(observation))


if __name__ == "__main__":
    unittest.main()
