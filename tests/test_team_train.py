"""The Ataraxos KL penalties of the 2v2 PPO."""

from __future__ import annotations

import unittest

import torch
from torch.distributions import Normal, kl_divergence

from robot_soccer.regularized_ppo import gaussian_kl, magnet_coefficient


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

    def test_magnet_weight_anneals_as_in_ataraxos(self) -> None:
        self.assertAlmostEqual(magnet_coefficient(1, 0.05, 0.3), 0.05)
        self.assertAlmostEqual(magnet_coefficient(1000, 0.05, 0.3), 0.05 / 1000**0.3)
        self.assertAlmostEqual(magnet_coefficient(0, 0.05, 0.3), 0.05)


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
