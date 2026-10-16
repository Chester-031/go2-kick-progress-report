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


if __name__ == "__main__":
    unittest.main()
