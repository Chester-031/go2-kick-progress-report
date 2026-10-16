"""Warm-starting the 2v2 policy from single-robot weights."""

from __future__ import annotations

import unittest

import torch

from robot_soccer.team_env import OPPONENT_COLUMNS, TEAM_OBSERVATION_DIM
from robot_soccer.team_train import widen_first_layers


def mlp(inputs: int) -> torch.nn.Sequential:
    return torch.nn.Sequential(torch.nn.Linear(inputs, 16), torch.nn.ELU(), torch.nn.Linear(16, 3))


class WidenTest(unittest.TestCase):
    def test_widened_policy_plays_like_the_single_robot_policy(self) -> None:
        torch.manual_seed(0)
        single = mlp(70)
        state = {f"actor.{name}": value for name, value in single.state_dict().items()}
        state.update({f"critic.{name}": value for name, value in single.state_dict().items()})
        wide_state = widen_first_layers(state, TEAM_OBSERVATION_DIM)
        wide = mlp(TEAM_OBSERVATION_DIM)
        wide.load_state_dict({name[len("actor."):]: value for name, value in wide_state.items() if name.startswith("actor.")})

        observation = torch.randn(32, TEAM_OBSERVATION_DIM)
        single_input = observation[:, :70].clone()
        # Single-robot training only ever saw zeros in the opponent slot.
        single_input[:, list(OPPONENT_COLUMNS)] = 0.0
        torch.testing.assert_close(wide(observation), single(single_input))
        self.assertEqual(tuple(wide_state["critic.0.weight"].shape), (16, TEAM_OBSERVATION_DIM))

    def test_a_2v2_state_is_unchanged(self) -> None:
        state = {"actor.0.weight": torch.ones(4, TEAM_OBSERVATION_DIM), "critic.0.weight": torch.ones(4, TEAM_OBSERVATION_DIM)}
        self.assertTrue(torch.equal(widen_first_layers(state, TEAM_OBSERVATION_DIM)["actor.0.weight"], state["actor.0.weight"]))


if __name__ == "__main__":
    unittest.main()
