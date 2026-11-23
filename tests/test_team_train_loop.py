"""The whole 2v2 training loop (``team_train.run``) on the fake four-robot
scene: real RSL-RL PPO, ADR, the best-policy gate, metrics and
checkpoints.  Only Isaac Lab's scene construction is replaced."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import torch

# Imported before sys.modules is patched, so that the patch does not
# unload them afterwards.
import rsl_rl.runners  # noqa: F401
import tensordict  # noqa: F401

from robot_soccer import gpu_heartbeat, league, runtime, shaping, team_adr, team_env, team_train  # noqa: F401
from robot_soccer.regularized_ppo import RegularizedPPO
from tests.fake_team_scene import FakeTeamScene

# The fake scene has no physics: robots walk at this speed (m/s, +x), so
# they leave the arena within about 20 ticks and episodes end as stoppages
# (draws) every iteration or two.
WALK_M_PER_S = 20.0


def walking_scene(cfg: types.SimpleNamespace) -> FakeTeamScene:
    scene = FakeTeamScene(cfg.num_envs)
    scene.robot_velocity_xy[..., 0] = WALK_M_PER_S
    return scene


def fake_isaac_modules() -> dict[str, types.ModuleType]:
    """``isaaclab.envs.ManagerBasedRLEnv`` and ``team_env_cfg`` as
    ``team_train.run`` imports them, building the fake scene."""

    envs = types.ModuleType("isaaclab.envs")
    envs.ManagerBasedRLEnv = walking_scene  # type: ignore[attr-defined]
    cfg = types.ModuleType("robot_soccer.team_env_cfg")

    def team_soccer_env_cfg(*, control: str, num_envs: int, seed: int, device: str) -> types.SimpleNamespace:
        return types.SimpleNamespace(control=control, num_envs=num_envs, seed=seed, device=device)

    cfg.team_soccer_env_cfg = team_soccer_env_cfg  # type: ignore[attr-defined]
    return {"isaaclab.envs": envs, "robot_soccer.team_env_cfg": cfg}


def arguments(output: Path, *extra: str) -> object:
    """A small run: 32 environments (16 self-play, 8 versus-best, 8
    evaluation), 16 decisions each per iteration, 6 iterations; every
    versus-best episode a match, and a 4-match gate that a run of draws
    passes, so the learner is promoted every iteration or two."""

    args = team_train._parser().parse_args(
        [
            "--output-dir", str(output),
            "--num-envs", "32",
            "--steps-per-env", "16",
            "--iterations", "6",
            "--checkpoint-interval", "3",
            "--num-learning-epochs", "2",
            "--num-mini-batches", "4",
            "--adr-probe-share", "0.0",
            "--gate-window", "4",
            "--gate-threshold", "0.5",
            *extra,
        ]
    )
    args.device = "cpu"
    return args


def run_fake(output: Path, *extra: str) -> list[dict[str, torch.Tensor]]:
    """Run ``team_train.run`` on the fake scene; returns the policy's
    weights at the start of every PPO update (the weights that played that
    iteration's rollout)."""

    before_update: list[dict[str, torch.Tensor]] = []
    original = RegularizedPPO.update

    def recording_update(self: RegularizedPPO) -> dict[str, float]:
        before_update.append({name: value.detach().clone() for name, value in self.policy.state_dict().items()})
        return original(self)

    heartbeat = mock.Mock(wraps=gpu_heartbeat.start_if_wanted)
    with mock.patch.dict(sys.modules, fake_isaac_modules()), mock.patch.object(
        RegularizedPPO, "update", recording_update
    ), mock.patch.object(gpu_heartbeat, "start_if_wanted", heartbeat):
        if team_train.run(arguments(output, *extra)) != 0:
            raise AssertionError("team_train.run failed")
    # The trainer asks for the heartbeat (on by default; a no-op on CPU).
    heartbeat.assert_called_once_with(True, "cpu")
    return before_update


def metrics(output: Path) -> list[dict]:
    return [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]


class TeamTrainLoopTest(unittest.TestCase):
    def test_promotes_the_weights_that_played_the_winning_matches(self) -> None:
        """The gate is judged on matches the rollout's policy played, so
        that policy (before the iteration's PPO update) becomes the best
        policy, in its generation file and in the training checkpoint."""

        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / "run"
            before_update = run_fake(output)
            records = metrics(output)
            self.assertEqual([record["iteration"] for record in records], [1, 2, 3, 4, 5, 6])
            self.assertEqual(len(before_update), 6)
            promoted = [record["iteration"] for record in records if record["promoted"]]
            self.assertGreaterEqual(len(promoted), 2)
            for generation, iteration in enumerate(promoted, start=1):
                best = torch.load(output / f"best_generation_{generation:04d}.pt", weights_only=True)
                self.assertEqual(best["generation"], generation)
                played = before_update[iteration - 1]
                self.assertEqual(set(best["model_state_dict"]), set(played))
                for name, value in played.items():
                    self.assertTrue(torch.equal(best["model_state_dict"][name], value), name)
                if iteration < len(before_update):
                    # The update changed the weights, so this tells the order apart.
                    updated = before_update[iteration]
                    self.assertFalse(all(torch.equal(updated[name], played[name]) for name in played))
            last = torch.load(output / "model_iteration_00006.pt", weights_only=True)
            latest = torch.load(output / f"best_generation_{len(promoted):04d}.pt", weights_only=True)
            for name, value in latest["model_state_dict"].items():
                self.assertTrue(torch.equal(last["best_state_dict"][name], value), name)
            self.assertEqual(last["gate_state"]["opponent"], len(promoted))
            info = json.loads((output / "run_info.json").read_text())
            self.assertEqual((info["arguments"]["gpu_heartbeat"], info["gpu_heartbeat"]), ("True", False))

            # Self-play summaries carry pooled contact sums and the per-role
            # reward ledger (all draws here: robots walk off the field).
            selfplay = [record["summary"]["selfplay"] for record in records if "selfplay" in record["summary"]]
            self.assertTrue(selfplay)
            for part in selfplay:
                self.assertGreater(part["robot_seconds"], 0.0)
                self.assertIn("teammate_contact_share_episode_mean", part)
            attack = [part["ledger"]["attack"] for part in selfplay if "attack" in part.get("ledger", {})]
            self.assertTrue(attack)
            for ledger in attack:
                self.assertEqual(set(ledger), {"episodes", "lead", "teammate", "defenders"})
                self.assertEqual(ledger["lead"]["goal"], 0.0)
                self.assertNotEqual(ledger["lead"]["shaping"], 0.0)


if __name__ == "__main__":
    unittest.main()
