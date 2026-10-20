"""The 2v2 Optuna worker's pure parts: the search space, how a trial
becomes team_train arguments, and the score."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

import optuna

from robot_soccer import team_train

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
_spec = importlib.util.spec_from_file_location("tune_team", ROOT / "scripts" / "tune_team.py")
tune = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tune)


def record(iteration: int, scores: dict[str, tuple[int, float]]) -> dict:
    return {
        "iteration": iteration,
        "summary": {"eval": {"by_difficulty": {d: {"episodes": n, "score": s} for d, (n, s) in scores.items()}}},
    }


class SearchSpaceTest(unittest.TestCase):
    def test_baselines_are_the_trainer_defaults_for_each_design(self) -> None:
        defaults = team_train._parser().parse_args(["--output-dir", "o"])
        designs = set()
        for baseline in tune.BASELINE_TRIALS:
            params = tune.suggest(optuna.trial.FixedTrial(baseline))
            designs.add(params["adr_design"])
            for name in ("lam", "learning_rate", "desired_kl", "num_learning_epochs", "num_mini_batches",
                         "clip_param", "past_kl_coef", "magnet_kl_base", "magnet_kl_power", "steps_per_env"):
                self.assertAlmostEqual(params[name], getattr(defaults, name), msg=name)
            self.assertAlmostEqual(params["gamma"], defaults.gamma)
        self.assertEqual(designs, {"shared", "ball"})

    def test_a_trial_becomes_arguments_team_train_accepts(self) -> None:
        baseline = dict(tune.BASELINE_TRIALS[1], steps_per_env=32)
        params = tune.suggest(optuna.trial.FixedTrial(baseline))
        arguments = tune.train_arguments(params, control="velocity", opponent=Path("frozen.pt"),
                                         budget_steps=500_000_000, num_envs=4096, output=Path("out"))
        parsed = team_train._parser().parse_args(arguments)
        self.assertEqual((parsed.control, parsed.adr_design), ("velocity", "ball"))
        self.assertEqual(parsed.eval_checkpoint, Path("frozen.pt"))
        # 500M environment steps at 4096 envs x 32 steps per iteration.
        self.assertEqual(parsed.iterations, 3815)
        self.assertAlmostEqual(parsed.magnet_kl_power, params["magnet_kl_power"])


class ScoreTest(unittest.TestCase):
    def test_score_pools_each_difficulty_over_the_last_fifth(self) -> None:
        records = [record(i, {"0.25": (10, 0.0), "0.5": (10, 0.0), "1": (10, 0.0)}) for i in range(1, 81)]
        records += [record(i, {"0.25": (10, 0.9), "0.5": (30, 0.6), "1": (10, 0.3)}) for i in range(81, 101)]
        self.assertAlmostEqual(tune.score(records), (0.9 + 0.6 + 0.3) / 3)

    def test_no_evaluation_episodes_scores_zero(self) -> None:
        self.assertEqual(tune.score([{"iteration": 1, "summary": {}}]), 0.0)


if __name__ == "__main__":
    unittest.main()
