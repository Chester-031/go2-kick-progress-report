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
    def test_the_baseline_is_the_trainer_defaults(self) -> None:
        defaults = team_train._parser().parse_args(["--output-dir", "o"])
        for baseline in tune.BASELINE_TRIALS:
            params = tune.suggest(optuna.trial.FixedTrial(baseline))
            self.assertEqual(params["adr_design"], defaults.adr_design)
            for name in ("lam", "learning_rate", "desired_kl", "num_learning_epochs",
                         "clip_param", "past_kl_coef", "magnet_kl_base", "magnet_kl_power", "steps_per_env"):
                self.assertAlmostEqual(params[name], getattr(defaults, name), msg=name)
            self.assertAlmostEqual(params["gamma"], defaults.gamma)

    def test_a_trial_becomes_arguments_team_train_accepts(self) -> None:
        baseline = dict(tune.BASELINE_TRIALS[0], steps_per_env=48)
        params = tune.suggest(optuna.trial.FixedTrial(baseline))
        arguments = tune.train_arguments(params, control="velocity", opponent=Path("frozen.pt"),
                                         budget_steps=500_000_000, num_envs=4096, output=Path("out"))
        parsed = team_train._parser().parse_args(arguments)
        self.assertEqual((parsed.control, parsed.adr_design), ("velocity", "shared"))
        self.assertEqual(parsed.eval_checkpoint, Path("frozen.pt"))
        # 500M environment steps at 4096 envs x 48 steps per iteration.
        self.assertEqual(parsed.iterations, 2544)
        self.assertAlmostEqual(parsed.magnet_kl_power, params["magnet_kl_power"])


class MinibatchCountTest(unittest.TestCase):
    """How many minibatches a rollout splits into follows from the trial's
    minibatch size and the rollout's length."""

    @staticmethod
    def minibatches(steps_per_env: int, num_envs: int = 65536, minibatch_samples: int = 589824) -> int:
        chosen = dict(tune.BASELINE_TRIALS[0], steps_per_env=steps_per_env, minibatch_samples=minibatch_samples)
        params = tune.suggest(optuna.trial.FixedTrial(chosen), max_minibatch_samples=589824)
        arguments = tune.train_arguments(params, control="position", opponent=Path("frozen.pt"),
                                         budget_steps=500_000_000, num_envs=num_envs, output=Path("out"))
        return team_train._parser().parse_args(arguments).num_mini_batches

    def test_the_count_is_not_searched_directly(self) -> None:
        params = tune.suggest(optuna.trial.FixedTrial(tune.BASELINE_TRIALS[0]))
        self.assertNotIn("num_mini_batches", params)
        self.assertNotIn("num_mini_batches", tune.BASELINE_TRIALS[0])

    def test_a_rollout_that_divides_evenly_hits_the_size_exactly(self) -> None:
        self.assertEqual(self.minibatches(24), 8)
        self.assertEqual(self.minibatches(48), 16)

    def test_never_exceeds_the_size_that_fits_and_divides_the_learner_rows(self) -> None:
        """team_train requires the minibatches to divide the learner rows
        (three quarters of the robots' rows: 3 per environment on average)."""

        rows = 3 * 65536
        for steps_per_env in (6, 12, 24, 48):
            # 500000 goes into no rollout evenly.
            count = self.minibatches(steps_per_env, minibatch_samples=500000)
            self.assertEqual(rows % count, 0, steps_per_env)
            self.assertLessEqual(rows * steps_per_env / count, 500000, steps_per_env)


class ExponentSamplingTest(unittest.TestCase):
    """Knobs spanning orders of magnitude are sampled by exponent."""

    def test_lam_and_epochs_are_searched_on_a_log_scale(self) -> None:
        trial = optuna.create_study().ask()
        tune.suggest(trial)
        distributions = trial.distributions
        self.assertNotIn("lam", distributions)
        self.assertTrue(distributions["one_minus_lam"].log)
        self.assertEqual((distributions["one_minus_lam"].low, distributions["one_minus_lam"].high), (0.01, 0.1))
        self.assertTrue(distributions["num_learning_epochs"].log)


class SearchedMinibatchTest(unittest.TestCase):
    """The environment count is fixed at the most that fits; the minibatch
    size is searched by exponent up to the most that fits in backprop."""

    def test_minibatch_size_is_searched_on_a_log_scale_up_to_the_memory_limit(self) -> None:
        trial = optuna.create_study().ask()
        tune.suggest(trial, max_minibatch_samples=442368)
        distribution = trial.distributions["minibatch_samples"]
        self.assertTrue(distribution.log)
        self.assertEqual((distribution.low, distribution.high), (16384, 442368))

    def test_the_baseline_uses_pilot9s_minibatch(self) -> None:
        """pilot9: 4096 environments, 24 steps, 4 minibatches (3 rows per environment)."""

        params = tune.suggest(optuna.trial.FixedTrial(tune.BASELINE_TRIALS[0]), max_minibatch_samples=442368)
        self.assertEqual(params["minibatch_samples"], 3 * 4096 * 24 // 4)

    def test_the_searched_size_sets_the_minibatch_count(self) -> None:
        chosen = dict(tune.BASELINE_TRIALS[0], minibatch_samples=147456)
        params = tune.suggest(optuna.trial.FixedTrial(chosen), max_minibatch_samples=442368)
        arguments = tune.train_arguments(params, control="position", opponent=Path("frozen.pt"),
                                         budget_steps=500_000_000, num_envs=49152, output=Path("out"))
        parsed = team_train._parser().parse_args(arguments)
        self.assertEqual(parsed.num_mini_batches, 3 * 49152 * 24 // 147456)


class RobotContactKnobTest(unittest.TestCase):
    """The tuner chooses the robot contact penalty, including none at all."""

    def test_the_baseline_has_no_penalty_like_the_trainer_defaults(self) -> None:
        defaults = team_train._parser().parse_args(["--output-dir", "o"])
        params = tune.suggest(optuna.trial.FixedTrial(tune.BASELINE_TRIALS[0]))
        self.assertEqual(params["robot_contact_penalty_per_second"], defaults.robot_contact_penalty_per_second)
        self.assertEqual(params["robot_contact_doubling_seconds"], defaults.robot_contact_doubling_seconds)
        self.assertEqual(params["robot_contact_penalty_per_second"], 0.0)

    def test_off_trials_do_not_draw_the_scales(self) -> None:
        study = optuna.create_study()
        trial = study.ask()
        while tune.suggest(trial)["robot_contact_penalty_per_second"] != 0.0:
            trial = study.ask()
        self.assertNotIn("robot_contact_penalty_per_second", trial.params)
        self.assertNotIn("robot_contact_doubling_seconds", trial.params)

    def test_on_trials_reach_team_train_as_flags(self) -> None:
        chosen = dict(tune.BASELINE_TRIALS[0], robot_contact_on=True, robot_contact_penalty_per_second=0.1,
                      robot_contact_doubling_seconds=0.5)
        params = tune.suggest(optuna.trial.FixedTrial(chosen))
        arguments = tune.train_arguments(params, control="position", opponent=Path("frozen.pt"),
                                         budget_steps=500_000_000, num_envs=4096, output=Path("out"))
        parsed = team_train._parser().parse_args(arguments)
        self.assertEqual((parsed.robot_contact_penalty_per_second, parsed.robot_contact_doubling_seconds), (0.1, 0.5))

    def test_contact_shares_are_pooled_over_the_last_fifth(self) -> None:
        def contact(iteration: int, teammate: float, opponent: float) -> dict:
            selfplay = {"episodes": 10, "teammate_contact_share": teammate, "opponent_contact_share": opponent}
            return {"iteration": iteration, "summary": {"selfplay": selfplay}}

        records = [contact(i, 0.9, 0.9) for i in range(1, 81)] + [contact(i, 0.1, 0.2) for i in range(81, 101)]
        self.assertEqual(tune.contact_shares(records), {"teammate_contact_share": 0.1, "opponent_contact_share": 0.2})


class ContactLimitTest(unittest.TestCase):
    """With a contact limit, a trial whose robots touch each other more than
    the limit (teammate plus opponent share of self-play time) is
    infeasible: the study's best trial is the best one within the limit."""

    @staticmethod
    def contact(teammate: float, opponent: float) -> list[dict]:
        selfplay = {"episodes": 10, "teammate_contact_share": teammate, "opponent_contact_share": opponent}
        return [{"iteration": i, "summary": {"selfplay": selfplay}} for i in range(1, 11)]

    def finished_study(self, max_contact_share: float | None) -> optuna.Study:
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction="maximize")
        for value, (teammate, opponent) in ((0.5, (0.10, 0.15)), (0.4, (0.01, 0.02))):
            trial = study.ask()
            tune.record_contact(trial, self.contact(teammate, opponent), max_contact_share)
            study.tell(trial, value)
        return study

    def test_the_best_trial_keeps_within_the_limit(self) -> None:
        study = self.finished_study(0.05)
        self.assertEqual(study.best_trial.value, 0.4)
        self.assertAlmostEqual(study.trials[0].constraints["contact_share"], 0.25 - 0.05)
        self.assertAlmostEqual(study.best_trial.user_attrs["opponent_contact_share"], 0.02)

    def test_without_a_limit_contact_is_only_recorded(self) -> None:
        study = self.finished_study(None)
        self.assertEqual(study.best_trial.value, 0.5)
        self.assertAlmostEqual(study.best_trial.user_attrs["teammate_contact_share"], 0.10)


class ScoreTest(unittest.TestCase):
    def test_score_pools_each_difficulty_over_the_last_fifth(self) -> None:
        records = [record(i, {"0.25": (10, 0.0), "0.5": (10, 0.0), "1": (10, 0.0)}) for i in range(1, 81)]
        records += [record(i, {"0.25": (10, 0.9), "0.5": (30, 0.6), "1": (10, 0.3)}) for i in range(81, 101)]
        self.assertAlmostEqual(tune.score(records), (0.9 + 0.6 + 0.3) / 3)

    def test_no_evaluation_episodes_scores_zero(self) -> None:
        self.assertEqual(tune.score([{"iteration": 1, "summary": {}}]), 0.0)


if __name__ == "__main__":
    unittest.main()
