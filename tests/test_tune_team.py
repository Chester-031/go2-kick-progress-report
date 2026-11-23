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
                                         budget_hours=10.0, output=Path("out"))
        parsed = team_train._parser().parse_args(arguments)
        self.assertEqual((parsed.control, parsed.adr_design), ("velocity", "shared"))
        self.assertEqual(parsed.eval_checkpoint, Path("frozen.pt"))
        self.assertEqual((parsed.num_envs, parsed.defense_share), (4096, 0.25))
        self.assertAlmostEqual(parsed.magnet_kl_power, params["magnet_kl_power"])

    def test_every_trial_trains_for_the_same_time(self) -> None:
        """Progress follows PPO updates, not samples (2026-11-08: trial 2 at
        32768 environments matched pilot9 at 4096 update for update with 4x
        the data per update), so trials get equal training time, Isaac's
        start-up not counted, whatever their environment count."""

        for num_envs in (2048, 32768):
            params = tune.suggest(optuna.trial.FixedTrial(dict(tune.BASELINE_TRIALS[0], num_envs=num_envs)))
            arguments = tune.train_arguments(params, control="velocity", opponent=Path("frozen.pt"),
                                             budget_hours=10.0, output=Path("out"))
            parsed = team_train._parser().parse_args(arguments)
            self.assertEqual(parsed.max_train_seconds, 36000.0)
            self.assertGreaterEqual(parsed.iterations, 10**6)

    def test_trained_minutes_add_up_rollouts_and_updates(self) -> None:
        records = [{"iteration": i, "timing": {"rollout_seconds": 50.0, "update_seconds": 10.0}} for i in range(1, 31)]
        self.assertAlmostEqual(tune.trained_minutes(records), 30.0)
        self.assertEqual(tune.trained_minutes([]), 0.0)

    def test_a_worker_starts_a_trial_only_if_it_can_finish_it(self) -> None:
        # 10 h of training plus up to 1 h of Isaac start-up.
        self.assertTrue(tune.time_for_trial(elapsed_hours=36.0, worker_hours=48.0, budget_hours=10.0))
        self.assertFalse(tune.time_for_trial(elapsed_hours=37.5, worker_hours=48.0, budget_hours=10.0))


class EnvironmentCountTest(unittest.TestCase):
    """The environment count is searched (it trades data per update against
    updates per hour); the baseline is pilot9's 4096 with its defense share."""

    def test_the_count_is_searched_from_2048_to_32768(self) -> None:
        trial = optuna.create_study().ask()
        tune.suggest(trial)
        self.assertEqual(tuple(trial.distributions["num_envs"].choices), (2048, 4096, 8192, 16384, 32768))

    def test_the_defense_share_is_searched(self) -> None:
        trial = optuna.create_study().ask()
        tune.suggest(trial)
        distribution = trial.distributions["defense_share"]
        self.assertEqual((distribution.low, distribution.high), (0.05, 0.5))

    def test_the_baseline_is_pilot9(self) -> None:
        params = tune.suggest(optuna.trial.FixedTrial(tune.BASELINE_TRIALS[0]))
        self.assertEqual((params["num_envs"], params["defense_share"]), (4096, 0.25))


class MinibatchCountTest(unittest.TestCase):
    """How many minibatches a rollout splits into follows from the trial's
    minibatch size and the rollout's length."""

    @staticmethod
    def minibatches(steps_per_env: int, num_envs: int = 32768, minibatch_samples: int = 294912) -> int:
        chosen = dict(tune.BASELINE_TRIALS[0], steps_per_env=steps_per_env, minibatch_samples=minibatch_samples,
                      num_envs=num_envs)
        params = tune.suggest(optuna.trial.FixedTrial(chosen))
        arguments = tune.train_arguments(params, control="position", opponent=Path("frozen.pt"),
                                         budget_hours=10.0, output=Path("out"))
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

        rows = 3 * 32768
        for steps_per_env in (6, 12, 24, 48):
            # 400000 goes into no rollout evenly.
            count = self.minibatches(steps_per_env, minibatch_samples=400000)
            self.assertEqual(rows % count, 0, steps_per_env)
            self.assertLessEqual(rows * steps_per_env / count, 400000, steps_per_env)

    def test_a_minibatch_larger_than_the_rollout_is_the_whole_rollout(self) -> None:
        self.assertEqual(self.minibatches(6, num_envs=2048, minibatch_samples=442368), 1)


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
    """The minibatch size is searched by exponent, from small to the most
    that fits in backprop."""

    def test_minibatch_size_is_searched_on_a_log_scale_up_to_the_memory_limit(self) -> None:
        trial = optuna.create_study().ask()
        tune.suggest(trial, max_minibatch_samples=442368)
        distribution = trial.distributions["minibatch_samples"]
        self.assertTrue(distribution.log)
        self.assertEqual((distribution.low, distribution.high), (4096, 442368))

    def test_the_baseline_uses_pilot9s_minibatch(self) -> None:
        """pilot9: 4096 environments, 24 steps, 4 minibatches (3 rows per environment)."""

        params = tune.suggest(optuna.trial.FixedTrial(tune.BASELINE_TRIALS[0]), max_minibatch_samples=442368)
        self.assertEqual(params["minibatch_samples"], 3 * 4096 * 24 // 4)

    def test_the_searched_size_sets_the_minibatch_count(self) -> None:
        chosen = dict(tune.BASELINE_TRIALS[0], minibatch_samples=147456, num_envs=32768)
        params = tune.suggest(optuna.trial.FixedTrial(chosen), max_minibatch_samples=442368)
        arguments = tune.train_arguments(params, control="position", opponent=Path("frozen.pt"),
                                         budget_hours=10.0, output=Path("out"))
        parsed = team_train._parser().parse_args(arguments)
        self.assertEqual(parsed.num_mini_batches, 3 * 32768 * 24 // 147456)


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
                                         budget_hours=10.0, output=Path("out"))
        parsed = team_train._parser().parse_args(arguments)
        self.assertEqual((parsed.robot_contact_penalty_per_second, parsed.robot_contact_doubling_seconds), (0.1, 0.5))

    def test_contact_shares_are_pooled_over_the_last_fifth(self) -> None:
        def contact(iteration: int, teammate: float, opponent: float) -> dict:
            selfplay = {"episodes": 10, "teammate_contact_share": teammate, "opponent_contact_share": opponent}
            return {"iteration": iteration, "summary": {"selfplay": selfplay}}

        records = [contact(i, 0.9, 0.9) for i in range(1, 81)] + [contact(i, 0.1, 0.2) for i in range(81, 101)]
        self.assertEqual(tune.contact_shares(records), {"teammate_contact_share": 0.1, "opponent_contact_share": 0.2})

    def test_contact_shares_pool_robot_seconds_across_iterations(self) -> None:
        """Iteration summaries carry contact and played robot-seconds, so the
        window pools them: an iteration of 1 s episodes without contact and
        one of 20 s episodes with 0.4 s of contact per robot touched for
        1.90% of the robots' time, where averaging episodes says 1.00%."""

        from tests.test_team_train import contact_episodes

        short = team_train.summarize(contact_episodes([50] * 3, [0.0] * 3), 0.02)
        long = team_train.summarize(contact_episodes([1000] * 3, [0.4] * 3), 0.02)
        records = [{"iteration": 1, "summary": short}, {"iteration": 2, "summary": long}]
        shares = tune.contact_shares(records, fraction=1.0)
        self.assertAlmostEqual(shares["teammate_contact_share"], 0.4 / 21.0)
        self.assertAlmostEqual(shares["opponent_contact_share"], 0.0)
        old = tune.contact_shares_episode_mean(records, fraction=1.0)
        self.assertAlmostEqual(old["teammate_contact_share"], 0.01)
        # One iteration holding both episodes pools the same way.
        both = [{"iteration": 1, "summary": team_train.summarize(contact_episodes([50, 1000], [0.0, 0.4]), 0.02)}]
        self.assertAlmostEqual(tune.contact_shares(both)["teammate_contact_share"], 0.4 / 21.0)

    def test_the_contact_limit_uses_pooled_robot_seconds(self) -> None:
        from tests.test_team_train import contact_episodes

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        records = [{"iteration": 1, "summary": team_train.summarize(contact_episodes([50, 1000], [0.0, 0.4]), 0.02)}]
        study = optuna.create_study(direction="maximize")
        trial = study.ask()
        # 1.90% pooled is over a 1.5% limit that the 1.00% episode mean met.
        tune.record_contact(trial, records, 0.015)
        study.tell(trial, 0.5)
        finished = study.trials[0]
        self.assertAlmostEqual(finished.constraints["contact_share"], 0.4 / 21.0 - 0.015)
        self.assertAlmostEqual(finished.user_attrs["teammate_contact_share"], 0.4 / 21.0)
        self.assertAlmostEqual(finished.user_attrs["teammate_contact_share_episode_mean"], 0.01)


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


class FakeProcess:
    """A trial's child process: running for ``polls_running`` polls, then
    exited with status 0; a SIGTERM that reaches it ends it with -15."""

    def __init__(self, polls_running: int) -> None:
        self.pid = 4242
        self.returncode: int | None = None
        self.polls = 0
        self.polls_running = polls_running
        self.terminated = False

    def poll(self) -> int | None:
        self.polls += 1
        if self.returncode is None and self.polls > self.polls_running:
            self.returncode = 0
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        if self.returncode is None:
            self.returncode = -15 if self.terminated else 0
        return self.returncode


class TrialExitRaceTest(unittest.TestCase):
    """The worker sleeps between polls, so a child can finish normally just
    before the worker reads its last records and asks the pruner."""

    RECORDS = [
        dict(
            record(i, {"0.25": (10, 0.25), "0.5": (10, 0.25), "1": (10, 0.25)}),
            timing={"rollout_seconds": 50.0, "update_seconds": 10.0},
        )
        for i in range(1, 11)
    ]

    def run_trial(self, process: FakeProcess, killpg) -> optuna.trial.FrozenTrial:
        import argparse
        import tempfile
        from unittest import mock

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction="maximize")
        records = self.RECORDS

        class Reader:
            def __init__(self, path) -> None:
                del path

            def update(self) -> list[dict]:
                return records

        with tempfile.TemporaryDirectory() as root:
            args = argparse.Namespace(
                max_minibatch_samples=tune.MINIBATCH_LIMIT, out_dir=Path(root), python="python", control="velocity",
                opponent=Path("frozen.pt"), budget_hours=1.0, poll_seconds=120.0, startup_seconds=2400.0,
                max_contact_share=None, study=study,
            )
            with mock.patch.object(tune.subprocess, "Popen", return_value=process), mock.patch.object(
                tune, "MetricsReader", Reader
            ), mock.patch.object(tune.time, "sleep"), mock.patch.object(
                tune.os, "killpg", side_effect=killpg
            ), mock.patch.object(optuna.trial.Trial, "should_prune", return_value=True):
                tune.run_trial(study.ask(), args)
        return study.trials[0]

    def test_a_child_that_finished_while_the_worker_slept_completes(self) -> None:
        signals: list[int] = []
        trial = self.run_trial(FakeProcess(polls_running=1), lambda pid, number: signals.append(number))
        self.assertEqual(trial.state, optuna.trial.TrialState.COMPLETE)
        self.assertAlmostEqual(trial.value, 0.25)
        self.assertEqual(signals, [])

    def test_a_process_group_gone_before_the_signal_completes(self) -> None:
        def gone(pid: int, number: int) -> None:
            raise ProcessLookupError(pid)

        trial = self.run_trial(FakeProcess(polls_running=10**6), gone)
        self.assertEqual(trial.state, optuna.trial.TrialState.COMPLETE)

    def test_a_running_trial_is_still_pruned(self) -> None:
        process = FakeProcess(polls_running=10**6)

        def terminate(pid: int, number: int) -> None:
            process.terminated = True

        trial = self.run_trial(process, terminate)
        self.assertEqual(trial.state, optuna.trial.TrialState.PRUNED)


class ScoreTest(unittest.TestCase):
    def test_score_pools_each_difficulty_over_the_last_fifth(self) -> None:
        records = [record(i, {"0.25": (10, 0.0), "0.5": (10, 0.0), "1": (10, 0.0)}) for i in range(1, 81)]
        records += [record(i, {"0.25": (10, 0.9), "0.5": (30, 0.6), "1": (10, 0.3)}) for i in range(81, 101)]
        self.assertAlmostEqual(tune.score(records), (0.9 + 0.6 + 0.3) / 3)

    def test_no_evaluation_episodes_scores_zero(self) -> None:
        self.assertEqual(tune.score([{"iteration": 1, "summary": {}}]), 0.0)


if __name__ == "__main__":
    unittest.main()
