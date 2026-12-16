"""Optuna worker for the 2v2 training (``robot_soccer.team_train``): tune
the PPO and KL settings for the ``shared`` ADR design (arm A).

Several copies run at once (a Slurm array), sharing one study per control
through a journal file, exactly as ``tune_optuna.py`` does for the
single-robot task: each copy asks for a trial, trains it as a fresh Isaac
Lab process from scratch, reports the score as the run goes so the median
pruner can stop weak trials, and repeats until the study has ``--trials``
trials, or until the worker's Slurm time (``--worker-hours``) could not fit
another whole trial (``time_for_trial``).  Every trial trains for the same
time (``--budget-hours``, Isaac's start-up not counted; ``team_train
--max-train-seconds``): progress follows PPO updates rather than samples
(the 2026-11-07 study's trial 2, 32768 environments, matched pilot9, 4096
environments, update for update with 4 times the data per update, and
pilot9 kept improving to its 10000th update, about 10 h), so a fixed number
of samples per trial favoured the environment counts that update least.

The number of environments is searched (``num_envs``, 2048 to 32768: data
per update against updates per hour), and so is the minibatch size, by
exponent, from 4096 up to the most that survives backprop next to the
physics buffers (``--max-minibatch-samples``); a size past the whole rollout is the
whole rollout.  How many minibatches a rollout splits into follows from that
size and the rollout's length (``minibatch_count``).

Every trial uses the ``shared`` design (every robot from the robot-ball
range).  The ``ball`` design (arm B: ball-only ADR, robots anywhere) was a
searched choice until its pilots showed it never starts learning: about 5%
of probes and no self-play episodes scored in 4k iterations, and the robots
learned to stand still (potential shaping repays approaching the ball at
the end of the episode, so without goals nothing pays for moving).

Searched (``suggest``): the environment count, the share of self-play
that are defense episodes once the attacker scores from 2.5 m
(``team_train --defense-share``, the defense practice of pilots 6 to 9), the
discount gamma (also the shaping discount), GAE lambda, learning rate
with its adaptive target KL, steps per env per iteration, the minibatch size,
epochs, the PPO clip, and the two Ataraxos KL weights with the magnet's
anneal power (0 = constant), and the robot contact penalty: whether there is
one, then its charge per second at the start of a contact and how many
seconds of contact double it (``team_env``: it stops at a goal a second,
the top of the range).  The floor penalty stays at the trainer's
default.  The first trial is pilot9's settings: the trainer's
defaults at 4096 environments with a defense share of 0.25
(``BASELINE_TRIALS``).  The control (position or velocity) is fixed per
study.

Score (``score``): the learner's match score (win 1, draw 0.5, loss 0)
against the frozen single-robot checkpoint of the control in the evaluation
slots, per fixed difficulty (0.25, 0.5, 1: the same starts for every design
and trial) pooled over the last fifth of the run's iterations, then
averaged over the difficulties.  How often robots touch teammates and opponents
does not count toward it; each trial records both shares (``contact_shares``:
robot-seconds in contact over robot-seconds played, pooled over the score
window).  With ``--max-contact-share`` a trial whose two shares add up to more than
the limit is infeasible (an Optuna constraint, ``record_contact``): the
sampler steers away from it and the study's best trial is the best one
within the limit, so the contact penalty's size is left to the tuner.  The
median pruner then spares a trial that is within the limit so far, since
it compares scores alone.

    python scripts/tune_team.py --storage study/journal.log --study-name go2-team-position \\
        --control position --opponent frozen/position_it16800.pt --trials 24 \\
        --budget-hours 10 --worker-hours 48 --python ISAAC_PYTHON --out-dir study/trials
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any

import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend

from tune_optuna import MetricsReader, open_study

DIFFICULTIES = ("0.25", "0.5", "1")
# pilot9: the defaults of robot_soccer.team_train (Optuna trial 34 of the
# single-robot study plus the paper's KL weights) at 4096 environments with
# a quarter of self-play defending.
_BASELINE = {
    "num_envs": 4096,
    "defense_share": 0.25,
    "one_minus_gamma": 1.0 - 0.9968,
    "one_minus_lam": 1.0 - 0.955,
    "learning_rate": 1.13e-3,
    "desired_kl": 0.0104,
    "steps_per_env": 24,
    # pilot9's: 4096 environments x 3 learner rows x 24 steps in 4 minibatches.
    "minibatch_samples": 73728,
    "num_learning_epochs": 4,
    "clip_param": 0.171,
    "past_kl_coef": 0.1,
    "magnet_kl_base": 0.05,
    "magnet_kl_power": 0.3,
    "robot_contact_on": False,
}
BASELINE_TRIALS = (_BASELINE,)


# The largest minibatch that fits next to 49152 environments on an A100 80GB
# at the longest rollout (go2-throughput-20261030 fit tests).
MINIBATCH_LIMIT = 442368
# Environment counts searched; 32768 is the fastest with robot-robot contact
# sensors and starts in about 32 min (go2-pair-contact-20261107 probes).
NUM_ENVS = (2048, 4096, 8192, 16384, 32768)
# Iteration cap of a trial: never reached, the training time ends it.
TRIAL_ITERATIONS = 10**6
# Worst Isaac start-up of a trial (32768 environments: about 32 min), which a
# worker leaves room for besides the training time.
STARTUP_ALLOWANCE_HOURS = 1.0


def suggest(trial: optuna.trial.BaseTrial, max_minibatch_samples: int = MINIBATCH_LIMIT) -> dict[str, Any]:
    """The trial's settings (``team_train`` flag names, plus
    ``minibatch_samples``, which ``train_arguments`` turns into a minibatch
    count).  A trial without a robot contact penalty does not draw its rate
    or doubling time."""

    contact_on = trial.suggest_categorical("robot_contact_on", [False, True])
    return {
        "adr_design": "shared",
        "num_envs": trial.suggest_categorical("num_envs", NUM_ENVS),
        "defense_share": trial.suggest_float("defense_share", 0.05, 0.5),
        # Searched as 1 - gamma on a log scale: 0.99 .. 0.999.
        "gamma": 1.0 - trial.suggest_float("one_minus_gamma", 1.0e-3, 1.0e-2, log=True),
        # Searched as 1 - lambda on a log scale: 0.9 .. 0.99.
        "lam": 1.0 - trial.suggest_float("one_minus_lam", 0.01, 0.1, log=True),
        "learning_rate": trial.suggest_float("learning_rate", 1.0e-4, 3.0e-3, log=True),
        "desired_kl": trial.suggest_float("desired_kl", 0.003, 0.03, log=True),
        "steps_per_env": trial.suggest_categorical("steps_per_env", [6, 12, 24, 48]),
        "minibatch_samples": trial.suggest_int("minibatch_samples", 4096, max_minibatch_samples, log=True),
        "num_learning_epochs": trial.suggest_int("num_learning_epochs", 2, 16, log=True),
        "clip_param": trial.suggest_float("clip_param", 0.1, 0.3),
        "past_kl_coef": trial.suggest_float("past_kl_coef", 0.003, 1.0, log=True),
        "magnet_kl_base": trial.suggest_float("magnet_kl_base", 0.003, 0.5, log=True),
        "magnet_kl_power": trial.suggest_float("magnet_kl_power", 0.0, 0.5),
        "robot_contact_penalty_per_second": (
            trial.suggest_float("robot_contact_penalty_per_second", 0.01, 1.0, log=True) if contact_on else 0.0
        ),
        # Recorded self-play clinches last seconds (touches over 1 s: 78% of
        # contact time, over 4 s: 49%).
        "robot_contact_doubling_seconds": (
            trial.suggest_float("robot_contact_doubling_seconds", 0.25, 4.0, log=True) if contact_on else math.inf
        ),
    }


def minibatch_count(*, num_envs: int, steps_per_env: int, minibatch_samples: int) -> int:
    """How many minibatches split a rollout into pieces of at most
    ``minibatch_samples``: the fewest that divide the learner's rows, as
    ``team_train`` requires.  The learner plays all four robots in the half of
    the environments that are self-play and two robots in the rest (the
    default split of slots): 3 rows per environment on average."""

    rows = 3 * num_envs
    fewest = math.ceil(rows * steps_per_env / minibatch_samples)
    return next(count for count in range(fewest, rows + 1) if rows % count == 0)


def train_arguments(
    params: dict[str, Any],
    *,
    control: str,
    opponent: Path,
    budget_hours: float,
    output: Path,
) -> list[str]:
    """``robot_soccer.team_train`` arguments for one trial: ``budget_hours``
    of training (``--max-train-seconds``) at the trial's environment count,
    minibatches of at most the trial's ``minibatch_samples``, checkpoints
    every 100 iterations and at the end."""

    arguments = [
        "--output-dir", str(output),
        "--control", control,
        "--eval-checkpoint", str(opponent),
        "--iterations", str(TRIAL_ITERATIONS),
        "--max-train-seconds", str(budget_hours * 3600.0),
        "--checkpoint-interval", "100",
        "--num-mini-batches",
        str(minibatch_count(num_envs=params["num_envs"], steps_per_env=params["steps_per_env"],
                            minibatch_samples=params["minibatch_samples"])),
    ]
    for name, value in params.items():
        if name == "minibatch_samples":
            continue
        arguments += ["--" + name.replace("_", "-"), str(value)]
    return arguments


def trained_minutes(records: list[dict[str, Any]]) -> float:
    """Minutes a run has trained (rollouts plus updates, Isaac's start-up
    not counted): the clock the pruner compares trials on, since every
    trial gets the same training time whatever its iteration length."""

    return sum(record["timing"]["rollout_seconds"] + record["timing"]["update_seconds"] for record in records) / 60.0


def time_for_trial(*, elapsed_hours: float, worker_hours: float, budget_hours: float) -> bool:
    """Whether a worker ``elapsed_hours`` into its ``worker_hours`` of Slurm
    time can still fit a whole trial: its training time plus the slowest
    Isaac start-up.  A trial cut off by the time limit would stay RUNNING in
    the study forever."""

    return elapsed_hours + budget_hours + STARTUP_ALLOWANCE_HOURS <= worker_hours


def score(records: list[dict[str, Any]], fraction: float = 0.2) -> float:
    """Mean over the fixed difficulties of the evaluation score pooled over
    the last ``fraction`` of ``records`` (0 when there are no such episodes)."""

    if not records:
        return 0.0
    window = records[-max(1, int(round(fraction * len(records)))):]
    scores = []
    for difficulty in DIFFICULTIES:
        episodes = total = 0.0
        for record in window:
            entry = record.get("summary", {}).get("eval", {}).get("by_difficulty", {}).get(difficulty)
            if entry and entry["episodes"]:
                episodes += entry["episodes"]
                total += entry["episodes"] * entry["score"]
        if episodes:
            scores.append(total / episodes)
    return sum(scores) / len(scores) if scores else 0.0


CONTACT_KINDS = ("teammate", "opponent")


def _selfplay_window(records: list[dict[str, Any]], fraction: float) -> list[dict[str, Any]]:
    window = records[-max(1, int(round(fraction * len(records)))):]
    return [part for part in (record.get("summary", {}).get("selfplay") for record in window) if part]


def contact_shares(records: list[dict[str, Any]], fraction: float = 0.2) -> dict[str, float]:
    """Share of the robots' self-play time touching a teammate and touching
    an opponent over the last ``fraction`` of ``records``, pooled: contact
    robot-seconds summed over the window divided by robot-seconds played
    (``team_train.summarize``), so a long clinch weighs by its length.
    Records from before the pooled sums (no ``robot_seconds``) fall back to
    the old statistic, ``contact_shares_episode_mean``."""

    parts = _selfplay_window(records, fraction)
    if not parts or not all("robot_seconds" in part for part in parts):
        return contact_shares_episode_mean(records, fraction)
    seconds = sum(part["robot_seconds"] for part in parts)
    return {
        f"{kind}_contact_share": (
            sum(part[f"{kind}_contact_robot_seconds"] for part in parts) / seconds if seconds else 0.0
        )
        for kind in CONTACT_KINDS
    }


def contact_shares_episode_mean(records: list[dict[str, Any]], fraction: float = 0.2) -> dict[str, float]:
    """The old statistic, kept as a diagnostic: the mean over self-play
    robot-episodes of each one's contact share, weighting every episode
    alike whatever its length (1 s without contact and 20 s with 0.4 s:
    1.00%, where the robots touched 1.90% of their time).  Keys as
    ``contact_shares``."""

    parts = _selfplay_window(records, fraction)
    episodes = sum(part["episodes"] for part in parts)

    def episode_mean(part: dict[str, Any], kind: str) -> float:
        # Records from before the pooled sums kept this under the plain name.
        return part.get(f"{kind}_contact_share_episode_mean", part[f"{kind}_contact_share"])

    return {
        f"{kind}_contact_share": (
            sum(part["episodes"] * episode_mean(part, kind) for part in parts) / episodes if episodes else 0.0
        )
        for kind in CONTACT_KINDS
    }


def record_contact(trial: optuna.trial.Trial, records: list[dict[str, Any]], max_contact_share: float | None) -> None:
    """Store the trial's pooled self-play contact shares
    (``contact_shares``) as user attributes, with the old per-episode means
    beside them (``..._episode_mean``), and, given a limit, its Optuna
    constraint ``contact_share``: pooled teammate plus opponent share minus
    ``max_contact_share`` (feasible at or below 0).  Call before ``tell``;
    unlike ``score``, this never changes the trial's value, only whether it
    can be the best."""

    shares = contact_shares(records)
    for name, share in shares.items():
        trial.set_user_attr(name, share)
    for name, share in contact_shares_episode_mean(records).items():
        trial.set_user_attr(f"{name}_episode_mean", share)
    if max_contact_share is not None:
        trial.set_constraint("contact_share", sum(shares.values()) - max_contact_share)


def signal_group(process: subprocess.Popen, signal_number: int) -> bool:
    """Send ``signal_number`` to a trial's process group; False when the
    group is already gone (the child exited between the last poll and now)."""

    try:
        os.killpg(process.pid, signal_number)
    except ProcessLookupError:
        return False
    return True


def run_trial(trial: optuna.trial.Trial, args: argparse.Namespace) -> None:
    params = suggest(trial, args.max_minibatch_samples)
    output = args.out_dir / f"trial_{trial.number:03d}"
    command = [
        args.python, "-m", "robot_soccer.team_train", "--headless", "--device", "cuda:0",
        *train_arguments(params, control=args.control, opponent=args.opponent, budget_hours=args.budget_hours,
                         output=output),
    ]
    trial.set_user_attr("output", str(output))
    trial.set_user_attr("params", params)
    print(f"[tune] trial {trial.number}: {json.dumps(params)}", flush=True)
    environment = dict(os.environ)
    if "TRAIN_PYTHONPATH" in environment:
        environment["PYTHONPATH"] = environment["TRAIN_PYTHONPATH"]
    with (args.out_dir / f"trial_{trial.number:03d}.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=environment
        )
        reader = MetricsReader(output / "metrics.jsonl")
        pruned = False
        started = time.monotonic()
        while process.poll() is None:
            time.sleep(args.poll_seconds)
            records = reader.update()
            # The child may have finished while the worker slept: a natural
            # exit takes the completion path below, never the prune or kill.
            if process.poll() is not None:
                break
            if not records:
                # Isaac sometimes hangs at startup: give up on this launch.
                if time.monotonic() - started > args.startup_seconds:
                    print(f"[tune] trial {trial.number}: no iteration after {args.startup_seconds} s", flush=True)
                    signal_group(process, signal.SIGKILL)
                    process.wait(timeout=120)
                continue
            trial.report(score(records), int(trained_minutes(records)))
            # The median pruner ranks scores alone, and trials over the
            # contact limit tend to score higher: a trial within the limit so
            # far is never pruned.
            within_limit = (
                args.max_contact_share is not None
                and sum(contact_shares(records).values()) <= args.max_contact_share
            )
            if trial.should_prune() and not within_limit:
                delivered = signal_group(process, signal.SIGTERM)
                process.wait(timeout=120)
                # A child that exited by itself just before the signal (group
                # already gone, or exit status 0) completed: not pruned.
                pruned = delivered and process.returncode != 0
                break
    records = reader.update()
    record_contact(trial, records, args.max_contact_share)
    if pruned:
        print(f"[tune] trial {trial.number} pruned at {score(records):.3f}", flush=True)
        args.study.tell(trial, state=optuna.trial.TrialState.PRUNED)
    elif process.returncode != 0 or not records:
        print(f"[tune] trial {trial.number} failed (exit {process.returncode})", flush=True)
        args.study.tell(trial, state=optuna.trial.TrialState.FAIL)
    else:
        value = score(records)
        print(f"[tune] trial {trial.number} score {value:.4f}", flush=True)
        args.study.tell(trial, value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--storage", type=Path, required=True, help="Optuna journal file shared by the workers")
    parser.add_argument("--study-name", required=True)
    parser.add_argument("--control", choices=("position", "velocity"), required=True)
    parser.add_argument("--opponent", type=Path, required=True, help="frozen single-robot checkpoint of the control")
    parser.add_argument("--trials", type=int, default=24)
    parser.add_argument("--budget-hours", type=float, required=True, help="training time per trial")
    parser.add_argument("--worker-hours", type=float, required=True, help="the worker's Slurm time limit")
    parser.add_argument("--max-minibatch-samples", type=int, default=MINIBATCH_LIMIT,
                        help="top of the searched minibatch size: what fits on the GPU during backprop")
    parser.add_argument("--max-contact-share", type=float,
                        help="feasible trials keep teammate + opponent contact share of self-play time at or below this")
    parser.add_argument("--startup-seconds", type=float, default=2400.0, help="stop a trial with no iteration by then")
    parser.add_argument("--python", required=True, help="the Isaac Lab python that runs robot_soccer.team_train")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--poll-seconds", type=float, default=120.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    worker_started = time.monotonic()
    worker = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    # The pruner counts trained minutes; it waits for 40% of the training time.
    study = open_study(JournalStorage(JournalFileBackend(str(args.storage))), args.study_name, args.seed, worker,
                       warmup_steps=int(0.4 * args.budget_hours * 60))
    args.study = study
    if worker == 0 and not study.trials:
        for baseline in BASELINE_TRIALS:
            study.enqueue_trial(baseline)
    else:
        time.sleep(30)
    while True:
        started = [t for t in study.get_trials(deepcopy=False) if t.state != optuna.trial.TrialState.WAITING]
        if len(started) >= args.trials:
            print("[tune] study has enough trials; worker done", flush=True)
            break
        elapsed_hours = (time.monotonic() - worker_started) / 3600.0
        if not time_for_trial(elapsed_hours=elapsed_hours, worker_hours=args.worker_hours,
                              budget_hours=args.budget_hours):
            print(f"[tune] {elapsed_hours:.1f} h in: no time for another trial; worker done", flush=True)
            break
        run_trial(study.ask(), args)
    sys.exit(0)


if __name__ == "__main__":
    main()
