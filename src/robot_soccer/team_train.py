"""Train 2v2 soccer by self-play, with ADR probes and matches against the
best policy so far.

Four position-controlled Go2s per environment (``team_env``), all driven by
one shared policy network; each robot acts on its own observation.  The
first ``num_envs - num_versus_best_envs`` environments are self-play: the
learning policy plays all four robots and every robot's transitions train
it.  In the last ``num_versus_best_envs`` the learning policy plays red and
a frozen copy of the best policy plays blue; only red's transitions train.
Episodes there are ADR probes or matches (``team_adr``).  When the learner
wins enough matches (``league.BestPolicyGate``) it becomes the best policy:
its weights are copied into the opponent, saved as
``best_generation_NNNN.pt``, and a new generation begins.

Each PPO iteration collects ``--steps-per-env`` steps in every environment,
feeding finished episodes to ADR and the gate as they finish, then runs one
PPO update (RSL-RL 3.1).  The PPO defaults are the Optuna trial-34
settings of the single-robot position policy.

Start from fresh weights, from a single-robot checkpoint
(``--initial-checkpoint``: its first layers are widened to the 2v2
observation with zero weights on every input the single-robot policy never
saw, opponent features included, so the network starts out playing exactly
like the single-robot policy), or continue with ``--resume`` (weights,
optimizer, best policy, ADR and gate state; write to a new output
directory).

Outputs in ``--output-dir``: ``run_info.json``, ``metrics.jsonl`` (one line
per iteration), checkpoints every ``--checkpoint-interval`` iterations and
at the end, and one best-policy file per generation.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
from typing import Any, Mapping

DEFAULTS = {
    "gamma": 0.9968,
    "lam": 0.955,
    # Where the adaptive schedule starts: a fresh Adam's first steps move
    # every weight by about the learning rate, which at the tuned 1.13e-3
    # wrecks a warm-started policy in the first update; from 1e-5 the
    # schedule climbs to its working rate within an iteration.
    "learning_rate": 1.0e-5,
    "schedule": "adaptive",
    "desired_kl": 0.0104,
    "entropy_coef": 0.00186,
    "num_learning_epochs": 4,
    "num_mini_batches": 4,
    "clip_param": 0.171,
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--initial-checkpoint", type=Path, help="single-robot (or 2v2) weights to start from")
    start.add_argument("--resume", type=Path, help="continue the 2v2 run that wrote this checkpoint")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=2048)
    parser.add_argument("--num-versus-best-envs", type=int, help="default: half of --num-envs")
    parser.add_argument("--steps-per-env", type=int, default=24)
    parser.add_argument("--iterations", type=int, default=20000, help="last iteration to run")
    parser.add_argument("--checkpoint-interval", type=int, default=100)
    parser.add_argument("--seed", type=int, default=83001)
    for name, value in DEFAULTS.items():
        parser.add_argument("--" + name.replace("_", "-"), type=type(value), default=value)
    parser.add_argument("--adr-buffer-size", type=int, default=64)
    parser.add_argument("--adr-low-threshold", type=float, default=0.2)
    parser.add_argument("--adr-high-threshold", type=float, default=0.4)
    parser.add_argument("--adr-probe-share", type=float, default=0.5, help="share of versus-best episodes that probe")
    parser.add_argument("--gate-window", type=int, default=400, help="matches the learner is judged on")
    parser.add_argument("--gate-threshold", type=float, default=0.55, help="mean match score that promotes it")
    return parser


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes((json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    temporary.replace(path)


def widen_first_layers(state: dict[str, Any], width: int) -> dict[str, Any]:
    """A copy of a policy ``state`` whose actor and critic take ``width``
    inputs.  A single-robot state (70 inputs) gets zero weights on the new
    inputs and on its opponent columns (zero, hence untrained, in
    single-robot training), so it computes exactly what it did on the
    inputs it knew."""

    from .config import POLICY_OBSERVATION_DIM
    from .team_env import OPPONENT_COLUMNS

    widened = dict(state)
    for key in ("actor.0.weight", "critic.0.weight"):
        weight = state[key]
        if weight.shape[1] == width:
            continue
        if weight.shape[1] != POLICY_OBSERVATION_DIM:
            raise ValueError(f"{key} takes {weight.shape[1]} inputs, expected {POLICY_OBSERVATION_DIM} or {width}")
        wide = weight.new_zeros(weight.shape[0], width)
        wide[:, :POLICY_OBSERVATION_DIM] = weight
        wide[:, list(OPPONENT_COLUMNS)] = 0.0
        widened[key] = wide
    return widened


def summarize(episodes: Mapping[str, Any], step_dt: float) -> dict[str, Any]:
    """Rates per episode kind for one iteration's finished episodes."""

    import torch

    from .team_adr import KINDS, PROBE, RED, SELFPLAY

    if not episodes:
        return {"episodes": 0}
    kind = episodes["kind"]
    summary: dict[str, Any] = {"episodes": int(kind.numel())}
    for index, name in enumerate(KINDS):
        rows = kind == index
        count = int(rows.sum())
        if not count:
            continue
        part: dict[str, Any] = {"episodes": count}
        for column in ("red_goal", "blue_goal", "boundary", "timeout"):
            part[column] = float(episodes[column][rows].float().mean())
        part["seconds"] = float(episodes["episode_steps"][rows].float().mean()) * step_dt
        part["falls_per_robot"] = float(episodes["falls"][rows].float().mean())
        part["touched_per_robot"] = float(episodes["touched"][rows].float().mean())
        part["shaping_return"] = float(episodes["shaping_return"][rows].mean())
        if index == SELFPLAY:
            advantaged = episodes["advantaged_team"][rows]
            scored = torch.where(advantaged == RED, episodes["red_goal"][rows], episodes["blue_goal"][rows])
            conceded = torch.where(advantaged == RED, episodes["blue_goal"][rows], episodes["red_goal"][rows])
            knob = advantaged >= 0
            if bool(knob.any()):
                part["advantaged_goal"] = float(scored[knob].float().mean())
                part["advantaged_conceded"] = float(conceded[knob].float().mean())
        if index == PROBE:
            part["success"] = part["red_goal"]
        summary[name] = part
    return summary


def run(args: argparse.Namespace) -> int:
    import torch
    from rsl_rl.runners import OnPolicyRunner
    from tensordict import TensorDict

    from isaaclab.envs import ManagerBasedRLEnv

    from .config import DIRECT_JOINT_TRAINING
    from .league import BestPolicyGate
    from .runtime import policy_module, prepare_output_directory, runner_config
    from .shaping import PotentialShaping, ShapingWeights
    from .team_adr import TeamADR
    from .team_env import TEAM_OBSERVATION_DIM, TeamSoccerEnv
    from .team_env_cfg import team_soccer_env_cfg

    settings = dataclasses.replace(
        DIRECT_JOINT_TRAINING,
        **{name: getattr(args, name) for name in DEFAULTS},
        steps_per_env=args.steps_per_env,
        iterations=args.iterations,
        checkpoint_interval=args.checkpoint_interval,
    )
    num_envs = args.num_envs
    versus = num_envs // 2 if args.num_versus_best_envs is None else args.num_versus_best_envs
    selfplay = num_envs - versus
    if not 0 < versus <= num_envs:
        raise ValueError("need at least one versus-best environment")
    learner_rows = 4 * selfplay + 2 * versus
    if learner_rows % settings.num_mini_batches:
        raise ValueError("learner rows must divide into the mini-batches")
    output = prepare_output_directory(args.output_dir)

    adr = TeamADR(
        num_envs=num_envs,
        num_versus_best_envs=versus,
        probe_share=args.adr_probe_share,
        buffer_size=args.adr_buffer_size,
        low_threshold=args.adr_low_threshold,
        high_threshold=args.adr_high_threshold,
        seed=args.seed,
    )
    gate = BestPolicyGate(window=args.gate_window, threshold=args.gate_threshold)
    resumed: Mapping[str, Any] | None = None
    if args.resume is not None:
        resumed = torch.load(args.resume, map_location="cpu", weights_only=True)
        adr.load_state_dict(resumed["adr_state"])
        gate.load_state_dict(resumed["gate_state"])
    first_iteration = 1 if resumed is None else int(resumed["iter"]) + 1

    scene = ManagerBasedRLEnv(cfg=team_soccer_env_cfg(num_envs=num_envs, seed=args.seed, device=args.device))
    env = TeamSoccerEnv(
        scene=scene,
        reset_sampler=adr,
        shaping=PotentialShaping(ShapingWeights(), gamma=settings.gamma),
    )
    device = env.device

    def learner(value: torch.Tensor) -> torch.Tensor:
        """Rows the learning policy plays: every robot of the self-play
        environments, then red in the versus-best environments."""

        tail = value.shape[2:]
        return torch.cat((value[:selfplay].reshape(-1, *tail), value[selfplay:, :2].reshape(-1, *tail)))

    def opponent(value: torch.Tensor) -> torch.Tensor:
        return value[selfplay:, 2:].reshape(-1, *value.shape[2:])

    class LearnerView:
        """What the RSL-RL runner sees: the learner's rows."""

        num_actions = 12

        def __init__(self) -> None:
            self.num_envs = learner_rows
            self.device = device

        def get_observations(self) -> TensorDict:
            return TensorDict({"policy": learner(env.observation)}, batch_size=[learner_rows], device=device)

    torch.manual_seed(args.seed)
    runner = OnPolicyRunner(
        LearnerView(),
        runner_config(
            settings=settings,
            device=args.device,
            iterations=args.iterations,
            num_steps=args.steps_per_env,
            seed=args.seed,
        ),
        log_dir=None,
        device=args.device,
    )
    policy = policy_module(runner)
    optimizer = runner.alg.optimizer
    best = copy.deepcopy(policy)
    if resumed is not None:
        policy.load_state_dict(resumed["model_state_dict"])
        optimizer.load_state_dict(resumed["optimizer_state_dict"])
        best.load_state_dict(resumed["best_state_dict"])
    else:
        if args.initial_checkpoint is not None:
            payload = torch.load(args.initial_checkpoint, map_location=device, weights_only=True)
            policy.load_state_dict(widen_first_layers(payload["model_state_dict"], TEAM_OBSERVATION_DIM))
        best.load_state_dict(policy.state_dict())
    best.eval()
    policy.train()

    def save_best(generation: int) -> None:
        torch.save({"model_state_dict": best.state_dict(), "generation": generation}, output / f"best_generation_{generation:04d}.pt")

    if resumed is None:
        save_best(gate.generation)
    _write_json(
        output / "run_info.json",
        {
            "arguments": {name: str(value) for name, value in vars(args).items()},
            "first_iteration": first_iteration,
            "ppo_settings": dataclasses.asdict(settings),
            "selfplay_envs": selfplay,
            "versus_best_envs": versus,
            "learner_rows": learner_rows,
            "observation_dim": TEAM_OBSERVATION_DIM,
        },
    )
    metrics_file = (output / "metrics.jsonl").open("a", encoding="utf-8", newline="\n")

    def checkpoint(iteration: int) -> None:
        path = output / f"model_iteration_{iteration:05d}.pt"
        temporary = path.with_suffix(".tmp")
        torch.save(
            {
                "model_state_dict": policy.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_state_dict": best.state_dict(),
                "iter": iteration,
                "adr_state": adr.state_dict(),
                "gate_state": gate.state_dict(),
                "infos": {"observation_dim": TEAM_OBSERVATION_DIM},
            },
            temporary,
        )
        temporary.replace(path)

    observation = TensorDict({"policy": learner(env.observation)}, batch_size=[learner_rows], device=device)
    try:
        for iteration in range(first_iteration, args.iterations + 1):
            batches: list[dict[str, torch.Tensor]] = []
            started = time.perf_counter()
            with torch.inference_mode():
                for _ in range(args.steps_per_env):
                    learner_action = runner.alg.act(observation)
                    opponent_observation = TensorDict(
                        {"policy": opponent(env.observation)}, batch_size=[2 * versus], device=device
                    )
                    action = torch.empty(num_envs, 4, 12, device=device)
                    action[:selfplay] = learner_action[: 4 * selfplay].reshape(selfplay, 4, 12)
                    action[selfplay:, :2] = learner_action[4 * selfplay:].reshape(versus, 2, 12)
                    action[selfplay:, 2:] = best.act(opponent_observation).reshape(versus, 2, 12)
                    next_observation, reward, done, extras = env.step(action)
                    observation = TensorDict(
                        {"policy": learner(next_observation)}, batch_size=[learner_rows], device=device
                    )
                    row_done = learner(done[:, None].expand(num_envs, 4))
                    runner.alg.process_env_step(observation, learner(reward), row_done, {})
                    episodes = extras["episodes"]
                    if episodes:
                        batches.append(episodes)
                        adr.record(episodes)
                        gate.record(episodes)
            rollout_seconds = time.perf_counter() - started
            update_started = time.perf_counter()
            with torch.no_grad():
                runner.alg.compute_returns(observation)
            losses = runner.alg.update()
            for value in losses.values():
                if not math.isfinite(float(value)):
                    raise RuntimeError(f"non-finite PPO loss: {losses}")
            update_seconds = time.perf_counter() - update_started

            promoted = False
            if gate.ready():
                best.load_state_dict(policy.state_dict())
                generation = gate.promote()
                adr.new_opponent(generation)
                save_best(generation)
                promoted = True
            episodes_all = (
                {name: torch.cat([batch[name] for batch in batches]) for name in batches[0]} if batches else {}
            )
            record = {
                "iteration": iteration,
                "summary": summarize(episodes_all, env.step_dt),
                "adr": adr.take_period_metrics(),
                "gate": gate.take_period_metrics(),
                "promoted": promoted,
                "losses": {name: float(value) for name, value in losses.items()},
                "learning_rate": float(runner.alg.learning_rate),
                "action_std": float(policy.std.mean()),
                "timing": {
                    "rollout_seconds": rollout_seconds,
                    "update_seconds": update_seconds,
                    "robot_steps_per_second": num_envs * 4 * args.steps_per_env / (rollout_seconds + update_seconds),
                },
            }
            metrics_file.write(json.dumps(record, sort_keys=True) + "\n")
            metrics_file.flush()
            if iteration % args.checkpoint_interval == 0 or iteration == args.iterations:
                checkpoint(iteration)
            summary = record["summary"]
            ranges = " ".join(
                f"{name}=[{values['low']:.2f},{values['high']:.2f}]" for name, values in record["adr"]["knobs"].items()
            )
            window = record["gate"]["window_score"]
            print(
                f"iteration={iteration} episodes={summary['episodes']} "
                f"selfplay_goal={summary.get('selfplay', {}).get('advantaged_goal', float('nan')):.3f} "
                f"probe_success={summary.get('probe', {}).get('success', float('nan')):.3f} "
                f"generation={gate.generation} window={record['gate']['window_matches']}:"
                f"{float('nan') if window is None else window:.3f} {ranges} "
                f"sps={record['timing']['robot_steps_per_second']:.0f}" + (" PROMOTED" if promoted else ""),
                flush=True,
            )
    finally:
        metrics_file.close()
    _write_json(output / "training_summary.json", {"status": "COMPLETE", "last_iteration": args.iterations})
    print(f"training=complete output={output}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args(argv)
    launcher = AppLauncher(args)
    _ = launcher.app
    return run(args)


if __name__ == "__main__":
    try:
        result = main()
    except Exception:
        traceback.print_exc()
        result = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(result)
