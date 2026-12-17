"""Train 2v2 soccer from scratch by self-play, with ADR probes and matches
against the best policy so far, judged by matches against a reference.

Four Go2s per environment (``team_env``; position or velocity joint
targets, ``--control``), all driven by one shared policy network; each
robot acts on its own observation.  The environments come in three kinds
of slot (``team_adr``):

- self-play (the first ``num_envs - num_versus_best_envs - num_eval_envs``):
  the learning policy plays all four robots from ADR starts, and every
  robot's transitions train it.  With ``--defense-share`` that share of
  them, once the policy scores from a ball 2.5 m out, are defense
  episodes: the attacker starts where it already scores and the defenders
  near the goal in the shot's path (``team_adr``), so the defenders can
  stop the goal and the attacker has to beat them;
- versus-best (the next ``num_versus_best_envs``): the learning policy
  plays red and a frozen copy of the best policy plays blue, in ADR probes
  and matches.  When the learner wins enough matches
  (``league.BestPolicyGate``) it becomes the best policy (saved as
  ``best_generation_NNNN.pt``): the weights that played the rollout that
  completed the winning record, before that iteration's PPO update;
- evaluation (the last ``num_eval_envs``): the learning policy plays red
  and a reference plays blue, from fixed-difficulty ADR starts (difficulty
  0.25, 0.5 and 1, either team attacking; the same tasks in every run).
  Red's score there (``eval`` in the metrics: win 1, draw 0.5, loss 0, per
  difficulty and as a rolling window) is a practice score, not a held-out
  one: red's transitions in these slots train PPO like any other (a sixth
  of the rows at the default slot split), so the learner trains on the
  opponent and starts it is scored on.  Held-out scores of saved
  checkpoints come from ``scripts/heldout_eval.py`` (``heldout``).  The
  reference is the learner's own snapshot from ``--eval-lag-iterations``
  iterations earlier (the initial random policy until then; snapshots every
  ``--snapshot-interval`` iterations), or, with ``--eval-checkpoint``, a
  frozen checkpoint playing its mean action: the hyperparameter-tuning
  setup, where everything else trains exactly as in a real run.  A
  single-robot checkpoint (70 inputs) sees the first 70 features of the 2v2
  observation with its opponent slot zeroed, as in its own training.

The learner and the best policy decide at ``--policy-hz`` (each decision
held over the 50 Hz ticks up to the next, ``TeamSoccerEnv.step_held``; 50 is
one tick a decision).  A frozen ``--eval-checkpoint`` always acts every tick,
the rate it was trained at.  ``--gamma`` and ``--lam`` are given per 50 Hz
tick and PPO gets them per decision (``gamma ** ticks``), so the horizon stays
the same number of seconds at every rate.

Only red's transitions train in versus-best and evaluation slots.  Each
PPO iteration collects ``--steps-per-env`` decisions in every environment,
feeding finished episodes to ADR and the match records as they finish,
then runs one PPO update (``regularized_ppo``: RSL-RL 3.1 PPO plus
Ataraxos' two reverse-KL penalties, toward the data-collection policy and
toward an annealed magnet that widens the action noise).  The other PPO defaults are the
Optuna trial-34 settings of the single-robot position policy, without its
entropy bonus (the magnet term replaces it).

Training starts from random weights; ``--resume`` continues a run
(weights, optimizer, best policy, evaluation snapshots, ADR and match
records; write to a new output directory).

Outputs in ``--output-dir``: ``run_info.json``, ``metrics.jsonl`` (one line
per iteration), checkpoints every ``--checkpoint-interval`` iterations and
at the end (``--iterations``, or the first iteration to end
``--max-train-seconds`` after training started), and one best-policy file per generation.

On CUDA, ``--gpu-heartbeat`` (on by default) keeps a tiny kernel running
beside training (``gpu_heartbeat``), so Torch's low-GPU-utilization policy
does not cancel runs whose training leaves the GPU idle half the time.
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
    "learning_rate": 1.13e-3,
    "schedule": "adaptive",
    "desired_kl": 0.0104,
    "entropy_coef": 0.0,
    "num_learning_epochs": 4,
    "num_mini_batches": 4,
    "clip_param": 0.171,
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--resume", type=Path, help="continue the 2v2 run that wrote this checkpoint")
    parser.add_argument("--control", choices=("position", "velocity"), default="position")
    parser.add_argument(
        "--eval-checkpoint", type=Path, help="frozen reference for the evaluation slots (default: the lagged learner)"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--num-versus-best-envs", type=int, help="default: a quarter of --num-envs")
    parser.add_argument("--num-eval-envs", type=int, help="default: a quarter of --num-envs")
    parser.add_argument("--steps-per-env", type=int, default=24, help="policy decisions per PPO iteration")
    parser.add_argument("--policy-hz", type=int, default=50, help="policy decisions per second; must divide 50")
    parser.add_argument("--iterations", type=int, default=40000, help="last iteration to run")
    parser.add_argument(
        "--max-train-seconds",
        type=float,
        help="also stop after the iteration that ends this long after training started (Isaac start-up not counted)",
    )
    parser.add_argument("--checkpoint-interval", type=int, default=100)
    parser.add_argument("--seed", type=int, default=83001)
    for name, value in DEFAULTS.items():
        parser.add_argument("--" + name.replace("_", "-"), type=type(value), default=value)
    parser.add_argument("--past-kl-coef", type=float, default=0.1, help="weight of KL(pi || data policy)")
    parser.add_argument("--magnet-kl-base", type=float, default=0.05, help="magnet weight = base / iteration^power")
    parser.add_argument("--magnet-kl-power", type=float, default=0.3)
    parser.add_argument("--magnet-std", type=float, default=1.0, help="std of the N(mean, std) magnet")
    parser.add_argument(
        "--adr-design",
        choices=("staged", "shared", "ball"),
        default="shared",
        help="how episodes start (team_adr.DESIGNS): staged knobs with a team distance knob, every robot from the "
        "robot-ball range (arm A), or ball-only ADR with robots anywhere (arm B)",
    )
    parser.add_argument(
        "--defense-share",
        type=float,
        default=0.0,
        help="share of self-play episodes that are defense episodes (defenders start near goal in the shot's path, "
        "team_adr) once every attack stage has opened; 0 = none",
    )
    parser.add_argument(
        "--defense-trigger-m",
        type=float,
        default=2.5,
        help="defense episodes also wait until self-play scores at least half the time from a ball this far from "
        "goal (team_adr scoring band; 2.5 = DEFENSE_TRIGGER_BALL_GOAL_M); 0 = start them as soon as every attack "
        "stage has opened",
    )
    parser.add_argument(
        "--floor-contact-penalty",
        type=float,
        default=1.0,
        help="reward taken from a robot each time a part other than its feet touches down on the floor (team_env)",
    )
    parser.add_argument(
        "--floor-contact-penalty-per-second",
        type=float,
        default=1.0,
        help="reward taken per second while a robot has a part other than its feet on the floor",
    )
    parser.add_argument(
        "--robot-contact-penalty-per-second",
        type=float,
        default=0.0,
        help="reward taken per second from both robots while two robots, teammates or opponents, touch (team_env)",
    )
    parser.add_argument(
        "--robot-contact-doubling-seconds",
        type=float,
        default=math.inf,
        help="seconds of contact that double the robot contact charge, up to a goal a second (default: never)",
    )
    parser.add_argument(
        "--lead-stages",
        default="robot_ball_distance_m:4,ball_goal_distance_m:4",
        help="knobs that open one at a time before the rest, as knob:upper-edge pairs in order (team_adr); "
        "'' = every knob from the start",
    )
    parser.add_argument(
        "--placement-retries",
        type=int,
        default=0,
        help="extra rounds of start draws for a self-play or probe start that does not fit on the field before "
        "it falls back (probes: counts as a failure); 0 = none",
    )
    parser.add_argument("--adr-buffer-size", type=int, default=64)
    parser.add_argument("--adr-low-threshold", type=float, default=0.2)
    parser.add_argument("--adr-high-threshold", type=float, default=0.4)
    parser.add_argument("--adr-probe-share", type=float, default=0.5, help="share of versus-best episodes that probe")
    parser.add_argument("--gate-window", type=int, default=400, help="matches the learner is judged on")
    parser.add_argument("--gate-threshold", type=float, default=0.55, help="mean match score that promotes it")
    parser.add_argument("--eval-lag-iterations", type=int, default=500, help="how far back the lagged reference is")
    parser.add_argument("--snapshot-interval", type=int, default=50, help="iterations between lagged snapshots")
    parser.add_argument("--eval-window", type=int, default=400, help="evaluation matches in the rolling score")
    parser.add_argument(
        "--opponent-pool",
        type=Path,
        nargs="+",
        default=None,
        help="frozen peer 2v2 checkpoints mixed into versus-best blue slots (sampled actions)",
    )
    parser.add_argument(
        "--opponent-pool-share",
        type=float,
        default=0.5,
        help="fraction of versus-best envs assigned to --opponent-pool (default 0.5)",
    )
    parser.add_argument(
        "--gpu-heartbeat",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="keep a tiny kernel running beside training so the GPU never reads idle (gpu_heartbeat)",
    )
    parser.add_argument(
        "--full-sensors",
        action="store_true",
        default=False,
        help="keep all 57 filtered PhysX robot-robot contact sensors and 4x19 link sensors (slower startup/step)",
    )
    parser.add_argument(
        "--fast-physx",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="disable unused global CCD & stabilization and match ball solver iterations (4/0) to robots",
    )
    parser.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="torch.compile actuator, observation, post-step, and PPO kernels on CUDA",
    )
    parser.add_argument(
        "--bf16",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="use bfloat16 autocast for PPO policy/value forward passes on CUDA",
    )
    parser.add_argument(
        "--defer-episode-export",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="batch finished-episode GPU->CPU transfers once per iteration instead of once per tick",
    )
    parser.add_argument(
        "--simplify-colliders",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="replace Go2's 17 convex-hull Cylinder colliders with 9 matching analytical Capsule/Sphere primitives",
    )
    parser.add_argument(
        "--physx-solver",
        choices=("tgs", "pgs"),
        default="tgs",
        help="PhysX solver type (tgs=1 default, pgs=0 faster projected Gauss-Seidel)",
    )
    return parser


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes((json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    temporary.replace(path)


def frozen_actor(path: Path, device: str) -> tuple[Any, int]:
    """The mean-action actor of a policy checkpoint (single-robot or 2v2)
    as a plain ``nn.Sequential`` (ELU between layers, as RSL-RL builds it),
    and how many observation features it reads."""

    import torch
    from torch import nn

    state = torch.load(path, map_location=device, weights_only=True)["model_state_dict"]
    indices = sorted(int(name.split(".")[1]) for name in state if name.startswith("actor.") and name.endswith(".weight"))
    layers: list[nn.Module] = []
    for position, index in enumerate(indices):
        weight = state[f"actor.{index}.weight"]
        layer = nn.Linear(weight.shape[1], weight.shape[0])
        layer.weight.data.copy_(weight)
        layer.bias.data.copy_(state[f"actor.{index}.bias"])
        layers.append(layer)
        if position < len(indices) - 1:
            layers.append(nn.ELU())
    actor = nn.Sequential(*layers).to(device).eval()
    return actor, int(state[f"actor.{indices[0]}.weight"].shape[1])


def summarize(episodes: Mapping[str, Any], step_dt: float) -> dict[str, Any]:
    """Rates per episode kind for one iteration's finished episodes."""

    import torch

    from .team_adr import DEFENSE, EVAL, KINDS, NUM_ROBOTS, PROBE, RED, SELFPLAY
    from .team_env import LEDGER

    def speed_by_role(rows: torch.Tensor) -> dict[str, float]:
        """Mean base speed of the lead attacker, its teammate and the two
        defenders over episodes ``rows`` (all with a lead attacker): which
        robots idle."""

        seconds = episodes["episode_steps"][rows].float().clamp(min=1.0)[:, None] * step_dt
        speed = episodes["travel_m"][rows] / seconds
        lead = episodes["lead_robot"][rows]
        index = torch.arange(int(rows.numel()))
        defenders = 2 * (1 - lead // 2)
        return {
            "lead": float(speed[index, lead].mean()),
            "teammate": float(speed[index, lead ^ 1].mean()),
            "defenders": float(((speed[index, defenders] + speed[index, defenders + 1]) / 2).mean()),
        }

    def ledger_by_role(rows: torch.Tensor) -> dict[str, Any]:
        """The discounted reward ledger (``team_env.LEDGER``: goal reward,
        shaping, and the touchdown, floor and robot-contact charges, each
        tick discounted to the episode's start) of the lead attacker, its
        teammate and the two defenders, summed over episodes ``rows`` (all
        with a lead attacker; the defenders' over both robots), with
        ``net`` = goal + shaping - charges: whether defending pays."""

        lead = episodes["lead_robot"][rows]
        index = torch.arange(int(rows.numel()))
        defenders = 2 * (1 - lead // 2)
        ledger: dict[str, Any] = {"episodes": int(rows.numel())}
        for role, slots in (("lead", (lead,)), ("teammate", (lead ^ 1,)), ("defenders", (defenders, defenders + 1))):
            sums = {
                name: float(sum(episodes[f"ledger_{name}"][rows][index, slot].double().sum() for slot in slots))
                for name in LEDGER
            }
            sums["net"] = (
                sums["goal"] + sums["shaping"] - sums["touchdown_charge"] - sums["floor_charge"]
                - sums["contact_charge"]
            )
            ledger[role] = sums
        return ledger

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
        # Mean base speed of each robot over the episode; statue robots
        # (off-ball robots idling) pull the slowest robot's toward 0.
        seconds = episodes["episode_steps"][rows].float().clamp(min=1.0)[:, None] * step_dt
        speed = episodes["travel_m"][rows] / seconds
        part["speed_per_robot"] = float(speed.mean())
        part["slowest_robot_speed"] = float(speed.amin(dim=1).mean())
        # What the stock motion penalties (not in the reward) would have
        # charged per robot-second: rises with harsh, jittery gaits.
        part["motion_cost_per_second"] = float((episodes["motion_cost"][rows] / seconds).mean())
        # Share of each robot's time with a part other than its feet on the
        # floor, and how often per episode one touched down (both charged).
        part["floor_share"] = float((episodes["floor_seconds"][rows] / seconds).mean())
        part["floor_touchdowns_per_robot"] = float(episodes["floor_touchdowns"][rows].float().mean())
        # Share of the robots' time touching a teammate and touching an
        # opponent, pooled: robot-seconds in touch over robot-seconds played
        # (a 1 s episode without contact and a 20 s one with 0.4 s per robot
        # are 0.4 / 21 = 1.90%).  The sums are logged too, so that windows of
        # several iterations pool the same way (``tune_team.contact_shares``).
        # The ``*_episode_mean`` shares are the old statistic, the mean of
        # each robot-episode's own share, which weighs a 1 s episode like a
        # 20 s one (1.00% in that example).
        robot_seconds = episodes["episode_steps"][rows].float().clamp(min=1.0) * step_dt * NUM_ROBOTS
        part["robot_seconds"] = float(robot_seconds.sum())
        for kind_of_robot in ("teammate", "opponent"):
            contact = episodes[f"{kind_of_robot}_contact_seconds"][rows]
            part[f"{kind_of_robot}_contact_robot_seconds"] = float(contact.sum())
            part[f"{kind_of_robot}_contact_share"] = float(contact.sum()) / part["robot_seconds"]
            part[f"{kind_of_robot}_contact_share_episode_mean"] = float((contact / seconds).mean())
        part["robot_touches_per_robot"] = float(episodes["robot_touches"][rows].float().mean())
        if index == SELFPLAY:
            # Attack episodes (an ADR start) and defense episodes (the same,
            # with the defenders near goal) are reported apart.
            advantaged = episodes["advantaged_team"][rows]
            defense = episodes["defense"][rows]
            scored = torch.where(advantaged == RED, episodes["red_goal"][rows], episodes["blue_goal"][rows])
            conceded = torch.where(advantaged == RED, episodes["blue_goal"][rows], episodes["red_goal"][rows])
            part["defense_share"] = float(defense.float().mean())
            knob = (advantaged >= 0) & ~defense
            if bool(knob.any()):
                part["advantaged_goal"] = float(scored[knob].float().mean())
                part["advantaged_conceded"] = float(conceded[knob].float().mean())
                part["speed_by_role"] = speed_by_role(torch.nonzero(rows).flatten()[knob])
            if bool(defense.any()):
                part["defense_conceded"] = float(scored[defense].float().mean())
                part["defense_speed_by_role"] = speed_by_role(torch.nonzero(rows).flatten()[defense])
            # Defense probes: the attack, from its scoring band, did not score.
            on_defense = episodes["probe_knob"][rows] == DEFENSE
            if bool(on_defense.any()):
                part["defense_probe_success"] = float((~scored[on_defense]).float().mean())
            # What each role earned and paid, in attack and in defense episodes.
            if "ledger_goal" in episodes:
                selfplay_rows = torch.nonzero(rows).flatten()
                part["ledger"] = {
                    label: ledger_by_role(selfplay_rows[keep])
                    for label, keep in (("attack", knob), ("defense", defense))
                    if bool(keep.any())
                }
        if index == PROBE:
            part["success"] = part["red_goal"]
        if index == EVAL:
            score = 0.5 + 0.5 * episodes["red_goal"][rows].float() - 0.5 * episodes["blue_goal"][rows].float()
            difficulty = episodes["eval_difficulty"][rows]
            part["by_difficulty"] = {
                f"{float(value):g}": {
                    "episodes": int((difficulty == value).sum()),
                    "score": float(score[difficulty == value].mean()),
                    "win": float(episodes["red_goal"][rows][difficulty == value].float().mean()),
                    "loss": float(episodes["blue_goal"][rows][difficulty == value].float().mean()),
                }
                for value in difficulty.unique().tolist()
            }
        summary[name] = part
    return summary


def run(args: argparse.Namespace) -> int:
    import torch
    import torch.distributed as dist
    from rsl_rl.runners import OnPolicyRunner
    from tensordict import TensorDict

    from isaaclab.envs import ManagerBasedRLEnv

    from . import timing
    from .config import DIRECT_JOINT_TRAINING, POLICY_OBSERVATION_DIM
    from .league import BestPolicyGate, MatchRecord
    from .regularized_ppo import RegularizedPPO, magnet_coefficient
    from .runtime import policy_module, prepare_output_directory, runner_config
    from .shaping import PotentialShaping, ShapingWeights
    from .team_adr import EVAL, MATCH, TeamADR, parse_lead_stages
    from .team_env import SINGLE_ROBOT_OPPONENT_COLUMNS, TEAM_OBSERVATION_DIM, TICK_HZ, TeamSoccerEnv
    from .team_env_cfg import team_soccer_env_cfg

    if str(args.device).startswith("cuda") and torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        # Keep tiny CPU ops (ADR start sampler, metrics) single-threaded to avoid
        # 16-64 core OpenMP thread-pool spin-up stalls on large Xeon nodes.
        if os.environ.get("ROBOT_SOCCER_CPU_THREADS", "1") != "0":
            torch.set_num_threads(int(os.environ.get("ROBOT_SOCCER_CPU_THREADS", "1")))

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", str(world_size)))
    is_main = rank == 0
    dist_backend = ""
    if world_size > 1:
        gpu_count = torch.cuda.device_count() if str(args.device).startswith("cuda") else 0
        # Use NCCL when each local worker owns a distinct GPU; use Gloo when
        # multiple workers share a GPU (e.g., via CUDA MPS to fill PhysX SM gaps).
        if gpu_count >= local_world_size and str(args.device).startswith("cuda"):
            dist_backend = "nccl"
            torch.cuda.set_device(local_rank)
        else:
            dist_backend = "gloo"
            if str(args.device).startswith("cuda") and torch.cuda.is_available():
                torch.cuda.set_device(torch.device(args.device))
        if not dist.is_initialized():
            dist.init_process_group(backend=dist_backend)

    if TICK_HZ % args.policy_hz:
        raise ValueError(f"--policy-hz must divide the {TICK_HZ} Hz tick rate")
    ticks = TICK_HZ // args.policy_hz
    settings = dataclasses.replace(
        DIRECT_JOINT_TRAINING,
        **{name: getattr(args, name) for name in DEFAULTS},
        steps_per_env=args.steps_per_env,
        iterations=args.iterations,
        checkpoint_interval=args.checkpoint_interval,
    )
    settings = dataclasses.replace(settings, gamma=args.gamma**ticks, lam=args.lam**ticks)
    total_num_envs = args.num_envs
    total_versus = total_num_envs // 4 if args.num_versus_best_envs is None else args.num_versus_best_envs
    total_eval = total_num_envs // 4 if args.num_eval_envs is None else args.num_eval_envs
    total_selfplay = total_num_envs - total_versus - total_eval
    if world_size > 1:
        if any(v % world_size != 0 for v in (total_num_envs, total_versus, total_eval, total_selfplay)):
            raise ValueError(f"num_envs/versus/eval/selfplay must be divisible by WORLD_SIZE={world_size}")
    num_envs = total_num_envs // world_size
    versus = total_versus // world_size
    eval_envs = total_eval // world_size
    selfplay = total_selfplay // world_size
    if min(versus, selfplay, eval_envs) < 1:
        raise ValueError("every kind of slot needs at least one environment")
    if args.eval_lag_iterations % args.snapshot_interval:
        raise ValueError("--eval-lag-iterations must be a multiple of --snapshot-interval")
    learner_rows = 4 * selfplay + 2 * (versus + eval_envs)
    if learner_rows % settings.num_mini_batches:
        raise ValueError("learner rows must divide into the mini-batches")
    output = prepare_output_directory(args.output_dir) if is_main else args.output_dir
    from .gpu_heartbeat import start_if_wanted

    heartbeat = start_if_wanted(args.gpu_heartbeat and is_main, args.device)
    local_seed = int(args.seed) + rank * 10007

    adr = TeamADR(
        num_envs=num_envs,
        num_versus_best_envs=versus,
        num_eval_envs=eval_envs,
        design=args.adr_design,
        defense_share=args.defense_share,
        probe_share=args.adr_probe_share,
        buffer_size=args.adr_buffer_size,
        low_threshold=args.adr_low_threshold,
        high_threshold=args.adr_high_threshold,
        seed=local_seed,
        lead_stages=parse_lead_stages(args.lead_stages),
        placement_retries=args.placement_retries,
        defense_trigger_m=args.defense_trigger_m,
    )
    gate = BestPolicyGate(window=args.gate_window, threshold=args.gate_threshold)
    evaluation = MatchRecord(kind=EVAL, window=args.eval_window, current_opponent_only=False)
    resumed: Mapping[str, Any] | None = None
    if args.resume is not None:
        resumed = torch.load(args.resume, map_location="cpu", weights_only=True)
        adr.load_state_dict(resumed["adr_state"])
        gate.load_state_dict(resumed["gate_state"])
        evaluation.load_state_dict(resumed["eval_state"])
    first_iteration = 1 if resumed is None else int(resumed["iter"]) + 1

    import inspect

    cfg_kwargs: dict[str, Any] = dict(control=args.control, num_envs=num_envs, seed=local_seed, device=args.device)
    cfg_params = inspect.signature(team_soccer_env_cfg).parameters
    if "full_sensors" in cfg_params:
        cfg_kwargs["full_sensors"] = bool(getattr(args, "full_sensors", False))
    if "fast_physx" in cfg_params:
        cfg_kwargs["fast_physx"] = bool(getattr(args, "fast_physx", True))
    if "simplify_colliders" in cfg_params:
        cfg_kwargs["simplify_colliders"] = bool(getattr(args, "simplify_colliders", True))
    if "solver_type" in cfg_params:
        cfg_kwargs["solver_type"] = 0 if getattr(args, "physx_solver", "tgs") == "pgs" else 1
    scene = ManagerBasedRLEnv(cfg=team_soccer_env_cfg(**cfg_kwargs))
    use_compile = bool(getattr(args, "compile", True))
    use_bf16 = bool(getattr(args, "bf16", False))
    defer_export = bool(getattr(args, "defer_episode_export", True))
    env = TeamSoccerEnv(
        scene=scene,
        reset_sampler=adr,
        shaping=PotentialShaping(ShapingWeights(), gamma=args.gamma),
        floor_contact_penalty=args.floor_contact_penalty,
        floor_contact_penalty_per_second=args.floor_contact_penalty_per_second,
        robot_contact_penalty_per_second=args.robot_contact_penalty_per_second,
        robot_contact_doubling_seconds=args.robot_contact_doubling_seconds,
        use_compile=use_compile,
        defer_episode_export=defer_export,
        defer_finite_checks=True,
    )
    device = env.device
    best_rows = slice(selfplay, selfplay + versus)
    eval_rows = slice(selfplay + versus, num_envs)
    pool_paths: list[Path] = list(args.opponent_pool) if args.opponent_pool else []
    if pool_paths:
        if not (0.0 < args.opponent_pool_share < 1.0):
            raise ValueError("--opponent-pool-share must be strictly between 0 and 1")
        pool_envs = max(len(pool_paths), min(versus - 1, int(round(versus * args.opponent_pool_share))))
        best_only = versus - pool_envs
    else:
        pool_envs = 0
        best_only = versus
    best_only_rows = slice(selfplay, selfplay + best_only)

    def learner(value: torch.Tensor) -> torch.Tensor:
        """Rows the learning policy plays: every robot of the self-play
        environments, then red in the versus-best and evaluation environments."""

        tail = value.shape[2:]
        return torch.cat((value[:selfplay].reshape(-1, *tail), value[selfplay:, :2].reshape(-1, *tail)))

    def blue(value: torch.Tensor, rows: slice) -> TensorDict:
        observation = value[rows, 2:].reshape(-1, *value.shape[2:])
        return TensorDict({"policy": observation}, batch_size=[observation.shape[0]], device=device)

    frozen = None
    if args.eval_checkpoint is not None:
        frozen, frozen_inputs = frozen_actor(args.eval_checkpoint, args.device)
        if frozen_inputs not in (POLICY_OBSERVATION_DIM, TEAM_OBSERVATION_DIM):
            raise ValueError(f"evaluation checkpoint reads {frozen_inputs} features")

    def frozen_every_tick(action: torch.Tensor, value: torch.Tensor) -> None:
        """Blue's actions in the evaluation slots against a frozen checkpoint:
        its mean action, every tick (``step_held``)."""

        observation = value[eval_rows, 2:, :frozen_inputs].reshape(-1, frozen_inputs)
        if frozen_inputs == POLICY_OBSERVATION_DIM:
            observation = observation.clone()
            observation[:, SINGLE_ROBOT_OPPONENT_COLUMNS] = 0.0
        action[eval_rows, 2:] = frozen(observation).reshape(eval_envs, 2, 12)

    class LearnerView:
        """What the RSL-RL runner sees: the learner's rows."""

        num_actions = 12

        def __init__(self) -> None:
            self.num_envs = learner_rows
            self.device = device

        def get_observations(self) -> TensorDict:
            return TensorDict({"policy": learner(env.observation)}, batch_size=[learner_rows], device=device)

    torch.manual_seed(local_seed)
    # Hide torchrun env vars while constructing RSL-RL's OnPolicyRunner so it
    # does not reject multiple DDP workers sharing one GPU; RegularizedPPO
    # handles both single-GPU (gloo) and multi-GPU (nccl) DDP directly.
    _saved_dist_env = {k: os.environ.pop(k) for k in ("WORLD_SIZE", "RANK", "LOCAL_RANK") if k in os.environ}
    try:
        runner = OnPolicyRunner(
            LearnerView(),
            runner_config(
                settings=settings,
                device=args.device,
                iterations=args.iterations,
                num_steps=args.steps_per_env,
                seed=local_seed,
            ),
            log_dir=None,
            device=args.device,
        )
    finally:
        os.environ.update(_saved_dist_env)
    algorithm = RegularizedPPO.adopt(
        runner.alg,
        past_kl_coef=args.past_kl_coef,
        magnet_std=args.magnet_std,
        use_compile=use_compile,
        use_bf16=use_bf16,
        world_size=world_size,
        dist_backend=dist_backend,
    )
    policy = policy_module(runner)
    optimizer = algorithm.optimizer
    best = copy.deepcopy(policy)
    lagged = copy.deepcopy(policy)

    def acting_state() -> dict[str, torch.Tensor]:
        """What a frozen opponent needs to act: the actor and its noise."""

        return {
            name: value.detach().cpu().clone()
            for name, value in policy.state_dict().items()
            if name.startswith("actor.") or name == "std"
        }

    # Lagged snapshots by iteration, oldest first; the oldest is the reference.
    snapshots: dict[int, dict[str, torch.Tensor]]
    if resumed is not None:
        policy.load_state_dict(resumed["model_state_dict"])
        optimizer.load_state_dict(resumed["optimizer_state_dict"])
        best.load_state_dict(resumed["best_state_dict"])
        snapshots = {int(key): value for key, value in resumed["eval_snapshots"].items()}
    else:
        best.load_state_dict(policy.state_dict())
        snapshots = {0: acting_state()}
    lagged.load_state_dict(snapshots[adr.eval_opponent], strict=False)
    pool_slices: list[tuple[Any, slice]] = []
    if pool_paths:
        base_size, rem = divmod(pool_envs, len(pool_paths))
        cursor = selfplay + best_only
        for idx, ppath in enumerate(pool_paths):
            width = base_size + (1 if idx < rem else 0)
            peer = copy.deepcopy(policy)
            peer.load_state_dict(torch.load(ppath, map_location=device, weights_only=True)["model_state_dict"])
            peer.eval()
            pool_slices.append((peer, slice(cursor, cursor + width)))
            cursor += width
    best.eval()
    lagged.eval()
    policy.train()

    if world_size > 1:
        # Ensure identical initial weights across all DDP workers.
        init_states = [
            {k: v.detach().cpu() for k, v in policy.state_dict().items()} if is_main else None,
            {k: v.detach().cpu() for k, v in best.state_dict().items()} if is_main else None,
            {k: v.detach().cpu() for k, v in lagged.state_dict().items()} if is_main else None,
        ]
        dist.broadcast_object_list(init_states, src=0)
        if not is_main:
            policy.load_state_dict(init_states[0])
            best.load_state_dict(init_states[1])
            lagged.load_state_dict(init_states[2])

    def save_best(generation: int) -> None:
        if not is_main:
            return
        torch.save(
            {"model_state_dict": best.state_dict(), "generation": generation},
            output / f"best_generation_{generation:04d}.pt",
        )

    if resumed is None and is_main:
        save_best(gate.generation)
    if is_main:
        _write_json(
            output / "run_info.json",
            {
                "arguments": {name: str(value) for name, value in vars(args).items()},
                "first_iteration": first_iteration,
                "ppo_settings": dataclasses.asdict(settings),
                "world_size": world_size,
                "dist_backend": dist_backend,
                "selfplay_envs": total_selfplay,
                "versus_best_envs": total_versus,
                "best_only_envs": best_only * world_size,
                "opponent_pool_envs": pool_envs * world_size,
                "opponent_pool": [str(p) for p in pool_paths],
                "eval_envs": total_eval,
                "control": args.control,
                "policy_hz": args.policy_hz,
                "ticks_per_decision": ticks,
                "adr_design": args.adr_design,
                "defense_share": args.defense_share,
                "floor_contact_penalty": args.floor_contact_penalty,
                "floor_contact_penalty_per_second": args.floor_contact_penalty_per_second,
                "robot_contact_penalty_per_second": args.robot_contact_penalty_per_second,
                "robot_contact_doubling_seconds": args.robot_contact_doubling_seconds,
                "eval_reference": (
                    f"learner {args.eval_lag_iterations} iterations earlier"
                    if frozen is None
                    else f"frozen {args.eval_checkpoint}"
                ),
                "learner_rows": learner_rows * world_size,
                "observation_dim": TEAM_OBSERVATION_DIM,
                "gpu_heartbeat": heartbeat is not None,
            },
        )
    metrics_file = (output / "metrics.jsonl").open("a", encoding="utf-8", newline="\n") if is_main else None

    def checkpoint(iteration: int) -> None:
        path = output / f"model_iteration_{iteration:05d}.pt"
        temporary = path.with_suffix(".tmp")
        torch.save(
            {
                "model_state_dict": policy.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_state_dict": best.state_dict(),
                "eval_snapshots": snapshots,
                "iter": iteration,
                "adr_state": adr.state_dict(),
                "gate_state": gate.state_dict(),
                "eval_state": evaluation.state_dict(),
                "infos": {"observation_dim": TEAM_OBSERVATION_DIM},
            },
            temporary,
        )
        temporary.replace(path)

    fast_rollout = bool(getattr(algorithm, "_fast_scalar_gaussian", False))
    compile_opps = use_compile and device.type == "cuda" and os.environ.get("ROBOT_SOCCER_COMPILE", "1") != "0"

    def _make_sample_actor(mod: Any) -> Any:
        actor = mod.actor
        std_p = mod.std
        use_amp = use_bf16 and device.type == "cuda"

        def _sample(obs: torch.Tensor) -> torch.Tensor:
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    mean = actor(obs).float()
            else:
                mean = actor(obs)
            return mean + torch.randn_like(mean) * std_p

        return torch.compile(_sample, mode="default") if (fast_rollout and compile_opps) else _sample

    best_sample_fn = _make_sample_actor(best)
    lagged_sample_fn = _make_sample_actor(lagged)
    peer_fns = [(_make_sample_actor(peer), peer_rows) for peer, peer_rows in pool_slices]

    with torch.inference_mode():
        obs_tensor = learner(env.observation)
    observation = TensorDict({"policy": obs_tensor}, batch_size=[learner_rows], device=device)
    action = torch.empty(num_envs, 4, 12, device=device)
    previous_robot_positions: torch.Tensor | None = None
    last_iteration = args.iterations
    training_started = time.monotonic()

    def _record_episodes(episodes: dict[str, torch.Tensor]) -> None:
        batches.append(episodes)
        adr.record(episodes)
        if pool_slices and "env_id" in episodes:
            keep = episodes["env_id"] < (selfplay + best_only)
            if bool(keep.any()):
                gate.record({k: v[keep] for k, v in episodes.items()})
        else:
            gate.record(episodes)
        evaluation.record(episodes)

    try:
        for iteration in range(first_iteration, args.iterations + 1):
            algorithm.magnet_coef = magnet_coefficient(iteration, args.magnet_kl_base, args.magnet_kl_power)
            batches: list[dict[str, torch.Tensor]] = []
            started = time.perf_counter()
            with torch.inference_mode():
                for _ in range(args.steps_per_env):
                    with timing.section("act.learner"):
                        if fast_rollout:
                            learner_action = algorithm.fast_act(obs_tensor)
                        else:
                            learner_action = algorithm.act(observation)
                    action[:selfplay] = learner_action[: 4 * selfplay].reshape(selfplay, 4, 12)
                    action[selfplay:, :2] = learner_action[4 * selfplay:].reshape(versus + eval_envs, 2, 12)
                    with timing.section("act.blue"):
                        if fast_rollout:
                            b_obs = env.observation[best_only_rows, 2:].reshape(-1, TEAM_OBSERVATION_DIM)
                            action[best_only_rows, 2:] = best_sample_fn(b_obs).reshape(best_only, 2, 12)
                            for p_fn, peer_rows in peer_fns:
                                p_obs = env.observation[peer_rows, 2:].reshape(-1, TEAM_OBSERVATION_DIM)
                                action[peer_rows, 2:] = p_fn(p_obs).reshape(peer_rows.stop - peer_rows.start, 2, 12)
                            if frozen is None:
                                e_obs = env.observation[eval_rows, 2:].reshape(-1, TEAM_OBSERVATION_DIM)
                                action[eval_rows, 2:] = lagged_sample_fn(e_obs).reshape(eval_envs, 2, 12)
                        else:
                            action[best_only_rows, 2:] = best.act(blue(env.observation, best_only_rows)).reshape(best_only, 2, 12)
                            for peer, peer_rows in pool_slices:
                                action[peer_rows, 2:] = peer.act(blue(env.observation, peer_rows)).reshape(
                                    peer_rows.stop - peer_rows.start, 2, 12
                                )
                            if frozen is None:
                                action[eval_rows, 2:] = lagged.act(blue(env.observation, eval_rows)).reshape(eval_envs, 2, 12)
                    _env_section = timing.section("env.step_held")
                    _env_section.__enter__()
                    next_observation, reward, done, records = env.step_held(
                        action,
                        ticks=ticks,
                        tick_gamma=args.gamma,
                        every_tick=None if frozen is None else frozen_every_tick,
                    )
                    _env_section.__exit__(None, None, None)
                    obs_tensor = learner(next_observation)
                    row_done = learner(done[:, None].expand(num_envs, 4))
                    with timing.section("ppo.store"):
                        if fast_rollout:
                            algorithm.fast_store(learner(reward), row_done)
                        else:
                            observation = TensorDict({"policy": obs_tensor}, batch_size=[learner_rows], device=device)
                            algorithm.process_env_step(observation, learner(reward), row_done, {})
                    if records:
                        with timing.section("records"):
                            for episodes in records:
                                if world_size == 1:
                                    _record_episodes(episodes)
                                else:
                                    batches.append(episodes)
            env.check_finite()
            if env.defer_episode_export:
                with timing.section("records"):
                    drained = env.drain_episodes()
                    if drained:
                        if world_size == 1:
                            _record_episodes(drained)
                        else:
                            batches.append(drained)
            if world_size > 1:
                local_ep = (
                    {name: torch.cat([batch[name] for batch in batches]) for name in batches[0]} if batches else {}
                )
                gathered_ep: list[dict[str, torch.Tensor]] | None = [None] * world_size if is_main else None  # type: ignore[list-item]
                dist.gather_object(local_ep, gathered_ep, dst=0)
                batches = []
                if is_main:
                    assert gathered_ep is not None
                    nonempty = [ep for ep in gathered_ep if ep]
                    if nonempty:
                        merged = {name: torch.cat([ep[name] for ep in nonempty]) for name in nonempty[0]}
                        _record_episodes(merged)
            rollout_seconds = time.perf_counter() - started
            # A PhysX failure (out of GPU memory: "Scene state is corrupted")
            # does not raise; the scene just stops updating and training goes
            # on with frozen data.  No robot anywhere moving over a whole
            # rollout only happens then.
            if env._fast_substep is not None:
                robot_positions = env._root_pos_w
            else:
                robot_positions = torch.stack([robot.data.root_pos_w for robot in env.robots])
            if previous_robot_positions is not None and torch.equal(robot_positions, previous_robot_positions):
                raise RuntimeError("no robot moved during the rollout: the physics stopped (PhysX failure?)")
            previous_robot_positions = robot_positions.clone()
            # Promote the weights that played the qualifying matches: the
            # rollout's policy, before this iteration's update changes it.
            promoted = False
            if is_main and gate.ready():
                best.load_state_dict(policy.state_dict())
                generation = gate.promote()
                adr.new_opponent(generation)
                save_best(generation)
                promoted = True
            if world_size > 1:
                sync_pkg: list[Any] = [
                    (
                        adr._ranges.clone(),
                        adr._revision.clone(),
                        adr.lead_stage,
                        adr.opponent_generation,
                        adr.eval_opponent,
                        adr._attempts.clone(),
                        adr._scored.clone(),
                        promoted,
                    )
                    if is_main
                    else None
                ]
                dist.broadcast_object_list(sync_pkg, src=0)
                if not is_main:
                    r_t, rev_t, l_st, opp_g, ev_opp, att_t, sc_t, promoted = sync_pkg[0]
                    adr._ranges.copy_(r_t)
                    adr._revision.copy_(rev_t)
                    adr.lead_stage = l_st
                    adr.opponent_generation = opp_g
                    adr.eval_opponent = ev_opp
                    adr._attempts.copy_(att_t)
                    adr._scored.copy_(sc_t)
                    if promoted:
                        best.load_state_dict(policy.state_dict())
            update_started = time.perf_counter()
            with torch.no_grad():
                if fast_rollout:
                    algorithm.fast_compute_returns(obs_tensor)
                else:
                    algorithm.compute_returns(observation)
            losses = algorithm.update()
            for value in losses.values():
                if not math.isfinite(float(value)):
                    raise RuntimeError(f"non-finite PPO loss: {losses}")
            update_seconds = time.perf_counter() - update_started

            lagged_sync_state: dict[str, torch.Tensor] | None = None
            if is_main and frozen is None and iteration % args.snapshot_interval == 0:
                snapshots[iteration] = acting_state()
                target = max(0, iteration - args.eval_lag_iterations)
                if target != adr.eval_opponent and target in snapshots:
                    lagged.load_state_dict(snapshots[target], strict=False)
                    lagged_sync_state = snapshots[target]
                    adr.eval_opponent = target
                    evaluation.set_opponent(target, clear=False)
                snapshots = {key: value for key, value in snapshots.items() if key >= adr.eval_opponent}
            if world_size > 1 and frozen is None and iteration % args.snapshot_interval == 0:
                ls_pkg: list[Any] = [(adr.eval_opponent, lagged_sync_state) if is_main else None]
                dist.broadcast_object_list(ls_pkg, src=0)
                if not is_main:
                    ev_opp, l_state = ls_pkg[0]
                    adr.eval_opponent = ev_opp
                    if l_state is not None:
                        lagged.load_state_dict(l_state, strict=False)

            out_of_time = (
                args.max_train_seconds is not None and time.monotonic() - training_started >= args.max_train_seconds
            )
            if world_size > 1:
                oot_pkg: list[Any] = [out_of_time if is_main else None]
                dist.broadcast_object_list(oot_pkg, src=0)
                out_of_time = bool(oot_pkg[0])

            if is_main:
                episodes_all = (
                    {name: torch.cat([batch[name] for batch in batches]) for name in batches[0]} if batches else {}
                )
                record: dict[str, Any] = {
                    "iteration": iteration,
                    "summary": summarize(episodes_all, env.step_dt),
                    "adr": adr.take_period_metrics(),
                    "gate": gate.take_period_metrics(),
                    **(
                        {
                            "pool_match_score": float(
                                (0.5 + 0.5 * episodes_all["red_goal"][pm].float() - 0.5 * episodes_all["blue_goal"][pm].float()).mean()
                            )
                            if bool((pm := (episodes_all["env_id"] >= selfplay + best_only) & (episodes_all["env_id"] < selfplay + versus) & (episodes_all["kind"] == MATCH)).any())
                            else None
                        }
                        if pool_slices and episodes_all and "env_id" in episodes_all
                        else {}
                    ),
                    "eval": evaluation.take_period_metrics(),
                    "promoted": promoted,
                    "losses": {name: float(value) for name, value in losses.items()},
                    "magnet_coef": algorithm.magnet_coef,
                    "learning_rate": float(algorithm.learning_rate),
                    "action_std": float(policy.std.mean()),
                    "blowup_guards": {"observation_clips": env.observation_clips},
                    "timing": {
                        "rollout_seconds": rollout_seconds,
                        "update_seconds": update_seconds,
                        "robot_steps_per_second": total_num_envs * 4 * args.steps_per_env * ticks
                        / (rollout_seconds + update_seconds),
                        **({"sections": timing.take()} if timing.ENABLED else {}),
                    },
                }
                assert metrics_file is not None
                metrics_file.write(json.dumps(record, sort_keys=True) + "\n")
                metrics_file.flush()
                if iteration % args.checkpoint_interval == 0 or iteration == args.iterations or out_of_time:
                    checkpoint(iteration)
                summary = record["summary"]
                ranges = " ".join(
                    f"{name}=[{values['low']:.2f},{values['high']:.2f}]" for name, values in record["adr"]["knobs"].items()
                )

                def score(value: float | None) -> str:
                    return "nan" if value is None else f"{value:.3f}"

                print(
                    f"iteration={iteration} episodes={summary['episodes']} "
                    f"selfplay_goal={summary.get('selfplay', {}).get('advantaged_goal', float('nan')):.3f} "
                    f"probe_success={summary.get('probe', {}).get('success', float('nan')):.3f} "
                    f"slowest_speed={summary.get('selfplay', {}).get('slowest_robot_speed', float('nan')):.2f} "
                    f"floor_share={summary.get('selfplay', {}).get('floor_share', float('nan')):.2f} "
                    f"mate_touch={summary.get('selfplay', {}).get('teammate_contact_share', float('nan')):.2f} "
                    f"opp_touch={summary.get('selfplay', {}).get('opponent_contact_share', float('nan')):.2f} "
                    f"defense_success={summary.get('selfplay', {}).get('defense_probe_success', float('nan')):.3f} "
                    f"eval={score(record['eval']['window_score'])} "
                    f"generation={gate.generation} best_window={score(record['gate']['window_score'])} "
                    f"std={record['action_std']:.3f} {ranges} "
                    f"sps={record['timing']['robot_steps_per_second']:.0f}" + (" PROMOTED" if promoted else ""),
                    flush=True,
                )
            elif timing.ENABLED:
                timing.take()
            if out_of_time:
                last_iteration = iteration
                break
    finally:
        if metrics_file is not None:
            metrics_file.close()
        if world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()
    if is_main:
        _write_json(output / "training_summary.json", {"status": "COMPLETE", "last_iteration": last_iteration})
        print(f"training=complete output={output}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args(argv)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1 and str(args.device).startswith("cuda"):
        vis = [x for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip()]
        if len(vis) > 1:
            args.device = f"cuda:{local_rank % len(vis)}"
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
