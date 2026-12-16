"""Direct stochastic self-play in all slots. The reset labels still identify
ordinary ADR, probes/matches and fixed-difficulty starts. Matched retains
the legacy learner mask by role. Full trains on all four robots.
"""

from __future__ import annotations

import argparse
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
    parser.add_argument("--variant", choices=("A", "B", "C"), required=True)
    parser.add_argument("--resume", type=Path, help="continue the 2v2 run that wrote this checkpoint")
    parser.add_argument("--control", choices=("position", "velocity"), default="position")
    parser.add_argument("--rows", choices=("matched", "full"), required=True)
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
    parser.add_argument("--adr-buffer-size", type=int, default=64)
    parser.add_argument("--adr-low-threshold", type=float, default=0.2)
    parser.add_argument("--adr-high-threshold", type=float, default=0.4)
    parser.add_argument("--adr-probe-share", type=float, default=0.5, help="share of versus-best episodes that probe")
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
            red = episodes["advantaged_team"][rows] == RED
            part["red_attacks"] = int(red.sum())
            part["success"] = float(torch.where(red, episodes["red_goal"][rows], episodes["blue_goal"][rows]).float().mean())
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
    from rsl_rl.runners import OnPolicyRunner
    from tensordict import TensorDict

    from isaaclab.envs import ManagerBasedRLEnv

    from . import timing
    from .config import DIRECT_JOINT_TRAINING
    from .regularized_ppo import RegularizedPPO, magnet_coefficient
    from .runtime import policy_module, prepare_output_directory, runner_config
    from .shaping import PotentialShaping, ShapingWeights
    from .team_adr import TeamADR
    from .team_env import TEAM_OBSERVATION_DIM, TICK_HZ, TeamSoccerEnv
    from .team_env_cfg import team_soccer_env_cfg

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
    num_envs = args.num_envs
    versus = num_envs // 4 if args.num_versus_best_envs is None else args.num_versus_best_envs
    eval_envs = num_envs // 4 if args.num_eval_envs is None else args.num_eval_envs
    selfplay = num_envs - versus - eval_envs
    if min(versus, selfplay, eval_envs) < 1:
        raise ValueError("every kind of slot needs at least one environment")
    full = args.rows == "full"
    learner_rows = 4 * num_envs if full else 4 * selfplay + 2 * (versus + eval_envs)
    if learner_rows % settings.num_mini_batches:
        raise ValueError("learner rows must divide into the mini-batches")
    output = prepare_output_directory(args.output_dir)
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
        seed=args.seed,
    )
    # Swap colors in a seeded half of the probe/match slots. Preserve
    # the physical start, side of attack and PPO row selection by role.
    adr.swap_slots = torch.zeros(num_envs, dtype=torch.bool)
    perm = torch.randperm(versus, generator=torch.Generator().manual_seed(args.seed + 171))
    adr.swap_slots[selfplay + perm[:versus // 2]] = True
    resumed: Mapping[str, Any] | None = None
    if args.resume is not None:
        resumed = torch.load(args.resume, map_location="cpu", weights_only=True)
        assert resumed["rows"] == "matched" and resumed["seed"] == args.seed
        assert (resumed["iter"] == 4000 and "variant" not in resumed) or (
            resumed["iter"] > 4000 and resumed["variant"] == args.variant
        )
        if args.variant == "C":
            adr.enable_wall(args.seed)
            assert ("wall_rng" in resumed["adr_state"]) == (resumed["iter"] > 4000)
        adr.load_state_dict(resumed["adr_state"])
        if "rows" not in resumed:
            # Preserve ranges and revisions. Do not score probes partly against old opponents.
            adr.new_opponent(0)
            adr.eval_opponent = 0
        else:
            assert resumed["rows"] == args.rows and resumed["seed"] == args.seed
    assert resumed is not None and 4000 < args.iterations <= 12000
    first_iteration = 1 if resumed is None else int(resumed["iter"]) + 1

    scene = ManagerBasedRLEnv(
        cfg=team_soccer_env_cfg(control=args.control, num_envs=num_envs, seed=args.seed, device=args.device)
    )
    env = TeamSoccerEnv(
        scene=scene,
        reset_sampler=adr,
        shaping=PotentialShaping(ShapingWeights(), gamma=args.gamma),
        floor_contact_penalty=args.floor_contact_penalty,
        floor_contact_penalty_per_second=args.floor_contact_penalty_per_second,
        robot_contact_penalty_per_second=args.robot_contact_penalty_per_second,
        robot_contact_doubling_seconds=args.robot_contact_doubling_seconds,
    )
    device = env.device
    ids = torch.arange(num_envs * 4).view(num_envs, 4)
    ids[adr.swap_slots] = ids[adr.swap_slots][:, [2, 3, 0, 1]]
    train_ids = torch.cat((ids[:selfplay].flatten(), ids[selfplay:, :2].flatten())).to(device)
    rest_ids = ids[selfplay:, 2:].flatten().to(device)
    assert torch.cat((train_ids, rest_ids)).unique().numel() == num_envs * 4

    def learner(value: torch.Tensor) -> torch.Tensor:
        flat = value.flatten(0, 1)
        return flat if full else flat.index_select(0, train_ids)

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
    algorithm = RegularizedPPO.adopt(runner.alg, past_kl_coef=args.past_kl_coef, magnet_std=args.magnet_std)
    policy = policy_module(runner)
    optimizer = algorithm.optimizer
    if resumed is not None:
        policy.load_state_dict(resumed["model_state_dict"])
        optimizer.load_state_dict(resumed["optimizer_state_dict"])
    policy.train()
    assert not policy.state_dependent_std and policy.noise_std_type == "scalar"
    _write_json(
        output / "run_info.json",
        {
            "arguments": {name: str(value) for name, value in vars(args).items()},
            "first_iteration": first_iteration,
            "ppo_settings": dataclasses.asdict(settings),
            "selfplay_envs": num_envs,
            "ordinary_adr_envs": selfplay,
            "probe_match_envs": versus,
            "fixed_difficulty_envs": eval_envs,
            "opponent_pool_envs": 0,
            "opponent_pool": [],
            "control": args.control,
            "policy_hz": args.policy_hz,
            "ticks_per_decision": ticks,
            "adr_design": args.adr_design,
            "defense_share": args.defense_share,
            "floor_contact_penalty": args.floor_contact_penalty,
            "floor_contact_penalty_per_second": args.floor_contact_penalty_per_second,
            "robot_contact_penalty_per_second": args.robot_contact_penalty_per_second,
            "robot_contact_doubling_seconds": args.robot_contact_doubling_seconds,
            "eval_reference": "current policy (practice only)",
            "learner_rows": learner_rows,
            "observation_dim": TEAM_OBSERVATION_DIM,
            "gpu_heartbeat": False,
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
                "rows": args.rows,
                "seed": args.seed,
                "iter": iteration,
                "variant": args.variant,
                "adr_state": adr.state_dict(),
                "infos": {"observation_dim": TEAM_OBSERVATION_DIM},
            },
            temporary,
        )
        temporary.replace(path)

    observation = TensorDict({"policy": learner(env.observation)}, batch_size=[learner_rows], device=device)
    previous_robot_positions: torch.Tensor | None = None
    last_iteration = args.iterations
    training_started = time.monotonic()
    try:
        for iteration in range(first_iteration, args.iterations + 1):
            if args.variant == "B":
                algorithm.magnet_std = 1.0 - 0.5 * (iteration - 4000) / 8000
            algorithm.magnet_coef = magnet_coefficient(iteration, args.magnet_kl_base, args.magnet_kl_power)
            batches: list[dict[str, torch.Tensor]] = []
            started = time.perf_counter()
            with torch.inference_mode():
                for _ in range(args.steps_per_env):
                    with timing.section("act.learner"):
                        learner_action = algorithm.act(observation)
                    if full:
                        action = learner_action.view(num_envs, 4, 12)
                    else:
                        # Query the same actor without changing the PPO distribution cache.
                        other = env.observation.flatten(0, 1).index_select(0, rest_ids)
                        mean = policy.act_inference(TensorDict({"policy": other}, batch_size=[len(other)], device=device))
                        sampled = mean + torch.randn_like(mean) * policy.std
                        flat_action = torch.empty(num_envs * 4, 12, device=device)
                        flat_action.index_copy_(0, train_ids, learner_action)
                        flat_action.index_copy_(0, rest_ids, sampled)
                        action = flat_action.view(num_envs, 4, 12)
                    _env_section = timing.section("env.step_held")
                    _env_section.__enter__()
                    next_observation, reward, done, records = env.step_held(
                        action,
                        ticks=ticks,
                        tick_gamma=args.gamma,
                        every_tick=None,
                    )
                    _env_section.__exit__(None, None, None)
                    observation = TensorDict(
                        {"policy": learner(next_observation)}, batch_size=[learner_rows], device=device
                    )
                    row_done = learner(done[:, None].expand(num_envs, 4))
                    with timing.section("ppo.store"):
                        algorithm.process_env_step(observation, learner(reward), row_done, {})
                    with timing.section("records"):
                        for episodes in records:
                            batches.append(episodes)
                            adr.record(episodes)
            rollout_seconds = time.perf_counter() - started
            # A PhysX failure (out of GPU memory: "Scene state is corrupted")
            # does not raise; the scene just stops updating and training goes
            # on with frozen data.  No robot anywhere moving over a whole
            # rollout only happens then.
            robot_positions = torch.stack([robot.data.root_pos_w for robot in env.robots])
            if previous_robot_positions is not None and torch.equal(robot_positions, previous_robot_positions):
                raise RuntimeError("no robot moved during the rollout: the physics stopped (PhysX failure?)")
            previous_robot_positions = robot_positions.clone()
            update_started = time.perf_counter()
            with torch.no_grad():
                algorithm.compute_returns(observation)
            losses = algorithm.update()
            for value in losses.values():
                if not math.isfinite(float(value)):
                    raise RuntimeError(f"non-finite PPO loss: {losses}")
            update_seconds = time.perf_counter() - update_started

            episodes_all = (
                {name: torch.cat([batch[name] for batch in batches]) for name in batches[0]} if batches else {}
            )
            record: dict[str, Any] = {
                "iteration": iteration,
                "summary": summarize(episodes_all, env.step_dt),
                "adr": adr.take_period_metrics(),
                "losses": {name: float(value) for name, value in losses.items()},
                "magnet_coef": algorithm.magnet_coef,
                "magnet_std": algorithm.magnet_std,
                "wall_resets": adr.wall_resets,
                "learning_rate": float(algorithm.learning_rate),
                "action_std": float(policy.std.mean()),
                # Robot-steps since this process started where the blow-up guard bit.
                "blowup_guards": {"observation_clips": env.observation_clips},
                "timing": {
                    "rollout_seconds": rollout_seconds,
                    "update_seconds": update_seconds,
                    # Counted in 50 Hz ticks, the physics simulated, at every --policy-hz.
                    "robot_steps_per_second": num_envs * 4 * args.steps_per_env * ticks
                    / (rollout_seconds + update_seconds),
                    **({"sections": timing.take()} if timing.ENABLED else {}),
                },
            }
            metrics_file.write(json.dumps(record, sort_keys=True) + "\n")
            metrics_file.flush()
            out_of_time = (
                args.max_train_seconds is not None and time.monotonic() - training_started >= args.max_train_seconds
            )
            if iteration % args.checkpoint_interval == 0 or iteration == args.iterations or out_of_time:
                checkpoint(iteration)
            summary = record["summary"]
            ranges = " ".join(
                f"{name}=[{values['low']:.2f},{values['high']:.2f}]" for name, values in record["adr"]["knobs"].items()
            )

            print(
                f"iteration={iteration} episodes={summary['episodes']} "
                f"selfplay_goal={summary.get('selfplay', {}).get('advantaged_goal', float('nan')):.3f} "
                f"probe_success={summary.get('probe', {}).get('success', float('nan')):.3f} "
                f"slowest_speed={summary.get('selfplay', {}).get('slowest_robot_speed', float('nan')):.2f} "
                f"floor_share={summary.get('selfplay', {}).get('floor_share', float('nan')):.2f} "
                f"mate_touch={summary.get('selfplay', {}).get('teammate_contact_share', float('nan')):.2f} "
                f"opp_touch={summary.get('selfplay', {}).get('opponent_contact_share', float('nan')):.2f} "
                f"defense_success={summary.get('selfplay', {}).get('defense_probe_success', float('nan')):.3f} "
                f"std={record['action_std']:.3f} {ranges} "
                f"sps={record['timing']['robot_steps_per_second']:.0f}",
                flush=True,
            )
            if out_of_time:
                last_iteration = iteration
                break
    finally:
        metrics_file.close()
    _write_json(output / "training_summary.json", {"status": "COMPLETE", "last_iteration": last_iteration})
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
