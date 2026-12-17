"""Held-out evaluation of 2v2 checkpoints (``robot_soccer.heldout``).

Red plays each ``--red`` checkpoint (2v2 training checkpoints or
``best_generation_*.pt``) in every ``--red-modes`` mode (``sampled``: its
mean action plus its own noise, as training plays; ``mean``: the mean
action), blue the frozen ``--blue`` checkpoint's mean action every tick.
Starts come from the held-out bank: per condition (``--conditions``:
fixed difficulties ``d0.25``, ``d0.5``, ``d1`` as in training's evaluation
slots, red attacking, ``field``, whole-field match starts, and on request
``def0.5``, ``def1``, ``def2``: defenders that far from their block spots
in front of a ball at least 2 m out, red attacking and, swapped, defending
against the frozen striker) ``--starts``
base starts drawn with seeds from ``--seed-base`` (990000, away from
training's 83001), each played as drawn and with the teams swapped.  Every
bank row has its own environment slot (conditions x 2 x starts slots), so
one Isaac launch plays the whole bank once per checkpoint and mode, slot by
slot with the same start and physics randomization; sampled actions use
noise from ``--action-seed``, the same for every checkpoint.

Red decides at ``--red-hz`` (default: the checkpoint run's ``policy_hz``
from its ``run_info.json``, else 50) and holds its action between
decisions, as in training.  Writes JSON (``--out``): per checkpoint, red
mode and condition, W/D/L, score (W + D/2)/N, timeouts, mean goal time,
falls, floor and contact shares (``heldout.summarize_condition``), overall
and by attacking team, and every start's outcome for paired comparisons.

    python scripts/heldout_eval.py --headless --control velocity \\
        --red RUN_A/model_iteration_04200.pt RUN_B/model_iteration_04200.pt \\
        --blue frozen/velocity_it17400.pt --starts 128 --out heldout.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

TICK_HZ = 50


def run_policy_hz(checkpoint: Path) -> int | None:
    info = checkpoint.parent / "run_info.json"
    if not info.exists():
        return None
    value = json.loads(info.read_text()).get("policy_hz")
    return int(value) if value is not None else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--control", choices=("position", "velocity"), default="velocity")
    parser.add_argument("--red", type=Path, nargs="+", required=True, help="2v2 checkpoints to evaluate")
    parser.add_argument("--blue", type=Path, required=True, help="frozen opponent checkpoint (mean action)")
    parser.add_argument("--red-modes", default="sampled,mean", help="comma list of sampled, mean")
    parser.add_argument(
        "--blue-mode",
        choices=("mean", "match", "sampled"),
        default="mean",
        help="blue action mode: mean (frozen reference default), match (same as red mode), or sampled",
    )
    parser.add_argument(
        "--conditions",
        default="d0.25,d0.5,d1,field",
        help="comma list of dX (fixed difficulty X), field, and defX (defense: the defenders X m from their block "
        "spots, e.g. def0.5,def1,def2; put them after the others, which keep their seeds)",
    )
    parser.add_argument("--starts", type=int, default=128, help="base starts per condition (each played twice)")
    parser.add_argument("--seed-base", type=int, default=990000, help="condition i draws its starts with seed base + i")
    parser.add_argument("--action-seed", type=int, default=991000, help="noise of sampled red actions")
    parser.add_argument("--red-hz", type=int, help="red's decisions per second (default: its run's policy_hz, else 50)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--gpu-heartbeat",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="keep a tiny kernel running beside the evaluation so the GPU never reads idle (gpu_heartbeat)",
    )
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    modes = args.red_modes.split(",")
    conditions = args.conditions.split(",")
    if any(mode not in ("sampled", "mean") for mode in modes):
        parser.error("--red-modes takes sampled and/or mean")
    app = AppLauncher(args).app

    import torch
    from isaaclab.envs import ManagerBasedRLEnv

    from robot_soccer.heldout import (
        BankSampler,
        TeamPolicy,
        checkpoint_std,
        heldout_bank,
        play,
        summarize_condition,
    )
    from robot_soccer.shaping import PotentialShaping, ShapingWeights
    from robot_soccer.team_env import TeamSoccerEnv
    from robot_soccer.team_env_cfg import team_soccer_env_cfg
    from robot_soccer.team_train import frozen_actor

    from robot_soccer.gpu_heartbeat import start_if_wanted

    start_if_wanted(args.gpu_heartbeat, args.device)
    bank = heldout_bank(conditions, args.starts, args.seed_base)
    count = int(bank.robot_xy.shape[0])
    sampler = BankSampler(bank)
    # The training scene (50 Hz ticks); its startup randomization is seeded
    # by the bank's seed, so every slot's physics is the same in every run.
    scene = ManagerBasedRLEnv(
        cfg=team_soccer_env_cfg(
            control=args.control,
            num_envs=count,
            seed=args.seed_base,
            device=args.device,
            full_sensors=True,
            fast_physx=False,
            simplify_colliders=False,
        )
    )
    env = TeamSoccerEnv(scene=scene, reset_sampler=sampler, shaping=PotentialShaping(ShapingWeights(), gamma=0.99))
    blue_actor, blue_inputs = frozen_actor(args.blue, args.device)
    blue_std = checkpoint_std(args.blue, args.device) if args.blue_mode != "mean" else None
    output: dict = {
        "blue": str(args.blue),
        "blue_mode": args.blue_mode,
        "blue_action_std_mean": float(blue_std.mean()) if blue_std is not None else None,
        "control": args.control,
        "conditions": conditions,
        "starts_per_condition": args.starts,
        "seed_base": args.seed_base,
        "action_seed": args.action_seed,
        "environments": count,
        "checkpoints": {},
    }
    for path in args.red:
        red_hz = args.red_hz or run_policy_hz(path) or TICK_HZ
        if TICK_HZ % red_hz:
            raise SystemExit(f"red decides at {red_hz} Hz, which does not divide {TICK_HZ}")
        actor, inputs = frozen_actor(path, args.device)
        std = checkpoint_std(path, args.device)
        entry: dict = {"red_hz": red_hz, "action_std_mean": float(std.mean()), "modes": {}}
        for mode in modes:
            generator = torch.Generator(device=env.device).manual_seed(args.action_seed)
            red = TeamPolicy(actor, inputs, std=std if mode == "sampled" else None, generator=generator)
            blue_mode_now = "sampled" if (args.blue_mode == "sampled" or (args.blue_mode == "match" and mode == "sampled")) else "mean"
            blue_generator = (
                torch.Generator(device=env.device).manual_seed(args.action_seed + 1)
                if blue_mode_now == "sampled"
                else None
            )
            blue = TeamPolicy(
                blue_actor,
                blue_inputs,
                std=blue_std if blue_mode_now == "sampled" else None,
                generator=blue_generator,
            )
            started = time.monotonic()
            records = play(env, sampler, red, blue, red_ticks=TICK_HZ // red_hz)
            results = {
                condition: summarize_condition(records, bank, index, env.step_dt)
                for index, condition in enumerate(conditions)
            }
            entry["modes"][mode] = results
            line = "  ".join(
                f"{condition}: W/D/L {value['all']['wins']}/{value['all']['draws']}/{value['all']['losses']}"
                f" score {value['all']['score']:.3f}"
                for condition, value in results.items()
            )
            print(f"[heldout] {path} red={mode} blue={blue_mode_now} ({time.monotonic() - started:.0f} s)  {line}", flush=True)
        output["checkpoints"][str(path)] = entry
        args.out.write_bytes((json.dumps(output, indent=2) + "\n").encode("utf-8"))
    print(f"[heldout] wrote {args.out}", flush=True)
    env.close()
    app.close()


if __name__ == "__main__":
    main()
