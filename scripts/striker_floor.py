"""Why the frozen single-robot striker ends up on the floor in 2v2 play, and
whether weight-space edits (``robot_soccer.surgery``) keep it up.

Blue plays the striker (``--striker``, mean action every tick, as in the
held-out evaluation), edited by each ``--edits`` spec (``;``-separated, e.g.
``id;gain=0.8;spring=25``), in each ``--setups`` setup:

- ``red``: red plays ``--red`` (a 2v2 checkpoint, mean action at its
  ``policy_hz``): the held-out evaluation's match-up;
- ``parked``: red stands still (zero velocity targets: the drive's spring
  holds the standing pose), so the strikers only meet each other;
- ``solo``: red and the second striker (robot 3) stand still: one striker
  alone among three standing robots.

Starts are the held-out bank's (``--conditions``, ``--starts`` base starts,
each as drawn and swapped).  Per edit, setup and condition it writes the
held-out summary (``heldout.summarize_condition``), and per robot over the
ticks of each slot's first episode: floor share and which rule put it there
(tilted past 60 degrees, or the base, a knee, a hip/thigh or the head
below its height: ``team_env.FLOOR_LINK_HEIGHT_M``), falls (touchdowns), the
time of the first one, whether it got up again, and whether it had touched
its teammate or an opponent in the half second before it went down.
Edited policies are saved under ``--save-dir`` (``surgery.save_actor``).

    python scripts/striker_floor.py --headless --striker frozen/velocity_it17400.pt \\
        --red RUN/model_iteration_32000.pt --edits "id;gain=0.8" --out striker_floor.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import time

TICK_HZ = 50
CONTACT_N = 1.0
LOOKBACK_TICKS = 25


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--control", choices=("position", "velocity"), default="velocity")
    parser.add_argument("--striker", type=Path, required=True)
    parser.add_argument("--red", type=Path, help="2v2 checkpoint for the red setup")
    parser.add_argument("--setups", default="red,parked,solo")
    parser.add_argument("--edits", default="id")
    parser.add_argument("--conditions", default="field,d0.5")
    parser.add_argument("--starts", type=int, default=128)
    parser.add_argument("--seed-base", type=int, default=990000)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--save-dir", type=Path)
    parser.add_argument("--gpu-heartbeat", action=argparse.BooleanOptionalAction, default=True)
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    setups = args.setups.split(",")
    if "red" in setups and args.red is None:
        parser.error("the red setup needs --red")
    conditions = args.conditions.split(",")
    app = AppLauncher(args).app

    import torch
    from isaaclab.envs import ManagerBasedRLEnv

    from robot_soccer.gpu_heartbeat import start_if_wanted
    from robot_soccer.heldout import BankSampler, TeamPolicy, heldout_bank, summarize_condition
    from robot_soccer.shaping import PotentialShaping, ShapingWeights
    from robot_soccer.surgery import apply_edits, save_actor
    from robot_soccer.team_env import FLOOR_TILT_UP_Z, NUM_ROBOTS, TeamSoccerEnv
    from robot_soccer.team_env_cfg import team_soccer_env_cfg
    from robot_soccer.team_train import frozen_actor

    start_if_wanted(args.gpu_heartbeat, args.device)
    bank = heldout_bank(conditions, args.starts, args.seed_base)
    count = int(bank.robot_xy.shape[0])
    sampler = BankSampler(bank)
    scene = ManagerBasedRLEnv(
        cfg=team_soccer_env_cfg(control=args.control, num_envs=count, seed=args.seed_base, device=args.device)
    )
    env = TeamSoccerEnv(scene=scene, reset_sampler=sampler, shaping=PotentialShaping(ShapingWeights(), gamma=0.99))
    device = env.device
    names = list(env.robots[0].body_names)
    groups = {
        "base": [i for i, n in enumerate(names) if n == "base"],
        "knee": [i for i, n in enumerate(names) if "_calf" in n],
        "hip_thigh": [i for i, n in enumerate(names) if "_hip" in n or "_thigh" in n],
        "head": [i for i, n in enumerate(names) if "Head" in n],
    }
    heights = env.floor_link_height
    joint_names = list(env.robots[0].joint_names)
    print(f"[striker] joints {joint_names}", flush=True)
    striker, striker_inputs = frozen_actor(args.striker, device)
    red_actor = red_inputs = None
    red_ticks = 1
    if args.red is not None:
        red_actor, red_inputs = frozen_actor(args.red, device)
        info = args.red.parent / "run_info.json"
        hz = int(json.loads(info.read_text()).get("policy_hz", TICK_HZ)) if info.exists() else TICK_HZ
        red_ticks = TICK_HZ // hz

    def parked(observation: torch.Tensor) -> torch.Tensor:
        return torch.zeros(observation.shape[0], 2, 12, device=observation.device)

    def play(red, blue, ticks_red: int) -> tuple[dict, dict]:
        """heldout.play, plus per-tick floor diagnostics of all four robots."""

        ids = torch.arange(count, device=device)
        env.reset_sampler = sampler
        env._reset_idx(ids)
        observation = env.observation = env._observe()
        action = torch.zeros(count, NUM_ROBOTS, 12, device=device)
        finished = torch.zeros(count, dtype=torch.bool, device=device)
        columns: dict[str, torch.Tensor] = {}
        zeros = lambda dtype=torch.float32: torch.zeros(count, NUM_ROBOTS, device=device, dtype=dtype)  # noqa: E731
        acc_joint = torch.zeros(count, NUM_ROBOTS, 12, device=device)
        acc = {key: zeros() for key in ("ticks", "floor", "tilt", *groups, "touchdowns", "getups", "td_mate", "td_opp",
                                        "td_none", "base_height")}
        first_down = torch.full((count, NUM_ROBOTS), -1.0, device=device)
        last_mate = torch.full((count, NUM_ROBOTS), -10_000, device=device, dtype=torch.long)
        last_opp = last_mate.clone()
        previous = zeros(torch.bool)
        team = torch.tensor([0, 0, 1, 1], device=device)
        same = team[:, None] == team[None, :]
        tick = 0
        limit = env.max_episode_length + 1
        with torch.inference_mode():
            while not bool(finished.all()):
                if tick >= limit:
                    raise RuntimeError("environments did not finish")
                if tick % ticks_red == 0:
                    action[:, :2] = red(observation[:, :2])
                action[:, 2:] = blue(observation[:, 2:])
                observation, _, done, extras = env.step(action)
                tick += 1
                live = (~finished & ~done)[:, None].float()
                height = torch.stack([robot.data.body_pos_w[..., 2] for robot in env.robots], dim=1) - env.origins[
                    :, None, None, 2
                ]
                up = torch.stack([-robot.data.projected_gravity_b[:, 2] for robot in env.robots], dim=1)
                low = height < heights
                tilt = up < FLOOR_TILT_UP_Z
                floor = low.any(dim=2) | tilt
                forces = env.robot_contact_forces() > CONTACT_N
                mate = (forces & same[None]).any(dim=2)
                opp = (forces & ~same[None]).any(dim=2)
                last_mate = torch.where(mate, tick, last_mate)
                last_opp = torch.where(opp, tick, last_opp)
                down = floor & ~previous
                getup = ~floor & previous
                acc["ticks"] += live
                acc_joint += live[..., None] * observation[..., 12:24]
                acc["floor"] += live * floor
                acc["tilt"] += live * tilt
                for key, index in groups.items():
                    acc[key] += live * low[..., index].any(dim=2)
                acc["base_height"] += live * height[..., groups["base"][0]]
                acc["touchdowns"] += live * down
                acc["getups"] += live * getup
                recent_mate = (tick - last_mate) <= LOOKBACK_TICKS
                recent_opp = (tick - last_opp) <= LOOKBACK_TICKS
                acc["td_mate"] += live * (down & recent_mate)
                acc["td_opp"] += live * (down & recent_opp & ~recent_mate)
                acc["td_none"] += live * (down & ~recent_mate & ~recent_opp)
                first_down = torch.where((first_down < 0) & down & (live > 0), tick * env.step_dt, first_down)
                previous = floor
                episodes = extras["episodes"]
                if not episodes:
                    continue
                slots = torch.nonzero(done).flatten()
                first = ~finished[slots]
                for name, value in episodes.items():
                    if name not in columns:
                        columns[name] = torch.zeros((count, *value.shape[1:]), dtype=value.dtype)
                    columns[name][slots[first].cpu()] = value[first.to(value.device)].cpu()
                finished[slots[first]] = True
                previous[slots] = False
                last_mate[slots] = -10_000
                last_opp[slots] = -10_000
        return columns, {"acc": acc, "first_down": first_down, "joint": acc_joint}

    def per_robot(diag: dict, rows: torch.Tensor) -> list[dict]:
        acc = {key: value[rows].double() for key, value in diag["acc"].items()}
        first = diag["first_down"][rows]
        out = []
        for robot in range(NUM_ROBOTS):
            ticks = float(acc["ticks"][:, robot].sum())
            downs = float(acc["touchdowns"][:, robot].sum())
            fell = first[:, robot] >= 0
            entry = {
                "floor_share": float(acc["floor"][:, robot].sum()) / ticks,
                **{f"{key}_share": float(acc[key][:, robot].sum()) / ticks for key in ("tilt", *groups)},
                "mean_base_height": float(acc["base_height"][:, robot].sum()) / ticks,
                "touchdowns_per_episode": downs / int(rows.numel()),
                "episodes_with_touchdown": float(fell.double().mean()),
                "first_touchdown_s_median": float(first[fell, robot].median()) if bool(fell.any()) else None,
                "getups_per_touchdown": float(acc["getups"][:, robot].sum()) / downs if downs else None,
                "touchdowns_after_teammate_contact": float(acc["td_mate"][:, robot].sum()) / downs if downs else None,
                "touchdowns_after_opponent_contact": float(acc["td_opp"][:, robot].sum()) / downs if downs else None,
                "touchdowns_without_contact": float(acc["td_none"][:, robot].sum()) / downs if downs else None,
                "mean_joint_offset": (diag["joint"][rows, robot].double().sum(dim=0) / ticks).tolist(),
            }
            out.append(entry)
        return out

    output: dict = {"striker": str(args.striker), "red": str(args.red), "conditions": conditions,
                    "starts_per_condition": args.starts, "results": {}}
    if args.save_dir is not None:
        args.save_dir.mkdir(parents=True, exist_ok=True)
    std = torch.load(args.striker, map_location="cpu", weights_only=True)["model_state_dict"].get("std")
    offsets = None
    if "lift" in args.edits:
        # The unedited striker's mean joint offsets from the standing pose,
        # among standing robots, pooled over both strikers and every start.
        _, measured = play(parked, TeamPolicy(striker, striker_inputs), 1)
        ticks = measured["acc"]["ticks"][:, 2:].sum()
        offsets = (measured["joint"][:, 2:].sum(dim=(0, 1)) / ticks).tolist()
        output["joint_offsets"] = dict(zip(joint_names, offsets))
        print(f"[striker] mean joint offsets {[round(v, 3) for v in offsets]}", flush=True)
    for spec in args.edits.split(";"):
        actor = apply_edits(striker, spec, joint_names=joint_names, joint_offsets=offsets).to(device).eval()
        if args.save_dir is not None:
            safe = re.sub(r"[^A-Za-z0-9.=_-]+", "_", spec)
            save_actor(actor, str(args.save_dir / f"striker_{safe}.pt"), std=std, note=f"{args.striker} edited: {spec}")
        for setup in setups:
            policy = TeamPolicy(actor, striker_inputs)
            if setup == "solo":
                def blue(observation, policy=policy):
                    act = policy(observation)
                    act[:, 1] = 0.0
                    return act
            else:
                blue = policy
            red = TeamPolicy(red_actor, red_inputs) if setup == "red" else parked
            started = time.monotonic()
            records, diag = play(red, blue, red_ticks if setup == "red" else 1)
            result: dict = {}
            for index, condition in enumerate(conditions):
                rows = torch.nonzero(bank.tags["condition"] == index).flatten()
                summary = summarize_condition(records, bank, index, env.step_dt)
                summary.pop("per_start", None)
                result[condition] = {"summary": summary, "robots": per_robot(diag, rows.to(device))}
            output["results"].setdefault(spec, {})[setup] = result
            line = "  ".join(
                f"{c}: blue floor {r['robots'][2]['floor_share']:.2f}/{r['robots'][3]['floor_share']:.2f}"
                f" red floor {r['robots'][0]['floor_share']:.2f}"
                f" blue goals {r['summary']['all']['losses']}/{r['summary']['all']['episodes']}"
                for c, r in result.items()
            )
            print(f"[striker] {spec} {setup} ({time.monotonic() - started:.0f} s)  {line}", flush=True)
            args.out.write_bytes((json.dumps(output, indent=2) + "\n").encode("utf-8"))
    print(f"[striker] wrote {args.out}", flush=True)
    env.close()
    app.close()


if __name__ == "__main__":
    main()
