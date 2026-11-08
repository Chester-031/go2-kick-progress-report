"""Record 2v2 matches between two checkpoints, without Isaac's renderer.

Red plays ``--red`` and blue ``--blue`` (default: the same weights), both
with their mean actions, or with ``--sample-actions`` sampling from the
policy's action distribution as training does (training and its evaluation
score the sampled policy, so this is the behaviour the scores describe).  Starts (``--starts``): ``field``, the symmetric
random match starts of ``team_adr`` (ball and all four robots anywhere on
the field), or ``adr``, in-distribution starts drawn from the red
checkpoint's own ADR ranges as they were when it was saved (one team, at
random, attacking: the ball and its lead attacker placed by the
single-robot knobs, the others at least the team knob's distance from the
ball), the starts its self-play training episodes use.  Saves, for
the first episode of each of the first ``--episodes`` environment slots
(an unbiased sample), every link pose of the four robots and the ball pose
at every 50 Hz tick (positions relative to the environment origin,
quaternions w, x, y, z), the contact force on every link from the step
that led to that state (``link_forces``, newtons, world frame, the
strongest physics substep: ``TeamSoccerEnv.link_contact_forces``), the
largest contact force between each two robots from that step
(``robot_contact``, ``[4,4]`` newtons, its last physics substep:
``TeamSoccerEnv.robot_contact_forces``; both zero at an episode's first
tick) and how the episode ended.

For testing why robots behave as they do: ``--defenders`` changes what the
team defending an ``adr`` start does (``parked``: holds its standing pose;
``blind``: plays its policy with the opponent features of its observation
zeroed, still seeing the ball and its teammate), and ``--ranges-from`` takes
the ADR ranges from another checkpoint, so that checkpoints of different ages
play the same starts.  With one seed the first episode of every slot starts
the same in every condition, and mean actions make it deterministic: paired
comparisons.
``scripts/replay_isaac6.py`` replays the file on the Go2 model in Isaac
Sim 6 and ``scripts/encode_replay.py`` captions it.

    python scripts/record_team.py --headless --red RUN/best_generation_0001.pt --episodes 6 --out matches.npz

Checkpoints are 2v2 policy files of ``robot_soccer.team_train`` (training
checkpoints or ``best_generation_*.pt``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--control", choices=("position", "velocity"), default="position")
    parser.add_argument("--red", type=Path, required=True)
    parser.add_argument("--blue", type=Path, help="default: --red")
    parser.add_argument("--starts", choices=("field", "adr"), default="field")
    parser.add_argument("--red-label", default="red")
    parser.add_argument("--blue-label", default="blue")
    parser.add_argument("--episodes", type=int, default=6, help="episodes kept (<= num envs)")
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--defenders", choices=("policy", "parked", "blind"), default="policy")
    parser.add_argument("--ranges-from", type=Path, help="checkpoint giving the adr ranges (default: --red)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sample-actions", action="store_true", help="sample actions as in training (default: mean)")
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app = AppLauncher(args).app

    import copy

    import numpy as np
    import torch
    from isaaclab.envs import ManagerBasedRLEnv
    from rsl_rl.runners import OnPolicyRunner
    from tensordict import TensorDict

    from robot_soccer.config import DIRECT_JOINT_TRAINING
    from robot_soccer.runtime import policy_module, runner_config
    from robot_soccer.shaping import PotentialShaping, ShapingWeights
    from robot_soccer.config import POLICY_OBSERVATION_DIM
    from robot_soccer.team_adr import PARAMETERS, RED, ROBOT_TEAM, TeamADR
    from robot_soccer.team_env import (
        OUTCOMES,
        SINGLE_ROBOT_OPPONENT_COLUMNS,
        TEAM_OBSERVATION_DIM,
        TeamSoccerEnv,
    )
    from robot_soccer.team_env_cfg import team_soccer_env_cfg

    if args.starts == "field":
        # Every slot a versus slot and no probes: all match starts.
        adr = TeamADR(num_envs=args.num_envs, num_versus_best_envs=args.num_envs, probe_share=0.0, seed=args.seed)
    else:
        # Every slot a self-play slot on the checkpoint's ranges (set before
        # the environment draws its first starts).
        adr = TeamADR(num_envs=args.num_envs, num_versus_best_envs=0, seed=args.seed, lead_stages=())
        ranges_path = args.ranges_from or args.red
        saved_ranges = torch.load(ranges_path, map_location="cpu", weights_only=True)["adr_state"]["ranges"]
        for parameter, (low, high) in zip(PARAMETERS, saved_ranges):
            adr.set_range(parameter.name, low, high)
    scene = ManagerBasedRLEnv(
        cfg=team_soccer_env_cfg(control=args.control, num_envs=args.num_envs, seed=args.seed, device=args.device)
    )
    env = TeamSoccerEnv(scene=scene, reset_sampler=adr, shaping=PotentialShaping(ShapingWeights(), gamma=0.99))
    rows = args.num_envs * 2

    def pack(value: torch.Tensor) -> TensorDict:
        return TensorDict({"policy": value.reshape(rows, -1)}, batch_size=[rows], device=env.device)

    class TeamView:
        num_actions = 12
        num_envs = rows
        device = env.device

        def get_observations(self) -> TensorDict:
            return pack(env.observation[:, :2])

    runner = OnPolicyRunner(
        TeamView(),
        runner_config(settings=DIRECT_JOINT_TRAINING, device=args.device, iterations=1, num_steps=24),
        log_dir=None,
        device=args.device,
    )
    red = policy_module(runner)
    blue = copy.deepcopy(red)
    for policy, path in ((red, args.red), (blue, args.blue or args.red)):
        policy.load_state_dict(torch.load(path, map_location=env.device, weights_only=True)["model_state_dict"])
        policy.eval()
    origins = env.origins
    robot_team = torch.tensor(ROBOT_TEAM, device=env.device)
    # The 2v2 observation ends with 2 + 2 features of the other opponent.
    other_opponent_columns = slice(POLICY_OBSERVATION_DIM + 4, TEAM_OBSERVATION_DIM)

    saved: dict[str, np.ndarray] = {}
    index = []
    trace: list[dict[str, list[np.ndarray]]] = [
        {"bodies": [], "body_quats": [], "link_forces": [], "robot_contact": [], "ball": [], "ball_quat": []} for _ in range(args.num_envs)
    ]
    first_done = [False] * args.num_envs
    with torch.inference_mode():
        while len(index) < args.episodes:
            # The state before the step: a finished slot is reset inside step.
            bodies = torch.stack([robot.data.body_pos_w for robot in env.robots], dim=1) - origins[:, None, None, :]
            body_quats = torch.stack([robot.data.body_quat_w for robot in env.robots], dim=1)
            snapshot = {
                "bodies": bodies.cpu().numpy(),
                "body_quats": body_quats.cpu().numpy(),
                "link_forces": env.link_contact_forces().cpu().numpy(),
                "robot_contact": env.robot_contact_forces().cpu().numpy(),
                "ball": (env.ball.data.root_pos_w - origins).cpu().numpy(),
                "ball_quat": env.ball.data.root_quat_w.cpu().numpy(),
            }
            red_sides = env.red_goal_side.cpu().numpy()
            for slot in range(args.num_envs):
                for name, value in snapshot.items():
                    trace[slot][name].append(value[slot])
            attacking_now = env.reset_tags["advantaged_team"]
            defending = (attacking_now[:, None] >= 0) & (robot_team[None, :] != attacking_now[:, None])
            observation = env.observation
            if args.defenders == "blind":
                observation = observation.clone()
                hidden = torch.ones_like(observation, dtype=torch.bool)
                hidden[...] = False
                hidden[..., SINGLE_ROBOT_OPPONENT_COLUMNS] = True
                hidden[..., other_opponent_columns] = True
                observation[hidden & defending[..., None]] = 0.0
            red_act = red.act if args.sample_actions else red.act_inference
            blue_act = blue.act if args.sample_actions else blue.act_inference
            action = torch.cat(
                (
                    red_act(pack(observation[:, :2])).reshape(args.num_envs, 2, 12),
                    blue_act(pack(observation[:, 2:])).reshape(args.num_envs, 2, 12),
                ),
                dim=1,
            )
            if args.defenders == "parked":
                action[defending] = 0.0
            _, _, done, extras = env.step(action)
            for row, slot in enumerate(torch.nonzero(done).flatten().tolist()):
                if slot < args.episodes and not first_done[slot]:
                    first_done[slot] = True
                    key = f"match_e{slot}"
                    for name, values in trace[slot].items():
                        saved[f"{key}_{name}"] = np.stack(values).astype(np.float32)
                    outcome = OUTCOMES[int(extras["episodes"]["outcome"][row])]
                    seconds = int(extras["episodes"]["episode_steps"][row]) * env.step_dt
                    attacking = int(extras["episodes"]["advantaged_team"][row])
                    knobs = extras["episodes"]["knob_values"][row].tolist()
                    if attacking >= 0:
                        start_line = (
                            f"{'red' if attacking == RED else 'blue'} attacks: ball {knobs[0]:.1f} m from goal, "
                            f"attacker {knobs[1]:.1f} m from ball, others >= {knobs[5]:.1f} m"
                        )
                    else:
                        start_line = "random start over the whole field"
                    index.append({
                        "key": key,
                        "difficulty": 1.0,
                        "outcome": {"red_goal": f"{args.red_label} scores", "blue_goal": f"{args.blue_label} scores",
                                    "boundary": "draw (ball out)", "timeout": "draw (time up)"}[outcome],
                        "seconds": seconds,
                        "red_goal_side": int(red_sides[slot]),
                        "attacking_team": attacking,
                        "lead_robot": int(extras["episodes"]["lead_robot"][row]),
                        "knob_values": knobs,
                        "caption": [
                            f"2v2: red = {args.red_label}, blue = {args.blue_label}; "
                            f"red attacks the {'right' if red_sides[slot] > 0 else 'left'} goal",
                            start_line,
                        ],
                    })
                for values in trace[slot].values():
                    values.clear()
    saved["index_json"] = np.frombuffer(
        json.dumps({"body_names": list(env.robots[0].body_names), "teams": [0, 0, 1, 1], "episodes": index}).encode(),
        dtype=np.uint8,
    )
    np.savez_compressed(args.out, **saved)
    print(f"[record_team] wrote {args.out} episodes={len(index)}", flush=True)
    env.close()
    app.close()


if __name__ == "__main__":
    main()
