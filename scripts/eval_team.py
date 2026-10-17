"""Evaluate a 2v2 checkpoint against a frozen opponent under several start
distributions.

Red plays the checkpoint (``--red``), blue the frozen opponent (``--blue``:
a 2v2 checkpoint, or a single-robot one, which sees its 70 features with
the opponent slot zeroed), both with their mean actions.  Each condition
plays one episode in each of ``--episodes`` environment slots (the first
episode of every slot, so quick outcomes are not over-counted):

- ``adr``: the checkpoint's own ADR ranges at the time it was saved, the
  attacking team (whose goal the ball and lead attacker are placed for)
  chosen at random;
- ``d0.25``, ``d0.5``, ``d1``: the fixed evaluation difficulties of
  ``team_adr.TeamADR.difficulty_ranges``, attacking team at random;
- ``field``: symmetric random starts over the whole field (the matches).

Prints, per condition, red's win / draw / loss and score (win 1, draw 0.5),
overall and split by the attacking team, and writes them as JSON.

    python scripts/eval_team.py --headless --red RUN/model_iteration_04200.pt \
        --blue frozen/position_it16800.pt --out eval.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--control", choices=("position", "velocity"), default="position")
    parser.add_argument("--red", type=Path, required=True, help="2v2 training checkpoint (with its ADR state)")
    parser.add_argument("--blue", type=Path, required=True, help="frozen opponent checkpoint")
    parser.add_argument("--episodes", type=int, default=512)
    parser.add_argument("--conditions", default="adr,d0.25,d0.5,d1,field")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, required=True)
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app = AppLauncher(args).app

    import torch
    from isaaclab.envs import ManagerBasedRLEnv

    from robot_soccer.config import POLICY_OBSERVATION_DIM
    from robot_soccer.shaping import PotentialShaping, ShapingWeights
    from robot_soccer.team_adr import PARAMETERS, RED, TeamADR
    from robot_soccer.team_env import SINGLE_ROBOT_OPPONENT_COLUMNS, TeamSoccerEnv
    from robot_soccer.team_env_cfg import team_soccer_env_cfg
    from robot_soccer.team_train import frozen_actor

    count = args.episodes
    # Reconfigured per condition below; one environment serves them all.
    adr = TeamADR(num_envs=count, num_versus_best_envs=0, seed=args.seed, lead_parameter=None)
    scene = ManagerBasedRLEnv(
        cfg=team_soccer_env_cfg(control=args.control, num_envs=count, seed=args.seed, device=args.device)
    )
    env = TeamSoccerEnv(scene=scene, reset_sampler=adr, shaping=PotentialShaping(ShapingWeights(), gamma=0.99))
    red, red_inputs = frozen_actor(args.red, args.device)
    blue, blue_inputs = frozen_actor(args.blue, args.device)
    saved_ranges = torch.load(args.red, map_location="cpu", weights_only=True)["adr_state"]["ranges"]

    def act(actor: torch.nn.Module, inputs: int, observation: torch.Tensor) -> torch.Tensor:
        flat = observation[..., :inputs].reshape(-1, inputs)
        if inputs == POLICY_OBSERVATION_DIM:
            flat = flat.clone()
            flat[:, SINGLE_ROBOT_OPPONENT_COLUMNS] = 0.0
        return actor(flat).reshape(count, 2, 12)

    results: dict[str, dict] = {}
    for condition in args.conditions.split(","):
        # Every slot a self-play slot (ADR ranges), an evaluation slot
        # (one fixed difficulty) or a match slot (whole field).
        if condition == "adr":
            adr.first_versus_best_env = adr.first_eval_env = count
            for parameter, (low, high) in zip(PARAMETERS, saved_ranges):
                adr.set_range(parameter.name, low, high)
        elif condition.startswith("d"):
            adr.first_versus_best_env = adr.first_eval_env = 0
            adr.eval_difficulties = (float(condition[1:]),)
        elif condition == "field":
            adr.first_versus_best_env, adr.first_eval_env, adr.probe_share = 0, count, 0.0
        else:
            raise SystemExit(f"unknown condition {condition}")
        env._reset_idx(torch.arange(count, device=env.device))
        observation = env._observe()
        attacking = env.reset_tags["advantaged_team"].clone().cpu()
        outcome: dict[int, tuple[bool, bool]] = {}
        with torch.inference_mode():
            while len(outcome) < count:
                red_action = act(red, red_inputs, observation[:, :2])
                action = torch.cat((red_action, act(blue, blue_inputs, observation[:, 2:])), dim=1)
                observation, _, done, extras = env.step(action)
                episodes = extras["episodes"]
                for row, slot in enumerate(torch.nonzero(done).flatten().tolist()):
                    if slot not in outcome:
                        outcome[slot] = (bool(episodes["red_goal"][row]), bool(episodes["blue_goal"][row]))
        summary: dict[str, dict] = {}
        for label, keep in (("all", lambda slot: True), ("red_attacks", lambda slot: int(attacking[slot]) == RED),
                            ("blue_attacks", lambda slot: int(attacking[slot]) == 1 - RED)):
            rows = [outcome[slot] for slot in range(count) if keep(slot)]
            if not rows:
                continue
            wins = sum(1 for won, lost in rows if won)
            losses = sum(1 for won, lost in rows if lost)
            draws = len(rows) - wins - losses
            summary[label] = {
                "episodes": len(rows),
                "win": wins / len(rows),
                "draw": draws / len(rows),
                "loss": losses / len(rows),
                "score": (wins + 0.5 * draws) / len(rows),
            }
        results[condition] = summary
        line = "  ".join(
            f"{label}: n={value['episodes']} win {value['win']:.3f} draw {value['draw']:.3f} loss {value['loss']:.3f}"
            for label, value in summary.items()
        )
        print(f"[eval_team] {condition:6s} {line}", flush=True)
    args.out.write_bytes(
        (json.dumps({"red": str(args.red), "blue": str(args.blue), "ranges": saved_ranges, "results": results},
                    indent=2) + "\n").encode("utf-8")
    )
    print(f"[eval_team] wrote {args.out}", flush=True)
    env.close()
    app.close()


if __name__ == "__main__":
    main()
