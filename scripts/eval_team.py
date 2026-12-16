"""Evaluate a 2v2 checkpoint against a frozen opponent under several start
distributions.

Red plays the checkpoint (``--red``), blue the frozen opponent (``--blue``:
a 2v2 checkpoint, or a single-robot one, which sees its 70 features with
the opponent slot zeroed), both with their mean actions.  Each condition
plays one episode in each of ``--episodes`` environment slots (the first
episode of every slot, so quick outcomes are not over-counted):

- ``adr``: the start sampler the checkpoint trained on in its self-play
  slots, rebuilt from its saved ADR state and the run's ``run_info.json``
  (``--run-info``; ``TeamADR.training_sampler``): its design's placement
  (``shared`` places every robot from the robot-ball range), its defense
  episodes and their scoring bands, and only the stages it had opened,
  drawn with the evaluation's own seed; the attacking team at random as in
  training, and defense episodes reported apart as well;
- ``d0.25``, ``d0.5``, ``d1``: the fixed evaluation difficulties of
  ``team_adr.TeamADR.difficulty_ranges``, attacking team at random;
- ``field``: symmetric random starts over the whole field (the matches);
- ``solo0.25``, ``solo0.5``, ``solo1``: scoring skill alone: the fixed
  difficulty's single-robot starts with the other three robots as far
  from the ball as the field allows and standing still (zero action); red's
  checkpoint plays the lead attacker, whichever team it is on, and the score
  is that team's goal rate.  Run it with a single-robot checkpoint as
  ``--red`` too, to compare scoring alone across training setups.

Each side decides at its own rate (``--red-hz``, ``--blue-hz``, default the
50 Hz they usually train at): an action is held until the side's next
decision.  The scene ticks at 100 Hz here (physics stays 200 Hz) so that 5, 10,
20 and 50 Hz are all whole numbers of ticks; goals are judged every tick.

Prints, per condition, red's win / draw / loss and score (win 1, draw 0.5),
overall and split by the attacking team, and how red's robots moved (falls,
share of time with a part other than the feet on the floor, mean base speed;
the lead attacker alone under ``solo``), and writes them as JSON.

    python scripts/eval_team.py --headless --red RUN/model_iteration_04200.pt \
        --blue frozen/position_it16800.pt --out eval.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# Ticks per second of the scene here: 200 Hz physics, decimation 2.
EVAL_TICK_HZ = 100


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--control", choices=("position", "velocity"), default="position")
    parser.add_argument("--red", type=Path, required=True, help="2v2 training checkpoint (with its ADR state)")
    parser.add_argument("--blue", type=Path, required=True, help="frozen opponent checkpoint")
    parser.add_argument("--episodes", type=int, default=512)
    parser.add_argument("--conditions", default="adr,d0.25,d0.5,d1,field")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--red-hz", type=int, default=50, help="red's decisions per second; must divide 100")
    parser.add_argument("--blue-hz", type=int, default=50, help="blue's decisions per second; must divide 100")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--run-info", type=Path, help="the red run's run_info.json for the adr condition (default: beside --red)"
    )
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if EVAL_TICK_HZ % args.red_hz or EVAL_TICK_HZ % args.blue_hz:
        parser.error(f"--red-hz and --blue-hz must divide {EVAL_TICK_HZ}")
    app = AppLauncher(args).app

    import torch
    from isaaclab.envs import ManagerBasedRLEnv

    from robot_soccer.config import POLICY_OBSERVATION_DIM
    from robot_soccer.shaping import PotentialShaping, ShapingWeights
    from robot_soccer.team_adr import OTHERS, PARAMETERS, RED, TeamADR
    from robot_soccer.team_env import SINGLE_ROBOT_OPPONENT_COLUMNS, TeamSoccerEnv
    from robot_soccer.team_env_cfg import team_soccer_env_cfg
    from robot_soccer.team_train import frozen_actor

    count = args.episodes
    # Reconfigured per condition below; one environment serves them all.
    adr = TeamADR(num_envs=count, num_versus_best_envs=0, seed=args.seed, lead_stages=(), design="staged")
    red_adr_state = torch.load(args.red, map_location="cpu", weights_only=True)["adr_state"]
    saved_ranges = red_adr_state["ranges"]
    training_adr = None
    training_settings: dict = {}
    if "adr" in args.conditions.split(","):
        # The red run's own self-play sampler, with this evaluation's seed.
        run_info_path = args.run_info or args.red.parent / "run_info.json"
        run_info = json.loads(run_info_path.read_text()) if run_info_path.exists() else {}
        if not run_info:
            print(f"[eval_team] no {run_info_path}: adr uses the run's defaults and the checkpoint's design", flush=True)
        training_adr = TeamADR.training_sampler(red_adr_state, run_info, num_envs=count, seed=args.seed)
        training_settings = {
            "run_info": str(run_info_path) if run_info else None,
            "design": training_adr.design,
            "defense_share": training_adr.defense_share,
            "probe_share": training_adr.probe_share,
            "lead_stage": training_adr.lead_stage,
            "defense_active": training_adr.defense_active,
            "seed": args.seed,
        }
    cfg = team_soccer_env_cfg(
        control=args.control,
        num_envs=count,
        seed=args.seed,
        device=args.device,
        full_sensors=True,
        fast_physx=False,
        simplify_colliders=False,
    )
    cfg.decimation = 200 // EVAL_TICK_HZ
    scene = ManagerBasedRLEnv(cfg=cfg)
    env = TeamSoccerEnv(scene=scene, reset_sampler=adr, shaping=PotentialShaping(ShapingWeights(), gamma=0.99))
    red, red_inputs = frozen_actor(args.red, args.device)
    blue, blue_inputs = frozen_actor(args.blue, args.device)

    def act(actor: torch.nn.Module, inputs: int, observation: torch.Tensor) -> torch.Tensor:
        flat = observation[..., :inputs].reshape(-1, inputs)
        if inputs == POLICY_OBSERVATION_DIM:
            flat = flat.clone()
            flat[:, SINGLE_ROBOT_OPPONENT_COLUMNS] = 0.0
        return actor(flat).reshape(count, 2, 12)

    results: dict[str, dict] = {}
    for condition in args.conditions.split(","):
        # Every slot a self-play slot (the run's own sampler), an evaluation
        # slot (one fixed difficulty) or a match slot (whole field).
        env.reset_sampler = adr
        if condition == "adr":
            env.reset_sampler = training_adr
        elif condition.startswith("d"):
            adr.first_versus_best_env = adr.first_eval_env = 0
            adr.eval_difficulties = (float(condition[1:]),)
        elif condition == "field":
            adr.first_versus_best_env, adr.first_eval_env, adr.probe_share = 0, count, 0.0
        elif condition.startswith("solo"):
            # Self-play rows on the difficulty's ranges, the others pushed away.
            adr.first_versus_best_env = adr.first_eval_env = count
            for parameter, (low, high) in zip(PARAMETERS, TeamADR.difficulty_ranges(float(condition[4:])).tolist()):
                adr.set_range(parameter.name, low, high)
            adr.set_range(PARAMETERS[OTHERS].name, 8.0, 8.0)
        else:
            raise SystemExit(f"unknown condition {condition}")
        env._reset_idx(torch.arange(count, device=env.device))
        observation = env._observe()
        attacking = env.reset_tags["advantaged_team"].clone().cpu()
        defending = env.reset_tags["defense"].clone().cpu()
        lead = env.reset_tags["lead_robot"].clone()
        solo = condition.startswith("solo")
        outcome: dict[int, tuple[bool, bool]] = {}
        movement: dict[int, tuple[float, float, float, float]] = {}
        action = torch.zeros(count, 4, 12, device=env.device)
        slots = torch.arange(count, device=env.device)
        tick = 0
        with torch.inference_mode():
            while len(outcome) < count:
                if solo:
                    # Red's policy on the lead attacker only; everyone else stands.
                    if tick % (EVAL_TICK_HZ // args.red_hz) == 0:
                        all_robots = torch.cat(
                            (act(red, red_inputs, observation[:, :2]), act(red, red_inputs, observation[:, 2:])), dim=1
                        )
                        action[slots, lead] = all_robots[slots, lead]
                else:
                    if tick % (EVAL_TICK_HZ // args.red_hz) == 0:
                        action[:, :2] = act(red, red_inputs, observation[:, :2])
                    if tick % (EVAL_TICK_HZ // args.blue_hz) == 0:
                        action[:, 2:] = act(blue, blue_inputs, observation[:, 2:])
                observation, _, done, extras = env.step(action)
                tick += 1
                episodes = extras["episodes"]
                for row, slot in enumerate(torch.nonzero(done).flatten().tolist()):
                    if slot not in outcome:
                        red_goal, blue_goal = bool(episodes["red_goal"][row]), bool(episodes["blue_goal"][row])
                        if solo and int(attacking[slot]) != RED:
                            # Report the attacking team as "red" (win = it scored).
                            red_goal, blue_goal = blue_goal, red_goal
                        outcome[slot] = (red_goal, blue_goal)
                        robots = [int(lead[slot])] if solo else [0, 1]
                        seconds = max(float(episodes["episode_steps"][row]) * env.step_dt, env.step_dt)
                        movement[slot] = (
                            float(episodes["falls"][row][robots].float().mean()),
                            float(episodes["floor_seconds"][row][robots].mean()) / seconds,
                            float(episodes["travel_m"][row][robots].mean()) / seconds,
                            seconds,
                        )
        summary: dict[str, dict] = {}
        for label, keep in (("all", lambda slot: True), ("red_attacks", lambda slot: int(attacking[slot]) == RED),
                            ("blue_attacks", lambda slot: int(attacking[slot]) == 1 - RED),
                            ("defense", lambda slot: bool(defending[slot]))):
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
                **{
                    name: sum(movement[slot][column] for slot in range(count) if keep(slot)) / len(rows)
                    for column, name in enumerate(("falls", "floor_share", "speed", "seconds"))
                },
            }
        results[condition] = summary
        line = "  ".join(
            f"{label}: n={value['episodes']} win {value['win']:.3f} draw {value['draw']:.3f} loss {value['loss']:.3f}"
            f" falls {value['falls']:.2f} floor {value['floor_share']:.3f} speed {value['speed']:.2f}"
            f" secs {value['seconds']:.1f}"
            for label, value in summary.items()
        )
        print(f"[eval_team] {condition:6s} {line}", flush=True)
    args.out.write_bytes(
        (json.dumps({"red": str(args.red), "blue": str(args.blue), "red_hz": args.red_hz, "blue_hz": args.blue_hz,
                     "ranges": saved_ranges, "adr_sampler": training_settings, "results": results},
                    indent=2) + "\n").encode("utf-8")
    )
    print(f"[eval_team] wrote {args.out}", flush=True)
    env.close()
    app.close()


if __name__ == "__main__":
    main()
