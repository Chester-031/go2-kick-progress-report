"""The faster 2v2 step (branch perf/fast-step) against the step before it.

``tests.reference_team_env`` is ``team_env`` as it was before the speed work
(commit 52bb64b).  Both run side by side on twin fake scenes
(``tests.fake_team_scene``) from the same seed, through the same scripted
mayhem: random actions, robots walking off, the ball shot into goals and
out, robots touching each other, links pushed, robots lying down, huge
observations, and decisions held over several ticks with a per-tick
opponent.  Every tick, every tensor either one returns or keeps must be
identical, bit for bit; finished-episode records too (dtype, shape, values).
"""

from __future__ import annotations

import math
import unittest
from typing import Any

import torch

from robot_soccer.contact import ROBOT_BODY_NAMES
from robot_soccer.fast_step import detach_sensors, force_matrix_reader
from robot_soccer.shaping import PotentialShaping, ShapingWeights
from robot_soccer.team_adr import TeamADR
from robot_soccer.team_env import LEDGER, TeamSoccerEnv, rows_to_cpu
from tests import reference_team_env
from tests.fake_team_scene import LOW_OBSERVATION_DIM, FakeTeamScene

NUM_ENVS = 6
GAMMA = 0.97
STATE = (
    "red_goal_side",
    "episode_length",
    "touched",
    "down",
    "falls",
    "shaping_return",
    "motion_cost",
    "on_floor",
    "floor_touchdowns",
    "floor_seconds",
    "touching",
    "contact_time",
    "robot_touches",
    "teammate_contact_seconds",
    "opponent_contact_seconds",
    "travel",
    "observation",
)


def same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Same dtype, shape and bytes (NaN payloads and signed zeros included)."""

    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    return torch.equal(a.contiguous().reshape(-1).view(torch.uint8), b.contiguous().reshape(-1).view(torch.uint8))


def twins(**options: Any) -> tuple[list[FakeTeamScene], list[Any]]:
    """[old, new] scenes and environments, built identically, with
    20-tick episodes.  Each scene's proprioception comes from its own
    generator seeded alike, now and then huge (the blow-up guard), and each
    keeps the actions it is sent (``sent``), in its action manager too as
    Isaac Lab does (the logged action rate reads them).  Its physics now and
    then knocks a robot over or stands it back up mid-step."""

    scenes, envs = [], []
    for env_class in (reference_team_env.TeamSoccerEnv, TeamSoccerEnv):
        scene = FakeTeamScene(num_envs=NUM_ENVS)
        noise = torch.Generator().manual_seed(11)
        scene.sent = []
        physics = scene.step
        tumble = torch.Generator().manual_seed(12)

        def step(
            actions: torch.Tensor,
            scene: FakeTeamScene = scene,
            physics: Any = physics,
            tumble: torch.Generator = tumble,
        ) -> None:
            manager = scene.action_manager
            manager.prev_action[:] = manager.action
            manager.action[:] = actions
            scene.sent.append(actions.clone())
            physics(actions)
            env, robot = divmod(int(torch.randint(0, NUM_ENVS * 4, (), generator=tumble)), 4)
            if float(torch.rand((), generator=tumble)) < 0.3:
                fallen = float(torch.rand((), generator=tumble)) < 0.5
                data = scene.robots[robot].data
                data.projected_gravity_b[env] = torch.tensor([0.9, 0.0, -0.1] if fallen else [0.0, 0.0, -1.0])
                data.body_pos_w[env, :, 2] = 0.02 if fallen else 0.3

        scene.step = step

        def observations(scene: FakeTeamScene = scene, noise: torch.Generator = noise) -> dict[str, torch.Tensor]:
            groups = {}
            for name in ("policy", "robot_1", "robot_2", "robot_3"):
                value = torch.randn(scene.num_envs, LOW_OBSERVATION_DIM, generator=noise)
                if float(torch.rand((), generator=noise)) < 0.1:
                    value = value * 500.0
                groups[name] = value
            return groups

        scene.observation_manager.compute = observations
        env = env_class(
            scene=scene,
            reset_sampler=TeamADR(num_envs=NUM_ENVS, num_versus_best_envs=2, num_eval_envs=1, seed=3),
            shaping=PotentialShaping(ShapingWeights(), gamma=GAMMA),
            episode_seconds=0.4,
            floor_contact_penalty=1.0,
            floor_contact_penalty_per_second=1.0,
            robot_contact_penalty_per_second=0.5,
            robot_contact_doubling_seconds=0.1,
            **options,
        )
        scenes.append(scene)
        envs.append(env)
    return scenes, envs


def mayhem(scenes: list[FakeTeamScene], envs: list[Any], draw: torch.Generator) -> None:
    """One random disturbance, applied alike to both scenes."""

    n = NUM_ENVS
    choice = int(torch.randint(0, 8, (), generator=draw))
    env = int(torch.randint(0, n, (), generator=draw))
    robot, other = torch.randperm(4, generator=draw)[:2].tolist()
    link, other_link = (ROBOT_BODY_NAMES[i] for i in torch.randint(0, len(ROBOT_BODY_NAMES), (2,), generator=draw))
    velocity = torch.randn(n, 4, 2, generator=draw) * 0.8
    force = float(torch.rand((), generator=draw)) * 40.0
    shot = float(torch.rand((), generator=draw))
    for scene, team_env in zip(scenes, envs):
        if choice == 0:
            scene.robot_velocity_xy[:] = velocity
        elif choice == 1:
            # A shot along the field at the goal red attacks (or the other).
            side = float(team_env.red_goal_side[env]) * (1.0 if shot < 0.5 else -1.0)
            scene.place_ball(env, (side * 3.9, 0.3 * (shot - 0.5)), (side * 12.0, 0.0))
        elif choice == 2:
            scene.place_ball(env, (0.0, 2.9), (0.0, 30.0))  # out over the side line
        elif choice == 3:
            scene.press(env, robot, link, other, other_link, force)
        elif choice == 4:
            scene.press(env, robot, link, other, other_link, 0.0)
        elif choice == 5:
            scene.push_link(env, robot, "base", (0.0, 0.0, 10.0 * force))
        elif choice == 6:
            # Lying down: a knee on the floor and the base tilted.
            scene.robots[robot].data.body_pos_w[env, :, 2] = 0.01
            scene.robots[robot].data.projected_gravity_b[env] = torch.tensor([0.8, 0.0, -0.2])
        else:
            # The ball at a robot's feet (a touch).
            scene.ball.data.root_pos_w[env] = scene.robots[robot].data.body_pos_w[env, 0] + torch.tensor([0.1, 0, 0])


class FastStepEquivalenceTest(unittest.TestCase):
    def assert_same_state(self, envs: list[Any], where: str, scenes: list[FakeTeamScene] | None = None) -> None:
        old, new = envs
        if scenes is not None:
            self.assertEqual(len(scenes[0].sent), len(scenes[1].sent), where)
            for old_action, new_action in zip(scenes[0].sent, scenes[1].sent):
                self.assertTrue(same_bits(old_action, new_action), f"actions sent differ {where}")
        for name in STATE:
            self.assertTrue(same_bits(getattr(old, name), getattr(new, name)), f"{name} differs {where}")
        for name in LEDGER:
            self.assertTrue(same_bits(old.ledger[name], new.ledger[name]), f"ledger {name} differs {where}")
        self.assertEqual(list(old.reset_tags), list(new.reset_tags), where)
        for name in old.reset_tags:
            self.assertTrue(same_bits(old.reset_tags[name], new.reset_tags[name]), f"tag {name} differs {where}")
        self.assertEqual(old.observation_clips, new.observation_clips, where)
        self.assertTrue(same_bits(old.robot_contact_forces(), new.robot_contact_forces()), where)
        self.assertTrue(same_bits(old.link_contact_forces(), new.link_contact_forces()), where)
        self.assertTrue(
            same_bits(old.reset_sampler.generator.get_state(), new.reset_sampler.generator.get_state()), where
        )

    def assert_same_records(self, old: list[dict], new: list[dict], where: str) -> None:
        self.assertEqual(len(old), len(new), where)
        for old_record, new_record in zip(old, new):
            self.assertEqual(list(old_record), list(new_record), where)
            for name in old_record:
                self.assertTrue(same_bits(old_record[name], new_record[name]), f"record {name} differs {where}")
                self.assertTrue(new_record[name].is_contiguous())

    def test_plain_ticks_are_identical(self) -> None:
        scenes, envs = twins()
        self.assert_same_state(envs, "after construction")
        draw = torch.Generator().manual_seed(1)
        actions = torch.Generator().manual_seed(2)
        finished = 0
        outcomes: set[int] = set()
        kinds: set[int] = set()
        for tick in range(400):
            mayhem(scenes, envs, draw)
            action = torch.randn(NUM_ENVS, 4, 12, generator=actions)
            results = [env.step(action.clone()) for env in envs]
            for old, new in zip(results[0][:3], results[1][:3]):
                self.assertTrue(same_bits(old, new), f"step output differs at tick {tick}")
            old_episodes, new_episodes = (result[3]["episodes"] for result in results)
            self.assert_same_records(
                [old_episodes] if old_episodes else [], [new_episodes] if new_episodes else [], f"tick {tick}"
            )
            finished += int(results[0][2].sum())
            self.assert_same_state(envs, f"at tick {tick}", scenes)
            for record in [results[0][3]["episodes"]] if results[0][3]["episodes"] else []:
                outcomes.update(record["outcome"].tolist())
                kinds.update(record["kind"].tolist())
        # The script ends plenty of episodes, every way and of every kind.
        self.assertGreater(finished, 40)
        self.assertEqual(outcomes, {0, 1, 2, 3})
        self.assertEqual(kinds, {0, 1, 2, 3})

    def test_held_decisions_are_identical(self) -> None:
        scenes, envs = twins()
        draw = torch.Generator().manual_seed(4)
        actions = torch.Generator().manual_seed(5)
        finished = 0

        def frozen_opponent(action: torch.Tensor, observation: torch.Tensor) -> None:
            action[-2:, 2:] = observation[-2:, 2:, :12] * 0.1

        for decision in range(120):
            mayhem(scenes, envs, draw)
            action = torch.randn(NUM_ENVS, 4, 12, generator=actions)
            results = [
                env.step_held(action.clone(), ticks=3, tick_gamma=GAMMA, every_tick=frozen_opponent) for env in envs
            ]
            for old, new in zip(results[0][:3], results[1][:3]):
                self.assertTrue(same_bits(old, new), f"step_held output differs at decision {decision}")
            self.assert_same_records(results[0][3], results[1][3], f"decision {decision}")
            finished += int(results[0][2].sum())
            self.assert_same_state(envs, f"at decision {decision}", scenes)
        self.assertGreater(finished, 20)

    def test_non_finite_values_raise_the_same_error(self) -> None:
        cases = {
            "action": lambda scene: None,
            "ball": lambda scene: scene.ball.data.root_pos_w.__setitem__((1, 0), math.nan),
            "robot": lambda scene: scene.robots[2].data.root_quat_w.__setitem__((0, 1), math.inf),
            "velocity": lambda scene: scene.ball.data.root_lin_vel_w.__setitem__((3, 1), math.nan),
        }
        for case, spoil in cases.items():
            scenes, envs = twins()
            errors = []
            for scene, env in zip(scenes, envs):
                spoil(scene)
                action = torch.zeros(NUM_ENVS, 4, 12)
                if case == "action":
                    action[2, 1, 3] = math.nan
                try:
                    env.step(action)
                except (RuntimeError, ValueError) as error:
                    errors.append((type(error), str(error)))
                else:
                    errors.append(None)
            self.assertIsNotNone(errors[0], case)
            self.assertEqual(errors[0], errors[1], case)


class RowsToCpuTest(unittest.TestCase):
    def test_matches_one_copy_per_column(self) -> None:
        n = 7
        columns = {
            "a": torch.arange(n),
            "b": torch.rand(n, 4) > 0.5,
            "c": torch.randn(n, 4),
            "d": torch.randn(n),
            "e": torch.randint(0, 9, (n, 4)),
            "f": torch.randn(n, 6).masked_fill(torch.rand(n, 6) > 0.7, math.nan),
            "g": torch.rand(n) > 0.5,
        }
        rows = torch.tensor([5, 0, 3])
        expected = {name: value[rows].cpu() for name, value in columns.items()}
        got = rows_to_cpu(columns, rows)
        self.assertEqual(list(got), list(expected))
        for name in expected:
            self.assertTrue(same_bits(got[name], expected[name]), name)
            self.assertTrue(got[name].is_contiguous(), name)


class DirectContactReadTest(unittest.TestCase):
    def test_reads_the_physx_view_and_leaves_the_scene_loops(self) -> None:
        scene = FakeTeamScene(num_envs=2)
        sensor = scene.robot_contact_sensors[0]
        scene.press(1, 0, "base", 2, "FL_foot", 7.0)
        read = force_matrix_reader(sensor)
        self.assertIsNotNone(read)
        self.assertTrue(same_bits(read(), sensor.data.force_matrix_w))

        class Registry:
            def __init__(self) -> None:
                self._sensors = {"kept": object(), "gone": sensor}

        registry = Registry()
        self.assertEqual(detach_sensors(registry, [sensor]), 1)
        self.assertEqual(list(registry._sensors), ["kept"])
        self.assertEqual(detach_sensors(object(), [sensor]), 0)
        self.assertIsNone(force_matrix_reader(object()))


if __name__ == "__main__":
    unittest.main()
