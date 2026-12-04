"""The 2v2 task over a fake four-robot scene (``tests.fake_team_scene``)."""

from __future__ import annotations

import math
import unittest

import torch

from robot_soccer.shaping import PotentialShaping, ShapingWeights
from robot_soccer.team_adr import TeamADR
from robot_soccer.team_env import LEDGER, ROBOT_CONTACT_SENSORS, TeamSoccerEnv
from robot_soccer.task_limits import GOAL_CENTER_X_M
from tests.fake_team_scene import FakeTeamScene

STAND = torch.zeros(2, 4, 12)


def make_env() -> tuple[FakeTeamScene, TeamSoccerEnv]:
    """Two self-play environments from the ADR start point."""

    scene = FakeTeamScene(num_envs=2)
    env = TeamSoccerEnv(
        scene=scene,
        reset_sampler=TeamADR(num_envs=2, num_versus_best_envs=0, seed=5),
        shaping=PotentialShaping(ShapingWeights(), gamma=0.99),
    )
    return scene, env


def shoot_at_red_goal(scene: FakeTeamScene, env: TeamSoccerEnv, index: int) -> None:
    """Roll env ``index``'s ball over the goal line red attacks this step."""

    side = float(env.red_goal_side[index])
    scene.place_ball(index, (side * (GOAL_CENTER_X_M - 0.05), 0.0), (side * 10.0, 0.0))


class TravelTest(unittest.TestCase):
    def test_records_how_far_each_robot_walked_in_the_episode(self) -> None:
        """Statue robots show up as zero travel."""

        scene, env = make_env()
        # 0.25 m a step toward the middle of the field, so it stays inside.
        toward_middle = -float(torch.sign(scene.robot_xy()[0, 1, 1]))
        scene.robot_velocity_xy[0, 1] = torch.tensor([0.0, 12.5 * toward_middle])
        for _ in range(4):
            env.step(STAND)
        scene.robot_velocity_xy[:] = 0.0
        shoot_at_red_goal(scene, env, 0)

        _, _, _, extras = env.step(STAND)

        travel = extras["episodes"]["travel_m"][0]
        torch.testing.assert_close(travel, torch.tensor([0.0, 1.0, 0.0, 0.0]), atol=1e-4, rtol=0.0)


class MotionCostTest(unittest.TestCase):
    def test_motion_is_logged_but_not_penalized(self) -> None:
        """Moving costs a robot nothing in reward: with motion penalties,
        standing still beat trying whenever a goal was uncertain."""

        rewards, records = [], []
        for strain in (False, True):
            scene, env = make_env()
            if strain:
                scene.robots[0].data.applied_torque[:] = 20.0
                scene.robots[0].data.joint_acc[:] = 500.0
                scene.action_manager.action[:, :12] = 1.0
            _, reward, _, _ = env.step(STAND)
            shoot_at_red_goal(scene, env, 0)
            _, _, _, extras = env.step(STAND)
            rewards.append(reward)
            records.append(extras["episodes"])
        torch.testing.assert_close(rewards[0], rewards[1])
        self.assertEqual(float(records[0]["motion_cost"][0, 0]), 0.0)
        self.assertGreater(float(records[1]["motion_cost"][0, 0]), 0.0)


class LedgerTest(unittest.TestCase):
    """Episodes record each robot's reward split into goal, shaping and
    the three charges, every tick discounted to the episode's start: the
    parts add up to the discounted reward the robot was paid."""

    def test_the_ledger_splits_the_discounted_reward(self) -> None:
        gamma, dt = 0.99, 0.02
        scene = FakeTeamScene(num_envs=2)
        env = TeamSoccerEnv(
            scene=scene,
            reset_sampler=TeamADR(num_envs=2, num_versus_best_envs=0, seed=5),
            shaping=PotentialShaping(ShapingWeights(), gamma=gamma),
            floor_contact_penalty=1.0,
            floor_contact_penalty_per_second=2.0,
            robot_contact_penalty_per_second=0.5,
        )
        # In env 0, robot 1 lies on the floor and robots 0 and 3 touch;
        # robot 2 walks, so the shaping changes.
        scene.robots[1].data.body_pos_w[0, :, 2] = 0.05
        scene.press(0, 0, "Head_upper", 3, "base", 30.0)
        scene.robot_velocity_xy[0, 2] = torch.tensor([0.5, 0.0])
        rewards = [env.step(STAND)[1][0] for _ in range(2)]
        shoot_at_red_goal(scene, env, 0)
        _, reward, done, extras = env.step(STAND)
        rewards.append(reward[0])
        self.assertEqual(done.tolist(), [True, False])
        ledger = {name: extras["episodes"][f"ledger_{name}"][0] for name in LEDGER}

        paid = sum(gamma**tick * value for tick, value in enumerate(rewards))
        parts = ledger["goal"] + ledger["shaping"] - ledger["touchdown_charge"] - ledger["floor_charge"]
        torch.testing.assert_close(parts - ledger["contact_charge"], paid)
        three_ticks = 1.0 + gamma + gamma**2
        torch.testing.assert_close(ledger["goal"], torch.tensor([1.0, 1.0, -1.0, -1.0]) * gamma**2)
        torch.testing.assert_close(ledger["touchdown_charge"], torch.tensor([0.0, 1.0, 0.0, 0.0]))
        torch.testing.assert_close(ledger["floor_charge"], torch.tensor([0.0, 2.0 * dt * three_ticks, 0.0, 0.0]))
        contact = 0.5 * dt * three_ticks
        torch.testing.assert_close(ledger["contact_charge"], torch.tensor([contact, 0.0, 0.0, contact]))
        self.assertNotEqual(float(ledger["shaping"][2]), 0.0)
        # A new episode starts a new ledger.
        torch.testing.assert_close(env.ledger["goal"][0], torch.zeros(4))


class FloorContactTest(unittest.TestCase):
    """A robot is charged when a part other than its feet is on the floor:
    once per touchdown and then for every step it stays down."""

    @staticmethod
    def pair(touchdown: float = 1.0, per_second: float = 2.0) -> tuple[list[FakeTeamScene], list[TeamSoccerEnv]]:
        """Two identical environments (same starts) with the penalty on."""

        scenes, envs = [], []
        for _ in range(2):
            scene = FakeTeamScene(num_envs=2)
            envs.append(
                TeamSoccerEnv(
                    scene=scene,
                    reset_sampler=TeamADR(num_envs=2, num_versus_best_envs=0, seed=5),
                    shaping=PotentialShaping(ShapingWeights(), gamma=0.99),
                    floor_contact_penalty=touchdown,
                    floor_contact_penalty_per_second=per_second,
                )
            )
            scenes.append(scene)
        return scenes, envs

    def test_lying_down_costs_a_touchdown_then_every_step(self) -> None:
        scenes, envs = self.pair()
        # Robot 1 of the second environment lies on its belly: base and
        # hips a few centimetres off the floor, the same in both scenes
        # otherwise.
        robot = scenes[1].robots[1].data
        robot.body_pos_w[0, :, 2] = 0.05
        differences = []
        for _ in range(3):
            rewards = [env.step(STAND)[1] for env in envs]
            differences.append(rewards[1][0] - rewards[0][0])
        step = 2.0 * scenes[0].step_dt
        torch.testing.assert_close(differences[0], torch.tensor([0.0, -1.0 - step, 0.0, 0.0]))
        torch.testing.assert_close(differences[1], torch.tensor([0.0, -step, 0.0, 0.0]))
        torch.testing.assert_close(differences[2], torch.tensor([0.0, -step, 0.0, 0.0]))

    def test_feet_on_the_floor_are_free_and_a_robot_on_its_side_is_not(self) -> None:
        scenes, envs = self.pair()
        # Robot 0: standing, only its feet low.  Robot 2: tipped onto its side
        # (gravity along its body y axis) with every part at standing height.
        names = scenes[1].robots[0].body_names
        feet = [index for index, name in enumerate(names) if name.endswith("_foot")]
        scenes[1].robots[0].data.body_pos_w[0, feet, 2] = 0.02
        scenes[1].robots[2].data.projected_gravity_b[0] = torch.tensor([0.0, -1.0, 0.0])
        rewards = [env.step(STAND)[1] for env in envs]
        difference = rewards[1][0] - rewards[0][0]
        self.assertAlmostEqual(float(difference[0]), 0.0, places=5)
        self.assertLess(float(difference[2]), -1.0)

    def test_episodes_record_time_on_the_floor(self) -> None:
        scenes, envs = self.pair()
        scenes[0].robots[3].data.body_pos_w[0, :, 2] = 0.05
        for _ in range(3):
            envs[0].step(STAND)
        shoot_at_red_goal(scenes[0], envs[0], 0)
        episodes = envs[0].step(STAND)[3]["episodes"]
        self.assertEqual(episodes["floor_touchdowns"][0].tolist(), [0, 0, 0, 1])
        torch.testing.assert_close(episodes["floor_seconds"][0], torch.tensor([0.0, 0.0, 0.0, 4 * scenes[0].step_dt]))


class FallTest(unittest.TestCase):
    """Falling ends nothing, as in the single-robot task
    (``tests/test_terminations.py``): a robot tipped over on the floor, its
    base pressed on it, leaves the episode running to the next goal or the
    horizon, a goal its team scores while it is down counts, and the
    episode records the fall and the time down."""

    @staticmethod
    def knock_down(scene: FakeTeamScene, env: int, robot: int) -> None:
        """Robot ``robot`` of env ``env`` lies on its side: gravity along its
        body y axis, every link 5 cm off the floor, the base pressed on it."""

        data = scene.robots[robot].data
        data.projected_gravity_b[env] = torch.tensor([0.0, -1.0, 0.0])
        data.body_pos_w[env, :, 2] = 0.05
        scene.push_link(env, robot, "base", (0.0, 0.0, 50.0))

    def test_a_fallen_robot_ends_nothing_and_its_team_still_scores(self) -> None:
        scene, env = make_env()
        self.knock_down(scene, 0, 2)
        steps = 100
        for _ in range(steps):
            done = env.step(STAND)[2]
            self.assertFalse(bool(done.any()))
        # Blue scores in env 0 while robot 2 still lies there.
        side = -float(env.red_goal_side[0])
        scene.place_ball(0, (side * (GOAL_CENTER_X_M - 0.05), 0.0), (side * 10.0, 0.0))
        _, _, done, extras = env.step(STAND)
        episodes = extras["episodes"]
        self.assertEqual(done.tolist(), [True, False])
        self.assertTrue(bool(episodes["blue_goal"][0]))
        self.assertEqual(int(episodes["episode_steps"][0]), steps + 1)
        self.assertEqual(episodes["falls"][0].tolist(), [0, 0, 1, 0])
        self.assertEqual(episodes["floor_touchdowns"][0].tolist(), [0, 0, 1, 0])
        self.assertAlmostEqual(float(episodes["floor_seconds"][0, 2]), (steps + 1) * scene.step_dt, places=4)

    def test_every_robot_down_all_episode_still_plays_to_the_horizon(self) -> None:
        scene = FakeTeamScene(num_envs=2)
        env = TeamSoccerEnv(
            scene=scene,
            reset_sampler=TeamADR(num_envs=2, num_versus_best_envs=0, seed=5),
            shaping=PotentialShaping(ShapingWeights(), gamma=0.99),
            episode_seconds=1.0,
        )
        for robot in range(4):
            self.knock_down(scene, 0, robot)
        for _ in range(env.max_episode_length - 1):
            done = env.step(STAND)[2]
            self.assertFalse(bool(done.any()))
        _, _, done, extras = env.step(STAND)
        episodes = extras["episodes"]
        self.assertEqual(done.tolist(), [True, True])
        self.assertEqual(episodes["timeout"].tolist(), [True, True])
        self.assertEqual(episodes["falls"][0].tolist(), [1, 1, 1, 1])
        self.assertEqual(episodes["falls"][1].tolist(), [0, 0, 0, 0])


class RobotContactTest(unittest.TestCase):
    """Both robots of a contact are charged, teammates and opponents alike,
    for every step they stay in touch, at a rate that doubles with every
    ``doubling_seconds`` of contact (a brief touch costs little, a long
    clinch more and more) up to a goal a second.  A contact is
    physics saying that a link of one robot pushes on a link of another (the
    filtered robot-robot contact sensors), whichever links they are: neither
    closeness nor a contact force from the floor or the ball is one."""

    @staticmethod
    def pair(
        per_second: float = 0.5, doubling_seconds: float = math.inf
    ) -> tuple[list[FakeTeamScene], list[TeamSoccerEnv]]:
        """Two identical environments (same starts) with the penalty on."""

        scenes, envs = [], []
        for _ in range(2):
            scene = FakeTeamScene(num_envs=2)
            envs.append(
                TeamSoccerEnv(
                    scene=scene,
                    reset_sampler=TeamADR(num_envs=2, num_versus_best_envs=0, seed=5),
                    shaping=PotentialShaping(ShapingWeights(), gamma=0.99),
                    robot_contact_penalty_per_second=per_second,
                    robot_contact_doubling_seconds=doubling_seconds,
                )
            )
            scenes.append(scene)
        return scenes, envs

    @staticmethod
    def bring_link_near(scene: FakeTeamScene, mover: int, target: int, gap_m: float) -> None:
        """Put robot ``mover``'s Head_upper ``gap_m`` from robot ``target``'s base in env 0."""

        target_base = scene.robots[target].data.body_pos_w[0, 0]
        scene.robots[mover].data.body_pos_w[0, 3] = target_base + torch.tensor([gap_m, 0.0, 0.0])

    def test_both_robots_pay_every_step_in_touch(self) -> None:
        scenes, envs = self.pair()
        scenes[1].press(0, 0, "Head_upper", 3, "base", 30.0)  # opponents
        step = 0.5 * scenes[0].step_dt
        for _ in range(3):
            rewards = [env.step(STAND)[1] for env in envs]
            torch.testing.assert_close(rewards[1][0] - rewards[0][0], torch.tensor([-step, 0.0, 0.0, -step]))

    def test_the_rate_doubles_with_every_doubling_seconds_of_contact(self) -> None:
        dt = 0.02
        scenes, envs = self.pair(per_second=0.25, doubling_seconds=2 * dt)
        scenes[1].press(0, 1, "base", 2, "base", 30.0)
        for k in range(4):
            rewards = [env.step(STAND)[1] for env in envs]
            charge = 0.25 * dt * 2.0 ** (k / 2)
            torch.testing.assert_close(rewards[1][0] - rewards[0][0], torch.tensor([0.0, -charge, -charge, 0.0]))

    def test_time_apart_pays_back_contact_time_so_a_brief_gap_does_not_reset_it(self) -> None:
        """Otherwise robots could step apart for a tick to clear the count."""

        dt = 0.02
        scenes, envs = self.pair(per_second=0.2, doubling_seconds=2 * dt)
        scenes[1].press(0, 1, "base", 2, "base", 30.0)
        for _ in range(5):
            for env in envs:
                env.step(STAND)
        scenes[1].press(0, 1, "base", 2, "base", 0.0)
        rewards = [env.step(STAND)[1] for env in envs]
        torch.testing.assert_close(rewards[1][0], rewards[0][0])
        scenes[1].press(0, 1, "base", 2, "base", 30.0)
        rewards = [env.step(STAND)[1] for env in envs]
        charge = 0.2 * dt * 2.0 ** (4 / 2)
        torch.testing.assert_close(rewards[1][0] - rewards[0][0], torch.tensor([0.0, -charge, -charge, 0.0]))

    def test_the_rate_stops_at_a_goal_a_second(self) -> None:
        dt = 0.02
        scenes, envs = self.pair(per_second=0.5, doubling_seconds=dt)
        scenes[1].press(0, 1, "base", 2, "base", 30.0)
        for _ in range(10):
            rewards = [env.step(STAND)[1] for env in envs]
        torch.testing.assert_close(rewards[1][0] - rewards[0][0], torch.tensor([0.0, -dt, -dt, 0.0]))

    def test_teammates_pay_too(self) -> None:
        scenes, envs = self.pair()
        scenes[1].press(0, 2, "Head_upper", 3, "base", 30.0)
        rewards = [env.step(STAND)[1] for env in envs]
        step = 0.5 * scenes[0].step_dt
        torch.testing.assert_close(rewards[1][0] - rewards[0][0], torch.tensor([0.0, 0.0, -step, -step]))

    def test_any_links_count_feet_and_far_apart_origins_included(self) -> None:
        """Stepping on another robot is touching it, however far apart the
        two links' origins are."""

        scenes, envs = self.pair()
        scenes[1].press(0, 0, "FL_foot", 2, "base", 5.0)
        rewards = [env.step(STAND)[1] for env in envs]
        step = 0.5 * scenes[0].step_dt
        torch.testing.assert_close(rewards[1][0] - rewards[0][0], torch.tensor([-step, 0.0, -step, 0.0]))

    def test_a_contact_force_from_the_floor_or_ball_beside_a_robot_is_free(self) -> None:
        """A link pressed on the floor or the ball, right next to another
        robot, feels a contact force but touches no robot."""

        scenes, envs = self.pair()
        self.bring_link_near(scenes[1], mover=0, target=3, gap_m=0.1)
        scenes[1].push_link(0, 0, "Head_upper", (30.0, 0.0, 0.0))
        rewards = [env.step(STAND)[1] for env in envs]
        torch.testing.assert_close(rewards[1][0], rewards[0][0])

    def test_a_near_miss_is_free(self) -> None:
        scenes, envs = self.pair()
        self.bring_link_near(scenes[1], mover=0, target=3, gap_m=0.05)
        rewards = [env.step(STAND)[1] for env in envs]
        torch.testing.assert_close(rewards[1][0], rewards[0][0])

    def test_episodes_record_contact_by_kind_of_robot(self) -> None:
        scenes, envs = self.pair()
        scenes[0].press(0, 0, "Head_upper", 1, "base", 30.0)  # teammates
        scenes[0].press(0, 2, "Head_upper", 1, "RL_thigh", 30.0)  # opponents
        for _ in range(3):
            envs[0].step(STAND)
        shoot_at_red_goal(scenes[0], envs[0], 0)
        episodes = envs[0].step(STAND)[3]["episodes"]
        seconds = 4 * scenes[0].step_dt
        self.assertEqual(episodes["robot_touches"][0].tolist(), [1, 1, 1, 0])
        torch.testing.assert_close(episodes["teammate_contact_seconds"][0], torch.tensor([seconds, seconds, 0.0, 0.0]))
        torch.testing.assert_close(episodes["opponent_contact_seconds"][0], torch.tensor([0.0, seconds, seconds, 0.0]))

    def test_each_pair_of_robots_is_sensed_once(self) -> None:
        """The contact force between two robots is equal and opposite, so
        only each pair's lower-numbered robot carries sensors, filtered
        against the later robots' links: half the filter pairs, which cost
        PhysX startup and step time at scale."""

        self.assertEqual([len(row) for row in ROBOT_CONTACT_SENSORS], [19, 19, 19, 0])

    def test_robot_contact_forces_name_the_pair(self) -> None:
        """For recordings: the largest force between each two robots."""

        scenes, envs = self.pair()
        scenes[0].press(1, 3, "FR_calf", 1, "Head_lower", 12.0)
        forces = envs[0].robot_contact_forces()
        self.assertEqual(tuple(forces.shape), (2, 4, 4))
        expected = torch.zeros(4, 4)
        expected[1, 3] = expected[3, 1] = 12.0
        torch.testing.assert_close(forces[1], expected)
        torch.testing.assert_close(forces[0], torch.zeros(4, 4))


if __name__ == "__main__":
    unittest.main()
