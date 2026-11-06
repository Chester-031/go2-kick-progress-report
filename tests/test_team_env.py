"""The 2v2 task over a fake four-robot scene (``tests.fake_team_scene``)."""

from __future__ import annotations

import unittest

import torch

from robot_soccer.shaping import PotentialShaping, ShapingWeights
from robot_soccer.team_adr import TeamADR
from robot_soccer.team_env import TeamSoccerEnv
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



class RobotContactTest(unittest.TestCase):
    """Both robots of a contact are charged, teammates and opponents alike:
    once per touch and then for every step they stay in touch.  A contact is
    a link feeling a contact force that the floor or the ball cannot explain
    while another robot is within reach of it: closeness alone is not one."""

    @staticmethod
    def pair(touch: float = 1.0, per_second: float = 2.0) -> tuple[list[FakeTeamScene], list[TeamSoccerEnv]]:
        """Two identical environments (same starts) with the penalty on."""

        scenes, envs = [], []
        for _ in range(2):
            scene = FakeTeamScene(num_envs=2)
            envs.append(
                TeamSoccerEnv(
                    scene=scene,
                    reset_sampler=TeamADR(num_envs=2, num_versus_best_envs=0, seed=5),
                    shaping=PotentialShaping(ShapingWeights(), gamma=0.99),
                    robot_contact_penalty=touch,
                    robot_contact_penalty_per_second=per_second,
                )
            )
            scenes.append(scene)
        return scenes, envs

    @staticmethod
    def bring_link_near(scene: FakeTeamScene, mover: int, target: int, gap_m: float) -> None:
        """Put one link of robot ``mover`` ``gap_m`` from robot ``target``'s base in env 0."""

        target_base = scene.robots[target].data.body_pos_w[0, 0]
        scene.robots[mover].data.body_pos_w[0, 3] = target_base + torch.tensor([gap_m, 0.0, 0.0])

    @classmethod
    def touch(cls, scene: FakeTeamScene, mover: int, target: int, gap_m: float) -> None:
        """``bring_link_near``, with the link (``Head_upper``) and the
        target's base pushing on each other: 30 N, equal and opposite."""

        cls.bring_link_near(scene, mover, target, gap_m)
        scene.push_link(0, mover, "Head_upper", (30.0, 0.0, 0.0))
        scene.push_link(0, target, "base", (-30.0, 0.0, 0.0))

    def test_both_robots_pay_once_per_touch_then_every_step(self) -> None:
        scenes, envs = self.pair()
        self.touch(scenes[1], mover=0, target=3, gap_m=0.1)  # opponents
        differences = []
        for _ in range(3):
            rewards = [env.step(STAND)[1] for env in envs]
            differences.append(rewards[1][0] - rewards[0][0])
        step = 2.0 * scenes[0].step_dt
        torch.testing.assert_close(differences[0], torch.tensor([-1.0 - step, 0.0, 0.0, -1.0 - step]))
        torch.testing.assert_close(differences[1], torch.tensor([-step, 0.0, 0.0, -step]))
        torch.testing.assert_close(differences[2], torch.tensor([-step, 0.0, 0.0, -step]))

    def test_teammates_pay_too(self) -> None:
        scenes, envs = self.pair()
        self.touch(scenes[1], mover=2, target=3, gap_m=0.1)
        rewards = [env.step(STAND)[1] for env in envs]
        step = 2.0 * scenes[0].step_dt
        torch.testing.assert_close(rewards[1][0] - rewards[0][0], torch.tensor([0.0, 0.0, -1.0 - step, -1.0 - step]))

    def test_bodies_pressed_together_count_with_their_link_origins_apart(self) -> None:
        """Two links whose surfaces touch can have origins 0.2 m or more
        apart (each reaches about 0.1 m from its origin)."""

        scenes, envs = self.pair()
        self.touch(scenes[1], mover=0, target=3, gap_m=0.25)
        rewards = [env.step(STAND)[1] for env in envs]
        step = 2.0 * scenes[0].step_dt
        torch.testing.assert_close(rewards[1][0] - rewards[0][0], torch.tensor([-1.0 - step, 0.0, 0.0, -1.0 - step]))

    def test_links_close_without_a_contact_force_are_free(self) -> None:
        scenes, envs = self.pair()
        self.bring_link_near(scenes[1], mover=0, target=3, gap_m=0.1)
        rewards = [env.step(STAND)[1] for env in envs]
        torch.testing.assert_close(rewards[1][0], rewards[0][0])

    def test_a_link_pressed_on_the_floor_beside_a_robot_is_free(self) -> None:
        scenes, envs = self.pair()
        self.bring_link_near(scenes[1], mover=0, target=3, gap_m=0.25)
        scenes[1].robots[0].data.body_pos_w[0, 3, 2] = 0.04  # Head_upper on the floor
        scenes[1].push_link(0, 0, "Head_upper", (0.0, 0.0, 40.0))
        rewards = [env.step(STAND)[1] for env in envs]
        torch.testing.assert_close(rewards[1][0], rewards[0][0])

    def test_a_link_on_the_ball_beside_a_robot_is_free(self) -> None:
        scenes, envs = self.pair()
        self.bring_link_near(scenes[1], mover=0, target=3, gap_m=0.25)
        head = scenes[1].robots[0].data.body_pos_w[0, 3] - scenes[1].scene.env_origins[0]
        scenes[1].place_ball(0, (float(head[0]) - 0.15, float(head[1])))
        scenes[0].place_ball(0, (float(head[0]) - 0.15, float(head[1])))
        scenes[1].push_link(0, 0, "Head_upper", (30.0, 0.0, 0.0))
        rewards = [env.step(STAND)[1] for env in envs]
        torch.testing.assert_close(rewards[1][0], rewards[0][0])

    def test_a_near_miss_is_free(self) -> None:
        scenes, envs = self.pair()
        self.bring_link_near(scenes[1], mover=0, target=3, gap_m=0.2)
        rewards = [env.step(STAND)[1] for env in envs]
        torch.testing.assert_close(rewards[1][0], rewards[0][0])

    def test_episodes_record_contact_by_kind_of_robot(self) -> None:
        scenes, envs = self.pair()
        self.touch(scenes[0], mover=0, target=1, gap_m=0.1)  # teammates
        self.touch(scenes[0], mover=2, target=1, gap_m=-0.25)  # opponents, clear of robot 0
        for _ in range(3):
            envs[0].step(STAND)
        shoot_at_red_goal(scenes[0], envs[0], 0)
        episodes = envs[0].step(STAND)[3]["episodes"]
        seconds = 4 * scenes[0].step_dt
        self.assertEqual(episodes["robot_touches"][0].tolist(), [1, 1, 1, 0])
        torch.testing.assert_close(episodes["teammate_contact_seconds"][0], torch.tensor([seconds, seconds, 0.0, 0.0]))
        torch.testing.assert_close(episodes["opponent_contact_seconds"][0], torch.tensor([0.0, seconds, seconds, 0.0]))

if __name__ == "__main__":
    unittest.main()
