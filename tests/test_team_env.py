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

if __name__ == "__main__":
    unittest.main()
