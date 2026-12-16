"""A policy decision held over several 50 Hz ticks (``TeamSoccerEnv.step_held``)."""

from __future__ import annotations

import unittest

import torch

from robot_soccer.shaping import PotentialShaping, ShapingWeights
from robot_soccer.task_limits import GOAL_CENTER_X_M
from robot_soccer.team_adr import TeamADR
from robot_soccer.team_env import TeamSoccerEnv
from tests.fake_team_scene import FakeTeamScene

GAMMA = 0.9


def make_env() -> tuple[FakeTeamScene, TeamSoccerEnv]:
    """Two self-play environments from the ADR start point."""

    scene = FakeTeamScene(num_envs=2)
    env = TeamSoccerEnv(
        scene=scene,
        reset_sampler=TeamADR(num_envs=2, num_versus_best_envs=0, seed=5),
        shaping=PotentialShaping(ShapingWeights(), gamma=GAMMA),
    )
    return scene, env


def record_actions(scene: FakeTeamScene) -> list[torch.Tensor]:
    """The ``[N,48]`` action of every tick the scene is stepped from now on."""

    sent: list[torch.Tensor] = []
    original = scene.step

    def step(actions: torch.Tensor) -> None:
        sent.append(actions.clone())
        original(actions)

    scene.step = step  # type: ignore[method-assign]
    return sent


def potential(env: TeamSoccerEnv) -> torch.Tensor:
    """``[N,4]`` Phi of the current state."""

    robot = env._robot_state()
    ball = env.ball.data.root_pos_w[:, :2] - env.origins[:, :2]
    return env.shaping.potential(env._shaping_state(robot, ball)).reshape(env.num_envs, 4)


class HeldStepTest(unittest.TestCase):
    def test_one_tick_is_the_same_as_a_plain_step(self) -> None:
        results = []
        for held in (False, True):
            scene, env = make_env()
            scene.robot_velocity_xy[0, 1, 1] = 0.5
            action = torch.ones(2, 4, 12)
            results.append(
                env.step_held(action, ticks=1, tick_gamma=GAMMA)[:3] if held else env.step(action)[:3]
            )
        for plain, held in zip(*results):
            torch.testing.assert_close(plain, held)

    def test_holds_the_action_for_every_tick(self) -> None:
        scene, env = make_env()
        sent = record_actions(scene)
        action = torch.arange(2 * 4 * 12, dtype=torch.float32).reshape(2, 4, 12)
        env.step_held(action, ticks=10, tick_gamma=GAMMA)
        self.assertEqual(len(sent), 10)
        for tick_action in sent:
            torch.testing.assert_close(tick_action, action.reshape(2, 48))

    def test_shaping_telescopes_over_the_decision_as_potential_shaping_needs(self) -> None:
        """Summed with the tick discount, a decision's shaping is exactly
        gamma^ticks Phi(s') - Phi(s), so PPO with discount gamma^ticks sees
        potential-based shaping and it still cannot change the best policy."""

        scene, env = make_env()
        scene.robot_velocity_xy[0, 1, 1] = 0.5
        start = potential(env)
        _, reward, done, _ = env.step_held(torch.zeros(2, 4, 12), ticks=10, tick_gamma=GAMMA)
        self.assertFalse(bool(done.any()))
        torch.testing.assert_close(reward, GAMMA**10 * potential(env) - start, atol=1e-5, rtol=0.0)

    def test_a_goal_mid_decision_ends_the_transition_and_keeps_its_record(self) -> None:
        """The goal is judged at its own tick and credited with that tick's
        discount; ticks after it belong to the next episode, earn this
        transition nothing, and stand still rather than replay the old
        episode's action."""

        scene, env = make_env()
        sent = record_actions(scene)
        side = float(env.red_goal_side[0])
        # Crosses the line on the third tick.
        scene.place_ball(0, (side * (GOAL_CENTER_X_M - 0.5), 0.0), (side * 10.0, 0.0))
        start = potential(env)[0, 0]
        action = torch.ones(2, 4, 12)
        _, reward, done, episodes = env.step_held(action, ticks=10, tick_gamma=GAMMA)

        self.assertTrue(bool(done[0]))
        self.assertFalse(bool(done[1]))
        self.assertEqual(len(episodes), 1)
        self.assertTrue(bool(episodes[0]["red_goal"][0]))
        self.assertEqual(int(episodes[0]["episode_steps"][0]), 3)
        # Terminal Phi counts as 0, so: goal at tick 3, shaping -Phi(s0).
        torch.testing.assert_close(reward[0, 0], GAMMA**2 * 1.0 - start, atol=1e-5, rtol=0.0)
        self.assertEqual(float(sent[2][0].abs().sum()), 2 * 4 * 12 / 2)
        self.assertEqual(float(sent[3][0].abs().sum()), 0.0)
        self.assertEqual(float(sent[3][1].abs().sum()), 2 * 4 * 12 / 2)

    def test_native_rate_robots_choose_their_action_every_tick(self) -> None:
        """A frozen 50 Hz opponent keeps acting at 50 Hz against a slower
        learner; ``every_tick`` sees the current observation each tick."""

        scene, env = make_env()
        sent = record_actions(scene)
        calls = []

        def every_tick(action: torch.Tensor, observation: torch.Tensor) -> None:
            calls.append(observation.shape)
            action[:, 2:] = float(len(calls))

        env.step_held(torch.zeros(2, 4, 12), ticks=3, tick_gamma=GAMMA, every_tick=every_tick)
        self.assertEqual(calls, [(2, 4, env.observation.shape[2])] * 3)
        self.assertEqual([float(tick[0, 47]) for tick in sent], [1.0, 2.0, 3.0])
        self.assertEqual([float(tick[0, 0]) for tick in sent], [0.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
