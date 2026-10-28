"""The 2v2 soccer task over the four-robot Isaac Lab scene.

Robots 0 and 1 are red, 2 and 3 blue (``team_adr.ROBOT_TEAM``).  Every
policy step each robot sends 12 joint-position actions (one native 50 Hz
tick).  After the tick the task checks, per environment:

- a goal: the ball's centre past a goal line inside the mouth scores for
  the team attacking that goal (whoever touched it last);
- ball out over a side or end line, or any robot out of the walled arena:
  the episode ends with no score (a goal on that tick does not count);
- the 20 s horizon: the episode ends with no score.

Falls end nothing; episodes count them.  Touching the ball is judged from
geometry (``TeamSoccerEnv._near_ball``): the scene has no ball contact
sensor (see ``team_env_cfg``).

Rewards, per robot: +1 when its team scores and -1 when it concedes, plus
the potential-based shaping of ``shaping`` (ball to the goal its team
attacks, the robot to the ball, base height, upright; zero potential after
any terminal transition, so the horizon is a true finite horizon and PPO
never bootstraps across it), plus the stock Go2 motion regularizers (joint
torque, joint acceleration, action rate at the stock weights).

Each robot's observation (``TEAM_OBSERVATION_DIM``) is the single-robot
70-D observation (``observations.build_entity_observation``: 48-D stock
proprioception and 22 task features), with its nearest opponent in the
opponent slot, followed by 8 features: its teammate's and its other
opponent's position and velocity, in its body frame.

Starts come from a ``team_adr.TeamADR``-like sampler called with the env
ids being reset; its tags come back in the finished-episode records
(``extras["episodes"]``, one row per finished environment).
"""

from __future__ import annotations

from typing import Any, Callable

import torch

from .config import POLICY_OBSERVATION_DIM, FieldGeometry
from .contact import ROBOT_BODY_NAMES
from .observations import build_entity_observation, world_to_body, yaw_from_quaternion_wxyz
from .shaping import PotentialShaping, ShapingState
from .task_limits import (
    BALL_SIDE_BOUNDARY_M,
    BASE_FALL_FORCE_THRESHOLD_N,
    GOAL_CENTER_X_M,
    ROBOT_ARENA_HALF_LENGTH_M,
    ROBOT_ARENA_HALF_WIDTH_M,
    TERMINAL_GOAL_HALF_WIDTH_M,
)
from .team_adr import NUM_ROBOTS, ROBOT_TEAM, TeamStart

# Names of each robot's scene entities, in robot order (``team_env_cfg``).
ROBOT_ASSETS = ("robot", "robot_1", "robot_2", "robot_3")
ROBOT_PRIMS = ("Robot", "Robot_1", "Robot_2", "Robot_3")
OBSERVATION_GROUPS = ("policy", "robot_1", "robot_2", "robot_3")
CONTACT_SENSORS = ("contact_forces", "contact_forces_1", "contact_forces_2", "contact_forces_3")
TEAM_EXTRA_FEATURES = 8
TEAM_OBSERVATION_DIM = POLICY_OBSERVATION_DIM + TEAM_EXTRA_FEATURES
# Columns of the single-robot observation that describe its opponent (body
# x, y, vx, vy, present): always zero in single-robot training, so a frozen
# single-robot policy playing here is shown zeros there.
SINGLE_ROBOT_OPPONENT_COLUMNS = slice(60, 65)
OUTCOMES = ("red_goal", "blue_goal", "boundary", "timeout")
# A robot touches the ball when the ball's centre is this close to one of
# its body origins (``TeamSoccerEnv._near_ball``).
TOUCH_DISTANCE_M = 0.21
# Guards against a physics blow-up (robots colliding can spike a joint's
# acceleration and velocity by orders of magnitude for a tick).  The motion
# penalty of a normal step is at most about 0.3 per robot, a goal is 1; one
# blow-up tick cost about -600 and sent PPO's value loss to infinity
# (velocity pilot, iteration 1517).  Both bounds only touch such ticks, and
# the environment counts how often they bite.
REGULARIZER_FLOOR = -1.0
OBSERVATION_LIMIT = 100.0
# Stock Go2 regularizer weights (per second; times the 0.02 s step).
TORQUE_WEIGHT = -2.0e-4
JOINT_ACCELERATION_WEIGHT = -2.5e-7
ACTION_RATE_WEIGHT = -0.01


class TeamSoccerEnv:
    """2v2 soccer: ``step`` takes ``[N,4,12]`` actions and returns
    ``[N,4,D]`` observations, ``[N,4]`` rewards, ``[N]`` dones and extras."""

    def __init__(
        self,
        *,
        scene: Any,
        reset_sampler: Callable[[torch.Tensor], TeamStart],
        shaping: PotentialShaping,
        episode_seconds: float = 20.0,
        geometry: FieldGeometry = FieldGeometry(),
    ) -> None:
        self.scene = scene
        self.device = torch.device(scene.device)
        self.num_envs = int(scene.num_envs)
        self.robots = [scene.scene[name] for name in ROBOT_ASSETS]
        self.ball = scene.scene["ball"]
        self.base_contacts = [scene.scene[name] for name in CONTACT_SENSORS]
        for robot in self.robots:
            if sorted(robot.body_names) != sorted(ROBOT_BODY_NAMES):
                raise RuntimeError(f"robot bodies changed: {robot.body_names}")
        self.step_dt = float(scene.step_dt)
        self.max_episode_length = round(episode_seconds / self.step_dt)
        self.reset_sampler = reset_sampler
        self.shaping = shaping
        self.geometry = geometry
        self.origins = scene.scene.env_origins
        team = torch.tensor(ROBOT_TEAM, device=self.device)
        self.is_red = team == 0
        # Each robot's teammate, and its two opponents.
        self.teammate = torch.tensor([1, 0, 3, 2], device=self.device)
        self.opponents = torch.tensor([[2, 3], [2, 3], [0, 1], [0, 1]], device=self.device)

        n = self.num_envs
        self.red_goal_side = torch.ones(n, dtype=torch.long, device=self.device)
        self.episode_length = torch.zeros(n, dtype=torch.long, device=self.device)
        self.touched = torch.zeros(n, NUM_ROBOTS, dtype=torch.bool, device=self.device)
        self.down = torch.zeros(n, NUM_ROBOTS, dtype=torch.bool, device=self.device)
        self.falls = torch.zeros(n, NUM_ROBOTS, dtype=torch.long, device=self.device)
        self.shaping_return = torch.zeros(n, NUM_ROBOTS, device=self.device)
        self.regularizer_return = torch.zeros(n, NUM_ROBOTS, device=self.device)
        # How far each robot's base has walked this episode (statue robots: 0).
        self.travel = torch.zeros(n, NUM_ROBOTS, device=self.device)
        self.reset_tags: dict[str, torch.Tensor] = {}
        # Robot-steps where a blow-up guard bit, since construction.
        self.regularizer_floor_hits = 0
        self.observation_clips = 0
        self._reset_idx(torch.arange(n, device=self.device))
        self.observation = self._observe()

    # ------------------------------------------------------------------ state
    def _robot_state(self) -> dict[str, torch.Tensor]:
        """``[N,4,...]`` positions (env-local xy), heights, up axes."""

        position = torch.stack([robot.data.root_pos_w for robot in self.robots], dim=1)
        return {
            "xy": position[..., :2] - self.origins[:, None, :2],
            "height": position[..., 2] - self.origins[:, None, 2],
            "up": torch.stack([-robot.data.projected_gravity_b[:, 2] for robot in self.robots], dim=1),
        }

    def _attacked_goal_xy(self) -> torch.Tensor:
        """``[N,4,2]`` env-local centre of the goal each robot attacks."""

        side = torch.where(self.is_red[None, :], self.red_goal_side[:, None], -self.red_goal_side[:, None])
        goal = torch.zeros(self.num_envs, NUM_ROBOTS, 2, device=self.device)
        goal[..., 0] = side.float() * GOAL_CENTER_X_M
        return goal

    def _shaping_state(self, robot: dict[str, torch.Tensor], ball_xy: torch.Tensor) -> ShapingState:
        return ShapingState(
            robot["xy"].reshape(-1, 2),
            ball_xy[:, None, :].expand(-1, NUM_ROBOTS, -1).reshape(-1, 2),
            self._attacked_goal_xy().reshape(-1, 2),
            robot["height"].reshape(-1),
            robot["up"].reshape(-1),
        )

    # ------------------------------------------------------------------ reset
    def _reset_idx(self, env_ids: torch.Tensor) -> None:
        ids = env_ids.to(self.device, torch.long)
        count = int(ids.numel())
        if count == 0:
            return
        self.scene._reset_idx(ids)
        start = self.reset_sampler(ids)
        origins = self.origins[ids]
        robot_xy = start.robot_xy.to(self.device)
        robot_yaw = start.robot_yaw.to(self.device)
        for index, robot in enumerate(self.robots):
            joints = robot.data.default_joint_pos[ids]
            robot.write_joint_state_to_sim(joints, torch.zeros_like(joints), env_ids=ids)
            pose = torch.zeros(count, 7, device=self.device)
            pose[:, :2] = origins[:, :2] + robot_xy[:, index]
            pose[:, 2] = origins[:, 2] + robot.data.default_root_state[ids, 2]
            pose[:, 3] = torch.cos(robot_yaw[:, index] / 2.0)
            pose[:, 6] = torch.sin(robot_yaw[:, index] / 2.0)
            robot.write_root_pose_to_sim(pose, env_ids=ids)
            robot.write_root_velocity_to_sim(torch.zeros(count, 6, device=self.device), env_ids=ids)
        ball_state = self.ball.data.default_root_state[ids].clone()
        ball_state[:, :3] += origins
        ball_state[:, :2] = origins[:, :2] + start.ball_xy.to(self.device)
        self.ball.write_root_pose_to_sim(ball_state[:, :7], env_ids=ids)
        self.ball.write_root_velocity_to_sim(ball_state[:, 7:], env_ids=ids)
        self.red_goal_side[ids] = start.red_goal_side.to(self.device)
        for name, value in start.tags.items():
            if name not in self.reset_tags:
                self.reset_tags[name] = torch.zeros(
                    (self.num_envs, *value.shape[1:]), dtype=value.dtype, device=self.device
                )
            self.reset_tags[name][ids] = value.to(self.device)
        self.episode_length[ids] = 0
        self.touched[ids] = False
        self.down[ids] = False
        self.falls[ids] = 0
        self.shaping_return[ids] = 0.0
        self.regularizer_return[ids] = 0.0
        self.travel[ids] = 0.0
        # Sensor resets last: reading sensor data after them would restore
        # the previous episode's terminal contacts.
        for sensor in self.base_contacts:
            sensor.reset(ids)

    # ------------------------------------------------------------ observation
    def _observe(self) -> torch.Tensor:
        groups = self.scene.observation_manager.compute()
        proprio = torch.stack([groups[name] for name in OBSERVATION_GROUPS], dim=1)
        n = self.num_envs
        position = torch.stack([robot.data.root_pos_w for robot in self.robots], dim=1)
        velocity = torch.stack([robot.data.root_lin_vel_w for robot in self.robots], dim=1)
        quaternion = torch.stack([robot.data.root_quat_w for robot in self.robots], dim=1)
        yaw = yaw_from_quaternion_wxyz(quaternion.reshape(-1, 4)).reshape(n, NUM_ROBOTS)
        # Opponents of each robot, nearest first.
        opponent_position = position[:, self.opponents]  # [N,4,2,3]
        opponent_velocity = velocity[:, self.opponents]
        distance = torch.linalg.vector_norm(opponent_position[..., :2] - position[:, :, None, :2], dim=-1)
        order = distance.argsort(dim=2)
        opponent_position = opponent_position.gather(2, order[..., None].expand(-1, -1, -1, 3))
        opponent_velocity = opponent_velocity.gather(2, order[..., None].expand(-1, -1, -1, 3))
        goal_xy_w = self.origins[:, None, :2] + self._attacked_goal_xy() * (
            self.geometry.field_half_length / GOAL_CENTER_X_M
        )
        remaining = 1.0 - self.episode_length.float() / float(self.max_episode_length)

        def per_robot(value: torch.Tensor) -> torch.Tensor:
            return value[:, None].expand(n, NUM_ROBOTS, *value.shape[1:]).reshape(n * NUM_ROBOTS, *value.shape[1:])

        single, _ = build_entity_observation(
            low_observation=proprio.reshape(-1, proprio.shape[-1]),
            robot_position_w=position.reshape(-1, 3),
            robot_quaternion_wxyz=quaternion.reshape(-1, 4),
            ball_position_w=per_robot(self.ball.data.root_pos_w),
            ball_velocity_w=per_robot(self.ball.data.root_lin_vel_w),
            goal_xy_w=goal_xy_w.reshape(-1, 2),
            env_origin_xy_w=per_robot(self.origins[:, :2]),
            time_remaining=per_robot(remaining),
            contact_seen=self.touched.reshape(-1),
            opponent_position_w=opponent_position[:, :, 0].reshape(-1, 3),
            opponent_velocity_w=opponent_velocity[:, :, 0].reshape(-1, 3),
            opponent_present=torch.ones(n * NUM_ROBOTS, dtype=torch.bool, device=self.device),
            geometry=self.geometry,
        )
        flat_yaw = yaw.reshape(-1)
        own_xy = position[..., :2].reshape(-1, 2)
        mate = self.teammate
        extra = torch.cat(
            (
                world_to_body(position[:, mate, :2].reshape(-1, 2) - own_xy, flat_yaw) / 5.0,
                world_to_body(velocity[:, mate, :2].reshape(-1, 2), flat_yaw) / 3.0,
                world_to_body(opponent_position[:, :, 1, :2].reshape(-1, 2) - own_xy, flat_yaw) / 5.0,
                world_to_body(opponent_velocity[:, :, 1, :2].reshape(-1, 2), flat_yaw) / 3.0,
            ),
            dim=1,
        )
        observation = torch.cat((single, extra), dim=1).reshape(n, NUM_ROBOTS, TEAM_OBSERVATION_DIM)
        self.observation_clips += int((observation.abs() > OBSERVATION_LIMIT).any(dim=2).sum())
        return observation.clamp(-OBSERVATION_LIMIT, OBSERVATION_LIMIT)

    # ------------------------------------------------------------------- step
    @torch.inference_mode(False)
    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        n = self.num_envs
        if actions.shape != (n, NUM_ROBOTS, 12) or not bool(torch.isfinite(actions).all()):
            raise RuntimeError("actions must be finite [N,4,12]")
        before_robot = self._robot_state()
        before_ball = self.ball.data.root_pos_w[:, :2] - self.origins[:, :2]
        before = self._shaping_state(before_robot, before_ball)

        self.scene.step(actions.reshape(n, NUM_ROBOTS * 12).detach().clone())
        self.episode_length += 1

        after_robot = self._robot_state()
        ball_xy = self.ball.data.root_pos_w[:, :2] - self.origins[:, :2]
        self.touched |= self._near_ball()
        self.travel += torch.linalg.vector_norm(after_robot["xy"] - before_robot["xy"], dim=-1)
        base_force = torch.stack(
            [
                torch.linalg.vector_norm(sensor.data.net_forces_w_history[:, :, 0], dim=-1).amax(dim=1)
                for sensor in self.base_contacts
            ],
            dim=1,
        )
        down = base_force > BASE_FALL_FORCE_THRESHOLD_N
        self.falls += (down & ~self.down).long()
        self.down = down

        in_mouth = ball_xy[:, 1].abs() <= TERMINAL_GOAL_HALF_WIDTH_M
        red_x = self.red_goal_side.float() * ball_xy[:, 0]
        boundary = (
            (ball_xy[:, 1].abs() > BALL_SIDE_BOUNDARY_M)
            | ((ball_xy[:, 0].abs() > GOAL_CENTER_X_M) & ~in_mouth)
            | (after_robot["xy"][..., 0].abs() > ROBOT_ARENA_HALF_LENGTH_M).any(dim=1)
            | (after_robot["xy"][..., 1].abs() > ROBOT_ARENA_HALF_WIDTH_M).any(dim=1)
        )
        red_goal = (red_x >= GOAL_CENTER_X_M) & in_mouth & ~boundary
        blue_goal = (red_x <= -GOAL_CENTER_X_M) & in_mouth & ~boundary
        timeout = (self.episode_length >= self.max_episode_length) & ~(red_goal | blue_goal | boundary)
        done = red_goal | blue_goal | boundary | timeout

        terminal = done[:, None].expand(n, NUM_ROBOTS).reshape(-1)
        shaping, _ = self.shaping(before, self._shaping_state(after_robot, ball_xy), terminal)
        shaping = shaping.reshape(n, NUM_ROBOTS)
        regularizer = self._regularizers()
        self.regularizer_floor_hits += int((regularizer < REGULARIZER_FLOOR).sum())
        regularizer = regularizer.clamp(min=REGULARIZER_FLOOR)
        red_score = red_goal.float() - blue_goal.float()
        goal_reward = torch.where(self.is_red[None, :], red_score[:, None], -red_score[:, None])
        reward = goal_reward + shaping + regularizer
        if not bool(torch.isfinite(reward).all()):
            raise RuntimeError("non-finite reward")
        self.shaping_return += shaping
        self.regularizer_return += regularizer

        done_ids = torch.nonzero(done).flatten()
        episodes: dict[str, torch.Tensor] = {}
        if done_ids.numel():
            outcome = torch.full_like(done_ids, OUTCOMES.index("timeout"))
            outcome = torch.where(boundary[done_ids], OUTCOMES.index("boundary"), outcome)
            outcome = torch.where(blue_goal[done_ids], OUTCOMES.index("blue_goal"), outcome)
            outcome = torch.where(red_goal[done_ids], OUTCOMES.index("red_goal"), outcome)
            columns = {
                "outcome": outcome,
                "red_goal": red_goal[done_ids],
                "blue_goal": blue_goal[done_ids],
                "boundary": boundary[done_ids],
                "timeout": timeout[done_ids],
                "episode_steps": self.episode_length[done_ids],
                "touched": self.touched[done_ids],
                "falls": self.falls[done_ids],
                "shaping_return": self.shaping_return[done_ids],
                "regularizer_return": self.regularizer_return[done_ids],
                "travel_m": self.travel[done_ids],
                **{name: value[done_ids] for name, value in self.reset_tags.items()},
            }
            episodes = {name: value.cpu() for name, value in columns.items()}
            self._reset_idx(done_ids)
        self.observation = self._observe()
        return self.observation, reward, done, {"episodes": episodes}

    def _near_ball(self) -> torch.Tensor:
        """``[N,4]`` whether each robot touches the ball, from geometry: the
        ball's centre within ``TOUCH_DISTANCE_M`` of one of the robot's body
        origins.  Every Go2 link is within about 0.11 m of a link origin
        (mid-calf or mid-thigh to the knee, the base's sides to its centre or
        a hip), so a touching ball (radius 0.11 m) is about 0.16-0.17 m from
        one; balls a few centimetres short of a surface also count."""

        ball = self.ball.data.root_pos_w[:, None, :]
        return torch.stack(
            [
                torch.linalg.vector_norm(robot.data.body_pos_w - ball, dim=-1).amin(dim=1) <= TOUCH_DISTANCE_M
                for robot in self.robots
            ],
            dim=1,
        )

    def _regularizers(self) -> torch.Tensor:
        """``[N,4]`` the stock motion regularizers of the last step."""

        manager = self.scene.action_manager
        rate = (manager.action - manager.prev_action).reshape(self.num_envs, NUM_ROBOTS, 12).square().sum(dim=2)
        torque = torch.stack([robot.data.applied_torque.square().sum(dim=1) for robot in self.robots], dim=1)
        acceleration = torch.stack([robot.data.joint_acc.square().sum(dim=1) for robot in self.robots], dim=1)
        return self.step_dt * (
            TORQUE_WEIGHT * torque + JOINT_ACCELERATION_WEIGHT * acceleration + ACTION_RATE_WEIGHT * rate
        )

    def close(self) -> None:
        self.scene.close()
