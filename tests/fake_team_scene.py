"""A tiny stand-in for the four-robot Isaac Lab scene of ``team_env``, for
CPU tests of the 2v2 task logic (goals, stoppages, records, rewards).

It fakes only what ``TeamSoccerEnv`` touches.  There is no physics: robots
walk at ``robot_velocity_xy`` (zero unless a test sets it) and the ball
rolls at its velocity, so a test places the ball and gives it a velocity to
score.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch

from robot_soccer.contact import ROBOT_BODY_NAMES
from robot_soccer.team_env import ROBOT_CONTACT_SENSORS

ENV_SPACING_M = 12.0
LOW_OBSERVATION_DIM = 48


def _rows(env_ids: Any, count: int) -> torch.Tensor:
    if env_ids is None:
        return torch.arange(count)
    return torch.as_tensor(env_ids, dtype=torch.long).flatten().cpu()


class _Body:
    """A robot or the ball: root pose and velocity, written and read."""

    def __init__(self, num_envs: int, height_m: float, body_count: int) -> None:
        quaternion = torch.zeros(num_envs, 4)
        quaternion[:, 0] = 1.0
        default_root_state = torch.zeros(num_envs, 13)
        default_root_state[:, 2] = height_m
        default_root_state[:, 3] = 1.0
        self.body_names = list(ROBOT_BODY_NAMES)
        self.data = SimpleNamespace(
            root_pos_w=torch.zeros(num_envs, 3),
            root_quat_w=quaternion,
            root_lin_vel_w=torch.zeros(num_envs, 3),
            projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]).repeat(num_envs, 1),
            default_joint_pos=torch.zeros(num_envs, 12),
            default_root_state=default_root_state,
            body_pos_w=torch.zeros(num_envs, body_count, 3),
            applied_torque=torch.zeros(num_envs, 12),
            joint_acc=torch.zeros(num_envs, 12),
        )

    def write_root_pose_to_sim(self, pose: torch.Tensor, env_ids: Any = None) -> None:
        rows = _rows(env_ids, self.data.root_pos_w.shape[0])
        self.data.root_pos_w[rows] = pose[:, :3]
        self.data.root_quat_w[rows] = pose[:, 3:7]
        self.data.body_pos_w[rows] = pose[:, None, :3]

    def write_root_velocity_to_sim(self, velocity: torch.Tensor, env_ids: Any = None) -> None:
        rows = _rows(env_ids, self.data.root_pos_w.shape[0])
        self.data.root_lin_vel_w[rows] = velocity[:, :3]

    def write_joint_state_to_sim(self, position: torch.Tensor, velocity: torch.Tensor, env_ids: Any = None) -> None:
        del position, velocity, env_ids


class _LinkContacts:
    """A robot's unfiltered contact sensor over all its links, listing them
    in its own (sorted) order like Isaac Lab's, not the robot's; 4 substeps
    of history."""

    def __init__(self, num_envs: int) -> None:
        self.body_names = sorted(ROBOT_BODY_NAMES)
        self.data = SimpleNamespace(net_forces_w_history=torch.zeros(num_envs, 4, len(self.body_names), 3))

    def reset(self, env_ids: Any = None) -> None:
        self.data.net_forces_w_history[_rows(env_ids, self.data.net_forces_w_history.shape[0])] = 0.0


class _RobotContacts:
    """One robot link's contact sensor filtered against every link of the
    later robots: ``force_matrix_w`` ``[N,1,later robots x 19,3]``, those
    robots in robot order, each one's links in ``ROBOT_BODY_NAMES`` order.

    Like Isaac Lab's ``ContactSensor`` (update period 0), the sensor keeps a
    buffer that ``data`` refreshes from physics (``physics_force_matrix``,
    what ``press`` sets) for every environment that is due: all of them
    after a physics step (``update``), and those reset since.  Resetting
    zeroes the buffer.  ``contact_physx_view`` reads physics directly, as
    PhysX's contact view does."""

    def __init__(self, num_envs: int, later_robots: int) -> None:
        filters = later_robots * len(ROBOT_BODY_NAMES)
        self.physics_force_matrix = torch.zeros(num_envs, 1, filters, 3)
        self._data = SimpleNamespace(force_matrix_w=torch.zeros(num_envs, 1, filters, 3))
        self._due = torch.ones(num_envs, dtype=torch.bool)
        self.num_bodies = 1
        self._sim_physics_dt = 0.005
        self.contact_physx_view = SimpleNamespace(
            filter_count=filters,
            get_contact_force_matrix=lambda dt: self.physics_force_matrix.reshape(-1, filters, 3).clone(),
        )

    @property
    def data(self) -> SimpleNamespace:
        rows = torch.nonzero(self._due).flatten()
        self._data.force_matrix_w[rows] = self.physics_force_matrix[rows]
        self._due[rows] = False
        return self._data

    def update(self, dt: float) -> None:
        del dt
        self._due[:] = True

    def reset(self, env_ids: Any = None) -> None:
        rows = _rows(env_ids, self._due.shape[0])
        self._data.force_matrix_w[rows] = 0.0
        self._due[rows] = True


class _SceneEntries(dict):
    def __init__(self, entries: dict[str, Any], origins: torch.Tensor) -> None:
        super().__init__(entries)
        self.env_origins = origins


class FakeTeamScene:
    """The ``ManagerBasedRLEnv`` surface ``TeamSoccerEnv`` uses."""

    def __init__(self, num_envs: int) -> None:
        self.device = "cpu"
        self.num_envs = num_envs
        self.step_dt = 0.02
        origins = torch.zeros(num_envs, 3)
        origins[:, 0] = torch.arange(num_envs, dtype=torch.float32) * ENV_SPACING_M
        self.robots = [_Body(num_envs, 0.30, len(ROBOT_BODY_NAMES)) for _ in range(4)]
        self.ball = _Body(num_envs, 0.11, 1)
        entries: dict[str, Any] = {"ball": self.ball}
        for index, name in enumerate(("robot", "robot_1", "robot_2", "robot_3")):
            entries[name] = self.robots[index]
        for name in ("contact_forces", "contact_forces_1", "contact_forces_2", "contact_forces_3"):
            entries[name] = _LinkContacts(num_envs)
        for robot, row in enumerate(ROBOT_CONTACT_SENSORS):
            for name in row:
                entries[name] = _RobotContacts(num_envs, 3 - robot)
        self.scene = _SceneEntries(entries, origins)
        self.robot_contact_sensors = [entries[name] for row in ROBOT_CONTACT_SENSORS for name in row]
        self.observation_manager = SimpleNamespace(compute=self._observations)
        self.action_manager = SimpleNamespace(action=torch.zeros(num_envs, 48), prev_action=torch.zeros(num_envs, 48))
        # Each robot walks at this env-frame velocity during ``step``.
        self.robot_velocity_xy = torch.zeros(num_envs, 4, 2)

    def _observations(self) -> dict[str, torch.Tensor]:
        return {
            name: torch.zeros(self.num_envs, LOW_OBSERVATION_DIM)
            for name in ("policy", "robot_1", "robot_2", "robot_3")
        }

    def _reset_idx(self, env_ids: torch.Tensor) -> None:
        del env_ids

    def step(self, actions: torch.Tensor) -> None:
        del actions
        self.ball.data.root_pos_w += self.ball.data.root_lin_vel_w * self.step_dt
        for index, robot in enumerate(self.robots):
            shift = self.robot_velocity_xy[:, index] * self.step_dt
            robot.data.root_pos_w[:, :2] += shift
            robot.data.body_pos_w[..., :2] += shift[:, None]
        for sensor in self.robot_contact_sensors:
            sensor.update(self.step_dt)

    def place_ball(self, env: int, xy: tuple[float, float], velocity_xy: tuple[float, float] = (0.0, 0.0)) -> None:
        """Put env ``env``'s ball at env-local ``xy`` rolling at ``velocity_xy``."""

        origin = self.scene.env_origins[env]
        self.ball.data.root_pos_w[env, :2] = origin[:2] + torch.tensor(xy)
        self.ball.data.root_lin_vel_w[env, :2] = torch.tensor(velocity_xy)

    def push_link(self, env: int, robot: int, link: str, force: tuple[float, float, float]) -> None:
        """Make robot ``robot``'s ``link`` in env ``env`` feel ``force``
        (newtons, world frame) in one substep of every later step."""

        sensor = self.scene[("contact_forces", "contact_forces_1", "contact_forces_2", "contact_forces_3")[robot]]
        sensor.data.net_forces_w_history[env, 1, sensor.body_names.index(link)] = torch.tensor(force)

    def press(self, env: int, robot: int, link: str, other: int, other_link: str, force: float) -> None:
        """Make robot ``robot``'s ``link`` and robot ``other``'s
        ``other_link`` in env ``env`` push on each other with ``force``
        newtons (along x) in every later step, as the robot-robot contact
        sensor of the lower-numbered robot's link reports it."""

        (first, first_link), (second, second_link) = sorted(((robot, link), (other, other_link)))
        sensor = self.scene[ROBOT_CONTACT_SENSORS[first][ROBOT_BODY_NAMES.index(first_link)]]
        column = (second - first - 1) * len(ROBOT_BODY_NAMES) + ROBOT_BODY_NAMES.index(second_link)
        sensor.physics_force_matrix[env, 0, column] = torch.tensor([force, 0.0, 0.0])

    def robot_xy(self) -> torch.Tensor:
        """``[N,4,2]`` env-local robot positions."""

        position = torch.stack([robot.data.root_pos_w[:, :2] for robot in self.robots], dim=1)
        return position - self.scene.env_origins[:, None, :2]

    def ball_xy(self) -> torch.Tensor:
        """``[N,2]`` env-local ball positions."""

        return self.ball.data.root_pos_w[:, :2] - self.scene.env_origins[:, :2]
