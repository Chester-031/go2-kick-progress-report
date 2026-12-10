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
never bootstraps across it).  There are no motion penalties: with the stock
Go2 regularizers in the reward, standing still cost less than trying, so
robots that could not count on scoring (the three away from the ball, and
an attacker facing defenders) learned to stand still.  The stock
regularizers (joint torque, joint acceleration, action rate at the stock
weights) are still measured per robot and logged as ``motion_cost``, to
watch for harsh gaits.  What is charged is a robot having any part but its
feet on the floor (``floor_contact_penalty`` once per touchdown, then
``floor_contact_penalty_per_second`` while it stays down): without motion
penalties robots spent about half the match on their backs, and with them
they moved kneeling on their rear shins.  Being on the floor is judged
from geometry (``TeamSoccerEnv._on_floor``): the links' contact sensors give
the net force on a link, not what it touched.  Touching another robot, teammate or opponent, can be
charged too, to both robots, from contact sensors filtered robot against
robot (``TeamSoccerEnv._touching``: physics names the robot a link pushes
on), at a rate that grows with how long they have been in touch
(``robot_contact_penalty_per_second``, doubling every
``robot_contact_doubling_seconds``, up to
``ROBOT_CONTACT_MAX_PENALTY_PER_SECOND``): in recorded self-play, touches
over 1 s were 13% of touches but 78% of the time robots touched, so a flat
charge large enough to stop the long clinches would also tax the brief
bumps of play.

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

import concurrent.futures
import math
import os
from typing import Any, Callable

import torch

from . import timing
from .config import POLICY_OBSERVATION_DIM, FieldGeometry
from .contact import ROBOT_BODY_NAMES
from .fast_step import SceneStep, detach_sensors, force_matrix_reader, sync_free_contact_refresh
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
from .team_adr import NUM_ROBOTS, ROBOT_TEAM, TeamADR, TeamStart

# Ticks per second of ``TeamSoccerEnv.step`` in the training scene (stock Go2:
# 200 Hz physics, decimation 4).
TICK_HZ = 50
# Names of each robot's scene entities, in robot order (``team_env_cfg``).
ROBOT_ASSETS = ("robot", "robot_1", "robot_2", "robot_3")
ROBOT_PRIMS = ("Robot", "Robot_1", "Robot_2", "Robot_3")
OBSERVATION_GROUPS = ("policy", "robot_1", "robot_2", "robot_3")
CONTACT_SENSORS = ("contact_forces", "contact_forces_1", "contact_forces_2", "contact_forces_3")
# Robot-robot contact sensors (``team_env_cfg``), one per robot link, rows by
# robot and columns in ROBOT_BODY_NAMES order: each is filtered against every
# link of the later robots (PhysX filters one sensor body against many
# bodies, not several against several), those robots in robot order and each
# one's links in ROBOT_BODY_NAMES order.  The force between two robots is
# equal and opposite, so each pair is sensed once, from its lower-numbered
# robot, and the last robot has none: half the filter pairs, which cost
# PhysX startup and step time (at 8192 environments, sensing every pair from
# both sides took 12.6 min to start against 7.0 for once and 0.8 for none).
ROBOT_CONTACT_SENSORS = tuple(
    tuple(f"robot_contact_{robot}_{link}" for link in ROBOT_BODY_NAMES) if robot < NUM_ROBOTS - 1 else ()
    for robot in range(NUM_ROBOTS)
)
TEAM_EXTRA_FEATURES = 8
TEAM_OBSERVATION_DIM = POLICY_OBSERVATION_DIM + TEAM_EXTRA_FEATURES
# Columns of the single-robot observation that describe its opponent (body
# x, y, vx, vy, present): always zero in single-robot training, so a frozen
# single-robot policy playing here is shown zeros there.
SINGLE_ROBOT_OPPONENT_COLUMNS = slice(60, 65)
OUTCOMES = ("red_goal", "blue_goal", "boundary", "timeout")
# The parts of a robot's discounted episode reward the episode records keep
# (``ledger_<name>``): reward = goal + shaping - the three charges.
LEDGER = ("goal", "shaping", "touchdown_charge", "floor_charge", "contact_charge")
# A robot touches the ball when the ball's centre is this close to one of
# its body origins (``TeamSoccerEnv._near_ball``).
TOUCH_DISTANCE_M = 0.21
# Guard against a physics blow-up (robots colliding can spike a joint's
# velocity by orders of magnitude for a tick): observations are clipped to
# this, and the environment counts how often it bites.
OBSERVATION_LIMIT = 100.0
# A robot has a part other than its feet on the floor when it is tilted
# more than 60 degrees (its up axis below FLOOR_TILT_UP_Z: on its side or
# back, something else must be touching), or a link's origin is below that
# link's height here (metres; name fragments, first match).  Calibrated on
# recorded 2v2 play: in upright walking the base stays above 0.24 m, the
# knees (calf origins) above 0.05 m, hips, thighs and upper head above
# 0.13 m and the lower head above 0.065 m; a knee origin within 3 cm of the
# floor is the shin lying on it.  Feet are never counted.
FLOOR_TILT_UP_Z = 0.5
FLOOR_LINK_HEIGHT_M = {
    "base": 0.12,
    "_calf": 0.03,
    "_hip": 0.06,
    "_thigh": 0.06,
    "Head_upper": 0.06,
    "Head_lower": 0.04,
}
# The robot contact charge doubles with contact time but stops at a goal a
# second, so that long clinches cannot swamp every other reward.
ROBOT_CONTACT_MAX_PENALTY_PER_SECOND = 1.0
# Stock Go2 regularizer weights (per second; times the 0.02 s step), used
# only for the logged motion cost.
TORQUE_WEIGHT = 2.0e-4
JOINT_ACCELERATION_WEIGHT = 2.5e-7
ACTION_RATE_WEIGHT = 0.01


def rows_to_cpu(columns: dict[str, torch.Tensor], rows: torch.Tensor) -> dict[str, torch.Tensor]:
    """``{name: value[rows].cpu()}`` for ``[N,...]`` columns, gathered and
    copied once per dtype rather than once per column (each copy to the
    host waits for the GPU).  Each column comes back contiguous, with its
    own dtype and trailing shape."""

    by_dtype: dict[torch.dtype, list[str]] = {}
    for name, value in columns.items():
        by_dtype.setdefault(value.dtype, []).append(name)
    count = int(rows.numel())
    out: dict[str, torch.Tensor] = {}
    for names in by_dtype.values():
        flat = torch.cat([columns[name].reshape(columns[name].shape[0], -1) for name in names], dim=1)
        host = flat[rows].cpu()
        start = 0
        for name in names:
            shape = tuple(columns[name].shape[1:])
            width = math.prod(shape)
            out[name] = host[:, start : start + width].reshape(count, *shape).contiguous()
            start += width
    return {name: out[name] for name in columns}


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
        floor_contact_penalty: float = 0.0,
        floor_contact_penalty_per_second: float = 0.0,
        robot_contact_penalty_per_second: float = 0.0,
        robot_contact_doubling_seconds: float = math.inf,
    ) -> None:
        """``floor_contact_penalty``: reward taken from a robot each time a
        part other than its feet touches down on the floor;
        ``floor_contact_penalty_per_second``: taken per second while one
        stays there (``_on_floor``); both 0 by default (no charge).
        ``robot_contact_penalty_per_second``: taken per second from both
        robots while two touch (``_touching``; 0 by default), doubled for
        every ``robot_contact_doubling_seconds`` a robot has been in touch
        (default never) up to ``ROBOT_CONTACT_MAX_PENALTY_PER_SECOND``.  The
        contact time counts up while a robot touches another and back down
        while it touches none, so a brief gap barely lowers it (stepping
        apart for a tick clears nothing) and only as long apart as together
        clears it."""

        self.scene = scene
        self.device = torch.device(scene.device)
        self.num_envs = int(scene.num_envs)
        self.robots = [scene.scene[name] for name in ROBOT_ASSETS]
        self.ball = scene.scene["ball"]
        self.link_contacts = [scene.scene[name] for name in CONTACT_SENSORS]
        self.robot_contacts = [[scene.scene[name] for name in row] for row in ROBOT_CONTACT_SENSORS]
        # The robot-robot force matrices come straight from PhysX where the
        # sensors have a PhysX view (``fast_step.force_matrix_reader``); those
        # sensors then leave the scene's update and reset loops, whose
        # bookkeeping nothing reads any more.
        direct = [[force_matrix_reader(sensor) for sensor in row] for row in self.robot_contacts]
        self._robot_contact_reads = [
            [read or (lambda sensor=sensor: sensor.data.force_matrix_w) for read, sensor in zip(reads, row)]
            for reads, row in zip(direct, self.robot_contacts)
        ]
        self._sensors_to_reset = [*self.link_contacts] + [
            sensor
            for reads, row in zip(direct, self.robot_contacts)
            for read, sensor in zip(reads, row)
            if read is None
        ]
        self.detached_sensors = detach_sensors(
            scene.scene,
            [sensor for reads, row in zip(direct, self.robot_contacts) for read, sensor in zip(reads, row) if read],
        )
        # The per-link sensors refresh every physics substep; where they are
        # Isaac Lab contact sensors, without a host sync each time
        # (``fast_step.sync_free_contact_refresh``).
        masked = [sync_free_contact_refresh(sensor) for sensor in self.link_contacts]
        self.sync_free_link_sensors = sum(masked)
        # Right after a physics step every link sensor has just refreshed (it
        # keeps a history, so it refreshes every substep) and nothing is due:
        # its buffers are what ``data`` would return, without the refresh.
        self._link_data_after_physics = [
            (lambda sensor=sensor: sensor._data) if fresh else (lambda sensor=sensor: sensor.data)
            for sensor, fresh in zip(self.link_contacts, masked)
        ]
        for robot in self.robots:
            if sorted(robot.body_names) != sorted(ROBOT_BODY_NAMES):
                raise RuntimeError(f"robot bodies changed: {robot.body_names}")
        # The sensors list links in their own order: each sensor's column of
        # every link, in robot body order.
        self.contact_columns = [
            torch.tensor([list(sensor.body_names).index(name) for name in robot.body_names], device=self.device)
            for sensor, robot in zip(self.link_contacts, self.robots)
        ]
        self.base_link = list(self.robots[0].body_names).index("base")
        self.step_dt = float(scene.step_dt)
        self.floor_contact_penalty = float(floor_contact_penalty)
        self.floor_contact_penalty_per_second = float(floor_contact_penalty_per_second)
        self.robot_contact_penalty_per_second = float(robot_contact_penalty_per_second)
        self.robot_contact_doubling_seconds = float(robot_contact_doubling_seconds)
        # Per body (robot order): the height its origin counts as on the
        # floor below; feet never (-inf).
        self.floor_link_height = torch.tensor(
            [
                next((height for fragment, height in FLOOR_LINK_HEIGHT_M.items() if fragment in name), -math.inf)
                for name in self.robots[0].body_names
            ],
            device=self.device,
        )
        self.max_episode_length = round(episode_seconds / self.step_dt)
        # ``ManagerBasedRLEnv.step`` without the managers the task never
        # reads (``fast_step.SceneStep``), where that is provably the same.
        # None: ``scene.step``, for the reason in ``scene_step_fallback``.
        self._fast_scene_step, self.scene_step_fallback = SceneStep.attach(
            scene, longest_episode_s=float(episode_seconds)
        )
        if self._fast_scene_step is not None or self.detached_sensors:
            step = self._fast_scene_step
            print(
                "[team_env] scene step: "
                + ("stock (" + self.scene_step_fallback + ")" if step is None else "fast")
                + ("" if step is None else f", commands {'computed' if step.compute_commands else 'skipped (inert)'}")
                + (
                    ""
                    if step is None
                    else ", observation pass "
                    + (
                        f"run ({step.observation_fallback})"
                        if step.observation_generator is None
                        else f"skipped (RNG offset +{step.observation_offset})"
                    )
                )
                + f"; robot-robot contacts read from PhysX: {sum(read is not None for row in direct for read in row)}"
                + f", sensors out of the scene loops: {self.detached_sensors}"
                + f"; link sensors refreshed without host syncs: {self.sync_free_link_sensors}",
                flush=True,
            )
        self.reset_sampler = reset_sampler
        # TeamADR draws starts on the host from its own generator and state,
        # so it runs on a worker thread during the GPU side of each reset
        # (``_reset_idx``); other samplers run inline, as they are, and so
        # does TeamADR with ROBOT_SOCCER_SAMPLER_THREAD=0 (same results).
        self._sampler_pool = (
            concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="team-start-sampler")
            if isinstance(reset_sampler, TeamADR) and os.environ.get("ROBOT_SOCCER_SAMPLER_THREAD", "1") != "0"
            else None
        )
        self.shaping = shaping
        self.geometry = geometry
        self.origins = scene.scene.env_origins
        team = torch.tensor(ROBOT_TEAM, device=self.device)
        self.is_red = team == 0
        # Each robot's teammate, and its two opponents.
        self.teammate = torch.tensor([1, 0, 3, 2], device=self.device)
        self.opponents = torch.tensor([[2, 3], [2, 3], [0, 1], [0, 1]], device=self.device)
        self.same_team = team[:, None] == team[None, :]

        n = self.num_envs
        self.red_goal_side = torch.ones(n, dtype=torch.long, device=self.device)
        self.episode_length = torch.zeros(n, dtype=torch.long, device=self.device)
        self.touched = torch.zeros(n, NUM_ROBOTS, dtype=torch.bool, device=self.device)
        self.down = torch.zeros(n, NUM_ROBOTS, dtype=torch.bool, device=self.device)
        self.falls = torch.zeros(n, NUM_ROBOTS, dtype=torch.long, device=self.device)
        self.shaping_return = torch.zeros(n, NUM_ROBOTS, device=self.device)
        self.motion_cost = torch.zeros(n, NUM_ROBOTS, device=self.device)
        self.on_floor = torch.zeros(n, NUM_ROBOTS, dtype=torch.bool, device=self.device)
        self.floor_touchdowns = torch.zeros(n, NUM_ROBOTS, dtype=torch.long, device=self.device)
        self.floor_seconds = torch.zeros(n, NUM_ROBOTS, device=self.device)
        self.touching = torch.zeros(n, NUM_ROBOTS, dtype=torch.bool, device=self.device)
        # Seconds in touch with another robot, less seconds apart since (>= 0).
        self.contact_time = torch.zeros(n, NUM_ROBOTS, device=self.device)
        self.robot_touches = torch.zeros(n, NUM_ROBOTS, dtype=torch.long, device=self.device)
        self.teammate_contact_seconds = torch.zeros(n, NUM_ROBOTS, device=self.device)
        self.opponent_contact_seconds = torch.zeros(n, NUM_ROBOTS, device=self.device)
        # How far each robot's base has walked this episode (statue robots: 0).
        self.travel = torch.zeros(n, NUM_ROBOTS, device=self.device)
        # Each robot's reward this episode split into its parts, every tick
        # discounted to the episode's start with the shaping's per-tick
        # gamma (the PPO discount): goal reward, shaping, and the charges
        # (positive amounts taken) for touchdowns, time on the floor and
        # robot contact.  Logged only (``LEDGER``); the reward is unchanged.
        self.ledger_gamma = float(shaping.gamma)
        self.ledger = {name: torch.zeros(n, NUM_ROBOTS, device=self.device) for name in LEDGER}
        self.reset_tags: dict[str, torch.Tensor] = {}
        # Robot-steps where the blow-up guard bit, since construction
        # (``observation_clips``; counted on the device, read when logged).
        self._observation_clips = torch.zeros((), dtype=torch.long, device=self.device)
        self._reset_idx(torch.arange(n, device=self.device))
        self.observation = self._observe()

    @property
    def observation_clips(self) -> int:
        """Robot-steps where the blow-up guard bit, since construction."""

        return int(self._observation_clips)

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

    def _shaping_state(
        self, robot: dict[str, torch.Tensor], ball_xy: torch.Tensor, goal_xy: torch.Tensor | None = None
    ) -> ShapingState:
        """``goal_xy``: ``_attacked_goal_xy()`` if already computed."""

        if goal_xy is None:
            goal_xy = self._attacked_goal_xy()
        return ShapingState(
            robot["xy"].reshape(-1, 2),
            ball_xy[:, None, :].expand(-1, NUM_ROBOTS, -1).reshape(-1, 2),
            goal_xy.reshape(-1, 2),
            robot["height"].reshape(-1),
            robot["up"].reshape(-1),
        )

    # ------------------------------------------------------------------ reset
    def _draw_starts(self, ids: torch.Tensor) -> concurrent.futures.Future | None:
        """Start drawing the next starts of environments ``ids`` on the
        sampler's worker; None when the sampler runs inline (``_reset_idx``
        then calls it)."""

        if self._sampler_pool is None or ids.numel() == 0:
            return None
        return self._sampler_pool.submit(self.reset_sampler, ids.cpu())

    def _reset_idx(self, env_ids: torch.Tensor, pending: concurrent.futures.Future | None = None) -> None:
        """New episodes in environments ``env_ids``.  ``pending``: their
        starts, already being drawn (``_draw_starts``)."""

        ids = env_ids.to(self.device, torch.long)
        count = int(ids.numel())
        if count == 0:
            return
        # A TeamADR sampler works on the host (its own generator, its own
        # state) on a worker thread while this thread launches the GPU side
        # of the reset: Isaac Lab's reset, then this environment's counters
        # and sensors, none of which it reads or writes.  The PhysX writes
        # below keep their order.
        if pending is None:
            pending = self._draw_starts(ids)
        try:
            with timing.section("env.reset.scene"):
                self.scene._reset_idx(ids)
            self._clear_episodes(ids)
        except BaseException:
            if pending is not None:
                concurrent.futures.wait([pending])
            raise
        with timing.section("env.reset.sampler"):
            start = self.reset_sampler(ids) if pending is None else pending.result()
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

    def _clear_episodes(self, ids: torch.Tensor) -> None:
        """Zero the per-episode counters of environments ``ids`` and reset
        their sensors (before the new start is written: nothing reads the
        sensors in between)."""

        self.episode_length[ids] = 0
        self.touched[ids] = False
        self.down[ids] = False
        self.falls[ids] = 0
        self.shaping_return[ids] = 0.0
        self.motion_cost[ids] = 0.0
        self.on_floor[ids] = False
        self.floor_touchdowns[ids] = 0
        self.floor_seconds[ids] = 0.0
        self.touching[ids] = False
        self.contact_time[ids] = 0.0
        self.robot_touches[ids] = 0
        self.teammate_contact_seconds[ids] = 0.0
        self.opponent_contact_seconds[ids] = 0.0
        self.travel[ids] = 0.0
        for value in self.ledger.values():
            value[ids] = 0.0
        # Sensors reset after Isaac Lab's reset: reading sensor data after it
        # would restore the previous episode's terminal contacts.
        # Robot-robot sensors read straight from PhysX have no buffers to
        # reset.
        for sensor in self._sensors_to_reset:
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
        self._observation_clips += (observation.abs() > OBSERVATION_LIMIT).any(dim=2).sum()
        return observation.clamp(-OBSERVATION_LIMIT, OBSERVATION_LIMIT)

    # ------------------------------------------------------------------- step
    @torch.inference_mode(False)
    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        n = self.num_envs
        if actions.shape != (n, NUM_ROBOTS, 12) or not bool(torch.isfinite(actions).all()):
            raise RuntimeError("actions must be finite [N,4,12]")
        before_robot = self._robot_state()
        before_ball = self.ball.data.root_pos_w[:, :2] - self.origins[:, :2]
        # The goals change only at resets, after the shaping.
        goal_xy = self._attacked_goal_xy()
        before = self._shaping_state(before_robot, before_ball, goal_xy)

        with timing.section("env.physics"):
            scene_step = self.scene.step if self._fast_scene_step is None else self._fast_scene_step
            scene_step(actions.reshape(n, NUM_ROBOTS * 12).detach().clone())
        self.episode_length += 1
        _post = timing.section("env.post")
        _post.__enter__()

        after_robot = self._robot_state()
        ball_xy = self.ball.data.root_pos_w[:, :2] - self.origins[:, :2]
        self.touched |= self._near_ball()
        self.travel += torch.linalg.vector_norm(after_robot["xy"] - before_robot["xy"], dim=-1)
        link_forces = self._link_forces([read() for read in self._link_data_after_physics])
        down = torch.linalg.vector_norm(link_forces[:, :, self.base_link], dim=-1) > BASE_FALL_FORCE_THRESHOLD_N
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
        # Which environments finished is known here: the start sampler draws
        # their next starts on its worker (``_draw_starts``) while the rest of
        # the tick is computed, until ``_reset_idx`` writes them.
        done_ids = torch.nonzero(done).flatten()
        pending = self._draw_starts(done_ids)
        try:
            terminal = done[:, None].expand(n, NUM_ROBOTS).reshape(-1)
            shaping, _ = self.shaping(before, self._shaping_state(after_robot, ball_xy, goal_xy), terminal)
            shaping = shaping.reshape(n, NUM_ROBOTS)
            red_score = red_goal.float() - blue_goal.float()
            goal_reward = torch.where(self.is_red[None, :], red_score[:, None], -red_score[:, None])
            on_floor = self._on_floor(after_robot["up"])
            touchdown = on_floor & ~self.on_floor
            self.on_floor = on_floor
            self.floor_touchdowns += touchdown.long()
            self.floor_seconds += self.step_dt * on_floor.float()
            floor_charge = (
                self.floor_contact_penalty * touchdown.float()
                + self.floor_contact_penalty_per_second * self.step_dt * on_floor.float()
            )
            touching_teammate, touching_opponent = self._touching()
            touching = touching_teammate | touching_opponent
            touch = touching & ~self.touching
            self.touching = touching
            self.robot_touches += touch.long()
            self.teammate_contact_seconds += self.step_dt * touching_teammate.float()
            self.opponent_contact_seconds += self.step_dt * touching_opponent.float()
            rate = self.robot_contact_penalty_per_second * torch.exp2(
                self.contact_time / self.robot_contact_doubling_seconds
            )
            contact_charge = self.step_dt * touching.float() * rate.clamp(max=ROBOT_CONTACT_MAX_PENALTY_PER_SECOND)
            self.contact_time = (self.contact_time + torch.where(touching, self.step_dt, -self.step_dt)).clamp(min=0.0)
            reward = goal_reward + shaping - floor_charge - contact_charge
            if not bool(torch.isfinite(reward).all()):
                raise RuntimeError("non-finite reward")
            self.shaping_return += shaping
            self.motion_cost += self._motion_cost()
            # This tick's parts, discounted to the episode's start (tick t of the
            # episode by gamma^(t-1)).
            discount = (self.ledger_gamma ** (self.episode_length - 1).float())[:, None]
            for name, part in (
                ("goal", goal_reward),
                ("shaping", shaping),
                ("touchdown_charge", self.floor_contact_penalty * touchdown.float()),
                ("floor_charge", self.floor_contact_penalty_per_second * self.step_dt * on_floor.float()),
                ("contact_charge", contact_charge),
            ):
                self.ledger[name] += discount * part

            _post.__exit__(None, None, None)
            episodes: dict[str, torch.Tensor] = {}
            if done_ids.numel():
                outcome = torch.full_like(done, OUTCOMES.index("timeout"), dtype=torch.long)
                outcome = torch.where(boundary, OUTCOMES.index("boundary"), outcome)
                outcome = torch.where(blue_goal, OUTCOMES.index("blue_goal"), outcome)
                outcome = torch.where(red_goal, OUTCOMES.index("red_goal"), outcome)
                columns = {
                    "outcome": outcome,
                    "red_goal": red_goal,
                    "blue_goal": blue_goal,
                    "boundary": boundary,
                    "timeout": timeout,
                    "episode_steps": self.episode_length,
                    "touched": self.touched,
                    "falls": self.falls,
                    "shaping_return": self.shaping_return,
                    "motion_cost": self.motion_cost,
                    "floor_touchdowns": self.floor_touchdowns,
                    "floor_seconds": self.floor_seconds,
                    "robot_touches": self.robot_touches,
                    "teammate_contact_seconds": self.teammate_contact_seconds,
                    "opponent_contact_seconds": self.opponent_contact_seconds,
                    "travel_m": self.travel,
                    **{f"ledger_{name}": value for name, value in self.ledger.items()},
                    **self.reset_tags,
                }
                with timing.section("env.episodes_cpu"):
                    episodes = rows_to_cpu(columns, done_ids)
                    episodes["env_id"] = done_ids.detach().cpu()
                with timing.section("env.reset"):
                    self._reset_idx(done_ids, pending)
        except BaseException:
            if pending is not None:
                concurrent.futures.wait([pending])
            raise
        with timing.section("env.observe"):
            self.observation = self._observe()
        return self.observation, reward, done, {"episodes": episodes}

    def step_held(
        self,
        actions: torch.Tensor,
        *,
        ticks: int,
        tick_gamma: float,
        every_tick: Callable[[torch.Tensor, torch.Tensor], None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[dict[str, torch.Tensor]]]:
        """One policy decision: ``actions`` held for ``ticks`` calls of
        ``step`` (so goals, stoppages and the floor charge are still judged
        every tick, however slowly the policy acts).  This is how a policy
        below the native tick rate runs; ``step`` alone is one tick.

        ``every_tick(action, observation)`` runs before each tick and may
        overwrite rows of ``action`` in place: robots that act at the tick
        rate (a frozen 50 Hz opponent against a slower learner).

        Returns the observation after the last tick, each robot's reward,
        whether each environment finished an episode during the decision,
        and the records of every episode finished.  The reward adds up the
        ticks with discount ``tick_gamma`` (which must be the discount of the
        environment's shaping), so the shaping telescopes to gamma^ticks
        Phi(s') - Phi(s): potential-based for a PPO discounting one decision
        by ``tick_gamma ** ticks``.  An environment that finishes an episode
        ends its transition there: the rest of the decision's ticks start the
        next episode with every robot standing (zero action, not the old
        episode's action), and their rewards are not counted."""

        action = actions.clone()
        observation = self.observation
        total = torch.zeros(self.num_envs, NUM_ROBOTS, device=self.device)
        finished = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        records: list[dict[str, torch.Tensor]] = []
        discount = 1.0
        for _ in range(ticks):
            if every_tick is not None:
                every_tick(action, observation)
            action.masked_fill_(finished[:, None, None], 0.0)
            observation, reward, done, extras = self.step(action)
            total += discount * reward * (~finished)[:, None]
            finished |= done
            if extras["episodes"]:
                records.append(extras["episodes"])
            discount *= tick_gamma
        return observation, total, finished, records

    def link_contact_forces(self) -> torch.Tensor:
        """``[N,4,L,3]`` the net contact force (world frame, newtons) on each
        link of each robot, links in robot body order: of the physics
        substeps of the last step, the one where that link's force was
        largest.  Net means summed over everything the link touches (floor,
        ball, robots), so it says that a link was hit, not by what
        (``robot_contact_forces`` names robots).  The base's is the fall
        signal.  Zero right after a reset.  Public for recordings
        (``scripts/record_team.py``)."""

        return self._link_forces([sensor.data for sensor in self.link_contacts])

    def _link_forces(self, sensor_data: list[Any]) -> torch.Tensor:
        """``link_contact_forces`` from each link sensor's data."""

        forces = []
        for data, columns in zip(sensor_data, self.contact_columns):
            history = data.net_forces_w_history[:, :, columns]
            strongest = torch.linalg.vector_norm(history, dim=-1).argmax(dim=1)
            forces.append(torch.gather(history, 1, strongest[:, None, :, None].expand(-1, 1, -1, 3))[:, 0])
        return torch.stack(forces, dim=1)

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

    def _on_floor(self, up_z: torch.Tensor) -> torch.Tensor:
        """``[N,4]`` whether each robot has a part other than its feet on
        the floor, from geometry: tilted past ``FLOOR_TILT_UP_Z`` or a
        link's origin below its ``FLOOR_LINK_HEIGHT_M``.  Unlike the base
        contact sensors behind the ``falls`` count, this sees knees and
        shins, and ignores bumps into other robots or the ball.  ``up_z``:
        ``[N,4]`` the world-z of each base's up axis now
        (``_robot_state()["up"]``)."""

        height = torch.stack([robot.data.body_pos_w[..., 2] for robot in self.robots], dim=1)
        low = (height - self.origins[:, None, None, 2] < self.floor_link_height).any(dim=2)
        return low | (up_z < FLOOR_TILT_UP_Z)

    def robot_contact_forces(self) -> torch.Tensor:
        """``[N,4,4]`` the largest contact force (newtons) between any link
        of one robot and any link of another at the last physics substep of
        the last step, from the robot-robot contact sensors: symmetric, zero
        on the diagonal and wherever two robots do not touch.  Unlike
        ``link_contact_forces`` (net force per link, from anything), this
        names the other robot.  Public for recordings
        (``scripts/record_team.py``)."""

        links = len(ROBOT_BODY_NAMES)
        forces = torch.zeros(self.num_envs, NUM_ROBOTS, NUM_ROBOTS, device=self.device)
        for robot, row in enumerate(self.robot_contacts):
            if not row:
                continue
            later = list(range(robot + 1, NUM_ROBOTS))
            matrix = torch.stack([read()[:, 0] for read in self._robot_contact_reads[robot]], dim=1)
            strongest = torch.linalg.vector_norm(matrix, dim=-1).view(self.num_envs, links, len(later), links)
            forces[:, robot, later] = strongest.amax(dim=(1, 3))
        return forces + forces.transpose(1, 2)

    def _touching(self) -> tuple[torch.Tensor, torch.Tensor]:
        """``[N,4]`` whether each robot touches its teammate, and whether it
        touches an opponent, this step: any contact force between one of its
        links and one of the other robot's (``robot_contact_forces``), feet
        included; both robots of a pair touch.  Physics alone decides, so a
        link pressed on the floor or the ball next to a robot is no touch and
        two bodies pressed together are one wherever their link origins
        are."""

        touching = self.robot_contact_forces() > 0.0
        return (touching & self.same_team).any(dim=2), (touching & ~self.same_team).any(dim=2)

    def _motion_cost(self) -> torch.Tensor:
        """``[N,4]`` what the stock Go2 motion regularizers would have
        charged each robot for the last step (positive; logged only, not
        part of the reward)."""

        manager = self.scene.action_manager
        rate = (manager.action - manager.prev_action).reshape(self.num_envs, NUM_ROBOTS, 12).square().sum(dim=2)
        torque = torch.stack([robot.data.applied_torque.square().sum(dim=1) for robot in self.robots], dim=1)
        acceleration = torch.stack([robot.data.joint_acc.square().sum(dim=1) for robot in self.robots], dim=1)
        return self.step_dt * (
            TORQUE_WEIGHT * torque + JOINT_ACCELERATION_WEIGHT * acceleration + ACTION_RATE_WEIGHT * rate
        )

    def close(self) -> None:
        if self._sampler_pool is not None:
            self._sampler_pool.shutdown()
        self.scene.close()
