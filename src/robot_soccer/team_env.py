"""The 2v2 soccer task over the four-robot Isaac Lab scene.

Robots 0 and 1 are red, 2 and 3 blue (``team_adr.ROBOT_TEAM``).  Every
policy step each robot sends 12 joint-position or joint-velocity actions
(one native 50 Hz tick).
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
from .fast_ops import (
    PROPRIO_NOISE_SCALE_33,
    FastCPUADRSampler,
    build_go2_capsule_tables,
    compute_capsule_touching_eager,
    compute_post_step_fused_eager,
    compute_team_observation_eager,
    link_geometry_signals,
)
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
from .team_adr import NUM_ROBOTS, PARAMETERS, ROBOT_TEAM, TeamADR, TeamStart

TICK_HZ = 50
ROBOT_ASSETS = ("robot", "robot_1", "robot_2", "robot_3")
ROBOT_PRIMS = ("Robot", "Robot_1", "Robot_2", "Robot_3")
OBSERVATION_GROUPS = ("policy", "robot_1", "robot_2", "robot_3")
CONTACT_SENSORS = ("contact_forces", "contact_forces_1", "contact_forces_2", "contact_forces_3")
ROBOT_CONTACT_SENSORS = tuple(
    tuple(f"robot_contact_{robot}_{link}" for link in ROBOT_BODY_NAMES) if robot < NUM_ROBOTS - 1 else ()
    for robot in range(NUM_ROBOTS)
)
TEAM_EXTRA_FEATURES = 8
TEAM_OBSERVATION_DIM = POLICY_OBSERVATION_DIM + TEAM_EXTRA_FEATURES
SINGLE_ROBOT_OPPONENT_COLUMNS = slice(60, 65)
OUTCOMES = ("red_goal", "blue_goal", "boundary", "timeout")
LEDGER = ("goal", "shaping", "touchdown_charge", "floor_charge", "contact_charge")
TOUCH_DISTANCE_M = 0.21
OBSERVATION_LIMIT = 100.0
FLOOR_TILT_UP_Z = 0.5
FLOOR_LINK_HEIGHT_M = {
    "base": 0.12,
    "_calf": 0.03,
    "_hip": 0.06,
    "_thigh": 0.06,
    "Head_upper": 0.06,
    "Head_lower": 0.04,
}
ROBOT_CONTACT_MAX_PENALTY_PER_SECOND = 1.0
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
        selected = [columns[name][rows].reshape(count, -1) for name in names]
        host = torch.cat(selected, dim=1).cpu()
        start = 0
        for name in names:
            shape = tuple(columns[name].shape[1:])
            width = math.prod(shape)
            out[name] = host[:, start : start + width].reshape(count, *shape).contiguous()
            start += width
    return {name: out[name] for name in columns}


def _slice_columns_gpu(columns: dict[str, torch.Tensor], rows: torch.Tensor) -> dict[str, torch.Tensor]:
    """Slice ``columns`` at ``rows`` on device (zero host sync) for deferred CPU export."""

    return {name: value[rows] for name, value in columns.items()}


def _batches_to_cpu(gpu_batches: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Concatenate deferred GPU episode slices and copy to CPU in one transfer per dtype."""

    if not gpu_batches:
        return {}
    names = list(gpu_batches[0])
    cat_gpu = {name: torch.cat([b[name] for b in gpu_batches], dim=0) for name in names}
    count = int(cat_gpu[names[0]].shape[0])
    by_dtype: dict[torch.dtype, list[str]] = {}
    for name, value in cat_gpu.items():
        by_dtype.setdefault(value.dtype, []).append(name)
    out: dict[str, torch.Tensor] = {}
    for dtype_names in by_dtype.values():
        host = torch.cat([cat_gpu[name].reshape(count, -1) for name in dtype_names], dim=1).cpu()
        start = 0
        for name in dtype_names:
            shape = tuple(cat_gpu[name].shape[1:])
            width = math.prod(shape)
            out[name] = host[:, start : start + width].reshape(count, *shape).contiguous()
            start += width
    return {name: out[name] for name in names}


def _packed_batches_to_cpu(
    batches: list[tuple[torch.Tensor, ...]],
) -> dict[str, torch.Tensor]:
    """Concatenate packed GPU episode tuples and copy to CPU in 3 bulk transfers."""

    if not batches:
        return {}
    n_params = len(PARAMETERS)
    env_id_g = torch.cat([b[0] for b in batches], dim=0)
    out_b_g = torch.cat([b[1] for b in batches], dim=0)        # [M, 4] bool
    ep_len_g = torch.cat([b[2] for b in batches], dim=0)       # [M] i64
    ep_f32_g = torch.cat([b[3] for b in batches], dim=0)       # [M, 12, 4] f32
    ep_i64_g = torch.cat([b[4] for b in batches], dim=0)       # [M, 3, 4] i64
    touched_g = torch.cat([b[5] for b in batches], dim=0)      # [M, 4] bool
    tags_f32_g = torch.cat([b[6] for b in batches], dim=0)     # [M, P+1] f32
    tags_i64_g = torch.cat([b[7] for b in batches], dim=0)     # [M, 7] i64
    tags_bool_g = torch.cat([b[8] for b in batches], dim=0)    # [M] bool
    m = int(env_id_g.shape[0])

    # 3 single-sync bulk D2H transfers (one per dtype).
    f32_cpu = torch.cat((ep_f32_g.reshape(m, 48), tags_f32_g), dim=1).cpu()
    i64_cpu = torch.cat((env_id_g.unsqueeze(1), ep_len_g.unsqueeze(1), ep_i64_g.reshape(m, 12), tags_i64_g), dim=1).cpu()
    bool_cpu = torch.cat((out_b_g, touched_g, tags_bool_g.unsqueeze(1)), dim=1).cpu()

    ep_f32 = f32_cpu[:, :48].reshape(m, 12, NUM_ROBOTS)
    tags_f32 = f32_cpu[:, 48:]
    env_id = i64_cpu[:, 0].contiguous()
    ep_len = i64_cpu[:, 1].contiguous()
    ep_i64 = i64_cpu[:, 2:14].reshape(m, 3, NUM_ROBOTS)
    tags_i64 = i64_cpu[:, 14:21]

    red_goal = bool_cpu[:, 0].contiguous()
    blue_goal = bool_cpu[:, 1].contiguous()
    boundary = bool_cpu[:, 2].contiguous()
    timeout = bool_cpu[:, 3].contiguous()
    touched = bool_cpu[:, 4:8].contiguous()
    defense = bool_cpu[:, 8].contiguous()

    outcome = torch.full((m,), OUTCOMES.index("timeout"), dtype=torch.long)
    outcome = torch.where(boundary, OUTCOMES.index("boundary"), outcome)
    outcome = torch.where(blue_goal, OUTCOMES.index("blue_goal"), outcome)
    outcome = torch.where(red_goal, OUTCOMES.index("red_goal"), outcome)

    out: dict[str, torch.Tensor] = {
        "outcome": outcome,
        "red_goal": red_goal,
        "blue_goal": blue_goal,
        "boundary": boundary,
        "timeout": timeout,
        "episode_steps": ep_len,
        "touched": touched,
        "falls": ep_i64[:, 0, :].contiguous(),
        "shaping_return": ep_f32[:, 0, :].contiguous(),
        "motion_cost": ep_f32[:, 1, :].contiguous(),
        "floor_touchdowns": ep_i64[:, 1, :].contiguous(),
        "floor_seconds": ep_f32[:, 2, :].contiguous(),
        "robot_touches": ep_i64[:, 2, :].contiguous(),
        "teammate_contact_seconds": ep_f32[:, 4, :].contiguous(),
        "opponent_contact_seconds": ep_f32[:, 5, :].contiguous(),
        "travel_m": ep_f32[:, 6, :].contiguous(),
    }
    for i, name in enumerate(LEDGER):
        out[f"ledger_{name}"] = ep_f32[:, 7 + i, :].contiguous()
    out["kind"] = tags_i64[:, 0].contiguous()
    out["advantaged_team"] = tags_i64[:, 1].contiguous()
    out["lead_robot"] = tags_i64[:, 2].contiguous()
    out["probe_knob"] = tags_i64[:, 3].contiguous()
    out["probe_edge"] = tags_i64[:, 4].contiguous()
    out["probe_revision"] = tags_i64[:, 5].contiguous()
    out["knob_values"] = tags_f32[:, :n_params].contiguous()
    out["opponent"] = tags_i64[:, 6].contiguous()
    out["eval_difficulty"] = tags_f32[:, n_params].contiguous()
    out["defense"] = defense
    out["env_id"] = env_id
    return out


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
        use_compile: bool = True,
        defer_episode_export: bool = False,
        defer_finite_checks: bool = False,
        contact_radius_scale: float = 0.85,
    ) -> None:
        self.scene = scene
        self.device = torch.device(scene.device)
        self.num_envs = int(scene.num_envs)
        self.robots = [scene.scene[name] for name in ROBOT_ASSETS]
        self.ball = scene.scene["ball"]
        self.link_contacts = [scene.scene[name] for name in CONTACT_SENSORS]
        self.defer_episode_export = bool(defer_episode_export)
        self.defer_finite_checks = bool(defer_finite_checks)
        self._pending_episodes_gpu: list[dict[str, torch.Tensor]] = []
        self._pending_episodes_packed: list[tuple[torch.Tensor, ...]] = []
        self._nonfinite_flag = torch.zeros((), dtype=torch.bool, device=self.device)

        # Robot-robot filtered contact sensors are optional: when omitted
        # (``TeamSoccerEnvCfg(full_sensors=False)``), robot-robot touches are
        # computed from the broadphase-pruned 11-capsule Go2 Triton kernel.
        has_physx_rc = True
        robot_contacts: list[list[Any]] = []
        for row in ROBOT_CONTACT_SENSORS:
            sensors_row: list[Any] = []
            for name in row:
                try:
                    sensors_row.append(scene.scene[name])
                except KeyError:
                    has_physx_rc = False
                    break
            if not has_physx_rc:
                break
            robot_contacts.append(sensors_row)
        self.robot_contacts = robot_contacts if has_physx_rc else [[] for _ in ROBOT_CONTACT_SENSORS]
        self._use_geom_robot_contacts = not has_physx_rc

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
        masked = [sync_free_contact_refresh(sensor) for sensor in self.link_contacts]
        self.sync_free_link_sensors = sum(masked)
        self._link_data_after_physics = [
            (lambda sensor=sensor: sensor._data) if fresh else (lambda sensor=sensor: sensor.data)
            for sensor, fresh in zip(self.link_contacts, masked)
        ]
        for robot in self.robots:
            if sorted(robot.body_names) != sorted(ROBOT_BODY_NAMES):
                raise RuntimeError(f"robot bodies changed: {robot.body_names}")

        body_names = list(self.robots[0].body_names)
        self._body_base_idx = body_names.index("base")
        if all(list(sensor.body_names) == ["base"] for sensor in self.link_contacts):
            self._base_only_sensors = True
            self.contact_columns = [torch.tensor([0], device=self.device) for _ in self.link_contacts]
            self.base_link = 0
        else:
            self._base_only_sensors = False
            self.contact_columns = [
                torch.tensor([list(sensor.body_names).index(name) for name in robot.body_names], device=self.device)
                for sensor, robot in zip(self.link_contacts, self.robots)
            ]
            self.base_link = self._body_base_idx

        self._cap_a, self._cap_b, self._cap_r = build_go2_capsule_tables(
            body_names, self.device, scale=float(contact_radius_scale)
        )

        self.step_dt = float(scene.step_dt)
        self.floor_contact_penalty = float(floor_contact_penalty)
        self.floor_contact_penalty_per_second = float(floor_contact_penalty_per_second)
        self.robot_contact_penalty_per_second = float(robot_contact_penalty_per_second)
        self.robot_contact_doubling_seconds = float(robot_contact_doubling_seconds)
        self.floor_link_height = torch.tensor(
            [
                next((height for fragment, height in FLOOR_LINK_HEIGHT_M.items() if fragment in name), -math.inf)
                for name in body_names
            ],
            dtype=torch.float32,
            device=self.device,
        ).contiguous()
        self.max_episode_length = round(episode_seconds / self.step_dt)
        compile_on = bool(use_compile) and os.environ.get("ROBOT_SOCCER_COMPILE", "1") != "0"
        self._fast_scene_step, self.scene_step_fallback = SceneStep.attach(
            scene, longest_episode_s=float(episode_seconds), use_compile=compile_on
        )
        self._fast_substep = self._fast_scene_step.substep_driver if self._fast_scene_step is not None else None
        if self._fast_substep is not None and self._fast_substep.base_contact_views:
            self._sensors_to_reset = [s for s in self._sensors_to_reset if s not in self.link_contacts]

        self.reset_sampler = reset_sampler
        self._fast_cpu_sampler: FastCPUADRSampler | None = None
        if (
            self._fast_substep is not None
            and isinstance(reset_sampler, TeamADR)
            and os.environ.get("ROBOT_SOCCER_FAST_SAMPLER", "1") != "0"
        ):
            self._fast_cpu_sampler = FastCPUADRSampler(
                reset_sampler, device="cpu", seed=int(getattr(scene.cfg, "seed", 0))
            )
        self._sampler_pool = (
            concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="team-start-sampler")
            if isinstance(reset_sampler, TeamADR) and os.environ.get("ROBOT_SOCCER_SAMPLER_THREAD", "1") != "0"
            else None
        )

        self.shaping = shaping
        self.geometry = geometry
        self.origins = scene.scene.env_origins.contiguous()
        team = torch.tensor(ROBOT_TEAM, device=self.device)
        self.is_red = team == 0
        self.teammate = torch.tensor([1, 0, 3, 2], device=self.device)
        self.opponents = torch.tensor([[2, 3], [2, 3], [0, 1], [0, 1]], device=self.device)
        self._opp0 = torch.tensor([2, 2, 0, 0], dtype=torch.long, device=self.device)
        self._opp1 = torch.tensor([3, 3, 1, 1], dtype=torch.long, device=self.device)
        self.same_team = team[:, None] == team[None, :]

        n = self.num_envs
        self.red_goal_side = torch.ones(n, dtype=torch.long, device=self.device)
        self.episode_length = torch.zeros(n, dtype=torch.long, device=self.device)

        # Packed episode accumulators: 3 single-kernel index_fill_ on reset & 3 index_select on export.
        self._ep_f32 = torch.zeros(n, 12, NUM_ROBOTS, dtype=torch.float32, device=self.device)
        self.shaping_return = self._ep_f32[:, 0, :]
        self.motion_cost = self._ep_f32[:, 1, :]
        self.floor_seconds = self._ep_f32[:, 2, :]
        self.contact_time = self._ep_f32[:, 3, :]
        self.teammate_contact_seconds = self._ep_f32[:, 4, :]
        self.opponent_contact_seconds = self._ep_f32[:, 5, :]
        self.travel = self._ep_f32[:, 6, :]
        self.ledger = {name: self._ep_f32[:, 7 + i, :] for i, name in enumerate(LEDGER)}
        self.ledger_gamma = float(shaping.gamma)

        self._ep_i64 = torch.zeros(n, 3, NUM_ROBOTS, dtype=torch.long, device=self.device)
        self.falls = self._ep_i64[:, 0, :]
        self.floor_touchdowns = self._ep_i64[:, 1, :]
        self.robot_touches = self._ep_i64[:, 2, :]

        self._ep_bool = torch.zeros(n, 4, NUM_ROBOTS, dtype=torch.bool, device=self.device)
        self.touched = self._ep_bool[:, 0, :]
        self.down = self._ep_bool[:, 1, :]
        self.on_floor = self._ep_bool[:, 2, :]
        self.touching = self._ep_bool[:, 3, :]

        # Packed reset tags when using FastCPUADRSampler (views stay exposed via self.reset_tags).
        self._packed_tags = self._fast_cpu_sampler is not None
        if self._packed_tags:
            n_params = len(PARAMETERS)
            self._tags_f32 = torch.zeros(n, n_params + 1, dtype=torch.float32, device=self.device)
            self._tags_i64 = torch.zeros(n, 7, dtype=torch.long, device=self.device)
            self._tags_bool = torch.zeros(n, dtype=torch.bool, device=self.device)
            self.reset_tags: dict[str, torch.Tensor] = {
                "kind": self._tags_i64[:, 0],
                "advantaged_team": self._tags_i64[:, 1],
                "lead_robot": self._tags_i64[:, 2],
                "probe_knob": self._tags_i64[:, 3],
                "probe_edge": self._tags_i64[:, 4],
                "probe_revision": self._tags_i64[:, 5],
                "knob_values": self._tags_f32[:, :n_params],
                "opponent": self._tags_i64[:, 6],
                "eval_difficulty": self._tags_f32[:, n_params],
                "defense": self._tags_bool,
            }
        else:
            self.reset_tags = {}
        self._observation_clips = torch.zeros((), dtype=torch.long, device=self.device)

        # Fast GPU state caches & compiled obs/post kernels (active when FastSubstepDriver is attached).
        self._obs_noise_scale_33 = torch.tensor(PROPRIO_NOISE_SCALE_33, dtype=torch.float32, device=self.device)
        self._enable_obs_noise = bool(
            getattr(getattr(getattr(getattr(scene, "cfg", None), "observations", None), "policy", None), "enable_corruption", True)
        )
        if self._fast_substep is not None:
            self._root_pos_w = torch.zeros(n, NUM_ROBOTS, 3, dtype=torch.float32, device=self.device)
            self._root_quat_w = torch.zeros(n, NUM_ROBOTS, 4, dtype=torch.float32, device=self.device)
            self._root_quat_w[..., 0] = 1.0
            self._root_lin_vel_w = torch.zeros(n, NUM_ROBOTS, 3, dtype=torch.float32, device=self.device)
            self._root_ang_vel_w = torch.zeros(n, NUM_ROBOTS, 3, dtype=torch.float32, device=self.device)
            self._ball_pos_w = torch.zeros(n, 3, dtype=torch.float32, device=self.device)
            self._ball_vel_w = torch.zeros(n, 3, dtype=torch.float32, device=self.device)
            self._default_joint_pos = torch.stack([r.data.default_joint_pos for r in self.robots], dim=1).contiguous()
            self._default_root_z = torch.stack([r.data.default_root_state[:, 2] for r in self.robots], dim=1).contiguous()
            self._ball_default_root = self.ball.data.default_root_state.clone().contiguous()
            self._before_xy = torch.zeros(n, NUM_ROBOTS, 2, dtype=torch.float32, device=self.device)
            self._before_height = torch.zeros(n, NUM_ROBOTS, dtype=torch.float32, device=self.device)
            self._before_up = torch.ones(n, NUM_ROBOTS, dtype=torch.float32, device=self.device)
            self._before_ball_xy = torch.zeros(n, 2, dtype=torch.float32, device=self.device)
            # Preallocated output buffers for the fused Triton geometry kernel.
            self._near_ball_buf = torch.zeros(n, NUM_ROBOTS, dtype=torch.bool, device=self.device)
            self._low_floor_buf = torch.zeros(n, NUM_ROBOTS, dtype=torch.bool, device=self.device)
            self._close_bits_buf = torch.zeros(n, dtype=torch.uint8, device=self.device)
            self._touch_mate_buf = torch.zeros(n, NUM_ROBOTS, dtype=torch.bool, device=self.device)
            self._touch_opp_buf = torch.zeros(n, NUM_ROBOTS, dtype=torch.bool, device=self.device)

            # Preallocated pinned CPU staging buffers (eliminates per-tick cudaHostAlloc overhead).
            self._pin_f32 = (
                torch.empty((n, 14 + len(PARAMETERS) + 1), dtype=torch.float32, pin_memory=True)
                if (self._packed_tags and self.device.type == "cuda")
                else None
            )
            self._pin_i64 = (
                torch.empty((n, 9), dtype=torch.long, pin_memory=True)
                if (self._packed_tags and self.device.type == "cuda")
                else None
            )

            if compile_on and self.device.type == "cuda":
                self._observe_fn = torch.compile(compute_team_observation_eager, mode="default")
                self._post_step_fused_fn = torch.compile(compute_post_step_fused_eager, mode="default")
            else:
                self._observe_fn = compute_team_observation_eager
                self._post_step_fused_fn = compute_post_step_fused_eager
        else:
            self._observe_fn = None
            self._post_step_fused_fn = None

        if self._fast_scene_step is not None or self.detached_sensors:
            step = self._fast_scene_step
            sampler_desc = (
                "fast-cpu-thread"
                if (self._fast_cpu_sampler is not None and self._sampler_pool is not None)
                else ("fast-cpu" if self._fast_cpu_sampler is not None else ("thread" if self._sampler_pool is not None else "inline"))
            )
            print(
                "[team_env] scene step: "
                + ("stock (" + self.scene_step_fallback + ")" if step is None else "fast")
                + (
                    f", substep={'compiled' if self._fast_substep.compiled else 'eager'}"
                    if self._fast_substep is not None
                    else ""
                )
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
                + f"; robot-robot contacts: {'capsules(Triton)' if self._use_geom_robot_contacts else f'PhysX({sum(read is not None for row in direct for read in row)})'}"
                + f"; link sensors: {'base-only' if self._base_only_sensors else 'full'}"
                + f"; sampler: {sampler_desc}"
                + f"; defer_export={self.defer_episode_export}",
                flush=True,
            )

        self._reset_idx(torch.arange(n, device=self.device))
        self.observation = self._observe_fast() if self._fast_substep is not None else self._observe()

    def check_finite(self) -> None:
        """Check deferred GPU finiteness flag once per iteration."""

        if bool(self._nonfinite_flag):
            self._nonfinite_flag.fill_(False)
            raise RuntimeError("non-finite action, reward, or observation detected during rollout")

    def drain_episodes(self) -> dict[str, torch.Tensor]:
        """Copy all deferred finished episodes to CPU in one batched transfer."""

        if self._pending_episodes_packed:
            batches_p = self._pending_episodes_packed
            self._pending_episodes_packed = []
            return _packed_batches_to_cpu(batches_p)
        if not self._pending_episodes_gpu:
            return {}
        batches = self._pending_episodes_gpu
        self._pending_episodes_gpu = []
        return _batches_to_cpu(batches)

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
        if self._sampler_pool is None or ids.numel() == 0:
            return None
        return self._sampler_pool.submit(self.reset_sampler, ids.cpu())

    def _draw_starts_packed(self, ids_cpu: torch.Tensor) -> concurrent.futures.Future | None:
        if (
            self._fast_cpu_sampler is None
            or self._sampler_pool is None
            or ids_cpu.numel() <= 256
        ):
            return None
        return self._sampler_pool.submit(self._fast_cpu_sampler.sample_packed, ids_cpu, pin_memory=False)

    def _reset_idx_fast(
        self,
        ids: torch.Tensor,
        pending_packed: concurrent.futures.Future | None = None,
        ids_cpu: torch.Tensor | None = None,
    ) -> None:
        """Zero-clone partial PhysX reset with packed pinned-memory H2D transfer."""

        driver = self._fast_substep
        assert driver is not None
        count = int(ids.numel())
        if pending_packed is None and self._fast_cpu_sampler is not None:
            if ids_cpu is None:
                ids_cpu = ids.cpu()
            if self._sampler_pool is not None and count > 256:
                pending_packed = self._draw_starts_packed(ids_cpu)

        try:
            with timing.section("env.reset.scene"):
                driver.reset_buffers(ids)
                self._clear_episodes(ids)
        except BaseException:
            if pending_packed is not None:
                concurrent.futures.wait([pending_packed])
            raise

        with timing.section("env.reset.sampler"):
            if self._fast_cpu_sampler is not None:
                if pending_packed is not None:
                    f32_cpu, i64_cpu = pending_packed.result()
                else:
                    assert ids_cpu is not None
                    f32_cpu, i64_cpu = self._fast_cpu_sampler.sample_packed(ids_cpu, pin_memory=False)
                if self._pin_f32 is not None and self._pin_i64 is not None:
                    pf = self._pin_f32[:count]
                    pi = self._pin_i64[:count]
                    pf.copy_(f32_cpu)
                    pi.copy_(i64_cpu)
                    f32 = pf.to(self.device, non_blocking=True)
                    i64 = pi.to(self.device, non_blocking=True)
                else:
                    f32 = f32_cpu.to(self.device)
                    i64 = i64_cpu.to(self.device)
                robot_xy = f32[:, 0:8].view(count, NUM_ROBOTS, 2)
                robot_yaw = f32[:, 8:12]
                ball_xy = f32[:, 12:14]
                self._tags_f32.index_copy_(0, ids, f32[:, 14:])
                self.red_goal_side.index_copy_(0, ids, i64[:, 0])
                self._tags_i64.index_copy_(0, ids, i64[:, 1:8])
                self._tags_bool.index_copy_(0, ids, i64[:, 8].bool())
            else:
                start = self.reset_sampler(ids)
                robot_xy = start.robot_xy.to(self.device)
                robot_yaw = start.robot_yaw.to(self.device)
                ball_xy = start.ball_xy.to(self.device)
                self.red_goal_side.index_copy_(0, ids, start.red_goal_side.to(self.device))
                for name, value in start.tags.items():
                    if name not in self.reset_tags:
                        self.reset_tags[name] = torch.zeros(
                            (self.num_envs, *value.shape[1:]), dtype=value.dtype, device=self.device
                        )
                    self.reset_tags[name].index_copy_(0, ids, value.to(self.device))

        ids_i32 = ids.to(dtype=torch.int32)
        origins = self.origins.index_select(0, ids)
        half_yaw = robot_yaw * 0.5
        cos_h = torch.cos(half_yaw)
        sin_h = torch.sin(half_yaw)
        zeros_m4 = torch.zeros_like(cos_h)
        r_px = origins[:, None, 0] + robot_xy[..., 0]
        r_py = origins[:, None, 1] + robot_xy[..., 1]
        r_pz = origins[:, None, 2] + self._default_root_z.index_select(0, ids)
        r_pos = torch.stack((r_px, r_py, r_pz), dim=-1)
        r_quat_wxyz = torch.stack((cos_h, zeros_m4, zeros_m4, sin_h), dim=-1)
        r_pose_xyzw = torch.stack((r_px, r_py, r_pz, zeros_m4, zeros_m4, sin_h, cos_h), dim=-1)

        for i, view in enumerate(driver.robot_views):
            view.set_dof_positions(driver.reset_q[i], indices=ids_i32)
            view.set_dof_velocities(driver.reset_dq[i], indices=ids_i32)
            view.set_root_velocities(driver.reset_vel[i], indices=ids_i32)
            pbuf = driver.reset_pose_xyzw[i]
            pbuf.index_copy_(0, ids, r_pose_xyzw[:, i])
            view.set_root_transforms(pbuf, indices=ids_i32)

        self._root_pos_w.index_copy_(0, ids, r_pos)
        self._root_quat_w.index_copy_(0, ids, r_quat_wxyz)
        self._root_lin_vel_w.index_fill_(0, ids, 0.0)
        self._root_ang_vel_w.index_fill_(0, ids, 0.0)
        driver.last_joint_pos.index_copy_(0, ids, self._default_joint_pos.index_select(0, ids))
        driver.last_joint_vel.index_fill_(0, ids, 0.0)

        bdef = self._ball_default_root.index_select(0, ids)
        b_pos = torch.stack(
            (origins[:, 0] + ball_xy[:, 0], origins[:, 1] + ball_xy[:, 1], origins[:, 2] + bdef[:, 2]), dim=-1
        )
        b_pose_xyzw = torch.cat((b_pos, bdef[:, 4:7], bdef[:, 3:4]), dim=-1)
        driver.reset_ball_pose_xyzw.index_copy_(0, ids, b_pose_xyzw)
        driver.ball_view.set_transforms(driver.reset_ball_pose_xyzw, indices=ids_i32)
        driver.ball_view.set_velocities(driver.reset_ball_vel, indices=ids_i32)
        self._ball_pos_w.index_copy_(0, ids, b_pos)
        self._ball_vel_w.index_fill_(0, ids, 0.0)

    def _reset_idx(self, env_ids: torch.Tensor, pending: concurrent.futures.Future | None = None) -> None:
        """New episodes in environments ``env_ids``.  ``pending``: their
        starts, already being drawn (``_draw_starts``)."""

        ids = env_ids.to(self.device, torch.long)
        count = int(ids.numel())
        if count == 0:
            return
        if self._fast_substep is not None and pending is None:
            self._reset_idx_fast(ids)
            return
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
        """Zero per-episode counters of ``ids`` in 4 bulk index_fill_ ops and reset sensors."""

        self.episode_length.index_fill_(0, ids, 0)
        self._ep_f32.index_fill_(0, ids, 0.0)
        self._ep_i64.index_fill_(0, ids, 0)
        self._ep_bool.index_fill_(0, ids, False)
        for sensor in self._sensors_to_reset:
            sensor.reset(ids)

    # ------------------------------------------------------------ observation
    def _observe_fast(self) -> torch.Tensor:
        """Fused GPU observation computation (replaces ObservationManager + build_entity_observation)."""

        driver = self._fast_substep
        assert driver is not None and self._observe_fn is not None
        noise_u = (
            torch.rand((self.num_envs, NUM_ROBOTS, 33), device=self.device, dtype=torch.float32)
            if self._enable_obs_noise
            else None
        )
        obs, clips_delta, nonfinite, r_xy, r_h, r_up, b_xy = self._observe_fn(
            self._root_pos_w,
            self._root_quat_w,
            self._root_lin_vel_w,
            self._root_ang_vel_w,
            driver.last_joint_pos,
            driver.last_joint_vel,
            self._default_joint_pos,
            driver.last_action,
            self._ball_pos_w,
            self._ball_vel_w,
            self.origins,
            self.red_goal_side,
            self.episode_length,
            self.touched,
            noise_u,
            self._obs_noise_scale_33,
            self.is_red,
            self.teammate,
            self._opp0,
            self._opp1,
            float(self.geometry.field_half_length),
            float(self.geometry.field_half_width),
            float(self.max_episode_length),
        )
        self._observation_clips += clips_delta
        self._before_xy.copy_(r_xy)
        self._before_height.copy_(r_h)
        self._before_up.copy_(r_up)
        self._before_ball_xy.copy_(b_xy)
        if self.defer_finite_checks:
            self._nonfinite_flag |= nonfinite
        elif bool(nonfinite):
            raise RuntimeError("Policy observation contains a non-finite value.")
        return obs

    def _observe(self) -> torch.Tensor:
        groups = self.scene.observation_manager.compute()
        proprio = torch.stack([groups[name] for name in OBSERVATION_GROUPS], dim=1)
        n = self.num_envs
        position = torch.stack([robot.data.root_pos_w for robot in self.robots], dim=1)
        velocity = torch.stack([robot.data.root_lin_vel_w for robot in self.robots], dim=1)
        quaternion = torch.stack([robot.data.root_quat_w for robot in self.robots], dim=1)
        yaw = yaw_from_quaternion_wxyz(quaternion.reshape(-1, 4)).reshape(n, NUM_ROBOTS)
        opponent_position = position[:, self.opponents]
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
    def _step_fast(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Fused GPU step path (FastSubstepDriver + Triton geometry + compiled post/obs + overlapped CPU sampler)."""

        driver = self._fast_substep
        assert driver is not None and self._post_step_fused_fn is not None
        n = self.num_envs
        if actions.shape != (n, NUM_ROBOTS, 12):
            raise RuntimeError("actions must be finite [N,4,12]")
        if self.defer_finite_checks:
            self._nonfinite_flag |= ~torch.isfinite(actions).all()
        elif not bool(torch.isfinite(actions).all()):
            raise RuntimeError("actions must be finite [N,4,12]")

        with timing.section("env.physics"):
            driver.step(actions)
        self.episode_length += 1

        with timing.section("env.post"):
            v0, v1, v2, v3 = driver.robot_views
            rv0 = v0.get_root_velocities()
            rv1 = v1.get_root_velocities()
            rv2 = v2.get_root_velocities()
            rv3 = v3.get_root_velocities()
            lt0 = v0.get_link_transforms()
            lt1 = v1.get_link_transforms()
            lt2 = v2.get_link_transforms()
            lt3 = v3.get_link_transforms()
            bidx = self._body_base_idx
            t0 = lt0[:, bidx, :]
            t1 = lt1[:, bidx, :]
            t2 = lt2[:, bidx, :]
            t3 = lt3[:, bidx, :]
            bt = driver.ball_view.get_transforms()
            bv = driver.ball_view.get_velocities()

            near_ball, low_floor, touching_mate, touching_opp = link_geometry_signals(
                lt0,
                lt1,
                lt2,
                lt3,
                bt[:, :3],
                self.origins,
                self.floor_link_height,
                self._cap_a,
                self._cap_b,
                self._cap_r,
                base_idx=self._body_base_idx,
                compute_robot_contacts=self._use_geom_robot_contacts,
                out_near=self._near_ball_buf,
                out_low=self._low_floor_buf,
                out_close=self._close_bits_buf,
                out_mate=self._touch_mate_buf,
                out_opp=self._touch_opp_buf,
            )
            if not self._use_geom_robot_contacts:
                touching_mate, touching_opp = self._touching()

            w = self.shaping.weights
            reward, done, red_goal, blue_goal, boundary, timeout, reward_nonfinite = self._post_step_fused_fn(
                t0,
                t1,
                t2,
                t3,
                rv0,
                rv1,
                rv2,
                rv3,
                bt,
                bv,
                self._before_xy,
                self._before_height,
                self._before_up,
                self._before_ball_xy,
                near_ball,
                low_floor,
                touching_mate,
                touching_opp,
                self.origins,
                driver.base_max_force_sq_4n,
                driver.last_applied_torque,
                driver.last_joint_acc,
                driver.last_action,
                driver.prev_action,
                self.red_goal_side,
                self.episode_length,
                self.is_red,
                self._root_pos_w,
                self._root_quat_w,
                self._root_lin_vel_w,
                self._root_ang_vel_w,
                self._ball_pos_w,
                self._ball_vel_w,
                self._ep_f32,
                self._ep_i64,
                self._ep_bool,
                self.step_dt,
                self.max_episode_length,
                self.shaping.gamma,
                w.ball_goal,
                w.robot_ball,
                w.base_height,
                w.upright,
                w.nominal_base_height_m,
                self.floor_contact_penalty,
                self.floor_contact_penalty_per_second,
                self.robot_contact_penalty_per_second,
                self.robot_contact_doubling_seconds,
            )
            if self.defer_finite_checks:
                self._nonfinite_flag |= reward_nonfinite
            elif bool(reward_nonfinite):
                raise RuntimeError("non-finite reward")

        done_ids = torch.nonzero(done).flatten()
        episodes: dict[str, torch.Tensor] = {}
        if done_ids.numel():
            done_ids_cpu = done_ids.cpu() if self._fast_cpu_sampler is not None else None
            pending_packed = (
                self._draw_starts_packed(done_ids_cpu) if (done_ids_cpu is not None) else None
            )
            try:
                if self.defer_episode_export and self._packed_tags:
                    with timing.section("env.episodes_cpu"):
                        outcomes_b = torch.stack(
                            (
                                red_goal.index_select(0, done_ids),
                                blue_goal.index_select(0, done_ids),
                                boundary.index_select(0, done_ids),
                                timeout.index_select(0, done_ids),
                            ),
                            dim=1,
                        )
                        self._pending_episodes_packed.append(
                            (
                                done_ids,
                                outcomes_b,
                                self.episode_length.index_select(0, done_ids),
                                self._ep_f32.index_select(0, done_ids),
                                self._ep_i64.index_select(0, done_ids),
                                self.touched.index_select(0, done_ids),
                                self._tags_f32.index_select(0, done_ids),
                                self._tags_i64.index_select(0, done_ids),
                                self._tags_bool.index_select(0, done_ids),
                            )
                        )
                else:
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
                    if self.defer_episode_export:
                        with timing.section("env.episodes_cpu"):
                            ep_gpu = _slice_columns_gpu(columns, done_ids)
                            ep_gpu["env_id"] = done_ids
                            self._pending_episodes_gpu.append(ep_gpu)
                    else:
                        with timing.section("env.episodes_cpu"):
                            episodes = rows_to_cpu(columns, done_ids)
                            episodes["env_id"] = done_ids.detach().cpu()
                with timing.section("env.reset"):
                    self._reset_idx_fast(done_ids, pending_packed, ids_cpu=done_ids_cpu)
            except BaseException:
                if pending_packed is not None:
                    concurrent.futures.wait([pending_packed])
                raise

        with timing.section("env.observe"):
            self.observation = self._observe_fast()
        return self.observation, reward, done, {"episodes": episodes}

    @torch.inference_mode(False)
    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        if self._fast_substep is not None:
            return self._step_fast(actions)
        n = self.num_envs
        if actions.shape != (n, NUM_ROBOTS, 12) or not bool(torch.isfinite(actions).all()):
            raise RuntimeError("actions must be finite [N,4,12]")
        before_robot = self._robot_state()
        before_ball = self.ball.data.root_pos_w[:, :2] - self.origins[:, :2]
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
        self.down.copy_(down)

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
            self.on_floor.copy_(on_floor)
            self.floor_touchdowns += touchdown.long()
            self.floor_seconds += self.step_dt * on_floor.float()
            floor_charge = (
                self.floor_contact_penalty * touchdown.float()
                + self.floor_contact_penalty_per_second * self.step_dt * on_floor.float()
            )
            touching_teammate, touching_opponent = self._touching()
            touching = touching_teammate | touching_opponent
            touch = touching & ~self.touching
            self.touching.copy_(touching)
            self.robot_touches += touch.long()
            self.teammate_contact_seconds += self.step_dt * touching_teammate.float()
            self.opponent_contact_seconds += self.step_dt * touching_opponent.float()
            rate = self.robot_contact_penalty_per_second * torch.exp2(
                self.contact_time / self.robot_contact_doubling_seconds
            )
            contact_charge = self.step_dt * touching.float() * rate.clamp(max=ROBOT_CONTACT_MAX_PENALTY_PER_SECOND)
            self.contact_time.copy_((self.contact_time + torch.where(touching, self.step_dt, -self.step_dt)).clamp(min=0.0))
            reward = goal_reward + shaping - floor_charge - contact_charge
            if not bool(torch.isfinite(reward).all()):
                raise RuntimeError("non-finite reward")
            self.shaping_return += shaping
            self.motion_cost += self._motion_cost()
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
        if ticks == 1 and every_tick is None and self._fast_substep is not None:
            observation, reward, done, extras = self.step(actions)
            return observation, reward, done, ([extras["episodes"]] if extras["episodes"] else [])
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
        return self._link_forces([sensor.data for sensor in self.link_contacts])

    def _link_forces(self, sensor_data: list[Any]) -> torch.Tensor:
        forces = []
        for data, columns in zip(sensor_data, self.contact_columns):
            history = data.net_forces_w_history[:, :, columns]
            strongest = torch.linalg.vector_norm(history, dim=-1).argmax(dim=1)
            forces.append(torch.gather(history, 1, strongest[:, None, :, None].expand(-1, 1, -1, 3))[:, 0])
        return torch.stack(forces, dim=1)

    def _near_ball(self) -> torch.Tensor:
        ball = self.ball.data.root_pos_w[:, None, :]
        return torch.stack(
            [
                torch.linalg.vector_norm(robot.data.body_pos_w - ball, dim=-1).amin(dim=1) <= TOUCH_DISTANCE_M
                for robot in self.robots
            ],
            dim=1,
        )

    def _on_floor(self, up_z: torch.Tensor) -> torch.Tensor:
        height = torch.stack([robot.data.body_pos_w[..., 2] for robot in self.robots], dim=1)
        low = (height - self.origins[:, None, None, 2] < self.floor_link_height).any(dim=2)
        return low | (up_z < FLOOR_TILT_UP_Z)

    def robot_contact_forces(self) -> torch.Tensor:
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
        if self._use_geom_robot_contacts:
            body_pos = torch.stack([robot.data.body_pos_w for robot in self.robots], dim=1)
            return compute_capsule_touching_eager(
                body_pos, self._cap_a, self._cap_b, self._cap_r, base_idx=self._body_base_idx
            )
        touching = self.robot_contact_forces() > 0.0
        return (touching & self.same_team).any(dim=2), (touching & ~self.same_team).any(dim=2)

    def _motion_cost(self) -> torch.Tensor:
        if self._fast_substep is not None:
            d = self._fast_substep
            rate = (d.last_action - d.prev_action).square().sum(dim=2)
            torque = d.last_applied_torque.square().sum(dim=2)
            acceleration = d.last_joint_acc.square().sum(dim=2)
        else:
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
