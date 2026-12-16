"""Faster ticks of the 2v2 Isaac Lab scene, with the same results.

``TeamSoccerEnv`` steps a ``ManagerBasedRLEnv`` (``team_env_cfg``) but reads
only part of what that environment computes every tick.  This module skips
the rest, each part only where skipping it provably changes nothing the 2v2
task reads; anywhere else the stock code runs.
"""

from __future__ import annotations

import inspect
import os
from typing import Any, Callable, Iterable

import torch

from . import timing
from .fast_ops import (
    dc_motor_position_effort_4_eager,
    dc_motor_velocity_effort_4_eager,
    update_base_max_force_sq_4_eager,
)


def force_matrix_reader(sensor: Any) -> Callable[[], torch.Tensor] | None:
    """``() -> [N,1,F,3]`` the force matrix (world frame, newtons) of a
    one-body contact sensor with ``F`` filter bodies, at the last physics
    substep, read from PhysX; None when ``sensor`` has no PhysX contact view
    (then read ``sensor.data.force_matrix_w``)."""

    view = getattr(sensor, "contact_physx_view", None)
    dt = getattr(sensor, "_sim_physics_dt", None)
    if view is None or dt is None:
        return None
    bodies, filters = int(sensor.num_bodies), int(view.filter_count)
    if bodies != 1:
        return None

    def read() -> torch.Tensor:
        return view.get_contact_force_matrix(dt=dt).view(-1, bodies, filters, 3)

    return read


def masked_contact_refresh(sensor: Any) -> None:
    """Isaac Lab's ``SensorBase._update_outdated_buffers`` followed by
    ``ContactSensor._update_buffers_impl`` (extension 0.34.9) for a contact
    sensor with a net-force history and no filters, pose or air time: every
    environment that is due (``_is_outdated``) gets the net forces PhysX
    reports now, pushed onto its history, and its update time; the others
    keep theirs.  Masks instead of the list of due rows, so no host sync."""

    due = sensor._is_outdated
    data = sensor._data
    net = sensor.contact_physx_view.get_net_contact_forces(dt=sensor._sim_physics_dt)
    net = net.view(-1, sensor.num_bodies, 3)
    data.net_forces_w.copy_(torch.where(due[:, None, None], net, data.net_forces_w))
    history = data.net_forces_w_history
    pushed = torch.cat((data.net_forces_w[:, None], history[:, :-1]), dim=1)
    history.copy_(torch.where(due[:, None, None, None], pushed, history))
    sensor._timestamp_last_update.copy_(torch.where(due, sensor._timestamp, sensor._timestamp_last_update))
    due.fill_(False)


def sync_free_contact_refresh(sensor: Any) -> bool:
    """Make an Isaac Lab ``ContactSensor`` with a net-force history (and no
    filters, pose or air time) refresh with ``masked_contact_refresh``;
    whether it did (anything else keeps its own refresh)."""

    try:
        from isaaclab.sensors import ContactSensor
    except ImportError:
        return False
    if not isinstance(ContactSensor, type) or type(sensor) is not ContactSensor:
        return False
    cfg = sensor.cfg
    if cfg.history_length <= 0 or cfg.filter_prim_paths_expr or cfg.track_pose or cfg.track_air_time:
        return False
    sensor._update_outdated_buffers = lambda: masked_contact_refresh(sensor)
    return True


def detach_sensors(scene: Any, sensors: Iterable[Any]) -> int:
    """Take ``sensors`` out of an Isaac Lab ``InteractiveScene``'s update
    and reset loops (they stay alive and their PhysX views readable).
    Returns how many were taken out; 0 for a scene without that registry."""

    registry = getattr(scene, "_sensors", None)
    if not isinstance(registry, dict):
        return 0
    wanted = {id(sensor) for sensor in sensors}
    names = [name for name, sensor in registry.items() if id(sensor) in wanted]
    for name in names:
        del registry[name]
    return len(names)


def _inert_command(term: Any, longest_episode_s: float) -> bool:
    """Whether computing ``term`` every tick changes no command: the stock
    velocity command with all-zero ranges, no heading control, and no
    resample due within an episode (each scene reset resamples it)."""

    try:
        from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
    except ImportError:
        return False
    if type(term) is not UniformVelocityCommand:
        return False
    cfg = term.cfg
    ranges = cfg.ranges
    return (
        not cfg.heading_command
        and all(
            tuple(float(v) for v in r) == (0.0, 0.0) for r in (ranges.lin_vel_x, ranges.lin_vel_y, ranges.ang_vel_z)
        )
        and float(cfg.resampling_time_range[0]) > longest_episode_s
        and bool((term.vel_command_b == 0.0).all())
    )


def observation_rng_skip(manager: Any, device: torch.device) -> tuple[torch.Generator | None, int, str]:
    """``(generator, offset, "")`` when skipping a pass of the observation
    ``manager`` is the same as running it and discarding the result, once
    ``generator``'s Philox offset is moved on by ``offset``; else
    ``(None, 0, why)``.  Runs the pass three times to check (with the
    generator's state restored after)."""

    for group, cfgs in manager._group_obs_term_cfgs.items():
        if not manager._group_obs_concatenate[group]:
            return None, 0, f"observation group {group} is not concatenated"
        for cfg in cfgs:
            if not inspect.isfunction(cfg.func):
                return None, 0, f"observation term {cfg.func!r} keeps state"
            if cfg.modifiers or cfg.history_length > 0:
                return None, 0, "an observation term has modifiers or history"
            if cfg.noise is not None and not inspect.isfunction(cfg.noise.func):
                return None, 0, "an observation noise model keeps state"
    if getattr(manager, "_group_obs_class_modifiers", None):
        return None, 0, "the observation manager has class modifiers"
    if device.type != "cuda":
        return None, 0, f"observations on {device}"
    generator = torch.cuda.default_generators[device.index if device.index is not None else torch.cuda.current_device()]
    state = generator.get_state()
    try:
        start = generator.get_offset()
        manager.compute()
        offset = generator.get_offset() - start
        after_computed = manager.compute()
        generator.set_offset(start + offset)
        after_skipped = manager.compute()
        same = generator.get_offset() == start + 2 * offset and list(after_computed) == list(after_skipped)
        same = same and all(torch.equal(after_computed[name], after_skipped[name]) for name in after_computed)
    finally:
        generator.set_state(state)
    if not same:
        return None, 0, "a pass after a skipped one differs from a pass after a computed one"
    return generator, int(offset), ""


def _uniform_scalar(value: Any) -> float | None:
    """Return float if ``value`` is a scalar or a constant tensor, else None."""

    if isinstance(value, (int, float)):
        return float(value)
    if torch.is_tensor(value):
        lo = float(value.min())
        hi = float(value.max())
        if lo == hi:
            return lo
    return None


def _pack_final_dof_eager(
    q0: torch.Tensor,
    dq0: torch.Tensor,
    q1: torch.Tensor,
    dq1: torch.Tensor,
    q2: torch.Tensor,
    dq2: torch.Tensor,
    q3: torch.Tensor,
    dq3: torch.Tensor,
    prev_dq0: torch.Tensor,
    prev_dq1: torch.Tensor,
    prev_dq2: torch.Tensor,
    prev_dq3: torch.Tensor,
    e0: torch.Tensor,
    e1: torch.Tensor,
    e2: torch.Tensor,
    e3: torch.Tensor,
    inv_dt: float,
    out_q: torch.Tensor,
    out_dq: torch.Tensor,
    out_torque_acc: torch.Tensor,  # [N, 2, 4, 12]: slot 0 = torque, slot 1 = acc
) -> None:
    """Pack post-tick joint pos, vel, acc, and final applied torque in 1 compiled call."""

    q_all = torch.stack((q0, q1, q2, q3), dim=1)
    dq_all = torch.stack((dq0, dq1, dq2, dq3), dim=1)
    prev_dq_all = torch.stack((prev_dq0, prev_dq1, prev_dq2, prev_dq3), dim=1)
    e_all = torch.stack((e0, e1, e2, e3), dim=1)
    out_q.copy_(q_all)
    out_dq.copy_(dq_all)
    out_torque_acc.copy_(torch.stack((e_all, (dq_all - prev_dq_all) * inv_dt), dim=1))


class FastSubstepDriver:
    """Fused, compiled physics substep loop for the 4-Go2 soccer scene.

    Replaces Isaac Lab's per-substep ``action_manager.apply_action()``,
    ``scene.write_data_to_sim()`` (eager 13-kernel Python ``DCMotor`` per
    robot), and ``scene.update(dt)`` with direct PhysX view calls, a single
    4-robot compiled ``DCMotor`` dispatch per substep, contiguous ``[4, N]``
    base contact tracking, and direct ``_physx_sim_interface.simulate/fetch_results``.
    """

    def __init__(
        self,
        *,
        env: Any,
        robots: list[Any],
        ball: Any,
        control_mode: str,
        action_scale: float,
        use_default_offset: bool,
        stiffness: float,
        damping: float,
        saturation_effort: float,
        effort_limit: float,
        velocity_limit: float,
        base_contact_sensors: list[Any],
        use_compile: bool,
    ) -> None:
        self.env = env
        self.robots = robots
        self.ball = ball
        self.robot_views = [r.root_physx_view for r in robots]
        self.ball_view = ball.root_physx_view
        self.default_q = [r.data.default_joint_pos for r in robots]
        # When all envs share the exact same standing pose (always true for stock Go2),
        # broadcasting a [1, 12] row avoids reading 4*N*12 floats every substep.
        self._default_q_eff: list[torch.Tensor] = []
        for dq in self.default_q:
            if dq.ndim == 2 and bool((dq == dq[0:1]).all()):
                self._default_q_eff.append(dq[0:1].contiguous())
            else:
                self._default_q_eff.append(dq)
        self.all_indices = robots[0]._ALL_INDICES
        self.control_mode = control_mode
        self.action_scale = float(action_scale)
        self.use_default_offset = bool(use_default_offset)
        self.stiffness = float(stiffness)
        self.damping = float(damping)
        self.saturation_effort = float(saturation_effort)
        self.effort_limit = float(effort_limit)
        self.velocity_limit = float(velocity_limit)
        self.device = torch.device(env.device)
        self.num_envs = int(env.num_envs)
        self.decimation = int(env.cfg.decimation)
        self.physics_dt = float(env.physics_dt)
        self.step_dt = float(env.step_dt)
        self.physx_ctx = env.sim._physics_context
        self._physx_sim = getattr(self.physx_ctx, "_physx_sim_interface", None)
        self._sim_time = float(getattr(env.sim, "current_time", 0.0))
        self._substep_timing = os.environ.get("ROBOT_SOCCER_SUBSTEP_TIMING", "0") == "1"

        # Optional direct base-only contact sensors (detached from scene._sensors).
        self.base_contact_views = [s.contact_physx_view for s in base_contact_sensors]
        # Contiguous [4, N] so per-robot base force updates are fully coalesced.
        self.base_max_force_sq_4n = torch.zeros(len(robots), self.num_envs, device=self.device, dtype=torch.float32)

        # Separate packed [N, 2, 4, 12] buffers so compiled mutators never share base storage.
        n = self.num_envs
        nr = len(robots)
        self._action_hist = torch.zeros(n, 2, nr, 12, device=self.device, dtype=torch.float32)
        self.last_action = self._action_hist[:, 0, :, :]
        self.prev_action = self._action_hist[:, 1, :, :]
        self._torque_acc = torch.zeros(n, 2, nr, 12, device=self.device, dtype=torch.float32)
        self.last_applied_torque = self._torque_acc[:, 0, :, :]
        self.last_joint_acc = self._torque_acc[:, 1, :, :]
        self.last_joint_pos = torch.zeros(n, nr, 12, device=self.device, dtype=torch.float32)
        self.last_joint_vel = torch.zeros(n, nr, 12, device=self.device, dtype=torch.float32)

        # Persistent full-size buffers for zero-clone partial resets.
        self.reset_pose_xyzw = [torch.zeros(n, 7, device=self.device, dtype=torch.float32) for _ in robots]
        for buf in self.reset_pose_xyzw:
            buf[:, 6] = 1.0  # identity quat xyzw
        self.reset_vel = [torch.zeros(n, 6, device=self.device, dtype=torch.float32) for _ in robots]
        self.reset_q = [r.data.default_joint_pos.clone() for r in robots]
        self.reset_dq = [torch.zeros(n, 12, device=self.device, dtype=torch.float32) for _ in robots]
        self.reset_ball_pose_xyzw = torch.zeros(n, 7, device=self.device, dtype=torch.float32)
        self.reset_ball_pose_xyzw[:, 6] = 1.0
        self.reset_ball_vel = torch.zeros(n, 6, device=self.device, dtype=torch.float32)

        effort_4_fn = (
            dc_motor_velocity_effort_4_eager if control_mode == "velocity" else dc_motor_position_effort_4_eager
        )
        if use_compile and self.device.type == "cuda":
            self._effort_4_fn = torch.compile(effort_4_fn, mode="default")
            self._base_contact_fn = torch.compile(update_base_max_force_sq_4_eager, mode="default")
            self._pack_dof_fn = torch.compile(_pack_final_dof_eager, mode="default")
        else:
            self._effort_4_fn = effort_4_fn
            self._base_contact_fn = update_base_max_force_sq_4_eager
            self._pack_dof_fn = _pack_final_dof_eager
        self.compiled = bool(use_compile and self.device.type == "cuda")

    @classmethod
    def try_attach(cls, env: Any, *, use_compile: bool = True) -> FastSubstepDriver | None:
        if os.environ.get("ROBOT_SOCCER_FAST_SUBSTEP", "1") == "0":
            return None
        if env.sim.has_gui() or env.sim.has_rtx_sensors():
            return None
        try:
            from isaaclab.actuators import DCMotor
        except ImportError:
            return None
        robot_names = ("robot", "robot_1", "robot_2", "robot_3")
        try:
            robots = [env.scene[name] for name in robot_names]
            ball = env.scene["ball"]
        except Exception:
            return None
        if len(env.action_manager._terms) != 4:
            return None
        terms = list(env.action_manager._terms.values())
        scales = [_uniform_scalar(getattr(t, "_scale", None)) for t in terms]
        if any(s is None for s in scales) or len(set(scales)) != 1:
            return None
        scale = float(scales[0])
        term_names = list(env.action_manager._terms.keys())
        if all(n.startswith("joint_vel") for n in term_names):
            control_mode = "velocity"
            use_default_offset = False
        elif all(n.startswith("joint_pos") for n in term_names):
            control_mode = "position"
            use_default_offset = bool(getattr(terms[0].cfg, "use_default_offset", True))
        else:
            return None

        params = None
        for r in robots:
            if getattr(r, "has_external_wrench", False) or len(r.actuators) != 1:
                return None
            act = next(iter(r.actuators.values()))
            if not isinstance(act, DCMotor):
                return None
            idx = act.joint_indices
            if idx != slice(None) and list(idx) != list(range(12)):
                return None
            cur = (
                _uniform_scalar(act.stiffness),
                _uniform_scalar(act.damping),
                _uniform_scalar(act._saturation_effort),
                _uniform_scalar(act.effort_limit),
                _uniform_scalar(act.velocity_limit),
            )
            if any(v is None for v in cur):
                return None
            if params is None:
                params = cur
            elif params != cur:
                return None
        assert params is not None

        # Detach base-only (1-body) link contact sensors if present so we read
        # them directly without history-roll overhead.
        sensor_names = ("contact_forces", "contact_forces_1", "contact_forces_2", "contact_forces_3")
        base_sensors: list[Any] = []
        for sname in sensor_names:
            try:
                s = env.scene[sname]
            except Exception:
                base_sensors = []
                break
            if int(getattr(s, "num_bodies", 0)) == 1 and getattr(s, "contact_physx_view", None) is not None:
                base_sensors.append(s)
            else:
                base_sensors = []
                break
        if base_sensors:
            detach_sensors(env.scene, base_sensors)

        # Only use direct substep loop when no other sensors remain active in scene._sensors.
        if getattr(env.scene, "_sensors", None):
            return None

        return cls(
            env=env,
            robots=robots,
            ball=ball,
            control_mode=control_mode,
            action_scale=scale,
            use_default_offset=use_default_offset,
            stiffness=params[0],
            damping=params[1],
            saturation_effort=params[2],
            effort_limit=params[3],
            velocity_limit=params[4],
            base_contact_sensors=base_sensors,
            use_compile=use_compile,
        )

    def step(self, action_4x12: torch.Tensor) -> None:
        """Step ``decimation`` physics substeps for ``[N, 4, 12]`` actions."""

        env = self.env
        self.prev_action.copy_(self.last_action)
        self.last_action.copy_(action_4x12)

        # Transpose once to contiguous [4, N, 12] so per-robot targets are contiguous [N, 12].
        scaled_4n12 = (action_4x12 * self.action_scale).transpose(0, 1).contiguous()
        if self.control_mode == "velocity":
            t0, t1, t2, t3 = scaled_4n12[0], scaled_4n12[1], scaled_4n12[2], scaled_4n12[3]
        elif self.use_default_offset:
            t0 = scaled_4n12[0] + self._default_q_eff[0]
            t1 = scaled_4n12[1] + self._default_q_eff[1]
            t2 = scaled_4n12[2] + self._default_q_eff[2]
            t3 = scaled_4n12[3] + self._default_q_eff[3]
        else:
            t0, t1, t2, t3 = scaled_4n12[0], scaled_4n12[1], scaled_4n12[2], scaled_4n12[3]

        if self.base_contact_views:
            self.base_max_force_sq_4n.zero_()

        kp = self.stiffness
        kd = self.damping
        sat = self.saturation_effort
        emax = self.effort_limit
        vlim = self.velocity_limit
        all_idx = self.all_indices
        dt = self.physics_dt
        effort_4_fn = self._effort_4_fn
        base_contact_fn = self._base_contact_fn
        v0, v1, v2, v3 = self.robot_views
        def0, def1, def2, def3 = self._default_q_eff
        cviews = self.base_contact_views
        physx_sim = self._physx_sim
        sim = env.sim
        is_vel = self.control_mode == "velocity"
        dec = self.decimation
        sub_time = self._substep_timing

        prev_dq0 = prev_dq1 = prev_dq2 = prev_dq3 = None
        e0 = e1 = e2 = e3 = None

        for sub in range(dec):
            env._sim_step_counter += 1
            if sub_time:
                _s_act = timing.section("substep.act")
                _s_act.__enter__()
            q0 = v0.get_dof_positions()
            dq0 = v0.get_dof_velocities()
            q1 = v1.get_dof_positions()
            dq1 = v1.get_dof_velocities()
            q2 = v2.get_dof_positions()
            dq2 = v2.get_dof_velocities()
            q3 = v3.get_dof_positions()
            dq3 = v3.get_dof_velocities()
            if is_vel:
                e0, e1, e2, e3 = effort_4_fn(
                    q0, dq0, q1, dq1, q2, dq2, q3, dq3, def0, def1, def2, def3, t0, t1, t2, t3, kp, kd, sat, emax, vlim
                )
            else:
                e0, e1, e2, e3 = effort_4_fn(
                    q0, dq0, q1, dq1, q2, dq2, q3, dq3, t0, t1, t2, t3, kp, kd, sat, emax, vlim
                )
            v0.set_dof_actuation_forces(e0, all_idx)
            v1.set_dof_actuation_forces(e1, all_idx)
            v2.set_dof_actuation_forces(e2, all_idx)
            v3.set_dof_actuation_forces(e3, all_idx)
            if sub == dec - 1:
                prev_dq0, prev_dq1, prev_dq2, prev_dq3 = dq0, dq1, dq2, dq3
            if sub_time:
                _s_act.__exit__(None, None, None)
                _s_sim = timing.section("substep.sim")
                _s_sim.__enter__()
            if physx_sim is not None:
                physx_sim.simulate(dt, self._sim_time)
                physx_sim.fetch_results()
                self._sim_time += dt
            else:
                sim.step(render=False)
            if sub_time:
                _s_sim.__exit__(None, None, None)
            if cviews:
                if sub_time:
                    _s_cnt = timing.section("substep.contact")
                    _s_cnt.__enter__()
                f0 = cviews[0].get_net_contact_forces(dt=dt)
                f1 = cviews[1].get_net_contact_forces(dt=dt)
                f2 = cviews[2].get_net_contact_forces(dt=dt)
                f3 = cviews[3].get_net_contact_forces(dt=dt)
                base_contact_fn(self.base_max_force_sq_4n, f0, f1, f2, f3)
                if sub_time:
                    _s_cnt.__exit__(None, None, None)

        if sub_time:
            _s_end = timing.section("substep.tail")
            _s_end.__enter__()
        fq0 = v0.get_dof_positions()
        fdq0 = v0.get_dof_velocities()
        fq1 = v1.get_dof_positions()
        fdq1 = v1.get_dof_velocities()
        fq2 = v2.get_dof_positions()
        fdq2 = v2.get_dof_velocities()
        fq3 = v3.get_dof_positions()
        fdq3 = v3.get_dof_velocities()
        assert prev_dq0 is not None and e0 is not None
        self._pack_dof_fn(
            fq0,
            fdq0,
            fq1,
            fdq1,
            fq2,
            fdq2,
            fq3,
            fdq3,
            prev_dq0,
            prev_dq1,
            prev_dq2,
            prev_dq3,
            e0,
            e1,
            e2,
            e3,
            1.0 / dt,
            self.last_joint_pos,
            self.last_joint_vel,
            self._torque_acc,
        )
        for r in self.robots:
            r._data._sim_timestamp += self.step_dt
        self.ball._data._sim_timestamp += self.step_dt
        env.episode_length_buf += 1
        env.common_step_counter += 1
        if sub_time:
            _s_end.__exit__(None, None, None)

    def reset_buffers(self, ids: torch.Tensor) -> None:
        """Reset per-env action, sensor and acceleration buffers for ``ids``."""

        self._action_hist.index_fill_(0, ids, 0.0)
        self._torque_acc.index_fill_(0, ids, 0.0)
        self.base_max_force_sq_4n.index_fill_(1, ids, 0.0)
        self.env.episode_length_buf.index_fill_(0, ids, 0)


class SceneStep:
    """``ManagerBasedRLEnv.step`` without the managers whose results the
    2v2 task never reads (see the module docstring).  Build with
    ``attach``; call with the ``[N, 48]`` actions."""

    def __init__(
        self,
        env: Any,
        *,
        compute_commands: bool,
        observation_generator: torch.Generator | None = None,
        observation_offset: int = 0,
        observation_fallback: str = "",
        substep_driver: FastSubstepDriver | None = None,
    ) -> None:
        self.env = env
        self.compute_commands = compute_commands
        # None: run the observation pass (why: ``observation_fallback``).
        self.observation_generator = observation_generator
        self.observation_offset = observation_offset
        self.observation_fallback = observation_fallback
        self.substep_driver = substep_driver

    @classmethod
    def attach(
        cls, scene: Any, *, longest_episode_s: float, use_compile: bool = True
    ) -> tuple[SceneStep | None, str]:
        """The fast step for ``scene``, or None and why not (then step it
        with ``scene.step``)."""

        try:
            from isaaclab.envs import ManagerBasedRLEnv
        except ImportError:
            return None, "Isaac Lab is not loaded"
        if not isinstance(ManagerBasedRLEnv, type) or not isinstance(scene, ManagerBasedRLEnv):
            return None, f"{type(scene).__name__} is not a ManagerBasedRLEnv"
        if type(scene).step is not ManagerBasedRLEnv.step:
            return None, f"{type(scene).__name__} overrides step"
        for manager in ("termination_manager", "reward_manager", "recorder_manager"):
            terms = getattr(scene, manager).active_terms
            if len(terms):
                return None, f"the scene's {manager} has terms {list(terms)}"
        terms = list(scene.command_manager._terms.values())
        compute_commands = not all(_inert_command(term, longest_episode_s) for term in terms)
        generator, offset, why = observation_rng_skip(scene.observation_manager, torch.device(scene.device))
        driver = None
        if not compute_commands and "interval" not in scene.event_manager.available_modes:
            driver = FastSubstepDriver.try_attach(scene, use_compile=use_compile)
        return (
            cls(
                scene,
                compute_commands=compute_commands,
                observation_generator=generator,
                observation_offset=offset,
                observation_fallback=why,
                substep_driver=driver,
            ),
            "",
        )

    def __call__(self, action: torch.Tensor) -> None:
        if self.substep_driver is not None:
            self.substep_driver.step(action.reshape(self.substep_driver.num_envs, 4, 12))
            if self.observation_generator is not None:
                generator = self.observation_generator
                generator.set_offset(generator.get_offset() + self.observation_offset)
            return
        env = self.env
        # As ManagerBasedRLEnv.step (Isaac Lab 2.0, extension 0.34.9).
        env.action_manager.process_action(action.to(env.device))
        env.recorder_manager.record_pre_step()
        is_rendering = env.sim.has_gui() or env.sim.has_rtx_sensors()
        for _ in range(env.cfg.decimation):
            env._sim_step_counter += 1
            env.action_manager.apply_action()
            env.scene.write_data_to_sim()
            env.sim.step(render=False)
            if env._sim_step_counter % env.cfg.sim.render_interval == 0 and is_rendering:
                env.sim.render()
            env.scene.update(dt=env.physics_dt)
        env.episode_length_buf += 1
        env.common_step_counter += 1
        # Not run: termination and reward managers without terms, and the
        # scene's own resets, which only terminations would trigger.
        if self.compute_commands:
            env.command_manager.compute(dt=env.step_dt)
        if "interval" in env.event_manager.available_modes:
            env.event_manager.apply(mode="interval", dt=env.step_dt)
        if self.observation_generator is None:
            env.obs_buf = env.observation_manager.compute()
        else:
            # The random numbers the unread observation pass would draw.
            generator = self.observation_generator
            generator.set_offset(generator.get_offset() + self.observation_offset)
