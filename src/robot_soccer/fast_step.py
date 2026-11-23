"""Faster ticks of the 2v2 Isaac Lab scene, with the same results.

``TeamSoccerEnv`` steps a ``ManagerBasedRLEnv`` (``team_env_cfg``) but reads
only part of what that environment computes every tick.  This module skips
the rest, each part only where skipping it provably changes nothing the 2v2
task reads; anywhere else the stock code runs.

- ``SceneStep``: ``ManagerBasedRLEnv.step`` of Isaac Lab 2.0 (extension
  0.34.9) statement for statement (actions, the ``decimation`` physics
  substeps with their writes and scene updates, the step counters,
  interval events, the observation pass, so every random number is drawn
  in the same order), without

  * the termination and reward managers, when they have no terms (the 2v2
    scene keeps none): they only fill buffers with False and 0;
  * the search for environments the scene resets on its own (a host sync
    every tick): without terminations there are none;
  * the command manager, when its only command is the stock velocity
    command made inert (``direct_env_cfg``: every range 0, no heading, the
    next resample further away than an episode lasts): it then keeps every
    command at zero whether computed or not, and computing it only
    accumulates unread error metrics (with two host syncs a tick).

- ``force_matrix_reader``: a robot-robot contact sensor's force matrix
  read straight from its PhysX contact view.  Isaac Lab's sensor refreshes
  its buffer from that same view whenever it is read after a physics step
  (its update period is 0, so every environment is due after every
  substep), so the values are the same; what goes is the bookkeeping of 57
  sensors per environment: a timestamp update every physics substep, a host
  sync and a net-force read per sensor per tick, and resetting their
  buffers at every episode end (``detach_sensors``).
"""

from __future__ import annotations

from typing import Any, Callable, Iterable

import torch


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
        and all(tuple(float(v) for v in r) == (0.0, 0.0) for r in (ranges.lin_vel_x, ranges.lin_vel_y, ranges.ang_vel_z))
        and float(cfg.resampling_time_range[0]) > longest_episode_s
        and bool((term.vel_command_b == 0.0).all())
    )


class SceneStep:
    """``ManagerBasedRLEnv.step`` without the managers whose results the
    2v2 task never reads (see the module docstring).  Build with
    ``attach``; call with the ``[N, 48]`` actions."""

    def __init__(self, env: Any, *, compute_commands: bool) -> None:
        self.env = env
        self.compute_commands = compute_commands

    @classmethod
    def attach(cls, scene: Any, *, longest_episode_s: float) -> tuple[SceneStep | None, str]:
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
        return cls(scene, compute_commands=compute_commands), ""

    def __call__(self, action: torch.Tensor) -> None:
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
        env.obs_buf = env.observation_manager.compute()
