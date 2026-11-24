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
    accumulates unread error metrics (with two host syncs a tick);
  * the observation pass at the end of the step, whose result nobody reads
    (``TeamSoccerEnv`` computes the observation again after its resets).
    Its only lasting effect is the random numbers its noise draws from the
    CUDA generator, so instead the generator's Philox offset moves on by
    exactly what that pass consumes (measured at start-up, and checked
    there: a pass after a skipped one must equal a pass after a computed
    one, bit for bit; otherwise the pass runs).  The data the pass reads are
    caches each refreshed from PhysX before any write to that robot
    (``write_*_to_sim`` reads the cache before writing), so where they are
    first read does not change their values.

- ``force_matrix_reader``: a robot-robot contact sensor's force matrix
  read straight from its PhysX contact view.  Isaac Lab's sensor refreshes
  its buffer from that same view whenever it is read after a physics step
  (its update period is 0, so every environment is due after every
  substep), so the values are the same; what goes is the bookkeeping of 57
  sensors per environment: a timestamp update every physics substep, a host
  sync and a net-force read per sensor per tick, and resetting their
  buffers at every episode end (``detach_sensors``).

- ``sync_free_contact_refresh``: the per-link contact sensors (net force
  with a history over the physics substeps) refresh every substep.  Isaac
  Lab lists the environments due with ``nonzero`` (a host sync), then copies
  into those rows; ``masked_contact_refresh`` does the same over every row
  with masks, value for value, without the sync.
"""

from __future__ import annotations

import inspect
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
    ) -> None:
        self.env = env
        self.compute_commands = compute_commands
        # None: run the observation pass (why: ``observation_fallback``).
        self.observation_generator = observation_generator
        self.observation_offset = observation_offset
        self.observation_fallback = observation_fallback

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
        generator, offset, why = observation_rng_skip(scene.observation_manager, torch.device(scene.device))
        return (
            cls(
                scene,
                compute_commands=compute_commands,
                observation_generator=generator,
                observation_offset=offset,
                observation_fallback=why,
            ),
            "",
        )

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
        if self.observation_generator is None:
            env.obs_buf = env.observation_manager.compute()
        else:
            # The random numbers the unread observation pass would draw.
            generator = self.observation_generator
            generator.set_offset(generator.get_offset() + self.observation_offset)
