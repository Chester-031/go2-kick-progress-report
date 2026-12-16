"""``fast_step.SceneStep`` against ``ManagerBasedRLEnv.step`` (Isaac Lab 2.0,
extension 0.34.9), on a recording stand-in for the Isaac Lab environment.

``stock_step`` below is that ``step`` copied statement for statement; the
fast step must make the same calls in the same order, minus exactly the
unread managers it documents."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from typing import Any

import torch

from robot_soccer.fast_step import SceneStep, masked_contact_refresh, observation_rng_skip

DECIMATION = 4


class Recorder:
    """An Isaac Lab ``ManagerBasedRLEnv`` that logs every call."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.device = "cpu"
        self.cfg = SimpleNamespace(decimation=DECIMATION, sim=SimpleNamespace(render_interval=DECIMATION))
        self.physics_dt = 0.005
        self.step_dt = 0.02
        self._sim_step_counter = 0
        self.episode_length_buf = torch.zeros(3, dtype=torch.long)
        self.common_step_counter = 0
        log = self.calls.append

        def manager(name: str, **methods: Any) -> SimpleNamespace:
            def call(method: str, result: Any) -> Any:
                return lambda *a, **k: (log(f"{name}.{method}"), result)[1]

            return SimpleNamespace(**{method: call(method, result) for method, result in methods.items()})

        self.action_manager = manager("action", process_action=None, apply_action=None)
        self.recorder_manager = manager("recorder", record_pre_step=None)
        self.recorder_manager.active_terms = []
        self.sim = manager("sim", has_gui=False, has_rtx_sensors=False, step=None, render=None)
        self.scene = manager("scene", write_data_to_sim=None, update=None)
        self.termination_manager = manager("termination", compute=torch.zeros(3, dtype=torch.bool))
        self.termination_manager.terminated = self.termination_manager.time_outs = None
        self.reward_manager = manager("reward", compute=torch.zeros(3))
        self.command_manager = manager("command", compute=None)
        self.event_manager = manager("event", apply=None)
        self.event_manager.available_modes = ["startup", "reset"]
        self.observation_manager = manager("observation", compute={"policy": torch.zeros(3, 2)})


def stock_step(self: Recorder, action: torch.Tensor) -> None:
    """``ManagerBasedRLEnv.step`` of Isaac Lab extension 0.34.9."""

    self.action_manager.process_action(action.to(self.device))
    self.recorder_manager.record_pre_step()
    is_rendering = self.sim.has_gui() or self.sim.has_rtx_sensors()
    for _ in range(self.cfg.decimation):
        self._sim_step_counter += 1
        self.action_manager.apply_action()
        self.scene.write_data_to_sim()
        self.sim.step(render=False)
        if self._sim_step_counter % self.cfg.sim.render_interval == 0 and is_rendering:
            self.sim.render()
        self.scene.update(dt=self.physics_dt)
    self.episode_length_buf += 1
    self.common_step_counter += 1
    self.reset_buf = self.termination_manager.compute()
    self.reset_terminated = self.termination_manager.terminated
    self.reset_time_outs = self.termination_manager.time_outs
    self.reward_buf = self.reward_manager.compute(dt=self.step_dt)
    if len(self.recorder_manager.active_terms) > 0:
        raise AssertionError("no recorders here")
    reset_env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
    if len(reset_env_ids) > 0:
        raise AssertionError("no terminations here")
    self.command_manager.compute(dt=self.step_dt)
    if "interval" in self.event_manager.available_modes:
        self.event_manager.apply(mode="interval", dt=self.step_dt)
    self.obs_buf = self.observation_manager.compute()


class SceneStepTest(unittest.TestCase):
    def run_both(self, **options: Any) -> tuple[Recorder, Recorder]:
        stock, fast = Recorder(), Recorder()
        for _ in range(2):
            stock_step(stock, torch.zeros(3, 48))
            SceneStep(fast, **options)(torch.zeros(3, 48))
        return stock, fast

    def test_same_calls_without_the_unread_managers(self) -> None:
        stock, fast = self.run_both(compute_commands=False)
        skipped = {"termination.compute", "reward.compute", "command.compute"}
        self.assertEqual(fast.calls, [call for call in stock.calls if call not in skipped])
        self.assertEqual(fast._sim_step_counter, stock._sim_step_counter)
        self.assertEqual(fast.common_step_counter, stock.common_step_counter)
        self.assertTrue(torch.equal(fast.episode_length_buf, stock.episode_length_buf))
        self.assertIn("observation.compute", fast.calls)

    def test_commands_and_interval_events_run_when_they_matter(self) -> None:
        stock, fast = Recorder(), Recorder()
        for env in (stock, fast):
            env.event_manager.available_modes.append("interval")
        stock_step(stock, torch.zeros(3, 48))
        SceneStep(fast, compute_commands=True)(torch.zeros(3, 48))
        self.assertEqual(fast.calls, [c for c in stock.calls if c not in {"termination.compute", "reward.compute"}])
        self.assertIn("command.compute", fast.calls)
        self.assertIn("event.apply", fast.calls)

    def test_a_skipped_observation_pass_moves_the_generator_on_instead(self) -> None:
        class Generator:
            offset = 100

            def get_offset(self) -> int:
                return self.offset

            def set_offset(self, offset: int) -> None:
                self.offset = offset

        generator = Generator()
        stock, fast = self.run_both(compute_commands=False, observation_generator=generator, observation_offset=24)
        skipped = {"termination.compute", "reward.compute", "command.compute", "observation.compute"}
        self.assertEqual(fast.calls, [c for c in stock.calls if c not in skipped])
        self.assertEqual(generator.offset, 100 + 2 * 24)

    def test_observation_skip_needs_stateless_terms_on_cuda(self) -> None:
        def term(env: Any) -> torch.Tensor:
            return torch.zeros(2, 3)

        def noise(data: torch.Tensor, cfg: Any) -> torch.Tensor:
            return data

        def manager(**cfg: Any) -> SimpleNamespace:
            options = dict(func=term, modifiers=None, history_length=0, noise=SimpleNamespace(func=noise))
            options.update(cfg)
            return SimpleNamespace(
                _group_obs_term_cfgs={"policy": [SimpleNamespace(**options)]},
                _group_obs_concatenate={"policy": True},
                _group_obs_class_modifiers=[],
                compute=lambda: {"policy": torch.zeros(2, 3)},
            )

        self.assertIn("on cpu", observation_rng_skip(manager(), torch.device("cpu"))[2])
        self.assertIn("history", observation_rng_skip(manager(history_length=3), torch.device("cpu"))[2])
        self.assertIn("keeps state", observation_rng_skip(manager(func=object()), torch.device("cpu"))[2])
        stateful = SimpleNamespace(func=object())
        self.assertIn("noise model", observation_rng_skip(manager(noise=stateful), torch.device("cpu"))[2])


def isaac_refresh(sensor: Any) -> None:
    """``SensorBase._update_outdated_buffers`` and the net-force part of
    ``ContactSensor._update_buffers_impl``, Isaac Lab extension 0.34.9."""

    outdated_env_ids = sensor._is_outdated.nonzero().squeeze(-1)
    if len(outdated_env_ids) > 0:
        env_ids = outdated_env_ids
        if len(env_ids) == sensor._num_envs:
            env_ids = slice(None)
        net_forces_w = sensor.contact_physx_view.get_net_contact_forces(dt=sensor._sim_physics_dt)
        sensor._data.net_forces_w[env_ids, :, :] = net_forces_w.view(-1, sensor._num_bodies, 3)[env_ids]
        if sensor.cfg.history_length > 0:
            sensor._data.net_forces_w_history[env_ids, 1:] = sensor._data.net_forces_w_history[env_ids, :-1].clone()
            sensor._data.net_forces_w_history[env_ids, 0] = sensor._data.net_forces_w[env_ids]
        sensor._timestamp_last_update[outdated_env_ids] = sensor._timestamp[outdated_env_ids]
        sensor._is_outdated[outdated_env_ids] = False


class MaskedContactRefreshTest(unittest.TestCase):
    def test_same_buffers_as_isaac_lab_for_any_set_of_due_environments(self) -> None:
        num_envs, bodies, history = 9, 5, 4
        physics = {"forces": torch.zeros(num_envs * bodies, 3)}

        def sensor() -> SimpleNamespace:
            return SimpleNamespace(
                _num_envs=num_envs,
                _num_bodies=bodies,
                num_bodies=bodies,
                _sim_physics_dt=0.005,
                cfg=SimpleNamespace(history_length=history),
                contact_physx_view=SimpleNamespace(get_net_contact_forces=lambda dt: physics["forces"].clone()),
                _data=SimpleNamespace(
                    net_forces_w=torch.zeros(num_envs, bodies, 3),
                    net_forces_w_history=torch.zeros(num_envs, history, bodies, 3),
                ),
                _timestamp=torch.zeros(num_envs),
                _timestamp_last_update=torch.zeros(num_envs),
                _is_outdated=torch.ones(num_envs, dtype=torch.bool),
            )

        draw = torch.Generator().manual_seed(3)
        isaac, masked = sensor(), sensor()
        for call in range(60):
            physics["forces"] = torch.randn(num_envs * bodies, 3, generator=draw)
            # Every environment due, none, or some.
            if call % 3 == 0:
                due = torch.ones(num_envs, dtype=torch.bool)
            elif call % 3 == 1:
                due = torch.zeros(num_envs, dtype=torch.bool)
            else:
                due = torch.rand(num_envs, generator=draw) < 0.5
            stamp = torch.rand(num_envs, generator=draw)
            for one in (isaac, masked):
                one._is_outdated.copy_(due)
                one._timestamp.copy_(stamp)
            isaac_refresh(isaac)
            masked_contact_refresh(masked)
            for name in ("net_forces_w", "net_forces_w_history"):
                self.assertTrue(torch.equal(getattr(isaac._data, name), getattr(masked._data, name)), (call, name))
            self.assertTrue(torch.equal(isaac._timestamp_last_update, masked._timestamp_last_update), call)
            self.assertTrue(torch.equal(isaac._is_outdated, masked._is_outdated), call)


if __name__ == "__main__":
    unittest.main()
