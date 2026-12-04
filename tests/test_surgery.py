"""Weight-space edits of a frozen single-robot policy (``surgery``)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn

from robot_soccer import surgery


def mlp(seed: int = 0) -> nn.Sequential:
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(70, 32), nn.ELU(), nn.Linear(32, 16), nn.ELU(), nn.Linear(16, 12))


def observations(count: int = 64, seed: int = 1) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return 3.0 * torch.randn(count, 70, generator=generator)


class SurgeryTest(unittest.TestCase):
    def test_a_linear_path_adds_exactly_its_term(self) -> None:
        actor = mlp()
        weight = torch.randn(12, 70, generator=torch.Generator().manual_seed(2))
        bias = torch.randn(12, generator=torch.Generator().manual_seed(3))
        wider = surgery.add_linear_path(actor, weight, bias)
        x = observations()
        with torch.no_grad():
            torch.testing.assert_close(wider(x), actor(x) + x @ weight.T + bias, atol=2e-4, rtol=0)
        # Still Linear/ELU only, one unit wider per output at every hidden layer.
        widths = [m.out_features for m in wider if isinstance(m, nn.Linear)]
        self.assertEqual(widths, [44, 28, 12])

    def test_gain_scales_every_output(self) -> None:
        actor, x = mlp(), observations()
        with torch.no_grad():
            torch.testing.assert_close(surgery.scale_output(actor, 0.6)(x), 0.6 * actor(x))

    def test_a_pinned_input_is_ignored(self) -> None:
        actor, x = mlp(), observations()
        pinned = surgery.pin_inputs(actor, {66: 1.0, 67: 0.0})
        y = x.clone()
        y[:, 66], y[:, 67] = 1.0, 0.0
        with torch.no_grad():
            torch.testing.assert_close(pinned(x), actor(y), atol=1e-5, rtol=0)

    def test_the_spring_pulls_joints_back_through_the_drive(self) -> None:
        """25 N m/rad more: a joint 0.1 rad past the standing pose asks for
        25 x 0.1 / (damping 1 x 6 rad/s per unit) less action."""

        actor, x = mlp(), observations()
        stiffer = surgery.apply_edits(actor, "spring=25")
        offset = torch.zeros(12)
        offset[3] = 0.1
        y = x.clone()
        y[:, surgery.JOINT_POSITION_COLUMNS] += offset
        with torch.no_grad():
            change = (stiffer(y) - actor(y)) - (stiffer(x) - actor(x))
        expected = torch.zeros(64, 12)
        expected[:, 3] = -25.0 * 0.1 / 6.0
        torch.testing.assert_close(change, expected, atol=2e-4, rtol=0)

    def test_a_dead_zone_spring_acts_only_beyond_its_zone(self) -> None:
        """50 N m/rad beyond 0.3 rad on the calves: a calf 0.2 rad out gets
        nothing, 0.5 rad out gets 50 x 0.2 / 6 back; thighs never."""

        actor, x = mlp(), observations()
        x[:, surgery.JOINT_POSITION_COLUMNS] = 0.0
        edited = surgery.apply_edits(actor, "dz=50:0.3@calf")
        calf = surgery.GO2_JOINT_NAMES.index("FL_calf_joint")
        thigh = surgery.GO2_JOINT_NAMES.index("FL_thigh_joint")
        for joint, offset, expected in ((calf, 0.2, 0.0), (calf, 0.5, -50 * 0.2 / 6), (calf, -0.5, 50 * 0.2 / 6),
                                        (thigh, 0.5, 0.0)):
            y = x.clone()
            y[:, surgery.JOINT_POSITION_COLUMNS.start + joint] = offset
            with torch.no_grad():
                change = edited(y) - actor(y)
            want = torch.zeros(64, 12)
            want[:, joint] = expected
            torch.testing.assert_close(change, want, atol=0.02, rtol=0)
        self.assertEqual(int(surgery.joint_mask("thigh/calf").sum()), 8)
        with self.assertRaises(ValueError):
            surgery.joint_mask("tail")

    def test_lift_shifts_the_joint_positions_it_reads(self) -> None:
        actor, x = mlp(), observations()
        offsets = [0.1 * (joint + 1) for joint in range(12)]
        lifted = surgery.apply_edits(actor, "lift=0.5@calf", joint_offsets=offsets)
        y = x.clone()
        for joint, name in enumerate(surgery.GO2_JOINT_NAMES):
            if "_calf" in name:
                y[:, surgery.JOINT_POSITION_COLUMNS.start + joint] += 0.5 * offsets[joint]
        with torch.no_grad():
            torch.testing.assert_close(lifted(x), actor(y), atol=1e-5, rtol=0)
        with self.assertRaises(ValueError):
            surgery.apply_edits(actor, "lift=0.5")

    def test_a_position_policy_drives_the_velocity_scene_with_the_same_torque(self) -> None:
        actor, x = mlp(), observations()
        converted = surgery.apply_edits(actor, "p2v")
        joint_velocity = x[:, surgery.JOINT_VELOCITY_COLUMNS]
        # What the position policy read as its last action, from the last
        # velocity action the scene shows (this tick's joint velocities).
        seen = x.clone()
        seen[:, surgery.LAST_ACTION_COLUMNS] = (x[:, surgery.LAST_ACTION_COLUMNS] - joint_velocity / 12.0) / (6.25 / 6.0)
        with torch.no_grad():
            position_action = actor(seen)
            velocity_action = converted(x)
        position_torque = 25.0 * 0.25 * position_action - 0.5 * joint_velocity  # + 25 (q0 - q), the same in both
        velocity_torque = 1.0 * (6.0 * velocity_action - joint_velocity)
        torch.testing.assert_close(velocity_torque, position_torque, atol=2e-3, rtol=0)

    def test_edits_chain_and_save_as_a_frozen_actor(self) -> None:
        from robot_soccer.team_train import frozen_actor

        actor, x = mlp(), observations()
        edited = surgery.apply_edits(actor, "gain=0.8+damp=2@hip+pin=68:1.0+dz=40:0.4+spring=5@thigh/calf")
        self.assertTrue(torch.equal(surgery.apply_edits(actor, "id")(x), actor(x)))
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "edited.pt"
            surgery.save_actor(edited, str(path), std=torch.ones(12), note="test")
            loaded, inputs = frozen_actor(path, "cpu")
        self.assertEqual(inputs, 70)
        with torch.no_grad():
            torch.testing.assert_close(loaded(x), edited(x))
        with self.assertRaises(ValueError):
            surgery.apply_edits(actor, "wings=2")


if __name__ == "__main__":
    unittest.main()
