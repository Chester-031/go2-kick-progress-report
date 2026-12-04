"""Weight-space edits of a frozen single-robot policy, without training.

The frozen velocity striker (``team_train.frozen_actor``: an
``nn.Sequential`` of ``Linear`` layers with ELU between them, reading the 70
single-robot features and writing 12 joint velocity targets in units of
``direct_env_cfg.VELOCITY_ACTION_SCALE`` rad/s) is the held-out opponent of
the 2v2 runs, and in 2v2 play it spends about 70% of its time on the floor.
These edits change what it computes by rewriting its weights, so the edited
policy is still a plain MLP that ``frozen_actor``-style loaders read
(``save_actor``):

- ``gain=A``: the output layer times ``A`` (every joint velocity target
  scaled; the standing-pose spring of the velocity drive is unchanged);
- ``pin=C:V,...``: input column ``C`` held at ``V`` (its first-layer weights
  folded into the bias and zeroed), for features whose 2v2 values the
  policy never saw in training;
- ``spring=K``: an exact linear path added through the network
  (``add_linear_path``) that adds ``-K / (damping x scale)`` times each
  joint's offset from the standing pose to its velocity target, i.e. ``K``
  N m/rad more stiffness toward the standing pose on top of the drive's 25;
- ``damp=K``: the same with the joint velocities, ``K`` N m s/rad more
  damping;
- ``dz=K:D``: a dead-zone spring, ``K`` N m/rad more stiffness only for
  the part of a joint's offset beyond ``D`` rad either way
  (``add_hidden_path``: two sharp ELU hinges per joint, ``deadzone_units``),
  so ordinary strides keep the striker's own gait and deep bends are
  pushed back.
- ``lift=F``: the joint positions it reads shifted by ``F`` times its own
  habitual offsets from the standing pose (``joint_offsets``, measured in
  play): it keeps steering its legs to the posture it is used to seeing,
  which leaves them ``F`` of the way back toward standing (first-layer bias
  only, ``shift_inputs``).

``spring``, ``damp``, ``dz`` and ``lift`` take ``@thigh/calf``-style joint groups
(``hip``, ``thigh``, ``calf``; default every joint).

``apply_edits("gain=0.8+spring=25")`` chains them left to right.
"""

from __future__ import annotations

import copy
from typing import Sequence

import torch
from torch import nn

# The stock 48-D proprioceptive block that opens the 70 single-robot
# features: base linear and angular velocity, projected gravity, velocity
# command, joint positions relative to the standing pose, joint velocities,
# last action (Isaac Lab's Go2 flat-terrain policy group, in that order).
PROJECTED_GRAVITY_COLUMNS = slice(6, 9)
JOINT_POSITION_COLUMNS = slice(12, 24)
JOINT_VELOCITY_COLUMNS = slice(24, 36)
NUM_JOINTS = 12
# Isaac Lab's Go2 joint order (the order of the joint observations and
# actions); ``striker_floor.py`` checks it against the scene.
GO2_JOINT_NAMES = tuple(f"{leg}_{part}_joint" for part in ("hip", "thigh", "calf") for leg in ("FL", "FR", "RL", "RR"))
# ELU(SHARPNESS z) / SHARPNESS is relu(z) to within 1 / SHARPNESS: outside
# a dead zone the idle unit of the pair sits at -1, an offset of gain / SHARPNESS
# (0.008 action units for 50 N m/rad); pass-through values stay below the margin.
SHARPNESS = 1000.0
# The velocity drive (direct_env_cfg): target velocity = scale x action,
# torque = damping x (target - velocity) + 25 x (standing pose - position).
VELOCITY_ACTION_SCALE = 6.0
VELOCITY_DRIVE_DAMPING = 1.0
# Pre-activation offset that keeps a pass-through unit in ELU's identity
# range (ELU(z) = z for z > 0): observations are clipped to +-100, so the
# spring and damping paths stay within +-420 (float32 spacing near 1e3: 6e-5).
PASS_MARGIN = 1.0e3


def _layers(actor: nn.Sequential) -> list[nn.Linear]:
    layers = [module for module in actor if isinstance(module, nn.Linear)]
    activations = [module for module in actor if not isinstance(module, nn.Linear)]
    if len(layers) < 2 or any(not isinstance(module, nn.ELU) for module in activations):
        raise ValueError("expected Linear layers with ELU between them")
    return layers


def _rebuild(layers: Sequence[nn.Linear]) -> nn.Sequential:
    modules: list[nn.Module] = []
    for index, layer in enumerate(layers):
        modules.append(layer)
        if index < len(layers) - 1:
            modules.append(nn.ELU())
    return nn.Sequential(*modules)


def _linear(weight: torch.Tensor, bias: torch.Tensor) -> nn.Linear:
    layer = nn.Linear(weight.shape[1], weight.shape[0]).to(device=weight.device, dtype=weight.dtype)
    with torch.no_grad():
        layer.weight.copy_(weight)
        layer.bias.copy_(bias)
    return layer


def scale_output(actor: nn.Sequential, gain: float) -> nn.Sequential:
    """``actor`` with every output multiplied by ``gain``."""

    layers = [copy.deepcopy(layer) for layer in _layers(actor)]
    with torch.no_grad():
        layers[-1].weight.mul_(gain)
        layers[-1].bias.mul_(gain)
    return _rebuild(layers)


def pin_inputs(actor: nn.Sequential, values: dict[int, float]) -> nn.Sequential:
    """``actor`` with input column ``c`` read as ``values[c]`` whatever it is."""

    layers = [copy.deepcopy(layer) for layer in _layers(actor)]
    first = layers[0]
    with torch.no_grad():
        for column, value in values.items():
            first.bias.add_(first.weight[:, column] * float(value))
            first.weight[:, column] = 0.0
    return _rebuild(layers)


def shift_inputs(actor: nn.Sequential, shifts: dict[int, float]) -> nn.Sequential:
    """``actor`` reading input column ``c`` as its value plus ``shifts[c]``."""

    layers = [copy.deepcopy(layer) for layer in _layers(actor)]
    first = layers[0]
    with torch.no_grad():
        for column, value in shifts.items():
            first.bias.add_(first.weight[:, column] * float(value))
    return _rebuild(layers)


def add_linear_path(actor: nn.Sequential, weight: torch.Tensor, bias: torch.Tensor | None = None) -> nn.Sequential:
    """``actor`` plus ``weight @ x + bias`` on its output, exactly, as a
    wider MLP: each hidden layer gets one more unit per output, which
    carries its output's term offset by ``PASS_MARGIN`` (so ELU passes it
    unchanged) to the last layer, which adds it and takes the offset off."""

    layers = _layers(actor)
    outputs, inputs = layers[-1].out_features, layers[0].in_features
    if tuple(weight.shape) != (outputs, inputs):
        raise ValueError(f"weight must be {outputs} x {inputs}")
    device, dtype = layers[0].weight.device, layers[0].weight.dtype
    weight = weight.to(device=device, dtype=dtype)
    bias = torch.zeros(outputs, device=device, dtype=dtype) if bias is None else bias.to(device=device, dtype=dtype)
    margin = torch.full((outputs,), PASS_MARGIN, device=device, dtype=dtype)
    eye = torch.eye(outputs, device=device, dtype=dtype)
    built: list[nn.Linear] = []
    for index, layer in enumerate(layers):
        old_w, old_b = layer.weight.detach(), layer.bias.detach()
        if index == 0:
            new_w = torch.cat((old_w, weight), dim=0)
            new_b = torch.cat((old_b, bias + margin))
        elif index < len(layers) - 1:
            top = torch.cat((old_w, torch.zeros(old_w.shape[0], outputs, device=device, dtype=dtype)), dim=1)
            low = torch.cat((torch.zeros(outputs, old_w.shape[1], device=device, dtype=dtype), eye), dim=1)
            new_w = torch.cat((top, low), dim=0)
            new_b = torch.cat((old_b, torch.zeros(outputs, device=device, dtype=dtype)))
        else:
            new_w = torch.cat((old_w, eye), dim=1)
            new_b = old_b - margin
        built.append(_linear(new_w, new_b))
    return _rebuild(built)


def add_hidden_path(
    actor: nn.Sequential, weight: torch.Tensor, bias: torch.Tensor, readout: torch.Tensor
) -> nn.Sequential:
    """``actor`` plus ``readout @ ELU(weight @ x + bias)`` on its output, as a
    wider MLP: the first hidden layer gets the new units, every later hidden
    layer one pass-through unit per new unit (offset by ``PASS_MARGIN`` into
    ELU's identity range: ELU >= -1), and the last layer reads them and
    takes the offset back off."""

    layers = _layers(actor)
    units, inputs = weight.shape
    outputs = layers[-1].out_features
    if bias.shape != (units,) or readout.shape != (outputs, units) or inputs != layers[0].in_features:
        raise ValueError("weight [units, inputs], bias [units] and readout [outputs, units] must match the actor")
    device, dtype = layers[0].weight.device, layers[0].weight.dtype
    weight, bias, readout = (t.to(device=device, dtype=dtype) for t in (weight, bias, readout))
    eye = torch.eye(units, device=device, dtype=dtype)
    offset = torch.zeros(units, device=device, dtype=dtype)
    built: list[nn.Linear] = []
    for index, layer in enumerate(layers):
        old_w, old_b = layer.weight.detach(), layer.bias.detach()
        if index == 0:
            new_w, new_b = torch.cat((old_w, weight), dim=0), torch.cat((old_b, bias))
        elif index < len(layers) - 1:
            top = torch.cat((old_w, torch.zeros(old_w.shape[0], units, device=device, dtype=dtype)), dim=1)
            low = torch.cat((torch.zeros(units, old_w.shape[1], device=device, dtype=dtype), eye), dim=1)
            step = PASS_MARGIN if index == 1 else 0.0
            new_w = torch.cat((top, low), dim=0)
            new_b = torch.cat((old_b, torch.full((units,), step, device=device, dtype=dtype)))
            offset = offset + step
        else:
            new_w, new_b = torch.cat((old_w, readout), dim=1), old_b - readout @ offset
        built.append(_linear(new_w, new_b))
    return _rebuild(built)


def joint_mask(groups: str | None, joint_names: Sequence[str] = GO2_JOINT_NAMES) -> torch.Tensor:
    """``[12]`` bool: the joints of ``groups`` (``thigh/calf``; None or
    empty: all)."""

    if not groups:
        return torch.ones(len(joint_names), dtype=torch.bool)
    wanted = groups.split("/")
    if any(group not in ("hip", "thigh", "calf") for group in wanted):
        raise ValueError(f"joint groups are hip, thigh, calf: {groups!r}")
    return torch.tensor([any(f"_{group}" in name for group in wanted) for name in joint_names])


def deadzone_units(
    stiffness: float, dead: float, mask: torch.Tensor, inputs: int = 70
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``add_hidden_path`` terms of a dead-zone spring: for each joint in
    ``mask``, units ELU(s (q - dead)) and ELU(s (-q - dead)) (q: its offset
    from the standing pose, s = ``SHARPNESS``), read out so that its
    velocity target gets -k (relu(q - dead) - relu(-q - dead)), k the gain
    that makes ``stiffness`` N m/rad through the drive.  Inside the dead
    zone both units sit at -1 and cancel."""

    joints = torch.nonzero(mask).flatten()
    gain = float(stiffness) / (VELOCITY_DRIVE_DAMPING * VELOCITY_ACTION_SCALE)
    weight = torch.zeros(2 * len(joints), inputs)
    readout = torch.zeros(NUM_JOINTS, 2 * len(joints))
    for unit, joint in enumerate(joints.tolist()):
        column = JOINT_POSITION_COLUMNS.start + joint
        weight[2 * unit, column], weight[2 * unit + 1, column] = SHARPNESS, -SHARPNESS
        readout[joint, 2 * unit], readout[joint, 2 * unit + 1] = -gain / SHARPNESS, gain / SHARPNESS
    bias = torch.full((2 * len(joints),), -SHARPNESS * float(dead))
    return weight, bias, readout


def spring_weight(stiffness: float, inputs: int = 70, mask: torch.Tensor | None = None) -> torch.Tensor:
    """``[12, inputs]`` the action term that adds ``stiffness`` N m/rad
    toward the standing pose through the velocity drive (joints in
    ``mask``; default all)."""

    weight = torch.zeros(NUM_JOINTS, inputs)
    gain = -float(stiffness) / (VELOCITY_DRIVE_DAMPING * VELOCITY_ACTION_SCALE)
    selected = torch.ones(NUM_JOINTS, dtype=torch.bool) if mask is None else mask
    weight[:, JOINT_POSITION_COLUMNS] = gain * torch.diag(selected.float())
    return weight


def damping_weight(damping: float, inputs: int = 70, mask: torch.Tensor | None = None) -> torch.Tensor:
    """``[12, inputs]`` the action term that adds ``damping`` N m s/rad
    (joints in ``mask``; default all)."""

    weight = torch.zeros(NUM_JOINTS, inputs)
    gain = -float(damping) / (VELOCITY_DRIVE_DAMPING * VELOCITY_ACTION_SCALE)
    selected = torch.ones(NUM_JOINTS, dtype=torch.bool) if mask is None else mask
    weight[:, JOINT_VELOCITY_COLUMNS] = gain * torch.diag(selected.float())
    return weight


def apply_edits(
    actor: nn.Sequential,
    spec: str,
    joint_names: Sequence[str] = GO2_JOINT_NAMES,
    joint_offsets: Sequence[float] | None = None,
) -> nn.Sequential:
    """``actor`` after the edits in ``spec`` (``+``-separated, left to
    right; ``id`` or empty: unchanged).  ``joint_offsets``: the policy's
    mean joint offsets from the standing pose in play, for ``lift``."""

    edited = copy.deepcopy(actor)
    inputs = _layers(edited)[0].in_features
    for part in (piece.strip() for piece in spec.split("+")):
        if not part or part == "id":
            continue
        name, _, value = part.partition("=")
        value, _, groups = value.partition("@")
        mask = joint_mask(groups, joint_names)
        if name == "gain":
            edited = scale_output(edited, float(value))
        elif name == "pin":
            pins = {}
            for item in value.split(","):
                column, _, pinned = item.partition(":")
                pins[int(column)] = float(pinned)
            edited = pin_inputs(edited, pins)
        elif name == "spring":
            edited = add_linear_path(edited, spring_weight(float(value), inputs, mask))
        elif name == "damp":
            edited = add_linear_path(edited, damping_weight(float(value), inputs, mask))
        elif name == "lift":
            if joint_offsets is None:
                raise ValueError("lift needs the policy's joint offsets")
            shifts = {
                JOINT_POSITION_COLUMNS.start + joint: float(value) * float(joint_offsets[joint])
                for joint in torch.nonzero(mask).flatten().tolist()
            }
            edited = shift_inputs(edited, shifts)
        elif name == "dz":
            stiffness, _, dead = value.partition(":")
            edited = add_hidden_path(edited, *deadzone_units(float(stiffness), float(dead), mask, inputs))
        else:
            raise ValueError(f"unknown edit {part!r}")
    return edited


def save_actor(actor: nn.Sequential, path: str, *, std: torch.Tensor | None = None, note: str = "") -> None:
    """Write ``actor`` as a checkpoint ``frozen_actor`` reads
    (``model_state_dict`` with ``actor.<i>.weight``/``bias``)."""

    state = {f"actor.{index}.{name}": value.detach().cpu().clone() for index, module in enumerate(actor)
             if isinstance(module, nn.Linear) for name, value in module.state_dict().items()}
    if std is not None:
        state["std"] = std.detach().cpu().clone()
    torch.save({"model_state_dict": state, "surgery": note}, path)
