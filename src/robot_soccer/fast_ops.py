"""Compiled GPU/Triton kernels and fast progressive CPU start sampling for Go2 2v2 soccer.

Every kernel preserves the exact mathematical definitions of:
- Isaac Lab's ``DCMotor`` actuator (PD + velocity-dependent torque saturation);
- ``TeamSoccerEnv._observe`` + ``observations.build_entity_observation``;
- ``TeamSoccerEnv.step`` post-physics rewards, terminations, shaping, floor
  and robot-contact charges, motion cost, and discounted reward ledger;
- ``TeamADR`` start placement, accelerated with progressive float32 rejection
  sampling on CPU (zero GPU host syncs, ~128x less candidate work).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from .adr import LOWER, UPPER
from .task_limits import (
    BALL_SIDE_BOUNDARY_M,
    BASE_FALL_FORCE_THRESHOLD_N,
    GOAL_CENTER_X_M,
    ROBOT_ARENA_HALF_LENGTH_M,
    ROBOT_ARENA_HALF_WIDTH_M,
    TERMINAL_GOAL_HALF_WIDTH_M,
)
from .team_adr import (
    BALL_FIELD_LIMIT_XY,
    DEFENDER_SPOTS_M,
    DEFENSE,
    DEFENSE_MIN_BALL_GOAL_M,
    DEFENSE_TRIGGER_BALL_GOAL_M,
    EVAL,
    LANE_GUARD_UNTIL_M,
    MATCH,
    NUM_ROBOTS,
    OTHER_BAND_M,
    OTHER_FLOOR_M,
    OTHERS,
    PARAMETER_INDEX,
    PARAMETERS,
    PROBE,
    RED,
    ROBOT_BALL_CLEARANCE_M,
    ROBOT_FIELD_LIMIT_XY,
    ROBOT_SEPARATION_M,
    ROBOT_TEAM,
    SELFPLAY,
    TeamADR,
    TeamStart,
)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only environments without Triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

# Stock Go2 proprioception uniform noise half-widths (33 noisy dims of 48):
# base_lin_vel (3), base_ang_vel (3), projected_gravity (3),
# joint_pos (12), joint_vel (12).
PROPRIO_NOISE_SCALE_33 = (
    0.1, 0.1, 0.1,
    0.2, 0.2, 0.2,
    0.05, 0.05, 0.05,
    *([0.01] * 12),
    *([1.5] * 12),
)

# Legacy per-link sphere radii (kept for compatibility with tests/fallback).
DEFAULT_LINK_CONTACT_RADII_M: dict[str, float] = {
    "base": 0.095,
    "_hip": 0.055,
    "Head_upper": 0.065,
    "Head_lower": 0.045,
    "_thigh": 0.058,
    "_calf": 0.040,
    "_foot": 0.024,
}

# Physical Unitree Go2 11-capsule skeleton approximation for fast broadphase-pruned
# robot-robot contact detection when the 57 filtered PhysX contact sensors are
# omitted: 2 torso/hip rails, 1 head capsule, 4 thigh capsules, 4 calf/foot capsules.
DEFAULT_GO2_CAPSULE_SPECS: tuple[tuple[str, str, float], ...] = (
    ("RL_hip", "FL_hip", 0.054),
    ("RR_hip", "FR_hip", 0.054),
    ("Head_upper", "Head_lower", 0.045),
    ("FL_thigh", "FL_calf", 0.028),
    ("FR_thigh", "FR_calf", 0.028),
    ("RL_thigh", "RL_calf", 0.028),
    ("RR_thigh", "RR_calf", 0.028),
    ("FL_calf", "FL_foot", 0.020),
    ("FR_calf", "FR_foot", 0.020),
    ("RL_calf", "RL_foot", 0.020),
    ("RR_calf", "RR_foot", 0.020),
)

# Two Go2 robots cannot touch when their bases are further apart than this (m).
BROADPHASE_BASE_DIST_M = 0.96

# Six unordered pairs of the 4 robots: (a, b) with a < b.
ROBOT_PAIRS: tuple[tuple[int, int], ...] = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))

# Stock Go2 regularizer weights (per second), matching team_env.py.
TORQUE_WEIGHT = 2.0e-4
JOINT_ACCELERATION_WEIGHT = 2.5e-7
ACTION_RATE_WEIGHT = 0.01
FLOOR_TILT_UP_Z = 0.5
TOUCH_DISTANCE_M = 0.21
OBSERVATION_LIMIT = 100.0
ROBOT_CONTACT_MAX_PENALTY_PER_SECOND = 1.0
GOAL_DIRECTION_EPSILON_M = 1.0e-6
LONGITUDINAL_NORMALIZER_M = 8.0


def link_contact_radii(body_names: tuple[str, ...] | list[str], device: torch.device, scale: float = 1.0) -> torch.Tensor:
    """``[L]`` collision sphere radius per robot link, in ``body_names`` order."""

    radii = []
    for name in body_names:
        radius = next((r for frag, r in DEFAULT_LINK_CONTACT_RADII_M.items() if frag in name), 0.04)
        radii.append(radius * scale)
    return torch.tensor(radii, dtype=torch.float32, device=device)


def build_go2_capsule_tables(
    body_names: tuple[str, ...] | list[str],
    device: torch.device,
    *,
    scale: float = 1.0,
    specs: tuple[tuple[str, str, float], ...] = DEFAULT_GO2_CAPSULE_SPECS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(idx_a [C] int32, idx_b [C] int32, radii [C] float32)`` on ``device``."""

    name_to_idx = {name: i for i, name in enumerate(body_names)}
    ia = [name_to_idx[a] for a, _, _ in specs]
    ib = [name_to_idx[b] for _, b, _ in specs]
    rr = [float(r) * float(scale) for _, _, r in specs]
    return (
        torch.tensor(ia, dtype=torch.int32, device=device),
        torch.tensor(ib, dtype=torch.int32, device=device),
        torch.tensor(rr, dtype=torch.float32, device=device),
    )


# ------------------------------------------------------------------ actuator
def dc_motor_effort_eager(
    joint_pos: torch.Tensor,
    joint_vel: torch.Tensor,
    target_pos: torch.Tensor,
    target_vel: torch.Tensor,
    stiffness: torch.Tensor,
    damping: torch.Tensor,
    saturation_effort: torch.Tensor,
    effort_limit: torch.Tensor,
    velocity_limit: torch.Tensor,
) -> torch.Tensor:
    """Exact ``DCMotor`` PD + velocity-dependent saturation torque."""

    effort = stiffness * (target_pos - joint_pos) + damping * (target_vel - joint_vel)
    vel_ratio = joint_vel / velocity_limit
    max_effort = torch.clamp(saturation_effort * (1.0 - vel_ratio), min=0.0, max=effort_limit)
    min_effort = torch.clamp(saturation_effort * (-1.0 - vel_ratio), min=-effort_limit, max=0.0)
    return torch.clamp(effort, min=min_effort, max=max_effort)


def dc_motor_velocity_effort_eager(
    joint_pos: torch.Tensor,
    joint_vel: torch.Tensor,
    default_joint_pos: torch.Tensor,
    target_vel: torch.Tensor,
    stiffness: float,
    damping: float,
    saturation_effort: float,
    effort_limit: float,
    velocity_limit: float,
) -> torch.Tensor:
    """Fast scalar-gain ``DCMotor`` torque for velocity control (position held at standing pose)."""

    effort = stiffness * (default_joint_pos - joint_pos) + damping * (target_vel - joint_vel)
    vel_ratio = joint_vel * (1.0 / velocity_limit)
    max_effort = torch.clamp(saturation_effort * (1.0 - vel_ratio), min=0.0, max=effort_limit)
    min_effort = torch.clamp(saturation_effort * (-1.0 - vel_ratio), min=-effort_limit, max=0.0)
    return torch.clamp(effort, min=min_effort, max=max_effort)


def dc_motor_position_effort_eager(
    joint_pos: torch.Tensor,
    joint_vel: torch.Tensor,
    target_pos: torch.Tensor,
    stiffness: float,
    damping: float,
    saturation_effort: float,
    effort_limit: float,
    velocity_limit: float,
) -> torch.Tensor:
    """Fast scalar-gain ``DCMotor`` torque for position control (zero target velocity)."""

    effort = stiffness * (target_pos - joint_pos) - damping * joint_vel
    vel_ratio = joint_vel * (1.0 / velocity_limit)
    max_effort = torch.clamp(saturation_effort * (1.0 - vel_ratio), min=0.0, max=effort_limit)
    min_effort = torch.clamp(saturation_effort * (-1.0 - vel_ratio), min=-effort_limit, max=0.0)
    return torch.clamp(effort, min=min_effort, max=max_effort)


def dc_motor_velocity_effort_4_eager(
    q0: torch.Tensor,
    dq0: torch.Tensor,
    q1: torch.Tensor,
    dq1: torch.Tensor,
    q2: torch.Tensor,
    dq2: torch.Tensor,
    q3: torch.Tensor,
    dq3: torch.Tensor,
    def0: torch.Tensor,
    def1: torch.Tensor,
    def2: torch.Tensor,
    def3: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
    t2: torch.Tensor,
    t3: torch.Tensor,
    stiffness: float,
    damping: float,
    saturation_effort: float,
    effort_limit: float,
    velocity_limit: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused 4-robot ``DCMotor`` velocity torque (1 compiled dispatch per substep)."""

    e0 = dc_motor_velocity_effort_eager(q0, dq0, def0, t0, stiffness, damping, saturation_effort, effort_limit, velocity_limit)
    e1 = dc_motor_velocity_effort_eager(q1, dq1, def1, t1, stiffness, damping, saturation_effort, effort_limit, velocity_limit)
    e2 = dc_motor_velocity_effort_eager(q2, dq2, def2, t2, stiffness, damping, saturation_effort, effort_limit, velocity_limit)
    e3 = dc_motor_velocity_effort_eager(q3, dq3, def3, t3, stiffness, damping, saturation_effort, effort_limit, velocity_limit)
    return e0, e1, e2, e3


def dc_motor_position_effort_4_eager(
    q0: torch.Tensor,
    dq0: torch.Tensor,
    q1: torch.Tensor,
    dq1: torch.Tensor,
    q2: torch.Tensor,
    dq2: torch.Tensor,
    q3: torch.Tensor,
    dq3: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
    t2: torch.Tensor,
    t3: torch.Tensor,
    stiffness: float,
    damping: float,
    saturation_effort: float,
    effort_limit: float,
    velocity_limit: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused 4-robot ``DCMotor`` position torque (1 compiled dispatch per substep)."""

    e0 = dc_motor_position_effort_eager(q0, dq0, t0, stiffness, damping, saturation_effort, effort_limit, velocity_limit)
    e1 = dc_motor_position_effort_eager(q1, dq1, t1, stiffness, damping, saturation_effort, effort_limit, velocity_limit)
    e2 = dc_motor_position_effort_eager(q2, dq2, t2, stiffness, damping, saturation_effort, effort_limit, velocity_limit)
    e3 = dc_motor_position_effort_eager(q3, dq3, t3, stiffness, damping, saturation_effort, effort_limit, velocity_limit)
    return e0, e1, e2, e3


def update_base_max_force_sq_4_eager(
    cur_max_sq: torch.Tensor,  # [4, N]
    f0: torch.Tensor,          # [N, 3]
    f1: torch.Tensor,          # [N, 3]
    f2: torch.Tensor,          # [N, 3]
    f3: torch.Tensor,          # [N, 3]
) -> None:
    """In-place update of ``[4, N]`` max squared base contact force across substeps."""

    s0 = (f0 * f0).sum(dim=-1)
    s1 = (f1 * f1).sum(dim=-1)
    s2 = (f2 * f2).sum(dim=-1)
    s3 = (f3 * f3).sum(dim=-1)
    cur_max_sq.copy_(torch.maximum(cur_max_sq, torch.stack((s0, s1, s2, s3), dim=0)))


# --------------------------------------------------------------- observation
def _quat_rotate_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate world-frame vector ``v`` ``[...,3]`` into body frame by wxyz quaternion ``q`` ``[...,4]``."""

    q_w = q[..., 0:1]
    q_vec = q[..., 1:4]
    a = v * (2.0 * q_w * q_w - 1.0)
    b = torch.cross(q_vec, v, dim=-1) * q_w * 2.0
    c = q_vec * (q_vec * v).sum(dim=-1, keepdim=True) * 2.0
    return a - b + c


def _projected_gravity_from_quat(q: torch.Tensor) -> torch.Tensor:
    """Rotate world gravity ``(0, 0, -1)`` into body frame by wxyz quaternion ``q`` ``[...,4]``."""

    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    gx = 2.0 * (w * y - x * z)
    gy = -2.0 * (w * x + y * z)
    gz = -(2.0 * (w * w + z * z) - 1.0)
    return torch.stack((gx, gy, gz), dim=-1)


def compute_team_observation_eager(
    root_pos_w: torch.Tensor,         # [N, 4, 3]
    root_quat_w: torch.Tensor,        # [N, 4, 4] wxyz
    root_lin_vel_w: torch.Tensor,     # [N, 4, 3]
    root_ang_vel_w: torch.Tensor,     # [N, 4, 3]
    joint_pos: torch.Tensor,          # [N, 4, 12]
    joint_vel: torch.Tensor,          # [N, 4, 12]
    default_joint_pos: torch.Tensor,  # [N, 4, 12]
    last_action: torch.Tensor,        # [N, 4, 12]
    ball_pos_w: torch.Tensor,         # [N, 3]
    ball_vel_w: torch.Tensor,         # [N, 3]
    origins: torch.Tensor,            # [N, 3]
    red_goal_side: torch.Tensor,      # [N] long (+1/-1)
    episode_length: torch.Tensor,     # [N] long
    touched: torch.Tensor,            # [N, 4] bool
    noise_u: torch.Tensor | None,     # [N, 4, 33] uniform in [0, 1) or None
    noise_scale_33: torch.Tensor,     # [33]
    is_red: torch.Tensor,             # [4] bool
    teammate_idx: torch.Tensor,       # [4] long
    opp0_idx: torch.Tensor,           # [4] long
    opp1_idx: torch.Tensor,           # [4] long
    field_half_length: float,
    field_half_width: float,
    max_episode_length: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused 78-D 2v2 observation for all ``[N, 4]`` robots.

    Returns ``(obs_clamped, clips_delta, nonfinite, robot_xy_local, robot_height, robot_up, ball_xy_local)``.
    """

    # 1. Body-frame proprioception (shared quaternion math).
    lin_vel_b = _quat_rotate_inverse(root_quat_w, root_lin_vel_w)
    ang_vel_b = _quat_rotate_inverse(root_quat_w, root_ang_vel_w)
    proj_grav_b = _projected_gravity_from_quat(root_quat_w)
    joint_pos_rel = joint_pos - default_joint_pos
    if noise_u is not None:
        noise = (noise_u * 2.0 - 1.0) * noise_scale_33
        lin_vel_b = lin_vel_b + noise[..., 0:3]
        ang_vel_b = ang_vel_b + noise[..., 3:6]
        proj_grav_noisy = proj_grav_b + noise[..., 6:9]
        joint_pos_rel = joint_pos_rel + noise[..., 9:21]
        joint_vel_obs = joint_vel + noise[..., 21:33]
    else:
        proj_grav_noisy = proj_grav_b
        joint_vel_obs = joint_vel

    zeros3 = torch.zeros_like(lin_vel_b)
    proprio = torch.cat(
        (lin_vel_b, ang_vel_b, proj_grav_noisy, zeros3, joint_pos_rel, joint_vel_obs, last_action),
        dim=-1,
    )  # [N, 4, 48]

    # 2. Yaw, cos, sin computed ONCE per robot.
    w = root_quat_w[..., 0]
    qx = root_quat_w[..., 1]
    qy = root_quat_w[..., 2]
    qz = root_quat_w[..., 3]
    yaw = torch.atan2(2.0 * (w * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    cos_y = torch.cos(yaw)
    sin_y = torch.sin(yaw)

    def to_body(vx: torch.Tensor, vy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return cos_y * vx + sin_y * vy, -sin_y * vx + cos_y * vy

    robot_xy_w = root_pos_w[..., :2]
    ball_xy_w = ball_pos_w[:, None, :2]
    ball_vel_xy = ball_vel_w[:, None, :2]
    origin_xy = origins[:, None, :2]

    robot_xy_local = robot_xy_w - origin_xy
    robot_height = root_pos_w[..., 2] - origins[:, None, 2]
    robot_up = -proj_grav_b[..., 2]
    ball_xy_local = ball_pos_w[:, :2] - origins[:, :2]

    # Attacked goal in world coordinates: origin_xy + (side * field_half_length, 0).
    side = torch.where(is_red[None, :], red_goal_side[:, None], -red_goal_side[:, None]).to(root_pos_w.dtype)
    goal_x_w = origin_xy[..., 0] + side * field_half_length
    goal_y_w = origin_xy[..., 1]

    ball_rel_x = ball_xy_w[..., 0] - robot_xy_w[..., 0]
    ball_rel_y = ball_xy_w[..., 1] - robot_xy_w[..., 1]
    ball_bx, ball_by = to_body(ball_rel_x, ball_rel_y)

    goal_rel_x = goal_x_w - robot_xy_w[..., 0]
    goal_rel_y = goal_y_w - robot_xy_w[..., 1]
    goal_bx, goal_by = to_body(goal_rel_x, goal_rel_y)

    bvel_bx, bvel_by = to_body(ball_vel_xy[..., 0], ball_vel_xy[..., 1])

    gdelta_x = goal_x_w - ball_xy_w[..., 0]
    gdelta_y = goal_y_w - ball_xy_w[..., 1]
    gdist = torch.hypot(gdelta_x, gdelta_y).clamp_min(GOAL_DIRECTION_EPSILON_M)
    gdir_wx = gdelta_x / gdist
    gdir_wy = gdelta_y / gdist
    gdir_bx, gdir_by = to_body(gdir_wx, gdir_wy)

    # Boundary rays (4 directions: front, left, back, right).
    lx = robot_xy_local[..., 0].clamp(-field_half_length, field_half_length)
    ly = robot_xy_local[..., 1].clamp(-field_half_width, field_half_width)
    eps = 1.1920929e-7  # float32 eps
    inv_diag = 1.0 / math.hypot(2.0 * field_half_length, 2.0 * field_half_width)
    inf_val = 1.0e9

    def ray(dx: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
        tx = torch.where(
            dx > eps,
            (field_half_length - lx) / torch.where(dx.abs() > eps, dx, torch.ones_like(dx)),
            torch.where(
                dx < -eps,
                (-field_half_length - lx) / torch.where(dx.abs() > eps, dx, -torch.ones_like(dx)),
                torch.full_like(dx, inf_val),
            ),
        )
        ty = torch.where(
            dy > eps,
            (field_half_width - ly) / torch.where(dy.abs() > eps, dy, torch.ones_like(dy)),
            torch.where(
                dy < -eps,
                (-field_half_width - ly) / torch.where(dy.abs() > eps, dy, -torch.ones_like(dy)),
                torch.full_like(dy, inf_val),
            ),
        )
        return (torch.minimum(tx, ty).clamp_min(0.0) * inv_diag).clamp(0.0, 1.0)

    r_front = ray(cos_y, sin_y)
    r_left = ray(-sin_y, cos_y)
    r_back = ray(-cos_y, -sin_y)
    r_right = ray(sin_y, -cos_y)

    # Opponents ordered nearest first without argsort (only 2 opponents per robot).
    o0_xy = robot_xy_w[:, opp0_idx]
    o1_xy = robot_xy_w[:, opp1_idx]
    o0_v = root_lin_vel_w[:, opp0_idx, :2]
    o1_v = root_lin_vel_w[:, opp1_idx, :2]
    d0_sq = (o0_xy[..., 0] - robot_xy_w[..., 0]).square() + (o0_xy[..., 1] - robot_xy_w[..., 1]).square()
    d1_sq = (o1_xy[..., 0] - robot_xy_w[..., 0]).square() + (o1_xy[..., 1] - robot_xy_w[..., 1]).square()
    swap = d1_sq < d0_sq

    near_xy_x = torch.where(swap, o1_xy[..., 0], o0_xy[..., 0])
    near_xy_y = torch.where(swap, o1_xy[..., 1], o0_xy[..., 1])
    near_vx = torch.where(swap, o1_v[..., 0], o0_v[..., 0])
    near_vy = torch.where(swap, o1_v[..., 1], o0_v[..., 1])

    far_xy_x = torch.where(swap, o0_xy[..., 0], o1_xy[..., 0])
    far_xy_y = torch.where(swap, o0_xy[..., 1], o1_xy[..., 1])
    far_vx = torch.where(swap, o0_v[..., 0], o1_v[..., 0])
    far_vy = torch.where(swap, o0_v[..., 1], o1_v[..., 1])

    near_bx, near_by = to_body(near_xy_x - robot_xy_w[..., 0], near_xy_y - robot_xy_w[..., 1])
    near_vbx, near_vby = to_body(near_vx, near_vy)

    mate_xy = robot_xy_w[:, teammate_idx]
    mate_v = root_lin_vel_w[:, teammate_idx, :2]
    mate_bx, mate_by = to_body(mate_xy[..., 0] - robot_xy_w[..., 0], mate_xy[..., 1] - robot_xy_w[..., 1])
    mate_vbx, mate_vby = to_body(mate_v[..., 0], mate_v[..., 1])

    far_bx, far_by = to_body(far_xy_x - robot_xy_w[..., 0], far_xy_y - robot_xy_w[..., 1])
    far_vbx, far_vby = to_body(far_vx, far_vy)

    present = torch.ones_like(side)
    time_rem = (1.0 - episode_length.to(root_pos_w.dtype) / max_episode_length).clamp(0.0, 1.0)[:, None].expand_as(side)
    contact_f = touched.to(root_pos_w.dtype)

    rfb_x = robot_xy_w[..., 0] - ball_xy_w[..., 0]
    rfb_y = robot_xy_w[..., 1] - ball_xy_w[..., 1]
    longitudinal = (rfb_x * gdir_wx + rfb_y * gdir_wy) * (1.0 / LONGITUDINAL_NORMALIZER_M)
    lateral = (rfb_x * (-gdir_wy) + rfb_y * gdir_wx) * (1.0 / field_half_width)

    tail = torch.stack(
        (
            ball_bx * 0.2,
            ball_by * 0.2,
            goal_bx * 0.125,
            goal_by * 0.125,
            bvel_bx * (1.0 / 3.0),
            bvel_by * (1.0 / 3.0),
            gdir_bx,
            gdir_by,
            r_front,
            r_left,
            r_back,
            r_right,
            near_bx * 0.2,
            near_by * 0.2,
            near_vbx * (1.0 / 3.0),
            near_vby * (1.0 / 3.0),
            present,
            side,
            time_rem,
            contact_f,
            longitudinal,
            lateral,
            mate_bx * 0.2,
            mate_by * 0.2,
            mate_vbx * (1.0 / 3.0),
            mate_vby * (1.0 / 3.0),
            far_bx * 0.2,
            far_by * 0.2,
            far_vbx * (1.0 / 3.0),
            far_vby * (1.0 / 3.0),
        ),
        dim=-1,
    )  # [N, 4, 30]

    obs = torch.cat((proprio, tail), dim=-1)  # [N, 4, 78]
    nonfinite = ~torch.isfinite(obs).all()
    clips_delta = (obs.abs() > OBSERVATION_LIMIT).any(dim=-1).sum()
    obs_clamped = obs.clamp(-OBSERVATION_LIMIT, OBSERVATION_LIMIT)
    return obs_clamped, clips_delta, nonfinite, robot_xy_local, robot_height, robot_up, ball_xy_local


# ----------------------------------------- broadphase + capsule contact ops
def _segment_segment_dist_sq_torch(
    p0: torch.Tensor,
    p1: torch.Tensor,
    q0: torch.Tensor,
    q1: torch.Tensor,
) -> torch.Tensor:
    """Exact branchless 3D segment-segment squared distance (Ericson §5.1.9)."""

    d1 = p1 - p0
    d2 = q1 - q0
    r = p0 - q0
    a = (d1 * d1).sum(dim=-1)
    e = (d2 * d2).sum(dim=-1)
    f = (d2 * r).sum(dim=-1)
    c = (d1 * r).sum(dim=-1)
    b = (d1 * d2).sum(dim=-1)
    denom = a * e - b * b

    safe_denom = torch.where(denom > 1.0e-12, denom, torch.ones_like(denom))
    s = torch.where(denom > 1.0e-12, ((b * f - c * e) / safe_denom).clamp(0.0, 1.0), torch.zeros_like(denom))
    safe_e = torch.where(e > 1.0e-12, e, torch.ones_like(e))
    t = torch.where(e > 1.0e-12, (b * s + f) / safe_e, torch.zeros_like(e))
    inv_a = torch.where(a > 1.0e-12, 1.0 / torch.where(a > 1.0e-12, a, torch.ones_like(a)), torch.zeros_like(a))
    s = torch.where(
        (t < 0.0) | (e <= 1.0e-12),
        (-c * inv_a).clamp(0.0, 1.0),
        torch.where(t > 1.0, ((b - c) * inv_a).clamp(0.0, 1.0), s),
    )
    t = t.clamp(0.0, 1.0)
    diff = r + s.unsqueeze(-1) * d1 - t.unsqueeze(-1) * d2
    return (diff * diff).sum(dim=-1)


def compute_capsule_touching_eager(
    body_pos_w: torch.Tensor,  # [N, 4, L, 3]
    cap_a: torch.Tensor,       # [C] int32/int64
    cap_b: torch.Tensor,       # [C] int32/int64
    cap_r: torch.Tensor,       # [C] float32
    base_idx: int = 0,
    broadphase_dist_m: float = BROADPHASE_BASE_DIST_M,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference PyTorch broadphase-pruned capsule-capsule robot contact detector."""

    n = body_pos_w.shape[0]
    device = body_pos_w.device
    ia = cap_a.long()
    ib = cap_b.long()
    r_sum_sq = (cap_r[:, None] + cap_r[None, :]).square()  # [C, C]
    bp_sq = float(broadphase_dist_m) * float(broadphase_dist_m)
    base = body_pos_w[:, :, base_idx, :]  # [N, 4, 3]

    pair_hits: dict[tuple[int, int], torch.Tensor] = {}
    for a, b in ROBOT_PAIRS:
        close = ((base[:, a] - base[:, b]).square().sum(dim=-1)) <= bp_sq
        hit = torch.zeros(n, dtype=torch.bool, device=device)
        if bool(close.any()):
            pa0 = body_pos_w[close, a][:, ia]  # [M, C, 3]
            pa1 = body_pos_w[close, a][:, ib]
            pb0 = body_pos_w[close, b][:, ia]
            pb1 = body_pos_w[close, b][:, ib]
            dsq = _segment_segment_dist_sq_torch(pa0[:, :, None, :], pa1[:, :, None, :], pb0[:, None, :, :], pb1[:, None, :, :])
            hit[close] = (dsq <= r_sum_sq[None, :, :]).any(dim=(1, 2))
        pair_hits[(a, b)] = hit

    p01 = pair_hits[(0, 1)]
    p23 = pair_hits[(2, 3)]
    p02 = pair_hits[(0, 2)]
    p03 = pair_hits[(0, 3)]
    p12 = pair_hits[(1, 2)]
    p13 = pair_hits[(1, 3)]
    mate = torch.stack((p01, p01, p23, p23), dim=1)
    opp = torch.stack((p02 | p03, p12 | p13, p02 | p12, p03 | p13), dim=1)
    return mate, opp


def compute_geom_touching_eager(
    body_pos_w: torch.Tensor,   # [N, 4, L, 3]
    radii_sum: torch.Tensor,    # [L, L]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Legacy sphere-sphere robot-robot contact detector (kept for tests)."""

    p01 = (torch.cdist(body_pos_w[:, 0], body_pos_w[:, 1]) <= radii_sum).any(dim=(1, 2))
    p23 = (torch.cdist(body_pos_w[:, 2], body_pos_w[:, 3]) <= radii_sum).any(dim=(1, 2))
    p02 = (torch.cdist(body_pos_w[:, 0], body_pos_w[:, 2]) <= radii_sum).any(dim=(1, 2))
    p03 = (torch.cdist(body_pos_w[:, 0], body_pos_w[:, 3]) <= radii_sum).any(dim=(1, 2))
    p12 = (torch.cdist(body_pos_w[:, 1], body_pos_w[:, 2]) <= radii_sum).any(dim=(1, 2))
    p13 = (torch.cdist(body_pos_w[:, 1], body_pos_w[:, 3]) <= radii_sum).any(dim=(1, 2))

    mate = torch.stack((p01, p01, p23, p23), dim=1)
    opp = torch.stack((p02 | p03, p12 | p13, p02 | p12, p03 | p13), dim=1)
    return mate, opp


if _HAS_TRITON:

    @triton.jit
    def _link_ball_floor_broadphase_kernel(
        lt0_ptr,
        lt1_ptr,
        lt2_ptr,
        lt3_ptr,
        ball_ptr,
        orig_ptr,
        flh_ptr,
        out_near_ptr,
        out_low_ptr,
        out_close_ptr,
        n_envs,
        lt_stride_n,
        lt_stride_l,
        ball_stride_n,
        orig_stride_n,
        BASE_IDX: tl.constexpr,
        NUM_LINKS: tl.constexpr,
        TOUCH_DIST_SQ: tl.constexpr,
        BROADPHASE_R_SQ: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        env = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        valid = env < n_envs

        b_off = env * ball_stride_n
        bx = tl.load(ball_ptr + b_off + 0, mask=valid, other=0.0)
        by = tl.load(ball_ptr + b_off + 1, mask=valid, other=0.0)
        bz = tl.load(ball_ptr + b_off + 2, mask=valid, other=0.0)
        oz = tl.load(orig_ptr + env * orig_stride_n + 2, mask=valid, other=0.0)

        base_lt = env * lt_stride_n

        # Robot 0
        near0 = tl.zeros((BLOCK_N,), dtype=tl.int1)
        low0 = tl.zeros((BLOCK_N,), dtype=tl.int1)
        b0x = tl.zeros((BLOCK_N,), dtype=tl.float32)
        b0y = tl.zeros((BLOCK_N,), dtype=tl.float32)
        b0z = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for l in tl.static_range(NUM_LINKS):
            off = base_lt + l * lt_stride_l
            lx = tl.load(lt0_ptr + off + 0, mask=valid, other=0.0)
            ly = tl.load(lt0_ptr + off + 1, mask=valid, other=0.0)
            lz = tl.load(lt0_ptr + off + 2, mask=valid, other=0.0)
            fh = tl.load(flh_ptr + l)
            dx = lx - bx
            dy = ly - by
            dz = lz - bz
            near0 = near0 | ((dx * dx + dy * dy + dz * dz) <= TOUCH_DIST_SQ)
            low0 = low0 | ((lz - oz) < fh)
            if l == BASE_IDX:
                b0x = lx
                b0y = ly
                b0z = lz

        # Robot 1
        near1 = tl.zeros((BLOCK_N,), dtype=tl.int1)
        low1 = tl.zeros((BLOCK_N,), dtype=tl.int1)
        b1x = tl.zeros((BLOCK_N,), dtype=tl.float32)
        b1y = tl.zeros((BLOCK_N,), dtype=tl.float32)
        b1z = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for l in tl.static_range(NUM_LINKS):
            off = base_lt + l * lt_stride_l
            lx = tl.load(lt1_ptr + off + 0, mask=valid, other=0.0)
            ly = tl.load(lt1_ptr + off + 1, mask=valid, other=0.0)
            lz = tl.load(lt1_ptr + off + 2, mask=valid, other=0.0)
            fh = tl.load(flh_ptr + l)
            dx = lx - bx
            dy = ly - by
            dz = lz - bz
            near1 = near1 | ((dx * dx + dy * dy + dz * dz) <= TOUCH_DIST_SQ)
            low1 = low1 | ((lz - oz) < fh)
            if l == BASE_IDX:
                b1x = lx
                b1y = ly
                b1z = lz

        # Robot 2
        near2 = tl.zeros((BLOCK_N,), dtype=tl.int1)
        low2 = tl.zeros((BLOCK_N,), dtype=tl.int1)
        b2x = tl.zeros((BLOCK_N,), dtype=tl.float32)
        b2y = tl.zeros((BLOCK_N,), dtype=tl.float32)
        b2z = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for l in tl.static_range(NUM_LINKS):
            off = base_lt + l * lt_stride_l
            lx = tl.load(lt2_ptr + off + 0, mask=valid, other=0.0)
            ly = tl.load(lt2_ptr + off + 1, mask=valid, other=0.0)
            lz = tl.load(lt2_ptr + off + 2, mask=valid, other=0.0)
            fh = tl.load(flh_ptr + l)
            dx = lx - bx
            dy = ly - by
            dz = lz - bz
            near2 = near2 | ((dx * dx + dy * dy + dz * dz) <= TOUCH_DIST_SQ)
            low2 = low2 | ((lz - oz) < fh)
            if l == BASE_IDX:
                b2x = lx
                b2y = ly
                b2z = lz

        # Robot 3
        near3 = tl.zeros((BLOCK_N,), dtype=tl.int1)
        low3 = tl.zeros((BLOCK_N,), dtype=tl.int1)
        b3x = tl.zeros((BLOCK_N,), dtype=tl.float32)
        b3y = tl.zeros((BLOCK_N,), dtype=tl.float32)
        b3z = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for l in tl.static_range(NUM_LINKS):
            off = base_lt + l * lt_stride_l
            lx = tl.load(lt3_ptr + off + 0, mask=valid, other=0.0)
            ly = tl.load(lt3_ptr + off + 1, mask=valid, other=0.0)
            lz = tl.load(lt3_ptr + off + 2, mask=valid, other=0.0)
            fh = tl.load(flh_ptr + l)
            dx = lx - bx
            dy = ly - by
            dz = lz - bz
            near3 = near3 | ((dx * dx + dy * dy + dz * dz) <= TOUCH_DIST_SQ)
            low3 = low3 | ((lz - oz) < fh)
            if l == BASE_IDX:
                b3x = lx
                b3y = ly
                b3z = lz

        out_off = env * 4
        tl.store(out_near_ptr + out_off + 0, near0.to(tl.uint8), mask=valid)
        tl.store(out_near_ptr + out_off + 1, near1.to(tl.uint8), mask=valid)
        tl.store(out_near_ptr + out_off + 2, near2.to(tl.uint8), mask=valid)
        tl.store(out_near_ptr + out_off + 3, near3.to(tl.uint8), mask=valid)

        tl.store(out_low_ptr + out_off + 0, low0.to(tl.uint8), mask=valid)
        tl.store(out_low_ptr + out_off + 1, low1.to(tl.uint8), mask=valid)
        tl.store(out_low_ptr + out_off + 2, low2.to(tl.uint8), mask=valid)
        tl.store(out_low_ptr + out_off + 3, low3.to(tl.uint8), mask=valid)

        # 6-bit broadphase mask from the 4 base positions already in registers.
        c01 = ((b0x - b1x) * (b0x - b1x) + (b0y - b1y) * (b0y - b1y) + (b0z - b1z) * (b0z - b1z)) <= BROADPHASE_R_SQ
        c23 = ((b2x - b3x) * (b2x - b3x) + (b2y - b3y) * (b2y - b3y) + (b2z - b3z) * (b2z - b3z)) <= BROADPHASE_R_SQ
        c02 = ((b0x - b2x) * (b0x - b2x) + (b0y - b2y) * (b0y - b2y) + (b0z - b2z) * (b0z - b2z)) <= BROADPHASE_R_SQ
        c03 = ((b0x - b3x) * (b0x - b3x) + (b0y - b3y) * (b0y - b3y) + (b0z - b3z) * (b0z - b3z)) <= BROADPHASE_R_SQ
        c12 = ((b1x - b2x) * (b1x - b2x) + (b1y - b2y) * (b1y - b2y) + (b1z - b2z) * (b1z - b2z)) <= BROADPHASE_R_SQ
        c13 = ((b1x - b3x) * (b1x - b3x) + (b1y - b3y) * (b1y - b3y) + (b1z - b3z) * (b1z - b3z)) <= BROADPHASE_R_SQ

        bits = (
            c01.to(tl.uint8)
            | (c23.to(tl.uint8) << 1)
            | (c02.to(tl.uint8) << 2)
            | (c03.to(tl.uint8) << 3)
            | (c12.to(tl.uint8) << 4)
            | (c13.to(tl.uint8) << 5)
        )
        tl.store(out_close_ptr + env, bits, mask=valid)

    @triton.jit
    def _pair_capsule_hit(
        ptr_a,
        ptr_b,
        base_lt,
        p_mask,
        lt_stride_l,
        cap_a_ptr,
        cap_b_ptr,
        cap_r_ptr,
        NUM_CAPS: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        hit = tl.zeros((BLOCK_N,), dtype=tl.int1)
        if tl.sum(p_mask.to(tl.int32), axis=0) != 0:
            for c1 in range(NUM_CAPS):
                i1a = tl.load(cap_a_ptr + c1)
                i1b = tl.load(cap_b_ptr + c1)
                r1 = tl.load(cap_r_ptr + c1)
                o1a = base_lt + i1a * lt_stride_l
                o1b = base_lt + i1b * lt_stride_l
                p0x = tl.load(ptr_a + o1a + 0, mask=p_mask, other=0.0)
                p0y = tl.load(ptr_a + o1a + 1, mask=p_mask, other=0.0)
                p0z = tl.load(ptr_a + o1a + 2, mask=p_mask, other=0.0)
                p1x = tl.load(ptr_a + o1b + 0, mask=p_mask, other=0.0)
                p1y = tl.load(ptr_a + o1b + 1, mask=p_mask, other=0.0)
                p1z = tl.load(ptr_a + o1b + 2, mask=p_mask, other=0.0)
                d1x = p1x - p0x
                d1y = p1y - p0y
                d1z = p1z - p0z
                a_dot = d1x * d1x + d1y * d1y + d1z * d1z
                inv_a = tl.where(a_dot > 1.0e-12, 1.0 / tl.where(a_dot > 1.0e-12, a_dot, 1.0), 0.0)
                for c2 in range(NUM_CAPS):
                    i2a = tl.load(cap_a_ptr + c2)
                    i2b = tl.load(cap_b_ptr + c2)
                    r2 = tl.load(cap_r_ptr + c2)
                    o2a = base_lt + i2a * lt_stride_l
                    o2b = base_lt + i2b * lt_stride_l
                    q0x = tl.load(ptr_b + o2a + 0, mask=p_mask, other=0.0)
                    q0y = tl.load(ptr_b + o2a + 1, mask=p_mask, other=0.0)
                    q0z = tl.load(ptr_b + o2a + 2, mask=p_mask, other=0.0)
                    q1x = tl.load(ptr_b + o2b + 0, mask=p_mask, other=0.0)
                    q1y = tl.load(ptr_b + o2b + 1, mask=p_mask, other=0.0)
                    q1z = tl.load(ptr_b + o2b + 2, mask=p_mask, other=0.0)
                    d2x = q1x - q0x
                    d2y = q1y - q0y
                    d2z = q1z - q0z
                    rx = p0x - q0x
                    ry = p0y - q0y
                    rz = p0z - q0z
                    e_dot = d2x * d2x + d2y * d2y + d2z * d2z
                    f_dot = d2x * rx + d2y * ry + d2z * rz
                    c_dot = d1x * rx + d1y * ry + d1z * rz
                    b_dot = d1x * d2x + d1y * d2y + d1z * d2z
                    denom = a_dot * e_dot - b_dot * b_dot
                    safe_denom = tl.where(denom > 1.0e-12, denom, 1.0)
                    s_raw = (b_dot * f_dot - c_dot * e_dot) / safe_denom
                    s = tl.where(denom > 1.0e-12, tl.minimum(tl.maximum(s_raw, 0.0), 1.0), 0.0)
                    safe_e = tl.where(e_dot > 1.0e-12, e_dot, 1.0)
                    t = tl.where(e_dot > 1.0e-12, (b_dot * s + f_dot) / safe_e, 0.0)
                    s_t0 = tl.minimum(tl.maximum(-c_dot * inv_a, 0.0), 1.0)
                    s_t1 = tl.minimum(tl.maximum((b_dot - c_dot) * inv_a, 0.0), 1.0)
                    s = tl.where((t < 0.0) | (e_dot <= 1.0e-12), s_t0, tl.where(t > 1.0, s_t1, s))
                    t = tl.minimum(tl.maximum(t, 0.0), 1.0)
                    dx = rx + s * d1x - t * d2x
                    dy = ry + s * d1y - t * d2y
                    dz = rz + s * d1z - t * d2z
                    dsq = dx * dx + dy * dy + dz * dz
                    rsum = r1 + r2
                    hit = hit | (dsq <= rsum * rsum)
            hit = hit & p_mask
        return hit

    @triton.jit
    def _capsule_narrowphase_kernel(
        lt0_ptr,
        lt1_ptr,
        lt2_ptr,
        lt3_ptr,
        close_ptr,
        cap_a_ptr,
        cap_b_ptr,
        cap_r_ptr,
        out_mate_ptr,
        out_opp_ptr,
        n_envs,
        lt_stride_n,
        lt_stride_l,
        NUM_CAPS: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        env = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        valid = env < n_envs
        cb = tl.load(close_ptr + env, mask=valid, other=0).to(tl.int32)

        p01 = tl.zeros((BLOCK_N,), dtype=tl.int1)
        p23 = tl.zeros((BLOCK_N,), dtype=tl.int1)
        p02 = tl.zeros((BLOCK_N,), dtype=tl.int1)
        p03 = tl.zeros((BLOCK_N,), dtype=tl.int1)
        p12 = tl.zeros((BLOCK_N,), dtype=tl.int1)
        p13 = tl.zeros((BLOCK_N,), dtype=tl.int1)

        if tl.sum(cb, axis=0) != 0:
            base_lt = env * lt_stride_n
            p01 = _pair_capsule_hit(
                lt0_ptr, lt1_ptr, base_lt, ((cb & 1) != 0) & valid, lt_stride_l, cap_a_ptr, cap_b_ptr, cap_r_ptr, NUM_CAPS, BLOCK_N
            )
            p23 = _pair_capsule_hit(
                lt2_ptr, lt3_ptr, base_lt, ((cb & 2) != 0) & valid, lt_stride_l, cap_a_ptr, cap_b_ptr, cap_r_ptr, NUM_CAPS, BLOCK_N
            )
            p02 = _pair_capsule_hit(
                lt0_ptr, lt2_ptr, base_lt, ((cb & 4) != 0) & valid, lt_stride_l, cap_a_ptr, cap_b_ptr, cap_r_ptr, NUM_CAPS, BLOCK_N
            )
            p03 = _pair_capsule_hit(
                lt0_ptr, lt3_ptr, base_lt, ((cb & 8) != 0) & valid, lt_stride_l, cap_a_ptr, cap_b_ptr, cap_r_ptr, NUM_CAPS, BLOCK_N
            )
            p12 = _pair_capsule_hit(
                lt1_ptr, lt2_ptr, base_lt, ((cb & 16) != 0) & valid, lt_stride_l, cap_a_ptr, cap_b_ptr, cap_r_ptr, NUM_CAPS, BLOCK_N
            )
            p13 = _pair_capsule_hit(
                lt1_ptr, lt3_ptr, base_lt, ((cb & 32) != 0) & valid, lt_stride_l, cap_a_ptr, cap_b_ptr, cap_r_ptr, NUM_CAPS, BLOCK_N
            )

        out_off = env * 4
        tl.store(out_mate_ptr + out_off + 0, p01.to(tl.uint8), mask=valid)
        tl.store(out_mate_ptr + out_off + 1, p01.to(tl.uint8), mask=valid)
        tl.store(out_mate_ptr + out_off + 2, p23.to(tl.uint8), mask=valid)
        tl.store(out_mate_ptr + out_off + 3, p23.to(tl.uint8), mask=valid)

        tl.store(out_opp_ptr + out_off + 0, (p02 | p03).to(tl.uint8), mask=valid)
        tl.store(out_opp_ptr + out_off + 1, (p12 | p13).to(tl.uint8), mask=valid)
        tl.store(out_opp_ptr + out_off + 2, (p02 | p12).to(tl.uint8), mask=valid)
        tl.store(out_opp_ptr + out_off + 3, (p03 | p13).to(tl.uint8), mask=valid)


def link_geometry_signals(
    lt0: torch.Tensor,
    lt1: torch.Tensor,
    lt2: torch.Tensor,
    lt3: torch.Tensor,
    ball_pos_w: torch.Tensor,
    origins: torch.Tensor,
    floor_link_height: torch.Tensor,
    cap_a: torch.Tensor,
    cap_b: torch.Tensor,
    cap_r: torch.Tensor,
    *,
    base_idx: int,
    compute_robot_contacts: bool,
    out_near: torch.Tensor,
    out_low: torch.Tensor,
    out_close: torch.Tensor,
    out_mate: torch.Tensor,
    out_opp: torch.Tensor,
    broadphase_dist_m: float = BROADPHASE_BASE_DIST_M,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass link geometry: ``(near_ball, low_floor, touching_mate, touching_opp)``.

    Uses fused broadphase-pruned Triton kernels on CUDA (zero copy of the
    ``[N, 4, 19, 3]`` link array, warp-level skip of >95% non-close pairs) and
    falls back to exact PyTorch on CPU.
    """

    n = int(lt0.shape[0])
    num_links = int(lt0.shape[1])
    if _HAS_TRITON and lt0.is_cuda:
        assert lt0.stride() == lt1.stride() == lt2.stride() == lt3.stride()
        assert lt0.stride(2) == 1 and ball_pos_w.stride(1) == 1 and origins.stride(1) == 1
        assert floor_link_height.is_contiguous() and out_near.is_contiguous() and out_low.is_contiguous()
        grid1 = (triton.cdiv(n, 128),)
        _link_ball_floor_broadphase_kernel[grid1](
            lt0,
            lt1,
            lt2,
            lt3,
            ball_pos_w,
            origins,
            floor_link_height,
            out_near,
            out_low,
            out_close,
            n,
            lt0.stride(0),
            lt0.stride(1),
            ball_pos_w.stride(0),
            origins.stride(0),
            BASE_IDX=int(base_idx),
            NUM_LINKS=num_links,
            TOUCH_DIST_SQ=float(TOUCH_DISTANCE_M * TOUCH_DISTANCE_M),
            BROADPHASE_R_SQ=float(broadphase_dist_m * broadphase_dist_m),
            BLOCK_N=128,
        )
        if compute_robot_contacts:
            assert out_mate.is_contiguous() and out_opp.is_contiguous()
            grid2 = (triton.cdiv(n, 32),)
            _capsule_narrowphase_kernel[grid2](
                lt0,
                lt1,
                lt2,
                lt3,
                out_close,
                cap_a,
                cap_b,
                cap_r,
                out_mate,
                out_opp,
                n,
                lt0.stride(0),
                lt0.stride(1),
                NUM_CAPS=int(cap_a.shape[0]),
                BLOCK_N=32,
            )
        return out_near, out_low, out_mate, out_opp

    # Exact PyTorch fallback (CPU / tests).
    body_pos = torch.stack((lt0[..., :3], lt1[..., :3], lt2[..., :3], lt3[..., :3]), dim=1)
    near = ((body_pos - ball_pos_w[:, None, None, :]).square().sum(dim=-1).amin(dim=-1)) <= (
        TOUCH_DISTANCE_M * TOUCH_DISTANCE_M
    )
    low = (body_pos[..., 2] - origins[:, None, None, 2] < floor_link_height[None, None, :]).any(dim=2)
    out_near.copy_(near)
    out_low.copy_(low)
    if compute_robot_contacts:
        mate, opp = compute_capsule_touching_eager(
            body_pos, cap_a, cap_b, cap_r, base_idx=base_idx, broadphase_dist_m=broadphase_dist_m
        )
        out_mate.copy_(mate)
        out_opp.copy_(opp)
    return out_near, out_low, out_mate, out_opp


# ----------------------------------------------------------------- post-step
def compute_post_step_eager(
    before_xy: torch.Tensor,          # [N, 4, 2]
    before_height: torch.Tensor,      # [N, 4]
    before_up: torch.Tensor,          # [N, 4]
    before_ball_xy: torch.Tensor,     # [N, 2]
    after_pos_w: torch.Tensor,        # [N, 4, 3]
    after_quat_w: torch.Tensor,       # [N, 4, 4]
    body_pos_w: torch.Tensor,         # [N, 4, L, 3]
    ball_pos_w: torch.Tensor,         # [N, 3]
    origins: torch.Tensor,            # [N, 3]
    base_max_force_sq: torch.Tensor,  # [N, 4]
    applied_torque: torch.Tensor,     # [N, 4, 12]
    joint_acc: torch.Tensor,          # [N, 4, 12]
    action_diff: torch.Tensor,        # [N, 4, 12]
    red_goal_side: torch.Tensor,      # [N] long
    episode_length: torch.Tensor,     # [N] long (already incremented)
    prev_down: torch.Tensor,          # [N, 4] bool
    prev_on_floor: torch.Tensor,      # [N, 4] bool
    prev_touching: torch.Tensor,      # [N, 4] bool
    prev_contact_time: torch.Tensor,  # [N, 4] float
    is_red: torch.Tensor,             # [4] bool
    floor_link_height: torch.Tensor,  # [L] float
    radii_sum: torch.Tensor,          # [L, L] float
    physx_touch_mate: torch.Tensor | None,
    physx_touch_opp: torch.Tensor | None,
    step_dt: float,
    max_episode_length: int,
    gamma: float,
    w_ball_goal: float,
    w_robot_ball: float,
    w_base_height: float,
    w_upright: float,
    nominal_height: float,
    floor_contact_penalty: float,
    floor_contact_penalty_per_second: float,
    robot_contact_penalty_per_second: float,
    robot_contact_doubling_seconds: float,
) -> tuple[torch.Tensor, ...]:
    """Pure functional post-physics transition update (reference & unit tests)."""

    after_xy = after_pos_w[..., :2] - origins[:, None, :2]
    after_height = after_pos_w[..., 2] - origins[:, None, 2]
    after_up = 2.0 * (after_quat_w[..., 0].square() + after_quat_w[..., 3].square()) - 1.0
    ball_xy = ball_pos_w[:, :2] - origins[:, :2]

    near_ball = ((body_pos_w - ball_pos_w[:, None, None, :]).square().sum(dim=-1).amin(dim=-1)) <= (
        TOUCH_DISTANCE_M * TOUCH_DISTANCE_M
    )
    travel_delta = torch.hypot(after_xy[..., 0] - before_xy[..., 0], after_xy[..., 1] - before_xy[..., 1])
    down = base_max_force_sq > (BASE_FALL_FORCE_THRESHOLD_N * BASE_FALL_FORCE_THRESHOLD_N)
    falls_delta = (down & ~prev_down).to(torch.long)

    in_mouth = ball_xy[:, 1].abs() <= TERMINAL_GOAL_HALF_WIDTH_M
    red_x = red_goal_side.to(ball_xy.dtype) * ball_xy[:, 0]
    boundary = (
        (ball_xy[:, 1].abs() > BALL_SIDE_BOUNDARY_M)
        | ((ball_xy[:, 0].abs() > GOAL_CENTER_X_M) & ~in_mouth)
        | (after_xy[..., 0].abs() > ROBOT_ARENA_HALF_LENGTH_M).any(dim=1)
        | (after_xy[..., 1].abs() > ROBOT_ARENA_HALF_WIDTH_M).any(dim=1)
    )
    red_goal = (red_x >= GOAL_CENTER_X_M) & in_mouth & ~boundary
    blue_goal = (red_x <= -GOAL_CENTER_X_M) & in_mouth & ~boundary
    timeout = (episode_length >= max_episode_length) & ~(red_goal | blue_goal | boundary)
    done = red_goal | blue_goal | boundary | timeout

    side = torch.where(is_red[None, :], red_goal_side[:, None], -red_goal_side[:, None]).to(after_xy.dtype)
    goal_x = side * GOAL_CENTER_X_M

    phi_before = (
        -w_ball_goal * torch.hypot(before_ball_xy[:, None, 0] - goal_x, before_ball_xy[:, None, 1])
        - w_robot_ball * torch.hypot(before_ball_xy[:, None, 0] - before_xy[..., 0], before_ball_xy[:, None, 1] - before_xy[..., 1])
        - w_base_height * (before_height - nominal_height).abs()
        - w_upright * (1.0 - before_up)
    )
    phi_after = (
        -w_ball_goal * torch.hypot(ball_xy[:, None, 0] - goal_x, ball_xy[:, None, 1])
        - w_robot_ball * torch.hypot(ball_xy[:, None, 0] - after_xy[..., 0], ball_xy[:, None, 1] - after_xy[..., 1])
        - w_base_height * (after_height - nominal_height).abs()
        - w_upright * (1.0 - after_up)
    )
    keep = (~done).to(after_xy.dtype)[:, None]
    shaping = gamma * keep * phi_after - phi_before

    red_score = red_goal.to(after_xy.dtype) - blue_goal.to(after_xy.dtype)
    goal_reward = torch.where(is_red[None, :], red_score[:, None], -red_score[:, None])

    low = (body_pos_w[..., 2] - origins[:, None, None, 2] < floor_link_height[None, None, :]).any(dim=2)
    on_floor = low | (after_up < FLOOR_TILT_UP_Z)
    touchdown = on_floor & ~prev_on_floor
    touchdown_charge = floor_contact_penalty * touchdown.to(after_xy.dtype)
    floor_time_charge = floor_contact_penalty_per_second * step_dt * on_floor.to(after_xy.dtype)
    floor_charge = touchdown_charge + floor_time_charge

    if physx_touch_mate is not None and physx_touch_opp is not None:
        touching_mate, touching_opp = physx_touch_mate, physx_touch_opp
    else:
        touching_mate, touching_opp = compute_geom_touching_eager(body_pos_w, radii_sum)
    touching = touching_mate | touching_opp
    touch_delta = (touching & ~prev_touching).to(torch.long)
    if robot_contact_penalty_per_second > 0.0:
        if math.isfinite(robot_contact_doubling_seconds):
            rate = robot_contact_penalty_per_second * torch.exp2(prev_contact_time / robot_contact_doubling_seconds)
        else:
            rate = torch.full_like(prev_contact_time, robot_contact_penalty_per_second)
        contact_charge = step_dt * touching.to(after_xy.dtype) * rate.clamp(max=ROBOT_CONTACT_MAX_PENALTY_PER_SECOND)
    else:
        contact_charge = torch.zeros_like(prev_contact_time)
    new_contact_time = (prev_contact_time + torch.where(touching, step_dt, -step_dt)).clamp(min=0.0)

    reward = goal_reward + shaping - floor_charge - contact_charge
    nonfinite = ~torch.isfinite(reward).all()

    motion_delta = step_dt * (
        TORQUE_WEIGHT * applied_torque.square().sum(dim=-1)
        + JOINT_ACCELERATION_WEIGHT * joint_acc.square().sum(dim=-1)
        + ACTION_RATE_WEIGHT * action_diff.square().sum(dim=-1)
    )
    discount = (gamma ** (episode_length - 1).to(after_xy.dtype))[:, None]

    return (
        near_ball,
        travel_delta,
        down,
        falls_delta,
        red_goal,
        blue_goal,
        boundary,
        timeout,
        done,
        shaping,
        goal_reward,
        on_floor,
        touchdown,
        touchdown_charge,
        floor_time_charge,
        touching_mate,
        touching_opp,
        touching,
        touch_delta,
        contact_charge,
        new_contact_time,
        reward,
        nonfinite,
        motion_delta,
        discount,
    )


def compute_post_step_fused_eager(
    # Raw PhysX views (contiguous per robot) -> packed into state buffers in-place
    t0: torch.Tensor,
    t1: torch.Tensor,
    t2: torch.Tensor,
    t3: torch.Tensor,
    v0: torch.Tensor,
    v1: torch.Tensor,
    v2: torch.Tensor,
    v3: torch.Tensor,
    bt: torch.Tensor,
    bv: torch.Tensor,
    # Pre-step state
    before_xy: torch.Tensor,          # [N, 4, 2]
    before_height: torch.Tensor,      # [N, 4]
    before_up: torch.Tensor,          # [N, 4]
    before_ball_xy: torch.Tensor,     # [N, 2]
    # Link geometry signals (from Triton kernel or PhysX sensors)
    near_ball: torch.Tensor,          # [N, 4] bool
    low_floor: torch.Tensor,          # [N, 4] bool
    touching_mate: torch.Tensor,      # [N, 4] bool
    touching_opp: torch.Tensor,       # [N, 4] bool
    # Driver & env state
    origins: torch.Tensor,            # [N, 3]
    base_max_force_sq_4n: torch.Tensor,  # [4, N]
    applied_torque: torch.Tensor,     # [N, 4, 12]
    joint_acc: torch.Tensor,          # [N, 4, 12]
    last_action: torch.Tensor,        # [N, 4, 12]
    prev_action: torch.Tensor,        # [N, 4, 12]
    red_goal_side: torch.Tensor,      # [N] long
    episode_length: torch.Tensor,     # [N] long (already incremented)
    is_red: torch.Tensor,             # [4] bool
    # Mutable state caches updated IN-PLACE (eliminating 55+ eager kernels/tick)
    root_pos_w: torch.Tensor,         # [N, 4, 3]
    root_quat_w: torch.Tensor,        # [N, 4, 4] wxyz
    root_lin_vel_w: torch.Tensor,     # [N, 4, 3]
    root_ang_vel_w: torch.Tensor,     # [N, 4, 3]
    ball_pos_w: torch.Tensor,         # [N, 3]
    ball_vel_w: torch.Tensor,         # [N, 3]
    ep_f32: torch.Tensor,             # [N, 12, 4]
    ep_i64: torch.Tensor,             # [N, 3, 4]
    ep_bool: torch.Tensor,            # [N, 4, 4]
    # Constants
    step_dt: float,
    max_episode_length: int,
    gamma: float,
    w_ball_goal: float,
    w_robot_ball: float,
    w_base_height: float,
    w_upright: float,
    nominal_height: float,
    floor_contact_penalty: float,
    floor_contact_penalty_per_second: float,
    robot_contact_penalty_per_second: float,
    robot_contact_doubling_seconds: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused PhysX-pack + post-step transition + in-place episode accumulator update.

    Returns ``(reward, done, red_goal, blue_goal, boundary, timeout, nonfinite)``.
    """

    # 1. Pack contiguous per-robot PhysX root transforms/velocities into [N, 4, *].
    t_all = torch.stack((t0, t1, t2, t3), dim=1)  # [N, 4, 7] xyzw
    v_all = torch.stack((v0, v1, v2, v3), dim=1)  # [N, 4, 6]
    after_pos_w = t_all[..., :3]
    # Convert PhysX xyzw -> wxyz
    after_quat_w = torch.cat((t_all[..., 6:7], t_all[..., 3:6]), dim=-1)
    root_pos_w.copy_(after_pos_w)
    root_quat_w.copy_(after_quat_w)
    root_lin_vel_w.copy_(v_all[..., :3])
    root_ang_vel_w.copy_(v_all[..., 3:6])
    b_pos = bt[:, :3]
    ball_pos_w.copy_(b_pos)
    ball_vel_w.copy_(bv[:, :3])

    # 2. Local coordinates & termination.
    after_xy = after_pos_w[..., :2] - origins[:, None, :2]
    after_height = after_pos_w[..., 2] - origins[:, None, 2]
    after_up = 2.0 * (after_quat_w[..., 0].square() + after_quat_w[..., 3].square()) - 1.0
    ball_xy = b_pos[:, :2] - origins[:, :2]

    travel_delta = torch.hypot(after_xy[..., 0] - before_xy[..., 0], after_xy[..., 1] - before_xy[..., 1])
    base_fsq = base_max_force_sq_4n.transpose(0, 1)  # [N, 4]
    down = base_fsq > (BASE_FALL_FORCE_THRESHOLD_N * BASE_FALL_FORCE_THRESHOLD_N)
    prev_touched = ep_bool[:, 0, :]
    prev_down = ep_bool[:, 1, :]
    prev_on_floor = ep_bool[:, 2, :]
    prev_touching = ep_bool[:, 3, :]
    prev_contact_time = ep_f32[:, 3, :]

    falls_delta = (down & ~prev_down).to(torch.long)

    in_mouth = ball_xy[:, 1].abs() <= TERMINAL_GOAL_HALF_WIDTH_M
    red_x = red_goal_side.to(ball_xy.dtype) * ball_xy[:, 0]
    boundary = (
        (ball_xy[:, 1].abs() > BALL_SIDE_BOUNDARY_M)
        | ((ball_xy[:, 0].abs() > GOAL_CENTER_X_M) & ~in_mouth)
        | (after_xy[..., 0].abs() > ROBOT_ARENA_HALF_LENGTH_M).any(dim=1)
        | (after_xy[..., 1].abs() > ROBOT_ARENA_HALF_WIDTH_M).any(dim=1)
    )
    red_goal = (red_x >= GOAL_CENTER_X_M) & in_mouth & ~boundary
    blue_goal = (red_x <= -GOAL_CENTER_X_M) & in_mouth & ~boundary
    timeout = (episode_length >= max_episode_length) & ~(red_goal | blue_goal | boundary)
    done = red_goal | blue_goal | boundary | timeout

    # 3. Potential-based shaping & goal reward.
    side = torch.where(is_red[None, :], red_goal_side[:, None], -red_goal_side[:, None]).to(after_xy.dtype)
    goal_x = side * GOAL_CENTER_X_M
    phi_before = (
        -w_ball_goal * torch.hypot(before_ball_xy[:, None, 0] - goal_x, before_ball_xy[:, None, 1])
        - w_robot_ball * torch.hypot(before_ball_xy[:, None, 0] - before_xy[..., 0], before_ball_xy[:, None, 1] - before_xy[..., 1])
        - w_base_height * (before_height - nominal_height).abs()
        - w_upright * (1.0 - before_up)
    )
    phi_after = (
        -w_ball_goal * torch.hypot(ball_xy[:, None, 0] - goal_x, ball_xy[:, None, 1])
        - w_robot_ball * torch.hypot(ball_xy[:, None, 0] - after_xy[..., 0], ball_xy[:, None, 1] - after_xy[..., 1])
        - w_base_height * (after_height - nominal_height).abs()
        - w_upright * (1.0 - after_up)
    )
    keep = (~done).to(after_xy.dtype)[:, None]
    shaping = gamma * keep * phi_after - phi_before

    red_score = red_goal.to(after_xy.dtype) - blue_goal.to(after_xy.dtype)
    goal_reward = torch.where(is_red[None, :], red_score[:, None], -red_score[:, None])

    # 4. Floor & robot-robot contact charges.
    on_floor = low_floor | (after_up < FLOOR_TILT_UP_Z)
    touchdown = on_floor & ~prev_on_floor
    on_floor_f = on_floor.to(after_xy.dtype)
    touchdown_charge = floor_contact_penalty * touchdown.to(after_xy.dtype)
    floor_time_charge = floor_contact_penalty_per_second * step_dt * on_floor_f
    floor_charge = touchdown_charge + floor_time_charge

    touching = touching_mate | touching_opp
    touch_delta = (touching & ~prev_touching).to(torch.long)
    if robot_contact_penalty_per_second > 0.0:
        if math.isfinite(robot_contact_doubling_seconds):
            rate = robot_contact_penalty_per_second * torch.exp2(prev_contact_time / robot_contact_doubling_seconds)
        else:
            rate = torch.full_like(prev_contact_time, robot_contact_penalty_per_second)
        contact_charge = step_dt * touching.to(after_xy.dtype) * rate.clamp(max=ROBOT_CONTACT_MAX_PENALTY_PER_SECOND)
    else:
        contact_charge = torch.zeros_like(prev_contact_time)
    new_contact_time = (prev_contact_time + torch.where(touching, step_dt, -step_dt)).clamp(min=0.0)

    reward = goal_reward + shaping - floor_charge - contact_charge
    nonfinite = ~torch.isfinite(reward).all()

    action_diff = last_action - prev_action
    motion_delta = step_dt * (
        TORQUE_WEIGHT * applied_torque.square().sum(dim=-1)
        + JOINT_ACCELERATION_WEIGHT * joint_acc.square().sum(dim=-1)
        + ACTION_RATE_WEIGHT * action_diff.square().sum(dim=-1)
    )
    discount = (gamma ** (episode_length - 1).to(after_xy.dtype))[:, None]

    # 5. Functional whole-tensor in-place updates (no slice aliasing for Inductor).
    new_ep_bool = torch.stack((prev_touched | near_ball, down, on_floor, touching), dim=1)
    new_ep_i64 = torch.stack(
        (
            ep_i64[:, 0, :] + falls_delta,
            ep_i64[:, 1, :] + touchdown.to(torch.long),
            ep_i64[:, 2, :] + touch_delta,
        ),
        dim=1,
    )
    new_ep_f32 = torch.stack(
        (
            ep_f32[:, 0, :] + shaping,
            ep_f32[:, 1, :] + motion_delta,
            ep_f32[:, 2, :] + step_dt * on_floor_f,
            new_contact_time,
            ep_f32[:, 4, :] + step_dt * touching_mate.to(after_xy.dtype),
            ep_f32[:, 5, :] + step_dt * touching_opp.to(after_xy.dtype),
            ep_f32[:, 6, :] + travel_delta,
            ep_f32[:, 7, :] + discount * goal_reward,
            ep_f32[:, 8, :] + discount * shaping,
            ep_f32[:, 9, :] + discount * touchdown_charge,
            ep_f32[:, 10, :] + discount * floor_time_charge,
            ep_f32[:, 11, :] + discount * contact_charge,
        ),
        dim=1,
    )
    ep_bool.copy_(new_ep_bool)
    ep_i64.copy_(new_ep_i64)
    ep_f32.copy_(new_ep_f32)

    return reward, done, red_goal, blue_goal, boundary, timeout, nonfinite


# ----------------------------------- fast progressive NumPy CPU ADR sampler
_ROBOT_TEAM_NP = np.asarray(ROBOT_TEAM, dtype=np.int64)
_LIMIT_NP = np.asarray(ROBOT_FIELD_LIMIT_XY, dtype=np.float32)
_BALL_LIMIT_NP = np.asarray(BALL_FIELD_LIMIT_XY, dtype=np.float32) - np.float32(0.3)
_EYE4_NP = np.eye(NUM_ROBOTS, dtype=np.float32) * np.float32(1.0e6)
_FALLBACK_ROBOT_NP = np.asarray(
    [[-1.5, 1.0], [-1.5, -1.0], [1.5, 1.0], [1.5, -1.0]], dtype=np.float32
)
_STARTS_NP = np.asarray([p.start for p in PARAMETERS], dtype=np.float32)
_DEG2RAD_F32 = np.float32(math.pi / 180.0)
_PI_F32 = np.float32(math.pi)
_SEP_SQ_F32 = np.float32(ROBOT_SEPARATION_M * ROBOT_SEPARATION_M)
_CLR_SQ_F32 = np.float32(ROBOT_BALL_CLEARANCE_M * ROBOT_BALL_CLEARANCE_M)


def _start_is_legal_np(robot_xy: np.ndarray, ball_xy: np.ndarray) -> np.ndarray:
    robot_on = (np.abs(robot_xy[..., 0]) <= _LIMIT_NP[0]) & (np.abs(robot_xy[..., 1]) <= _LIMIT_NP[1])
    ball_on = (np.abs(ball_xy[:, 0]) <= BALL_FIELD_LIMIT_XY[0]) & (np.abs(ball_xy[:, 1]) <= BALL_FIELD_LIMIT_XY[1])
    diff = robot_xy[:, :, None, :] - robot_xy[:, None, :, :]
    pair_sq = np.sum(diff * diff, axis=-1) + _EYE4_NP[None, :, :]
    apart = pair_sq.reshape(robot_xy.shape[0], -1).min(axis=1) >= _SEP_SQ_F32
    bdiff = robot_xy - ball_xy[:, None, :]
    clear = np.sum(bdiff * bdiff, axis=-1).min(axis=1) >= _CLR_SQ_F32
    return robot_on.all(axis=1) & ball_on & apart & clear


def _reset_geometry_np(
    values: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    count = values.shape[0]
    ball_goal = values[:, 0]
    robot_ball = values[:, 1]
    facing = values[:, 2] * _DEG2RAD_F32
    bearing = values[:, 3] * _DEG2RAD_F32
    ball_angle = values[:, 4] * _DEG2RAD_F32

    signs = (rng.integers(0, 2, size=(4, count), dtype=np.int8).astype(np.float32) * 2.0) - 1.0
    goal_side = signs[0]
    lateral = signs[1] * ball_angle
    goal_x = goal_side * np.float32(GOAL_CENTER_X_M)
    ball_x = goal_x - goal_side * ball_goal * np.cos(lateral)
    ball_y = ball_goal * np.sin(lateral)
    behind = np.arctan2(ball_y, ball_x - goal_x)
    around = behind + signs[2] * bearing
    robot_x = ball_x + robot_ball * np.cos(around)
    robot_y = ball_y + robot_ball * np.sin(around)
    to_ball = np.arctan2(ball_y - robot_y, ball_x - robot_x)
    yaw = to_ball + signs[3] * facing
    yaw = np.arctan2(np.sin(yaw), np.cos(yaw))
    legal = (
        (np.abs(robot_x) <= ROBOT_FIELD_LIMIT_XY[0])
        & (np.abs(robot_y) <= ROBOT_FIELD_LIMIT_XY[1])
        & (np.abs(ball_x) <= BALL_FIELD_LIMIT_XY[0])
        & (np.abs(ball_y) <= BALL_FIELD_LIMIT_XY[1])
    )
    return (
        np.stack((robot_x, robot_y), axis=1),
        yaw,
        np.stack((ball_x, ball_y), axis=1),
        goal_side.astype(np.int64),
        legal,
    )


def _team_starts_np(
    values: np.ndarray,
    lead: np.ndarray,
    rng: np.random.Generator,
    *,
    placement: str,
    shared_range: np.ndarray | None,
    lane_guard: bool,
    defense: np.ndarray | None,
    other_candidates: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    count = values.shape[0]
    single_xy, single_yaw, ball, single_side, legal = _reset_geometry_np(values[:, :OTHERS], rng)
    rows = np.arange(count)
    robot = np.zeros((count, NUM_ROBOTS, 2), dtype=np.float32)
    yaw = rng.uniform(-_PI_F32, _PI_F32, size=(count, NUM_ROBOTS)).astype(np.float32)
    placed = np.zeros((count, NUM_ROBOTS), dtype=np.bool_)
    if placement == "uniform":
        legal = (np.abs(ball[:, 0]) <= BALL_FIELD_LIMIT_XY[0]) & (np.abs(ball[:, 1]) <= BALL_FIELD_LIMIT_XY[1])
    else:
        robot[rows, lead] = single_xy
        yaw[rows, lead] = single_yaw
        placed[rows, lead] = True

    lead_team = _ROBOT_TEAM_NP[lead]
    attack_side = single_side.astype(np.float32)

    if defense is not None and bool(defense.any()):
        goal = np.stack((attack_side * np.float32(GOAL_CENTER_X_M), np.zeros_like(attack_side)), axis=1)
        bg = ball - goal
        bnorm = np.maximum(np.sqrt(np.sum(bg * bg, axis=1, keepdims=True)), np.float32(1.0e-9))
        unit = bg / bnorm
        defending_team = 1 - lead_team
        radius = values[:, DEFENSE]
        for order, along in enumerate(DEFENDER_SPOTS_M):
            slot_of_row = 2 * defending_team + order
            spot = np.clip(goal + np.float32(along) * unit, -_LIMIT_NP, _LIMIT_NP)
            around = rng.uniform(-_PI_F32, _PI_F32, size=(count, other_candidates)).astype(np.float32)
            candidate = spot[:, None, :] + radius[:, None, None] * np.stack((np.cos(around), np.sin(around)), axis=-1)
            on_field = (np.abs(candidate[..., 0]) <= _LIMIT_NP[0]) & (np.abs(candidate[..., 1]) <= _LIMIT_NP[1])
            tb = candidate - ball[:, None, :]
            to_ball_sq = np.sum(tb * tb, axis=-1)
            gd = robot[:, None, :, :] - candidate[:, :, None, :]
            gap_sq = np.where(placed[:, None, :], np.sum(gd * gd, axis=-1), np.float32(1.0e6))
            clear = defense[:, None] & on_field & (gap_sq.min(axis=2) >= _SEP_SQ_F32) & (to_ball_sq >= _CLR_SQ_F32)
            choice = clear.argmax(axis=1)
            found = clear.any(axis=1)
            if bool(found.any()):
                robot[rows[found], slot_of_row[found]] = candidate[found, choice[found]]
                placed[rows[found], slot_of_row[found]] = True
            legal &= found | ~defense

    for slot in range(NUM_ROBOTS):
        shape = (count, other_candidates)
        if placement == "shared":
            assert shared_range is not None
            low_s = np.maximum(shared_range[:, 0], np.float32(OTHER_FLOOR_M))
            high_s = np.maximum(shared_range[:, 1], np.float32(OTHER_BAND_M))
            u = rng.random(shape, dtype=np.float32)
            radius = low_s[:, None] + (high_s - low_s)[:, None] * u
            around = (rng.random(shape, dtype=np.float32) * np.float32(2.0 * math.pi)) - _PI_F32
            candidate = ball[:, None, :] + radius[..., None] * np.stack((np.cos(around), np.sin(around)), axis=-1)
            on_field = (np.abs(candidate[..., 0]) <= _LIMIT_NP[0]) & (np.abs(candidate[..., 1]) <= _LIMIT_NP[1])
        else:
            u = rng.random((count, other_candidates, 2), dtype=np.float32)
            candidate = (u * np.float32(2.0) - np.float32(1.0)) * _LIMIT_NP[None, None, :]
            on_field = np.ones(shape, dtype=np.bool_)
        tb = candidate - ball[:, None, :]
        to_ball_sq = np.sum(tb * tb, axis=-1)
        gd = robot[:, None, :, :] - candidate[:, :, None, :]
        gap_sq = np.where(placed[:, None, :], np.sum(gd * gd, axis=-1), np.float32(1.0e6))
        clear = on_field & (gap_sq.min(axis=2) >= _SEP_SQ_F32) & (to_ball_sq >= _CLR_SQ_F32)
        if placement == "minimum":
            far_enough = clear & (to_ball_sq >= (values[:, OTHERS, None] ** 2))
            farthest = np.where(clear, to_ball_sq, np.float32(-1.0)).argmax(axis=1)
            choice = np.where(far_enough.any(axis=1), far_enough.argmax(axis=1), farthest)
        else:
            if lane_guard:
                defender = ROBOT_TEAM[slot] != lead_team
                ahead = (candidate[..., 0] - ball[:, None, 0]) * attack_side[:, None] > 0.0
                clear &= ~(defender[:, None] & ahead)
            choice = clear.argmax(axis=1)
        free = ~placed[:, slot]
        found = clear.any(axis=1) & free
        if bool(found.any()):
            robot[found, slot] = candidate[found, choice[found]]
            placed[found, slot] = True
        legal &= found | ~free

    red_side = np.where(lead_team == RED, single_side, -single_side)
    return robot, yaw, ball, red_side, legal & _start_is_legal_np(robot, ball)


def _match_starts_np(
    count: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    u_r = rng.random((count, NUM_ROBOTS, 2), dtype=np.float32)
    robot = (u_r * np.float32(2.0) - np.float32(1.0)) * _LIMIT_NP[None, None, :]
    u_b = rng.random((count, 2), dtype=np.float32)
    ball = (u_b * np.float32(2.0) - np.float32(1.0)) * _BALL_LIMIT_NP[None, :]
    legal = _start_is_legal_np(robot, ball)
    for _ in range(4):
        if bool(legal.all()):
            break
        redo = np.flatnonzero(~legal)
        m = int(redo.size)
        c = 8
        cand_r = (rng.random((m * c, NUM_ROBOTS, 2), dtype=np.float32) * np.float32(2.0) - np.float32(1.0)) * _LIMIT_NP
        cand_b = (rng.random((m * c, 2), dtype=np.float32) * np.float32(2.0) - np.float32(1.0)) * _BALL_LIMIT_NP
        cand_ok = _start_is_legal_np(cand_r, cand_b).reshape(m, c)
        has_ok = cand_ok.any(axis=1)
        if bool(has_ok.any()):
            pick = cand_ok.argmax(axis=1)
            cand_r = cand_r.reshape(m, c, NUM_ROBOTS, 2)
            cand_b = cand_b.reshape(m, c, 2)
            idx = np.arange(m)
            robot[redo[has_ok]] = cand_r[idx[has_ok], pick[has_ok]]
            ball[redo[has_ok]] = cand_b[idx[has_ok], pick[has_ok]]
        legal[redo] = has_ok
    stuck = ~legal
    if bool(stuck.any()):
        robot[stuck] = _FALLBACK_ROBOT_NP
        ball[stuck] = 0.0
    yaw = (rng.random((count, NUM_ROBOTS), dtype=np.float32) * np.float32(2.0 * math.pi)) - _PI_F32
    side = rng.integers(0, 2, size=(count,), dtype=np.int64) * 2 - 1
    return robot, yaw, ball, side


class FastTeamADRSampler:
    """Pure-NumPy progressive float32 rejection start sampler backed by ``TeamADR``.

    Avoids both GPU host-sync stalls and PyTorch ATen/OpenMP dispatch overhead on
    small reset batches (~40 us/tick vs ~2.5 ms in PyTorch CPU or ~4.5 ms on GPU),
    while preserving exact ``TeamADR`` distributions, ranges, probes, and tags.
    """

    def __init__(self, adr: TeamADR, device: torch.device | str = "cpu", seed: int = 0) -> None:
        self.adr = adr
        self.device = torch.device(device)
        self.rng = np.random.default_rng(int(seed) + 918273)
        self.active_np = np.asarray(adr.active_knobs, dtype=np.int64)
        self.unused_np = np.ones(len(PARAMETERS), dtype=np.bool_)
        self.unused_np[self.active_np] = False
        self.eval_diffs_np = np.asarray(adr.eval_difficulties, dtype=np.float32)
        self.eval_diff_ranges_np = np.stack(
            [adr.difficulty_ranges(d).numpy().astype(np.float32) for d in adr.eval_difficulties],
            axis=0,
        )

    def _sample_raw_np(
        self, env_ids: torch.Tensor
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        adr = self.adr
        adr._open_gate_if_due()
        rng = self.rng
        ids = env_ids.detach().cpu().numpy().astype(np.int64, copy=False)
        count = int(ids.size)
        n_params = len(PARAMETERS)

        evaluation = ids >= adr.first_eval_env
        versus_best = (ids >= adr.first_versus_best_env) & ~evaluation
        kind = np.full((count,), SELFPLAY, dtype=np.int64)
        probe_draw = rng.random(count, dtype=np.float32) < adr.probe_share
        kind = np.where(versus_best, np.where(probe_draw, PROBE, MATCH), kind)
        kind = np.where(evaluation, EVAL, kind)

        opponent = np.full((count,), -1, dtype=np.int64)
        opponent = np.where(versus_best, adr.opponent_generation, opponent)
        opponent = np.where(evaluation, adr.eval_opponent, opponent)

        knob = self.active_np[rng.integers(0, len(self.active_np), size=(count,))]
        edge = rng.integers(0, 2, size=(count,), dtype=np.int64)

        defense = np.zeros(count, dtype=np.bool_)
        defense_probe = np.zeros(count, dtype=np.bool_)
        defense_on = adr.defense_active
        if defense_on:
            share_draw = rng.random(count, dtype=np.float32) < adr.defense_share
            defense = (kind == SELFPLAY) & share_draw
            dprobe_draw = rng.random(count, dtype=np.float32) < adr.probe_share
            defense_probe = defense & dprobe_draw
            knob = np.where(defense_probe, DEFENSE, knob)

        advantaged = rng.integers(0, 2, size=(count,), dtype=np.int64)
        advantaged = np.where(kind == PROBE, RED, advantaged)
        lead = 2 * advantaged + rng.integers(0, 2, size=(count,), dtype=np.int64)

        ranges_np = adr._ranges.numpy().astype(np.float32)
        rev_np = adr._revision.numpy().astype(np.int64, copy=False)
        low = np.broadcast_to(ranges_np[:, 0], (count, n_params)).copy()
        high = np.broadcast_to(ranges_np[:, 1], (count, n_params)).copy()
        low[:, self.unused_np] = _STARTS_NP[self.unused_np]
        high[:, self.unused_np] = _STARTS_NP[self.unused_np]

        if not adr.lead_done:
            knob.fill(adr.lead_stages[adr.lead_stage][0])
            held = np.ones(n_params, dtype=np.bool_)
            for idx, _ in adr.lead_stages[: adr.lead_stage + 1]:
                held[idx] = False
            low[:, held] = _STARTS_NP[held]
            high[:, held] = _STARTS_NP[held]

        if defense_on and bool(defense.any()):
            low[defense, DEFENSE] = ranges_np[DEFENSE, LOWER]
            high[defense, DEFENSE] = ranges_np[DEFENSE, UPPER]
            band = adr.scoring_band_high().numpy().astype(np.float32)
            mask = defense[:, None] & ~self.unused_np[None, :]
            high = np.where(mask, np.maximum(np.minimum(high, band[None, :]), low), high)
            ball_goal_idx = PARAMETER_INDEX["ball_goal_distance_m"]
            low[defense, ball_goal_idx] = np.maximum(low[defense, ball_goal_idx], np.float32(DEFENSE_MIN_BALL_GOAL_M))
            high[defense, ball_goal_idx] = np.maximum(
                high[defense, ball_goal_idx], np.float32(DEFENSE_TRIGGER_BALL_GOAL_M)
            )

        difficulty = np.full((count,), -1.0, dtype=np.float32)
        eval_mask = kind == EVAL
        if bool(eval_mask.any()):
            eval_rows = np.flatnonzero(eval_mask)
            choice = rng.integers(0, len(self.eval_diffs_np), size=(eval_rows.size,))
            difficulty[eval_rows] = self.eval_diffs_np[choice]
            fixed = self.eval_diff_ranges_np[choice]
            low[eval_rows] = fixed[:, :, 0]
            high[eval_rows] = fixed[:, :, 1]

        probe_mask = (kind == PROBE) | defense_probe
        revision = np.full((count,), -1, dtype=np.int64)
        if bool(probe_mask.any()):
            probe_rows = np.flatnonzero(probe_mask)
            pinned = ranges_np[knob[probe_rows], edge[probe_rows]]
            low[probe_rows, knob[probe_rows]] = pinned
            high[probe_rows, knob[probe_rows]] = pinned
            revision[probe_rows] = rev_np[knob[probe_rows], edge[probe_rows]]

        values = np.zeros((count, n_params), dtype=np.float32)
        robot = np.zeros((count, NUM_ROBOTS, 2), dtype=np.float32)
        yaw = np.zeros((count, NUM_ROBOTS), dtype=np.float32)
        ball = np.zeros((count, 2), dtype=np.float32)
        red_side = np.ones((count,), dtype=np.int64)
        fits = np.zeros((count,), dtype=np.bool_)

        robot_ball_idx = PARAMETER_INDEX["robot_ball_distance_m"]
        lane_guard = bool(adr._ranges[robot_ball_idx, UPPER] < LANE_GUARD_UNTIL_M)
        symmetric_kind = kind == MATCH

        for group_mask, placement, is_eval in (
            (eval_mask, "minimum", True),
            ((~eval_mask) & (~symmetric_kind), adr.placement, False),
        ):
            remaining = np.flatnonzero(group_mask)
            if remaining.size == 0:
                continue
            extra_retries = int(getattr(adr, "placement_retries", 0)) if not is_eval else 0
            stages = ((2, 4), (6, 12), (24, 32)) + ((32, 32),) * extra_retries
            for copies, other_cands in stages:
                m = int(remaining.size)
                if m == 0:
                    break
                r_low = np.repeat(low[remaining], copies, axis=0)
                r_high = np.repeat(high[remaining], copies, axis=0)
                drawn = r_low + (r_high - r_low) * rng.random((m * copies, n_params), dtype=np.float32)
                placed = _team_starts_np(
                    drawn,
                    np.repeat(lead[remaining], copies),
                    rng,
                    placement=placement,
                    shared_range=np.stack((r_low[:, robot_ball_idx], r_high[:, robot_ball_idx]), axis=1),
                    lane_guard=lane_guard,
                    defense=np.repeat(defense[remaining], copies) if defense_on else None,
                    other_candidates=other_cands,
                )
                row_fits = placed[4].reshape(m, copies)
                ok = row_fits.any(axis=1)
                if bool(ok.any()):
                    ok_idx = np.flatnonzero(ok)
                    pick = ok_idx * copies + row_fits[ok_idx].argmax(axis=1)
                    dest = remaining[ok_idx]
                    values[dest] = drawn[pick]
                    robot[dest] = placed[0][pick]
                    yaw[dest] = placed[1][pick]
                    ball[dest] = placed[2][pick]
                    red_side[dest] = placed[3][pick]
                    fits[dest] = True
                remaining = remaining[~ok]

        no_value = (~eval_mask)[:, None] & self.unused_np[None, :]
        if defense_on:
            no_value[defense, DEFENSE] = False
        values[no_value] = np.nan

        legal = fits | symmetric_kind
        stuck_probe = ~legal & (kind == PROBE)
        stuck = stuck_probe | (~legal & defense_probe)
        if bool(stuck.any()):
            stuck_rows = np.flatnonzero(stuck)
            for index, side_val, pinned_rev in zip(
                knob[stuck_rows].tolist(),
                edge[stuck_rows].tolist(),
                revision[stuck_rows].tolist(),
            ):
                adr._period_unplaced[index, side_val] += 1
                if adr._is_current(index, side_val, pinned_rev):
                    adr._add_probe_result(index, side_val, success=False)

        symmetric = ~legal | symmetric_kind
        kind[stuck_probe] = MATCH
        defense &= ~symmetric
        defense_probe &= ~symmetric
        if bool(symmetric.any()):
            sym_rows = np.flatnonzero(symmetric)
            r_m, y_m, b_m, s_m = _match_starts_np(int(sym_rows.size), rng)
            robot[sym_rows] = r_m
            yaw[sym_rows] = y_m
            ball[sym_rows] = b_m
            red_side[sym_rows] = s_m
            values[sym_rows] = np.nan
            advantaged[sym_rows] = -1
            lead[sym_rows] = -1

        not_probe = (kind != PROBE) & ~defense_probe
        knob[not_probe] = -1
        edge[not_probe] = -1
        revision[not_probe] = -1
        yaw = np.arctan2(np.sin(yaw), np.cos(yaw)).astype(np.float32, copy=False)
        return (
            robot,
            yaw,
            ball,
            red_side,
            kind,
            advantaged,
            lead,
            knob,
            edge,
            revision,
            values,
            opponent,
            difficulty,
            defense,
        )

    def __call__(self, env_ids: torch.Tensor) -> TeamStart:
        (
            robot,
            yaw,
            ball,
            red_side,
            kind,
            advantaged,
            lead,
            knob,
            edge,
            revision,
            values,
            opponent,
            difficulty,
            defense,
        ) = self._sample_raw_np(env_ids)
        dev = self.device
        return TeamStart(
            robot_xy=torch.from_numpy(robot).to(dev),
            robot_yaw=torch.from_numpy(yaw).to(dev),
            ball_xy=torch.from_numpy(ball).to(dev),
            red_goal_side=torch.from_numpy(red_side).to(dev),
            tags={
                "kind": torch.from_numpy(kind).to(dev),
                "advantaged_team": torch.from_numpy(advantaged).to(dev),
                "lead_robot": torch.from_numpy(lead).to(dev),
                "probe_knob": torch.from_numpy(knob).to(dev),
                "probe_edge": torch.from_numpy(edge).to(dev),
                "probe_revision": torch.from_numpy(revision).to(dev),
                "knob_values": torch.from_numpy(values).to(dev),
                "opponent": torch.from_numpy(opponent).to(dev),
                "eval_difficulty": torch.from_numpy(difficulty).to(dev),
                "defense": torch.from_numpy(defense).to(dev),
            },
        )

    def sample_packed(self, env_ids: torch.Tensor, *, pin_memory: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Pack the entire start + tags into 2 contiguous tensors ``(f32_pack, i64_pack)``."""

        (
            robot,
            yaw,
            ball,
            red_side,
            kind,
            advantaged,
            lead,
            knob,
            edge,
            revision,
            values,
            opponent,
            difficulty,
            defense,
        ) = self._sample_raw_np(env_ids)
        m = int(robot.shape[0])
        f32_np = np.empty((m, 14 + values.shape[1] + 1), dtype=np.float32)
        f32_np[:, 0:8] = robot.reshape(m, 8)
        f32_np[:, 8:12] = yaw
        f32_np[:, 12:14] = ball
        f32_np[:, 14 : 14 + values.shape[1]] = values
        f32_np[:, -1] = difficulty
        i64_np = np.empty((m, 9), dtype=np.int64)
        i64_np[:, 0] = red_side
        i64_np[:, 1] = kind
        i64_np[:, 2] = advantaged
        i64_np[:, 3] = lead
        i64_np[:, 4] = knob
        i64_np[:, 5] = edge
        i64_np[:, 6] = revision
        i64_np[:, 7] = opponent
        i64_np[:, 8] = defense.astype(np.int64)
        f32 = torch.from_numpy(f32_np)
        i64 = torch.from_numpy(i64_np)
        if pin_memory and self.device.type == "cpu":
            f32 = f32.pin_memory()
            i64 = i64.pin_memory()
        return f32, i64


FastCPUADRSampler = FastTeamADRSampler
