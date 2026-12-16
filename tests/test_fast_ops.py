"""Numerical equivalence tests for ``robot_soccer.fast_ops`` and fast PPO."""

from __future__ import annotations

import math
import unittest

import torch

from robot_soccer.config import FieldGeometry
from robot_soccer.contact import ROBOT_BODY_NAMES
from robot_soccer.fast_ops import (
    PROPRIO_NOISE_SCALE_33,
    FastCPUADRSampler,
    FastTeamADRSampler,
    build_go2_capsule_tables,
    compute_capsule_touching_eager,
    compute_post_step_eager,
    compute_post_step_fused_eager,
    compute_team_observation_eager,
    dc_motor_position_effort_4_eager,
    dc_motor_position_effort_eager,
    dc_motor_velocity_effort_4_eager,
    dc_motor_velocity_effort_eager,
    link_contact_radii,
    link_geometry_signals,
    update_base_max_force_sq_4_eager,
)
from robot_soccer.observations import build_entity_observation, world_to_body, yaw_from_quaternion_wxyz
from robot_soccer.regularized_ppo import _ppo_loss_core, _update_adaptive_lr_gpu, gaussian_kl, magnet_kl
from robot_soccer.shaping import PotentialShaping, ShapingState, ShapingWeights
from robot_soccer.task_limits import GOAL_CENTER_X_M
from robot_soccer.team_adr import NUM_ROBOTS, PARAMETERS, ROBOT_TEAM, TeamADR, start_is_legal
from robot_soccer.team_env import (
    FLOOR_LINK_HEIGHT_M,
    LEDGER,
    OBSERVATION_LIMIT,
    OUTCOMES,
    TEAM_OBSERVATION_DIM,
    _packed_batches_to_cpu,
)


def _ref_quat_rotate_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    q_w = q[..., 0]
    q_vec = q[..., 1:]
    a = v * (2.0 * q_w**2 - 1.0).unsqueeze(-1)
    b = torch.cross(q_vec, v, dim=-1) * q_w.unsqueeze(-1) * 2.0
    c = q_vec * torch.sum(q_vec * v, dim=-1, keepdim=True) * 2.0
    return a - b + c


class FastOpsEquivalenceTest(unittest.TestCase):
    def test_dc_motor_matches_reference(self) -> None:
        g = torch.Generator().manual_seed(7)
        q = torch.randn(32, 12, generator=g)
        dq = torch.randn(32, 12, generator=g) * 15.0
        q_def = torch.randn(32, 12, generator=g) * 0.5
        dq_tgt = torch.randn(32, 12, generator=g) * 6.0
        kp, kd, sat, emax, vlim = 25.0, 1.0, 23.5, 23.5, 30.0

        # Velocity control reference
        raw_v = kp * (q_def - q) + kd * (dq_tgt - dq)
        hi = torch.clip(sat * (1.0 - dq / vlim), min=0.0, max=emax)
        lo = torch.clip(sat * (-1.0 - dq / vlim), min=-emax, max=0.0)
        ref_v = torch.clip(raw_v, min=lo, max=hi)
        got_v = dc_motor_velocity_effort_eager(q, dq, q_def, dq_tgt, kp, kd, sat, emax, vlim)
        torch.testing.assert_close(got_v, ref_v, atol=1e-5, rtol=1e-5)

        # 4-robot velocity control matches 1-robot exactly
        e4 = dc_motor_velocity_effort_4_eager(
            q, dq, q, dq, q, dq, q, dq, q_def, q_def, q_def, q_def, dq_tgt, dq_tgt, dq_tgt, dq_tgt,
            kp, kd, sat, emax, vlim,
        )
        for e in e4:
            torch.testing.assert_close(e, ref_v, atol=1e-5, rtol=1e-5)

        # Position control reference
        q_tgt = q_def + 0.25 * torch.randn(32, 12, generator=g)
        raw_p = kp * (q_tgt - q) + 0.5 * (0.0 - dq)
        ref_p = torch.clip(raw_p, min=lo, max=hi)
        got_p = dc_motor_position_effort_eager(q, dq, q_tgt, kp, 0.5, sat, emax, vlim)
        torch.testing.assert_close(got_p, ref_p, atol=1e-5, rtol=1e-5)
        e4p = dc_motor_position_effort_4_eager(
            q, dq, q, dq, q, dq, q, dq, q_tgt, q_tgt, q_tgt, q_tgt, kp, 0.5, sat, emax, vlim
        )
        for e in e4p:
            torch.testing.assert_close(e, ref_p, atol=1e-5, rtol=1e-5)

    def test_base_max_force_sq_4(self) -> None:
        g = torch.Generator().manual_seed(19)
        cur = torch.zeros(4, 16)
        f = [torch.randn(16, 3, generator=g) * 10.0 for _ in range(4)]
        update_base_max_force_sq_4_eager(cur, f[0], f[1], f[2], f[3])
        ref = torch.stack([(x * x).sum(dim=-1) for x in f], dim=0)
        torch.testing.assert_close(cur, ref, atol=1e-5, rtol=1e-5)

    def test_observation_matches_reference(self) -> None:
        g = torch.Generator().manual_seed(42)
        n = 16
        origins = torch.randn(n, 3, generator=g) * 5.0
        root_pos = origins[:, None, :] + torch.cat(
            (torch.randn(n, 4, 2, generator=g) * 1.5, torch.full((n, 4, 1), 0.3)), dim=-1
        )
        raw_q = torch.randn(n, 4, 4, generator=g)
        root_quat = raw_q / torch.linalg.vector_norm(raw_q, dim=-1, keepdim=True)
        root_lin_vel = torch.randn(n, 4, 3, generator=g)
        root_ang_vel = torch.randn(n, 4, 3, generator=g)
        joint_pos = torch.randn(n, 4, 12, generator=g)
        default_q = torch.randn(n, 4, 12, generator=g) * 0.2
        joint_vel = torch.randn(n, 4, 12, generator=g)
        last_action = torch.randn(n, 4, 12, generator=g)
        ball_pos = origins + torch.cat((torch.randn(n, 2, generator=g) * 1.5, torch.full((n, 1), 0.11)), dim=-1)
        ball_vel = torch.randn(n, 3, generator=g)
        red_side = torch.randint(0, 2, (n,), generator=g) * 2 - 1
        ep_len = torch.randint(0, 1000, (n,), generator=g)
        touched = torch.rand(n, 4, generator=g) > 0.5
        geom = FieldGeometry()
        max_len = 1000

        team = torch.tensor(ROBOT_TEAM)
        is_red = team == 0
        teammate = torch.tensor([1, 0, 3, 2])
        opponents = torch.tensor([[2, 3], [2, 3], [0, 1], [0, 1]])
        opp0 = torch.tensor([2, 2, 0, 0])
        opp1 = torch.tensor([3, 3, 1, 1])

        grav = torch.tensor([0.0, 0.0, -1.0]).expand(n, 4, 3)
        lin_b = _ref_quat_rotate_inverse(root_quat, root_lin_vel)
        ang_b = _ref_quat_rotate_inverse(root_quat, root_ang_vel)
        proj_g = _ref_quat_rotate_inverse(root_quat, grav)
        proprio = torch.cat(
            (lin_b, ang_b, proj_g, torch.zeros(n, 4, 3), joint_pos - default_q, joint_vel, last_action),
            dim=-1,
        )
        yaw = yaw_from_quaternion_wxyz(root_quat.reshape(-1, 4)).reshape(n, 4)
        opp_pos = root_pos[:, opponents]
        opp_vel = root_lin_vel[:, opponents]
        dist = torch.linalg.vector_norm(opp_pos[..., :2] - root_pos[:, :, None, :2], dim=-1)
        order = dist.argsort(dim=2)
        opp_pos = opp_pos.gather(2, order[..., None].expand(-1, -1, -1, 3))
        opp_vel = opp_vel.gather(2, order[..., None].expand(-1, -1, -1, 3))
        side = torch.where(is_red[None, :], red_side[:, None], -red_side[:, None]).float()
        goal_xy_w = origins[:, None, :2] + torch.stack((side * geom.field_half_length, torch.zeros_like(side)), dim=-1)
        remaining = 1.0 - ep_len.float() / float(max_len)

        def per_robot(v: torch.Tensor) -> torch.Tensor:
            return v[:, None].expand(n, 4, *v.shape[1:]).reshape(n * 4, *v.shape[1:])

        single, _ = build_entity_observation(
            low_observation=proprio.reshape(-1, 48),
            robot_position_w=root_pos.reshape(-1, 3),
            robot_quaternion_wxyz=root_quat.reshape(-1, 4),
            ball_position_w=per_robot(ball_pos),
            ball_velocity_w=per_robot(ball_vel),
            goal_xy_w=goal_xy_w.reshape(-1, 2),
            env_origin_xy_w=per_robot(origins[:, :2]),
            time_remaining=per_robot(remaining),
            contact_seen=touched.reshape(-1),
            opponent_position_w=opp_pos[:, :, 0].reshape(-1, 3),
            opponent_velocity_w=opp_vel[:, :, 0].reshape(-1, 3),
            opponent_present=torch.ones(n * 4, dtype=torch.bool),
            geometry=geom,
        )
        flat_yaw = yaw.reshape(-1)
        own_xy = root_pos[..., :2].reshape(-1, 2)
        extra = torch.cat(
            (
                world_to_body(root_pos[:, teammate, :2].reshape(-1, 2) - own_xy, flat_yaw) / 5.0,
                world_to_body(root_lin_vel[:, teammate, :2].reshape(-1, 2), flat_yaw) / 3.0,
                world_to_body(opp_pos[:, :, 1, :2].reshape(-1, 2) - own_xy, flat_yaw) / 5.0,
                world_to_body(opp_vel[:, :, 1, :2].reshape(-1, 2), flat_yaw) / 3.0,
            ),
            dim=1,
        )
        ref_obs = torch.cat((single, extra), dim=1).reshape(n, 4, TEAM_OBSERVATION_DIM).clamp(-OBSERVATION_LIMIT, OBSERVATION_LIMIT)

        got_obs, clips, nonfinite, r_xy, r_h, r_up, b_xy = compute_team_observation_eager(
            root_pos, root_quat, root_lin_vel, root_ang_vel,
            joint_pos, joint_vel, default_q, last_action,
            ball_pos, ball_vel, origins, red_side, ep_len, touched,
            None, torch.tensor(PROPRIO_NOISE_SCALE_33),
            is_red, teammate, opp0, opp1,
            geom.field_half_length, geom.field_half_width, float(max_len),
        )
        self.assertFalse(bool(nonfinite))
        torch.testing.assert_close(got_obs, ref_obs, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(r_xy, root_pos[..., :2] - origins[:, None, :2], atol=1e-5, rtol=0)
        torch.testing.assert_close(r_h, root_pos[..., 2] - origins[:, None, 2], atol=1e-5, rtol=0)
        torch.testing.assert_close(r_up, -proj_g[..., 2], atol=1e-5, rtol=0)
        torch.testing.assert_close(b_xy, ball_pos[:, :2] - origins[:, :2], atol=1e-5, rtol=0)

    def test_post_step_and_fused_match_shaping_and_rewards(self) -> None:
        g = torch.Generator().manual_seed(9)
        n = 12
        origins = torch.zeros(n, 3)
        before_xy = (torch.rand(n, 4, 2, generator=g) * 2.0 - 1.0) * 1.5
        before_h = torch.full((n, 4), 0.28)
        before_up = torch.ones(n, 4)
        before_ball = (torch.rand(n, 2, generator=g) * 2.0 - 1.0) * 1.5
        after_pos = torch.cat((before_xy + (torch.rand(n, 4, 2, generator=g) - 0.5) * 0.2, torch.full((n, 4, 1), 0.27)), dim=-1)
        after_quat = torch.zeros(n, 4, 4)
        after_quat[..., 0] = 1.0
        body_pos = after_pos[:, :, None, :].expand(n, 4, len(ROBOT_BODY_NAMES), 3).clone()
        ball_pos = torch.cat((before_ball + 0.05, torch.full((n, 1), 0.11)), dim=-1)
        red_side = torch.ones(n, dtype=torch.long)
        ball_pos[0, 0] = GOAL_CENTER_X_M + 0.05
        ball_pos[0, 1] = 0.0

        weights = ShapingWeights()
        shaping_mod = PotentialShaping(weights, gamma=0.9968)
        team = torch.tensor(ROBOT_TEAM)
        is_red = team == 0
        side = torch.where(is_red[None, :], red_side[:, None], -red_side[:, None]).float()
        goal_xy = torch.stack((side * GOAL_CENTER_X_M, torch.zeros_like(side)), dim=-1)
        done_ref = torch.zeros(n, dtype=torch.bool)
        done_ref[0] = True
        ref_shaping, _ = shaping_mod(
            ShapingState(before_xy.reshape(-1, 2), before_ball[:, None].expand(n, 4, 2).reshape(-1, 2), goal_xy.reshape(-1, 2), before_h.reshape(-1), before_up.reshape(-1)),
            ShapingState(after_pos[..., :2].reshape(-1, 2), ball_pos[:, None, :2].expand(n, 4, 2).reshape(-1, 2), goal_xy.reshape(-1, 2), after_pos[..., 2].reshape(-1), torch.ones(n * 4)),
            done_ref[:, None].expand(n, 4).reshape(-1),
        )
        ref_shaping = ref_shaping.reshape(n, 4)

        flh = torch.tensor([next((h for f, h in FLOOR_LINK_HEIGHT_M.items() if f in name), -math.inf) for name in ROBOT_BODY_NAMES])
        radii = link_contact_radii(list(ROBOT_BODY_NAMES), torch.device("cpu"))
        pm = torch.zeros(n, 4, dtype=torch.bool)
        po = torch.zeros(n, 4, dtype=torch.bool)
        po[1, 0] = True
        po[1, 2] = True
        out = compute_post_step_eager(
            before_xy, before_h, before_up, before_ball,
            after_pos, after_quat, body_pos, ball_pos, origins,
            torch.zeros(n, 4), torch.zeros(n, 4, 12), torch.zeros(n, 4, 12), torch.zeros(n, 4, 12),
            red_side, torch.ones(n, dtype=torch.long),
            torch.zeros(n, 4, dtype=torch.bool), torch.zeros(n, 4, dtype=torch.bool),
            torch.zeros(n, 4, dtype=torch.bool), torch.zeros(n, 4),
            is_red, flh, radii[:, None] + radii[None, :], pm, po,
            0.02, 1000, 0.9968,
            weights.ball_goal, weights.robot_ball, weights.base_height, weights.upright, weights.nominal_base_height_m,
            1.0, 1.0, 0.0, math.inf,
        )
        red_goal, done, got_shaping, reward = out[4], out[8], out[9], out[21]
        self.assertTrue(bool(red_goal[0]))
        self.assertTrue(bool(done[0]))
        torch.testing.assert_close(got_shaping, ref_shaping, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(reward[0], torch.tensor([1.0, 1.0, -1.0, -1.0]) + ref_shaping[0], atol=1e-5, rtol=1e-5)

        # Now verify compute_post_step_fused_eager matches compute_post_step_eager bit-for-bit
        t_xyzw = [torch.cat((after_pos[:, i], torch.zeros(n, 3), torch.ones(n, 1)), dim=-1) for i in range(4)]
        v_raw = [torch.zeros(n, 6) for _ in range(4)]
        bt = torch.cat((ball_pos, torch.zeros(n, 3), torch.ones(n, 1)), dim=-1)
        bv = torch.zeros(n, 6)
        root_pos_w = torch.zeros(n, 4, 3)
        root_quat_w = torch.zeros(n, 4, 4)
        root_lv = torch.zeros(n, 4, 3)
        root_av = torch.zeros(n, 4, 3)
        b_pos_w = torch.zeros(n, 3)
        b_vel_w = torch.zeros(n, 3)
        ep_f32 = torch.zeros(n, 12, 4)
        ep_i64 = torch.zeros(n, 3, 4, dtype=torch.long)
        ep_bool = torch.zeros(n, 4, 4, dtype=torch.bool)
        low_floor = (body_pos[..., 2] - origins[:, None, None, 2] < flh[None, None, :]).any(dim=2)
        rew_f, done_f, rg_f, bg_f, bnd_f, to_f, nf_f = compute_post_step_fused_eager(
            t_xyzw[0], t_xyzw[1], t_xyzw[2], t_xyzw[3],
            v_raw[0], v_raw[1], v_raw[2], v_raw[3],
            bt, bv,
            before_xy, before_h, before_up, before_ball,
            out[0], low_floor, pm, po,
            origins, torch.zeros(4, n),
            torch.zeros(n, 4, 12), torch.zeros(n, 4, 12), torch.zeros(n, 4, 12), torch.zeros(n, 4, 12),
            red_side, torch.ones(n, dtype=torch.long), is_red,
            root_pos_w, root_quat_w, root_lv, root_av, b_pos_w, b_vel_w,
            ep_f32, ep_i64, ep_bool,
            0.02, 1000, 0.9968,
            weights.ball_goal, weights.robot_ball, weights.base_height, weights.upright, weights.nominal_base_height_m,
            1.0, 1.0, 0.0, math.inf,
        )
        self.assertFalse(bool(nf_f))
        torch.testing.assert_close(rew_f, reward, atol=1e-6, rtol=1e-6)
        self.assertTrue(torch.equal(done_f, done))
        self.assertTrue(torch.equal(rg_f, red_goal))
        torch.testing.assert_close(ep_f32[:, 0, :], got_shaping, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(ep_f32[:, 5, :], 0.02 * po.float(), atol=1e-6, rtol=1e-6)
        self.assertTrue(torch.equal(ep_bool[:, 3, :], po))

    def test_capsule_geometry_triton_matches_eager(self) -> None:
        g = torch.Generator().manual_seed(123)
        n = 128
        num_links = len(ROBOT_BODY_NAMES)
        # Place robots in realistic 2v2 layouts with ~25% close/touching pairs
        bases = (torch.rand(n, 4, 3, generator=g) - 0.5) * 4.0
        bases[..., 2] = 0.30
        # Force first 32 envs to have close pairs (0, 1) and (0, 2)
        bases[:32, 1] = bases[:32, 0] + (torch.rand(32, 3, generator=g) - 0.5) * 0.45
        bases[:32, 2] = bases[:32, 0] + (torch.rand(32, 3, generator=g) - 0.5) * 0.65
        offsets = (torch.rand(n, 4, num_links, 3, generator=g) - 0.5) * 0.38
        offsets[:, :, 0, :] = 0.0
        body_pos = bases[:, :, None, :] + offsets
        lt = [torch.cat((body_pos[:, i], torch.zeros(n, num_links, 4)), dim=-1).contiguous() for i in range(4)]
        ball_pos = bases[:, 0] + (torch.rand(n, 3, generator=g) - 0.5) * 0.5
        origins = torch.zeros(n, 3)
        flh = torch.tensor(
            [next((h for f, h in FLOOR_LINK_HEIGHT_M.items() if f in name), -math.inf) for name in ROBOT_BODY_NAMES],
            dtype=torch.float32,
        )
        cap_a, cap_b, cap_r = build_go2_capsule_tables(list(ROBOT_BODY_NAMES), torch.device("cpu"))

        # Pure CPU eager reference
        ref_near = ((body_pos - ball_pos[:, None, None, :]).square().sum(dim=-1).amin(dim=-1)) <= (0.21 * 0.21)
        ref_low = (body_pos[..., 2] - origins[:, None, None, 2] < flh[None, None, :]).any(dim=2)
        ref_mate, ref_opp = compute_capsule_touching_eager(body_pos, cap_a, cap_b, cap_r, base_idx=0)
        self.assertTrue(bool(ref_mate.any()) and bool(ref_opp.any()))

        # Test link_geometry_signals on CPU
        near, low, mate, opp = link_geometry_signals(
            lt[0], lt[1], lt[2], lt[3], ball_pos, origins, flh, cap_a, cap_b, cap_r,
            base_idx=0, compute_robot_contacts=True,
            out_near=torch.zeros(n, 4, dtype=torch.bool),
            out_low=torch.zeros(n, 4, dtype=torch.bool),
            out_close=torch.zeros(n, dtype=torch.uint8),
            out_mate=torch.zeros(n, 4, dtype=torch.bool),
            out_opp=torch.zeros(n, 4, dtype=torch.bool),
        )
        self.assertTrue(torch.equal(near, ref_near))
        self.assertTrue(torch.equal(low, ref_low))
        self.assertTrue(torch.equal(mate, ref_mate))
        self.assertTrue(torch.equal(opp, ref_opp))

        # Test Triton path on CUDA if available
        if torch.cuda.is_available():
            dev = torch.device("cuda:0")
            lt_g = [x.to(dev) for x in lt]
            near_g, low_g, mate_g, opp_g = link_geometry_signals(
                lt_g[0], lt_g[1], lt_g[2], lt_g[3], ball_pos.to(dev), origins.to(dev), flh.to(dev),
                cap_a.to(dev), cap_b.to(dev), cap_r.to(dev),
                base_idx=0, compute_robot_contacts=True,
                out_near=torch.zeros(n, 4, dtype=torch.bool, device=dev),
                out_low=torch.zeros(n, 4, dtype=torch.bool, device=dev),
                out_close=torch.zeros(n, dtype=torch.uint8, device=dev),
                out_mate=torch.zeros(n, 4, dtype=torch.bool, device=dev),
                out_opp=torch.zeros(n, 4, dtype=torch.bool, device=dev),
            )
            self.assertTrue(torch.equal(near_g.cpu(), ref_near))
            self.assertTrue(torch.equal(low_g.cpu(), ref_low))
            self.assertTrue(torch.equal(mate_g.cpu(), ref_mate))
            self.assertTrue(torch.equal(opp_g.cpu(), ref_opp))

    def test_fast_ppo_loss_and_adaptive_lr_match_reference(self) -> None:
        g = torch.Generator().manual_seed(13)
        b, a = 64, 12
        mean = torch.randn(b, a, generator=g, requires_grad=True)
        std_p = torch.full((a,), 0.85, requires_grad=True)
        val = torch.randn(b, 1, generator=g, requires_grad=True)
        actions = torch.randn(b, a, generator=g)
        tval = torch.randn(b, 1, generator=g)
        adv = torch.randn(b, 1, generator=g)
        ret = torch.randn(b, 1, generator=g)
        old_mu = torch.randn(b, a, generator=g)
        old_sig = torch.full((b, a), 0.9)
        old_lp = torch.distributions.Normal(old_mu, old_sig).log_prob(actions).sum(dim=-1, keepdim=True)

        dist = torch.distributions.Normal(mean, std_p.expand_as(mean))
        lp = dist.log_prob(actions).sum(dim=-1)
        ent = dist.entropy().sum(dim=-1).mean()
        kl_ref = gaussian_kl(old_mu, old_sig, mean, std_p.expand_as(mean)).mean()
        ratio = torch.exp(lp - old_lp.squeeze(-1))
        s_ref = torch.max(-adv.squeeze(-1) * ratio, -adv.squeeze(-1) * torch.clamp(ratio, 0.829, 1.171)).mean()
        vc = tval + (val - tval).clamp(-0.171, 0.171)
        v_ref = torch.max((val - ret).pow(2), (vc - ret).pow(2)).mean()
        pk_ref = gaussian_kl(mean, std_p.expand_as(mean), old_mu, old_sig).mean()
        mk_ref = magnet_kl(mean, std_p.expand_as(mean), 1.0).mean()
        loss_ref = s_ref + 1.0 * v_ref - 0.0 * ent + 0.1 * pk_ref + 0.02 * mk_ref

        # Verify both Python float and 0-D tensor magnet_coef match reference
        for mc in (0.02, torch.tensor(0.02)):
            loss_got, v_got, s_got, ent_got, pk_got, mk_got, kl_got = _ppo_loss_core(
                mean, std_p, val, actions, tval, adv, ret, old_lp, old_mu, old_sig,
                0.171, 1.0, 0.0, 0.1, mc, 1.0, True, False,
            )
            torch.testing.assert_close(loss_got, loss_ref, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(v_got, v_ref, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(s_got, s_ref, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(ent_got, ent, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(pk_got, pk_ref, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(mk_got, mk_ref, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(kl_got, kl_ref, atol=1e-5, rtol=1e-5)

        # Verify adaptive LR GPU tensor update
        lr_t = torch.tensor(1.0e-3)
        _update_adaptive_lr_gpu(lr_t, torch.tensor(0.03), 0.01)
        self.assertAlmostEqual(float(lr_t), 1.0e-3 / 1.5, places=7)
        _update_adaptive_lr_gpu(lr_t, torch.tensor(0.002), 0.01)
        self.assertAlmostEqual(float(lr_t), 1.0e-3, places=7)

    def test_fast_cpu_adr_sampler_and_packed_export(self) -> None:
        adr = TeamADR(num_envs=64, num_versus_best_envs=16, num_eval_envs=16, defense_share=0.25, seed=7)
        sampler = FastCPUADRSampler(adr, device="cpu", seed=7)
        ids = torch.arange(64)
        start = sampler(ids)
        self.assertEqual(tuple(start.robot_xy.shape), (64, NUM_ROBOTS, 2))
        self.assertEqual(tuple(start.robot_yaw.shape), (64, NUM_ROBOTS))
        self.assertEqual(tuple(start.ball_xy.shape), (64, 2))
        self.assertTrue(bool(start_is_legal(start.robot_xy.double(), start.ball_xy.double()).all()))

        f32, i64 = sampler.sample_packed(ids)
        self.assertEqual(tuple(f32.shape), (64, 14 + len(PARAMETERS) + 1))
        self.assertEqual(tuple(i64.shape), (64, 9))
        r_xy = f32[:, :8].view(64, NUM_ROBOTS, 2)
        b_xy = f32[:, 12:14]
        self.assertTrue(bool(start_is_legal(r_xy.double(), b_xy.double()).all()))

        # Verify _packed_batches_to_cpu unpacks all keys/shapes/outcomes cleanly
        outcomes_b = torch.zeros(4, 4, dtype=torch.bool)
        outcomes_b[0, 0] = True  # red_goal
        outcomes_b[1, 1] = True  # blue_goal
        outcomes_b[2, 2] = True  # boundary
        outcomes_b[3, 3] = True  # timeout
        packed = (
            torch.tensor([1, 2, 3, 4], dtype=torch.long),
            outcomes_b,
            torch.tensor([10, 20, 30, 40], dtype=torch.long),
            torch.ones(4, 12, 4),
            torch.ones(4, 3, 4, dtype=torch.long),
            torch.ones(4, 4, dtype=torch.bool),
            f32[:4, 14:],
            i64[:4, 1:8],
            i64[:4, 8].bool(),
        )
        ep = _packed_batches_to_cpu([packed])
        self.assertEqual(ep["outcome"].tolist(), [0, 1, 2, 3])
        self.assertEqual(ep["env_id"].tolist(), [1, 2, 3, 4])
        for name in LEDGER:
            self.assertEqual(tuple(ep[f"ledger_{name}"].shape), (4, 4))
        self.assertEqual(tuple(ep["knob_values"].shape), (4, len(PARAMETERS)))


if __name__ == "__main__":
    unittest.main()
