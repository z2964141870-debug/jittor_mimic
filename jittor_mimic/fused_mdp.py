"""Fused Single-Kernel Differentiable MDP Reward + Soft Termination + 690D Critic Features (`jt.code`).

Replaces ~130 lines of per-step Python/Jittor ops (`delta_R`, 14-body reference frame alignment,
geodesic `rot_angle_sq`, 10 dual-scale exponential rewards, uncheatable foot/dz/q tracking,
action slew & soft joint-limit penalties, soft termination, AND 690D `critic_features`) with
ONE CUDA / OpenMP CPU kernel for Forward and ONE kernel for Reverse-Mode Analytic Backward
across ALL 13 differentiable inputs `(p, R, v, w, q, qd, bp, bR, bv, bw, act, prev_act, goal_530)`.
"""

from __future__ import annotations

import jittor as jt
from jittor import Function


def _wrap_batch_kernel(name: str, body: str, b_expr: str = "in0_shape0") -> tuple[str, str]:
    cuda_src = (
        f"__global__ static void {name}(@ARGS_DEF) {{\n"
        f"    @PRECALC\n"
        f"    const int B = {b_expr};\n"
        f"    const int b = blockIdx.x * blockDim.x + threadIdx.x;\n"
        f"    if (b >= B) return;\n"
        f"{body}\n"
        f"}}\n"
        f"const int B = {b_expr};\n"
        f"const int threads = 128;\n"
        f"const int blocks = (B + threads - 1) / threads;\n"
        f"if (blocks > 0) {name}<<<blocks, threads>>>(@ARGS);\n"
    )
    cpu_src = (
        f"const int B = {b_expr};\n"
        f"#pragma omp parallel for schedule(static)\n"
        f"for (int b = 0; b < B; ++b) {{\n"
        f"{body}\n"
        f"}}\n"
    )
    return cuda_src, cpu_src


# cfg_vec[20] layout:
#  0: 1/body_pos_std_coarse^2   1: 1/body_pos_std_fine^2
#  2: 1/body_ori_std_coarse^2   3: 1/body_ori_std_fine^2
#  4: 1/body_linvel_std^2       5: 1/body_angvel_std^2
#  6: 1/root_z_std^2            7: 1/root_vxy_std^2       8: 1/root_ori_std^2
#  9: w_action_rate            10: w_slew_excess         11: slew_thresh
# 12: w_ank_qd                 13: w_feet_pos            14: w_foot_dz
# 15: w_q_track                16: w_joint_limit         17: ctrl_dt
# 18: term_height              19: term_tilt

_MDP_FWD_BODY = r"""
    // Inputs:
    //  0:p[B,3], 1:R[B,3,3], 2:v[B,3], 3:w[B,3], 4:q[B,22], 5:qd[B,22],
    //  6:bp[B,14,3], 7:bR[B,14,3,3], 8:bv[B,14,3], 9:bw[B,14,3],
    //  10:act[B,22], 11:prev_act[B,22], 12:goal_530[B,530],
    //  13:ref_p[B,3], 14:ref_R[B,3,3], 15:ref_v[B,3], 16:ref_q[B,22],
    //  17:ref_bp[B,14,3], 18:ref_bR[B,14,3,3], 19:ref_bv[B,14,3], 20:ref_bw[B,14,3],
    //  21:norm_ctx[B,30], 22:body_w[14], 23:soft_lo[22], 24:soft_hi[22], 25:cfg[20]
    // Outputs: 0:reward[B], 1:done[B], 2:cfeat[B,690]

    const int NB = in6_shape1;  // 14
    const int J  = in4_shape1;  // 22

    float px = @in0(b, 0), py = @in0(b, 1), pz = @in0(b, 2);
    float R[9], rR[9];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            R[r*3+c]  = @in1(b, r, c);
            rR[r*3+c] = @in14(b, r, c);
        }
    }
    float vx = @in2(b, 0), vy = @in2(b, 1), vz = @in2(b, 2);
    float wx = @in3(b, 0), wy = @in3(b, 1), wz = @in3(b, 2);
    float rpx = @in13(b, 0), rpy = @in13(b, 1), rpz = @in13(b, 2);

    // 1) delta_R = yaw_mat(R @ ref_R^T)
    float dfx = R[0]*rR[0] + R[1]*rR[1] + R[2]*rR[2];
    float dfy = R[3]*rR[0] + R[4]*rR[1] + R[5]*rR[2];
    float dinv = 1.0f / sqrtf(dfx*dfx + dfy*dfy + 1e-9f);
    float dc = dfx * dinv, ds = dfy * dinv;

    // 2) heading_t = yaw_mat(R)^T
    float hfx = R[0], hfy = R[3];
    float hinv = 1.0f / sqrtf(hfx*hfx + hfy*hfy + 1e-9f);
    float cy = hfx * hinv, sy = hfy * hinv;

    // 3) 14-body tracking errors + body_err in critic_feat[79..120]
    float e_pos = 0.0f, e_ori = 0.0f, e_lv = 0.0f, e_av = 0.0f;
    float e_feet = 0.0f;
    float sim_fz3 = 0.0f, sim_fz6 = 0.0f, ref_fz3 = 0.0f, ref_fz6 = 0.0f;

    for (int i = 0; i < NB; ++i) {
        float w_b = @in22(i);
        // ref_body_p = [px, py, rpz] + delta_R @ (ref_bp - ref_p)
        float dx0 = @in17(b, i, 0) - rpx;
        float dy0 = @in17(b, i, 1) - rpy;
        float dz0 = @in17(b, i, 2) - rpz;
        float rbp0 = px  + (dc * dx0 - ds * dy0);
        float rbp1 = py  + (ds * dx0 + dc * dy0);
        float rbp2 = rpz + dz0;

        float ep0 = rbp0 - @in6(b, i, 0);
        float ep1 = rbp1 - @in6(b, i, 1);
        float ep2 = rbp2 - @in6(b, i, 2);
        float d2p = ep0*ep0 + ep1*ep1 + ep2*ep2;
        e_pos += w_b * d2p;
        if (i == 3) { e_feet += 0.5f * d2p; sim_fz3 = @in6(b, i, 2); ref_fz3 = rbp2; }
        if (i == 6) { e_feet += 0.5f * d2p; sim_fz6 = @in6(b, i, 2); ref_fz6 = rbp2; }

        // body_err = H^T @ (ref_body_p - body_p) -> cfeat[79 + 3*i .. +2]
        @out2(b, 79 + 3*i + 0) = cy * ep0 + sy * ep1;
        @out2(b, 79 + 3*i + 1) = -sy * ep0 + cy * ep1;
        @out2(b, 79 + 3*i + 2) = ep2;

        // ref_body_R = delta_R @ ref_bR, trace(ref_body_R^T @ body_R)
        float tr = 0.0f;
        for (int c = 0; c < 3; ++c) {
            float rb0 = @in18(b, i, 0, c);
            float rb1 = @in18(b, i, 1, c);
            float rb2 = @in18(b, i, 2, c);
            float t0 = dc * rb0 - ds * rb1;
            float t1 = ds * rb0 + dc * rb1;
            tr += t0 * @in7(b, i, 0, c) + t1 * @in7(b, i, 1, c) + rb2 * @in7(b, i, 2, c);
        }
        float cos_v = fminf(fmaxf(0.5f * (tr - 1.0f), -1.0f + 1e-6f), 1.0f - 1e-6f);
        float ang = acosf(cos_v);
        e_ori += w_b * (ang * ang);

        // ref_body_v = delta_R @ ref_bv
        float rv0 = @in19(b, i, 0), rv1 = @in19(b, i, 1), rv2 = @in19(b, i, 2);
        float ev0 = (dc * rv0 - ds * rv1) - @in8(b, i, 0);
        float ev1 = (ds * rv0 + dc * rv1) - @in8(b, i, 1);
        float ev2 = rv2 - @in8(b, i, 2);
        e_lv += w_b * (ev0*ev0 + ev1*ev1 + ev2*ev2);

        // ref_body_w = delta_R @ ref_bw
        float rw0 = @in20(b, i, 0), rw1 = @in20(b, i, 1), rw2 = @in20(b, i, 2);
        float ew0 = (dc * rw0 - ds * rw1) - @in9(b, i, 0);
        float ew1 = (ds * rw0 + dc * rw1) - @in9(b, i, 1);
        float ew2 = rw2 - @in9(b, i, 2);
        e_av += w_b * (ew0*ew0 + ew1*ew1 + ew2*ew2);
    }

    // 4) Root tracking errors
    float e_rz = (rpz - pz) * (rpz - pz);
    float v_rob_hx = cy * vx + sy * vy;
    float v_rob_hy = -sy * vx + cy * vy;
    float rfx = rR[0], rfy = rR[3];
    float rinv = 1.0f / sqrtf(rfx*rfx + rfy*rfy + 1e-9f);
    float rcy = rfx * rinv, rsy = rfy * rinv;
    float rv_x = @in15(b, 0), rv_y = @in15(b, 1);
    float v_ref_hx = rcy * rv_x + rsy * rv_y;
    float v_ref_hy = -rsy * rv_x + rcy * rv_y;
    float e_rvxy = (v_ref_hx - v_rob_hx)*(v_ref_hx - v_rob_hx) + (v_ref_hy - v_rob_hy)*(v_ref_hy - v_rob_hy);

    float rtr = 0.0f;
    for (int k = 0; k < 9; ++k) rtr += rR[k] * R[k];
    float rcos = fminf(fmaxf(0.5f * (rtr - 1.0f), -1.0f + 1e-6f), 1.0f - 1e-6f);
    float rang = acosf(rcos);
    float e_rR = rang * rang;

    float r_pos = 0.55f * expf(-e_pos * @in25(0)) + 0.45f * expf(-e_pos * @in25(1));
    float r_ori = 0.55f * expf(-e_ori * @in25(2)) + 0.45f * expf(-e_ori * @in25(3));
    float r_lv  = expf(-e_lv * @in25(4));
    float r_av  = expf(-e_av * @in25(5));
    float r_rz  = 0.5f * expf(-e_rz * @in25(6));
    float r_vxy = 0.5f * expf(-e_rvxy * @in25(7));
    float r_rR  = 0.5f * expf(-e_rR * @in25(8));
    float tracking = r_pos + r_ori + r_lv + r_av + r_rz + r_vxy + r_rR;

    float w_feet = @in25(13), w_dz = @in25(14), w_q = @in25(15);
    if (w_feet > 0.0f) {
        tracking += w_feet * (0.50f * expf(-e_feet / (0.12f * 0.12f)) + 0.50f * expf(-e_feet / (0.045f * 0.045f)));
    }
    if (w_dz > 0.0f) {
        float ddz = (sim_fz3 - sim_fz6) - (ref_fz3 - ref_fz6);
        tracking += w_dz * expf(-(ddz * ddz) / (0.040f * 0.040f));
    }

    // 5) Joint & action terms + critic_feat q / qd / ref_q - q
    float e_q = 0.0f, act_rate = 0.0f, slew_ex = 0.0f, jlim = 0.0f;
    float slew_th = @in25(11);
    for (int j = 0; j < J; ++j) {
        float qj = @in4(b, j), qdj = @in5(b, j), rqj = @in16(b, j);
        float dq = rqj - qj;
        e_q += dq * dq;
        float da = @in10(b, j) - @in11(b, j);
        act_rate += da * da;
        float ex = fabsf(da) - slew_th;
        if (ex > 0.0f) slew_ex += ex * ex;
        float hi_ex = qj - @in24(j);
        float lo_ex = @in23(j) - qj;
        if (hi_ex > 0.0f) jlim += hi_ex;
        if (lo_ex > 0.0f) jlim += lo_ex;

        @out2(b, 13 + j) = qj;
        @out2(b, 13 + J + j) = qdj;
        @out2(b, 57 + j) = dq;
    }
    e_q /= (float)J;
    if (w_q > 0.0f) {
        tracking += w_q * expf(-e_q / (0.35f * 0.35f));
    }

    float ank_qd = @in5(b, 4)*@in5(b, 4) + @in5(b, 5)*@in5(b, 5) + @in5(b, 10)*@in5(b, 10) + @in5(b, 11)*@in5(b, 11);
    float rew = (tracking + @in25(9)*act_rate + @in25(10)*slew_ex + @in25(12)*ank_qd + @in25(16)*jlim) * @in25(17);
    @out0(b) = rew;

    // 6) Soft termination
    float e_h = fabsf(rpz - pz);
    float e_t = fabsf(rR[8] - R[8]);
    float sh = 1.0f / (1.0f + expf(-(e_h - @in25(18)) / 0.02f));
    float st = 1.0f / (1.0f + expf(-(e_t - @in25(19)) / 0.04f));
    @out1(b) = 1.0f - (1.0f - sh) * (1.0f - st);

    // 7) Remaining critic_feat[0..12], [121..129], [130..159], [160..689]
    @out2(b, 0)  = pz;
    @out2(b, 1)  = cy * R[0] + sy * R[3];
    @out2(b, 2)  = cy * R[1] + sy * R[4];
    @out2(b, 3)  = -sy * R[0] + cy * R[3];
    @out2(b, 4)  = -sy * R[1] + cy * R[4];
    @out2(b, 5)  = R[6];
    @out2(b, 6)  = R[7];
    @out2(b, 7)  = R[0]*vx + R[3]*vy + R[6]*vz;
    @out2(b, 8)  = R[1]*vx + R[4]*vy + R[7]*vz;
    @out2(b, 9)  = R[2]*vx + R[5]*vy + R[8]*vz;
    @out2(b, 10) = R[0]*wx + R[3]*wy + R[6]*wz;
    @out2(b, 11) = R[1]*wx + R[4]*wy + R[7]*wz;
    @out2(b, 12) = R[2]*wx + R[5]*wy + R[8]*wz;

    float rdx = rpx - px, rdy = rpy - py, rdz = rpz - pz;
    @out2(b, 121) = cy * rdx + sy * rdy;
    @out2(b, 122) = -sy * rdx + cy * rdy;
    @out2(b, 123) = rdz;

    // rel_rot = mat_to_6d(R^T @ ref_R)
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 2; ++c) {
            @out2(b, 124 + r*2 + c) = R[0*3+r]*rR[0*3+c] + R[1*3+r]*rR[1*3+c] + R[2*3+r]*rR[2*3+c];
        }
    }
    for (int c = 0; c < 30; ++c) @out2(b, 130 + c) = @in21(b, c);
    for (int g = 0; g < 530; ++g) @out2(b, 160 + g) = @in12(b, g);
"""


_MDP_BWD_BODY = r"""
    // Inputs:
    //  0:g_rew[B], 1:g_done[B], 2:g_cf[B,690],
    //  3:p[B,3], 4:R[B,3,3], 5:v[B,3], 6:w[B,3], 7:q[B,22], 8:qd[B,22],
    //  9:bp[B,14,3], 10:bR[B,14,3,3], 11:bv[B,14,3], 12:bw[B,14,3],
    //  13:act[B,22], 14:prev_act[B,22],
    //  15:ref_p[B,3], 16:ref_R[B,3,3], 17:ref_v[B,3], 18:ref_q[B,22],
    //  19:ref_bp[B,14,3], 20:ref_bR[B,14,3,3], 21:ref_bv[B,14,3], 22:ref_bw[B,14,3],
    //  23:body_w[14], 24:soft_lo[22], 25:soft_hi[22], 26:cfg[20]
    // Outputs:
    //  0:gp[B,3], 1:gR[B,3,3], 2:gv[B,3], 3:gw[B,3], 4:gq[B,22], 5:gqd[B,22],
    //  6:gbp[B,14,3], 7:gbR[B,14,3,3], 8:gbv[B,14,3], 9:gbw[B,14,3],
    //  10:gact[B,22], 11:gprev_act[B,22], 12:ggoal[B,530]

    const int NB = in9_shape1; // 14
    const int J  = in7_shape1; // 22

    float g_rew = @in0(b) * @in26(17); // scaled by ctrl_dt
    float g_done = @in1(b);

    float px = @in3(b, 0), py = @in3(b, 1), pz = @in3(b, 2);
    float R[9], rR[9];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            R[r*3+c]  = @in4(b, r, c);
            rR[r*3+c] = @in16(b, r, c);
        }
    }
    float vx = @in5(b, 0), vy = @in5(b, 1), vz = @in5(b, 2);
    float wx = @in6(b, 0), wy = @in6(b, 1), wz = @in6(b, 2);
    float rpx = @in15(b, 0), rpy = @in15(b, 1), rpz = @in15(b, 2);

    // Recompute delta_R and heading_t
    float dfx = R[0]*rR[0] + R[1]*rR[1] + R[2]*rR[2];
    float dfy = R[3]*rR[0] + R[4]*rR[1] + R[5]*rR[2];
    float dn2 = dfx*dfx + dfy*dfy + 1e-9f;
    float dinv = 1.0f / sqrtf(dn2);
    float dinv3 = dinv / dn2;
    float dc = dfx * dinv, ds = dfy * dinv;

    float hfx = R[0], hfy = R[3];
    float hn2 = hfx*hfx + hfy*hfy + 1e-9f;
    float hinv = 1.0f / sqrtf(hn2);
    float hinv3 = hinv / hn2;
    float cy = hfx * hinv, sy = hfy * hinv;

    // Pass 1: recompute scalar errors for exp derivatives
    float e_pos = 0.0f, e_ori = 0.0f, e_lv = 0.0f, e_av = 0.0f, e_feet = 0.0f;
    float sim_fz3 = 0.0f, sim_fz6 = 0.0f, ref_fz3 = 0.0f, ref_fz6 = 0.0f;
    float ep_all[14][3], ev_all[14][3], ew_all[14][3], dori_dtr[14];

    for (int i = 0; i < NB; ++i) {
        float w_b = @in23(i);
        float dx0 = @in19(b, i, 0) - rpx, dy0 = @in19(b, i, 1) - rpy, dz0 = @in19(b, i, 2) - rpz;
        float rbp0 = px + (dc * dx0 - ds * dy0);
        float rbp1 = py + (ds * dx0 + dc * dy0);
        float rbp2 = rpz + dz0;
        float ep0 = rbp0 - @in9(b, i, 0);
        float ep1 = rbp1 - @in9(b, i, 1);
        float ep2 = rbp2 - @in9(b, i, 2);
        ep_all[i][0] = ep0; ep_all[i][1] = ep1; ep_all[i][2] = ep2;
        float d2p = ep0*ep0 + ep1*ep1 + ep2*ep2;
        e_pos += w_b * d2p;
        if (i == 3) { e_feet += 0.5f * d2p; sim_fz3 = @in9(b, i, 2); ref_fz3 = rbp2; }
        if (i == 6) { e_feet += 0.5f * d2p; sim_fz6 = @in9(b, i, 2); ref_fz6 = rbp2; }

        float tr = 0.0f;
        for (int c = 0; c < 3; ++c) {
            float rb0 = @in20(b, i, 0, c), rb1 = @in20(b, i, 1, c), rb2 = @in20(b, i, 2, c);
            tr += (dc*rb0 - ds*rb1)*@in10(b, i, 0, c) + (ds*rb0 + dc*rb1)*@in10(b, i, 1, c) + rb2*@in10(b, i, 2, c);
        }
        float c_raw = 0.5f * (tr - 1.0f);
        float cos_v = fminf(fmaxf(c_raw, -1.0f + 1e-6f), 1.0f - 1e-6f);
        float ang = acosf(cos_v);
        e_ori += w_b * (ang * ang);
        dori_dtr[i] = (c_raw <= -1.0f + 1e-6f || c_raw >= 1.0f - 1e-6f) ? 0.0f : (-ang / sqrtf(1.0f - cos_v*cos_v));

        float rv0 = @in21(b, i, 0), rv1 = @in21(b, i, 1), rv2 = @in21(b, i, 2);
        float ev0 = (dc*rv0 - ds*rv1) - @in11(b, i, 0);
        float ev1 = (ds*rv0 + dc*rv1) - @in11(b, i, 1);
        float ev2 = rv2 - @in11(b, i, 2);
        ev_all[i][0] = ev0; ev_all[i][1] = ev1; ev_all[i][2] = ev2;
        e_lv += w_b * (ev0*ev0 + ev1*ev1 + ev2*ev2);

        float rw0 = @in22(b, i, 0), rw1 = @in22(b, i, 1), rw2 = @in22(b, i, 2);
        float ew0 = (dc*rw0 - ds*rw1) - @in12(b, i, 0);
        float ew1 = (ds*rw0 + dc*rw1) - @in12(b, i, 1);
        float ew2 = rw2 - @in12(b, i, 2);
        ew_all[i][0] = ew0; ew_all[i][1] = ew1; ew_all[i][2] = ew2;
        e_av += w_b * (ew0*ew0 + ew1*ew1 + ew2*ew2);
    }

    float g_epos = g_rew * (-0.55f * @in26(0) * expf(-e_pos * @in26(0)) - 0.45f * @in26(1) * expf(-e_pos * @in26(1)));
    float g_eori = g_rew * (-0.55f * @in26(2) * expf(-e_ori * @in26(2)) - 0.45f * @in26(3) * expf(-e_ori * @in26(3)));
    float g_elv  = g_rew * (-@in26(4) * expf(-e_lv * @in26(4)));
    float g_eav  = g_rew * (-@in26(5) * expf(-e_av * @in26(5)));

    float w_feet = @in26(13), w_dz = @in26(14), w_q = @in26(15);
    float g_efeet = 0.0f;
    if (w_feet > 0.0f) {
        const float ic = 1.0f / (0.12f * 0.12f);
        const float ifn = 1.0f / (0.045f * 0.045f);
        g_efeet = g_rew * w_feet * (-0.50f * ic * expf(-e_feet * ic) - 0.50f * ifn * expf(-e_feet * ifn));
    }
    float g_ddz = 0.0f;
    if (w_dz > 0.0f) {
        float ddz = (sim_fz3 - sim_fz6) - (ref_fz3 - ref_fz6);
        const float idz = 1.0f / (0.040f * 0.040f);
        g_ddz = g_rew * w_dz * (-2.0f * ddz * idz * expf(-(ddz * ddz) * idz));
    }

    float gp0 = 0.0f, gp1 = 0.0f, gp2 = 0.0f;
    float gR[9] = {0,0,0, 0,0,0, 0,0,0};
    float gv0 = 0.0f, gv1 = 0.0f, gv2 = 0.0f;
    float gw0 = 0.0f, gw1 = 0.0f, gw2 = 0.0f;
    float g_dc = 0.0f, g_ds = 0.0f;
    float g_cy = 0.0f, g_sy = 0.0f;

    // Pass 2: backprop through 14 bodies (reward + critic body_err)
    for (int i = 0; i < NB; ++i) {
        float w_b = @in23(i);
        float s_p = 2.0f * (g_epos * w_b + ((i == 3 || i == 6) ? 0.5f * g_efeet : 0.0f));
        // ep = ref_body_p - body_p
        float g_ep0 = s_p * ep_all[i][0];
        float g_ep1 = s_p * ep_all[i][1];
        float g_ep2 = s_p * ep_all[i][2];

        // critic body_err = H^T @ ep
        float gbe0 = @in2(b, 79 + 3*i + 0);
        float gbe1 = @in2(b, 79 + 3*i + 1);
        float gbe2 = @in2(b, 79 + 3*i + 2);
        g_cy += gbe0 * ep_all[i][0] + gbe1 * ep_all[i][1];
        g_sy += gbe0 * ep_all[i][1] - gbe1 * ep_all[i][0];
        g_ep0 += cy * gbe0 - sy * gbe1;
        g_ep1 += sy * gbe0 + cy * gbe1;
        g_ep2 += gbe2;

        // body_p grad
        @out6(b, i, 0) = -g_ep0;
        @out6(b, i, 1) = -g_ep1;
        float gbp2_val = -g_ep2;
        if (i == 3) gbp2_val += g_ddz;
        if (i == 6) gbp2_val -= g_ddz;
        @out6(b, i, 2) = gbp2_val;

        // ref_body_p = [px, py, rpz] + delta_R @ (ref_bp - ref_p)
        gp0 += g_ep0;
        gp1 += g_ep1;
        float dx0 = @in19(b, i, 0) - rpx, dy0 = @in19(b, i, 1) - rpy;
        g_dc += g_ep0 * dx0 + g_ep1 * dy0;
        g_ds += -g_ep0 * dy0 + g_ep1 * dx0;

        // body_R & delta_R from e_ori
        float s_o = g_eori * w_b * dori_dtr[i];
        for (int c = 0; c < 3; ++c) {
            float rb0 = @in20(b, i, 0, c), rb1 = @in20(b, i, 1, c), rb2 = @in20(b, i, 2, c);
            @out7(b, i, 0, c) = s_o * (dc * rb0 - ds * rb1);
            @out7(b, i, 1, c) = s_o * (ds * rb0 + dc * rb1);
            @out7(b, i, 2, c) = s_o * rb2;
            float bR0 = @in10(b, i, 0, c), bR1 = @in10(b, i, 1, c);
            g_dc += s_o * (bR0 * rb0 + bR1 * rb1);
            g_ds += s_o * (-bR0 * rb1 + bR1 * rb0);
        }

        // body_v & delta_R from e_lv
        float s_v = 2.0f * g_elv * w_b;
        float gev0 = s_v * ev_all[i][0], gev1 = s_v * ev_all[i][1], gev2 = s_v * ev_all[i][2];
        @out8(b, i, 0) = -gev0; @out8(b, i, 1) = -gev1; @out8(b, i, 2) = -gev2;
        float rv0 = @in21(b, i, 0), rv1 = @in21(b, i, 1);
        g_dc += gev0 * rv0 + gev1 * rv1;
        g_ds += -gev0 * rv1 + gev1 * rv0;

        // body_w & delta_R from e_av
        float s_w = 2.0f * g_eav * w_b;
        float gew0 = s_w * ew_all[i][0], gew1 = s_w * ew_all[i][1], gew2 = s_w * ew_all[i][2];
        @out9(b, i, 0) = -gew0; @out9(b, i, 1) = -gew1; @out9(b, i, 2) = -gew2;
        float rw0 = @in22(b, i, 0), rw1 = @in22(b, i, 1);
        g_dc += gew0 * rw0 + gew1 * rw1;
        g_ds += -gew0 * rw1 + gew1 * rw0;
    }

    // delta_R -> gR
    float g_dfx = (g_dc * (dn2 - dfx*dfx) - g_ds * dfx*dfy) * dinv3;
    float g_dfy = (-g_dc * dfx*dfy + g_ds * (dn2 - dfy*dfy)) * dinv3;
    gR[0] += g_dfx * rR[0]; gR[1] += g_dfx * rR[1]; gR[2] += g_dfx * rR[2];
    gR[3] += g_dfy * rR[0]; gR[4] += g_dfy * rR[1]; gR[5] += g_dfy * rR[2];

    // Root rewards: r_rz, r_vxy, r_rR
    float e_rz = (rpz - pz) * (rpz - pz);
    float g_erz = g_rew * (-0.5f * @in26(6) * expf(-e_rz * @in26(6)));
    gp2 += 2.0f * g_erz * (pz - rpz);

    float v_rob_hx = cy * vx + sy * vy;
    float v_rob_hy = -sy * vx + cy * vy;
    float rfx = rR[0], rfy = rR[3];
    float rinv = 1.0f / sqrtf(rfx*rfx + rfy*rfy + 1e-9f);
    float rcy = rfx * rinv, rsy = rfy * rinv;
    float rv_x = @in17(b, 0), rv_y = @in17(b, 1);
    float v_ref_hx = rcy * rv_x + rsy * rv_y;
    float v_ref_hy = -rsy * rv_x + rcy * rv_y;
    float dvx = v_rob_hx - v_ref_hx, dvy = v_rob_hy - v_ref_hy;
    float e_rvxy = dvx*dvx + dvy*dvy;
    float g_ervxy = g_rew * (-0.5f * @in26(7) * expf(-e_rvxy * @in26(7)));
    float g_vhx = 2.0f * g_ervxy * dvx;
    float g_vhy = 2.0f * g_ervxy * dvy;
    gv0 += cy * g_vhx - sy * g_vhy;
    gv1 += sy * g_vhx + cy * g_vhy;
    g_cy += g_vhx * vx + g_vhy * vy;
    g_sy += g_vhx * vy - g_vhy * vx;

    float rtr = 0.0f;
    for (int k = 0; k < 9; ++k) rtr += rR[k] * R[k];
    float rc_raw = 0.5f * (rtr - 1.0f);
    float rcos = fminf(fmaxf(rc_raw, -1.0f + 1e-6f), 1.0f - 1e-6f);
    float rang = acosf(rcos);
    float g_erR = g_rew * (-0.5f * @in26(8) * expf(-(rang*rang) * @in26(8)));
    float s_rR = (rc_raw <= -1.0f + 1e-6f || rc_raw >= 1.0f - 1e-6f) ? 0.0f : (g_erR * (-rang / sqrtf(1.0f - rcos*rcos)));
    for (int k = 0; k < 9; ++k) gR[k] += s_rR * rR[k];

    // Soft termination backward
    float e_h = fabsf(rpz - pz);
    float e_t = fabsf(rR[8] - R[8]);
    float sh = 1.0f / (1.0f + expf(-(e_h - @in26(18)) / 0.02f));
    float st = 1.0f / (1.0f + expf(-(e_t - @in26(19)) / 0.04f));
    float g_eh = g_done * (1.0f - st) * sh * (1.0f - sh) * (1.0f / 0.02f);
    float g_et = g_done * (1.0f - sh) * st * (1.0f - st) * (1.0f / 0.04f);
    gp2   += g_eh * ((pz > rpz) ? 1.0f : ((pz < rpz) ? -1.0f : 0.0f));
    gR[8] += g_et * ((R[8] > rR[8]) ? 1.0f : ((R[8] < rR[8]) ? -1.0f : 0.0f));

    // Critic invariant_features[0..12], root_err[121..123], rel_rot[124..129]
    gp2 += @in2(b, 0);
    float gf1 = @in2(b, 1), gf2 = @in2(b, 2), gf3 = @in2(b, 3), gf4 = @in2(b, 4);
    g_cy += gf1*R[0] + gf2*R[1] + gf3*R[3] + gf4*R[4];
    g_sy += gf1*R[3] + gf2*R[4] - gf3*R[0] - gf4*R[1];
    gR[0] += gf1*cy - gf3*sy;
    gR[1] += gf2*cy - gf4*sy;
    gR[3] += gf1*sy + gf3*cy;
    gR[4] += gf2*sy + gf4*cy;
    gR[6] += @in2(b, 5);
    gR[7] += @in2(b, 6);

    float gvb0 = @in2(b, 7), gvb1 = @in2(b, 8), gvb2 = @in2(b, 9);
    gv0 += R[0]*gvb0 + R[1]*gvb1 + R[2]*gvb2;
    gv1 += R[3]*gvb0 + R[4]*gvb1 + R[5]*gvb2;
    gv2 += R[6]*gvb0 + R[7]*gvb1 + R[8]*gvb2;
    gR[0] += vx*gvb0; gR[1] += vx*gvb1; gR[2] += vx*gvb2;
    gR[3] += vy*gvb0; gR[4] += vy*gvb1; gR[5] += vy*gvb2;
    gR[6] += vz*gvb0; gR[7] += vz*gvb1; gR[8] += vz*gvb2;

    float gwb0 = @in2(b, 10), gwb1 = @in2(b, 11), gwb2 = @in2(b, 12);
    gw0 += R[0]*gwb0 + R[1]*gwb1 + R[2]*gwb2;
    gw1 += R[3]*gwb0 + R[4]*gwb1 + R[5]*gwb2;
    gw2 += R[6]*gwb0 + R[7]*gwb1 + R[8]*gwb2;
    gR[0] += wx*gwb0; gR[1] += wx*gwb1; gR[2] += wx*gwb2;
    gR[3] += wy*gwb0; gR[4] += wy*gwb1; gR[5] += wy*gwb2;
    gR[6] += wz*gwb0; gR[7] += wz*gwb1; gR[8] += wz*gwb2;

    float rdx = rpx - px, rdy = rpy - py;
    float gre0 = @in2(b, 121), gre1 = @in2(b, 122), gre2 = @in2(b, 123);
    g_cy += gre0 * rdx + gre1 * rdy;
    g_sy += gre0 * rdy - gre1 * rdx;
    gp0 -= (cy * gre0 - sy * gre1);
    gp1 -= (sy * gre0 + cy * gre1);
    gp2 -= gre2;

    // rel_rot = mat_to_6d(R^T @ ref_R)
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 2; ++c) {
            float grr = @in2(b, 124 + r*2 + c);
            gR[0*3+r] += grr * rR[0*3+c];
            gR[1*3+r] += grr * rR[1*3+c];
            gR[2*3+r] += grr * rR[2*3+c];
        }
    }

    // Flush g_cy, g_sy -> gR[0], gR[3]
    gR[0] += (g_cy * (hn2 - hfx*hfx) - g_sy * hfx*hfy) * hinv3;
    gR[3] += (-g_cy * hfx*hfy + g_sy * (hn2 - hfy*hfy)) * hinv3;

    @out0(b, 0) = gp0; @out0(b, 1) = gp1; @out0(b, 2) = gp2;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            @out1(b, r, c) = gR[r*3+c];
    @out2(b, 0) = gv0; @out2(b, 1) = gv1; @out2(b, 2) = gv2;
    @out3(b, 0) = gw0; @out3(b, 1) = gw1; @out3(b, 2) = gw2;

    // Joint & action gradients
    float e_q = 0.0f;
    for (int j = 0; j < J; ++j) {
        float dq = @in18(b, j) - @in7(b, j);
        e_q += dq * dq;
    }
    e_q /= (float)J;
    float g_eq = (w_q > 0.0f) ? (g_rew * w_q * (-expf(-e_q / (0.35f * 0.35f)) / (0.35f * 0.35f))) : 0.0f;
    float slew_th = @in26(11);
    float w_ar = @in26(9), w_sl = @in26(10), w_ank = @in26(12), w_jl = @in26(16);

    for (int j = 0; j < J; ++j) {
        float qj = @in7(b, j), qdj = @in8(b, j), rqj = @in18(b, j);
        float gqj = @in2(b, 13 + j) - @in2(b, 57 + j);
        gqj += g_eq * (2.0f / (float)J) * (qj - rqj);
        if (qj > @in25(j)) gqj += g_rew * w_jl;
        if (qj < @in24(j)) gqj -= g_rew * w_jl;
        @out4(b, j) = gqj;

        float gqdj = @in2(b, 13 + J + j);
        if (j == 4 || j == 5 || j == 10 || j == 11) gqdj += g_rew * w_ank * 2.0f * qdj;
        @out5(b, j) = gqdj;

        float da = @in13(b, j) - @in14(b, j);
        float gda = g_rew * w_ar * 2.0f * da;
        float ex = fabsf(da) - slew_th;
        if (ex > 0.0f) {
            gda += g_rew * w_sl * 2.0f * ex * ((da >= 0.0f) ? 1.0f : -1.0f);
        }
        @out10(b, j) = gda;
        @out11(b, j) = -gda;
    }

    // goal_530 pass-through from cfeat[160..689]
    for (int g = 0; g < 530; ++g) @out12(b, g) = @in2(b, 160 + g);
"""

_MDP_FWD_CUDA, _MDP_FWD_CPU = _wrap_batch_kernel("fused_mdp_fwd_k", _MDP_FWD_BODY)
_MDP_BWD_CUDA, _MDP_BWD_CPU = _wrap_batch_kernel("fused_mdp_bwd_k", _MDP_BWD_BODY)


class FusedMDPRewardAndCritic(Function):
    """Single-kernel `reward_and_done + critic_features` with exact 13-input analytic VJP."""

    def execute(
        self,
        p: jt.Var, R: jt.Var, v: jt.Var, w: jt.Var, q: jt.Var, qd: jt.Var,
        bp: jt.Var, bR: jt.Var, bv: jt.Var, bw: jt.Var,
        action: jt.Var, prev_action: jt.Var, goal_530: jt.Var,
        ref_p: jt.Var, ref_R: jt.Var, ref_v: jt.Var, ref_q: jt.Var,
        ref_bp: jt.Var, ref_bR: jt.Var, ref_bv: jt.Var, ref_bw: jt.Var,
        norm_ctx: jt.Var, body_weights: jt.Var, soft_lo: jt.Var, soft_hi: jt.Var, cfg_vec: jt.Var,
    ) -> tuple[jt.Var, jt.Var, jt.Var]:
        B = int(p.shape[0])
        NB = int(bp.shape[1])
        J = int(q.shape[1])
        self._saved = (
            p, R, v, w, q, qd, bp, bR, bv, bw, action, prev_action,
            ref_p, ref_R, ref_v, ref_q, ref_bp, ref_bR, ref_bv, ref_bw,
            body_weights, soft_lo, soft_hi, cfg_vec, B, NB, J,
        )
        return jt.code(
            shapes=[(B,), (B,), (B, 690)],
            dtypes=["float32", "float32", "float32"],
            inputs=[
                p, R, v, w, q, qd, bp, bR, bv, bw, action, prev_action, goal_530,
                ref_p, ref_R, ref_v, ref_q, ref_bp, ref_bR, ref_bv, ref_bw,
                norm_ctx, body_weights, soft_lo, soft_hi, cfg_vec,
            ],
            cuda_src=_MDP_FWD_CUDA,
            cpu_src=_MDP_FWD_CPU,
        )

    def grad(self, g_rew, g_done, g_cf):
        (
            p, R, v, w, q, qd, bp, bR, bv, bw, action, prev_action,
            ref_p, ref_R, ref_v, ref_q, ref_bp, ref_bR, ref_bv, ref_bw,
            body_weights, soft_lo, soft_hi, cfg_vec, B, NB, J,
        ) = self._saved
        if g_rew is None: g_rew = jt.zeros((B,), dtype="float32")
        if g_done is None: g_done = jt.zeros((B,), dtype="float32")
        if g_cf is None: g_cf = jt.zeros((B, 690), dtype="float32")

        grads = jt.code(
            shapes=[
                (B, 3), (B, 3, 3), (B, 3), (B, 3), (B, J), (B, J),
                (B, NB, 3), (B, NB, 3, 3), (B, NB, 3), (B, NB, 3),
                (B, J), (B, J), (B, 530),
            ],
            dtypes=["float32"] * 13,
            inputs=[
                g_rew, g_done, g_cf,
                p, R, v, w, q, qd, bp, bR, bv, bw, action, prev_action,
                ref_p, ref_R, ref_v, ref_q, ref_bp, ref_bR, ref_bv, ref_bw,
                body_weights, soft_lo, soft_hi, cfg_vec,
            ],
            cuda_src=_MDP_BWD_CUDA,
            cpu_src=_MDP_BWD_CPU,
        )
        im = getattr(self, "input_mask", [0] * 13 + [-2] * 13)
        outs = list(grads) + [None] * 13
        return tuple(o if im[i] >= 0 else None for i, o in enumerate(outs))
