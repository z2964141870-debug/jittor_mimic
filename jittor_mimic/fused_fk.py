"""Fused Single-Kernel Differentiable Humanoid Forward + Backward Kinematics in Jittor (`jt.code`).

Why this exists (and why Jittor shines here):
  - In eager PyTorch (or Python-loop Jittor), batched 26-link humanoid FK dispatches ~150+ tiny
    kernels per call, reading/writing intermediate link poses to global VRAM every step.
  - Using Jittor's native inline `jt.code` C++/CUDA JIT engine, we fuse the ENTIRE kinematic
    tree forward pass AND its exact reverse-mode analytic adjoint (VJP wrt `p, R, v, w, q, qd`)
    into ONE CUDA kernel per pass (1 thread per robot env, all 26 link frames in fast local
    registers/L1, ZERO intermediate VRAM allocations, ZERO CMake/PyBind11 boilerplate!).
  - 100% robot-agnostic up to `MAX_BODIES=64, MAX_JOINTS=64` (Q1 22-DoF, G1, X2, etc.) and runs
    identically on CUDA (`cuda_src`) and OpenMP CPU (`cpu_src`).
"""

from __future__ import annotations

import jittor as jt
from jittor import Function

# Shared body of one batch item `b` for Forward FK (compiled identically on CUDA & CPU!)
_FK_FWD_BODY = r"""
    constexpr int MAX_N = 64;
    const int N = in6_shape0;
    const int M = in8_shape0;

    float pos[MAX_N][3];
    float rot[MAX_N][9];
    float lv[MAX_N][3];
    float av[MAX_N][3];

    // Root body 0
    pos[0][0] = @in0(b, 0); pos[0][1] = @in0(b, 1); pos[0][2] = @in0(b, 2);
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            rot[0][r * 3 + c] = @in1(b, r, c);
    lv[0][0] = @in2(b, 0); lv[0][1] = @in2(b, 1); lv[0][2] = @in2(b, 2);
    av[0][0] = @in3(b, 0); av[0][1] = @in3(b, 1); av[0][2] = @in3(b, 2);

    for (int i = 1; i < N; ++i) {
        const int pi = (int)@in6(i, 0);
        const int j  = (int)@in6(i, 1);
        const float op0 = @in7(i, 0), op1 = @in7(i, 1), op2 = @in7(i, 2);
        const float* pR = rot[pi];

        // r_off = rot[pi] @ off_p[i]
        const float ro0 = pR[0] * op0 + pR[1] * op1 + pR[2] * op2;
        const float ro1 = pR[3] * op0 + pR[4] * op1 + pR[5] * op2;
        const float ro2 = pR[6] * op0 + pR[7] * op1 + pR[8] * op2;
        pos[i][0] = pos[pi][0] + ro0;
        pos[i][1] = pos[pi][1] + ro1;
        pos[i][2] = pos[pi][2] + ro2;

        // R_off = rot[pi] @ off_R[i]
        float oR[9];
        for (int k = 0; k < 9; ++k) oR[k] = @in7(i, 6 + k);
        float Roff[9];
        for (int r = 0; r < 3; ++r) {
            const float a0 = pR[r * 3 + 0], a1 = pR[r * 3 + 1], a2 = pR[r * 3 + 2];
            Roff[r * 3 + 0] = a0 * oR[0] + a1 * oR[3] + a2 * oR[6];
            Roff[r * 3 + 1] = a0 * oR[1] + a1 * oR[4] + a2 * oR[7];
            Roff[r * 3 + 2] = a0 * oR[2] + a1 * oR[5] + a2 * oR[8];
        }

        if (j < 0) {
            for (int k = 0; k < 9; ++k) rot[i][k] = Roff[k];
            av[i][0] = av[pi][0]; av[i][1] = av[pi][1]; av[i][2] = av[pi][2];
        } else {
            const float ax0 = @in7(i, 3), ax1 = @in7(i, 4), ax2 = @in7(i, 5);
            const float th = @in4(b, j);
            const float dq = @in5(b, j);
            const float cs = cosf(th);
            const float sn = sinf(th);
            const float oc = 1.0f - cs;

            float Rj[9];
            Rj[0] = cs + ax0 * ax0 * oc;        Rj[1] = ax0 * ax1 * oc - ax2 * sn; Rj[2] = ax0 * ax2 * oc + ax1 * sn;
            Rj[3] = ax1 * ax0 * oc + ax2 * sn;  Rj[4] = cs + ax1 * ax1 * oc;       Rj[5] = ax1 * ax2 * oc - ax0 * sn;
            Rj[6] = ax2 * ax0 * oc - ax1 * sn;  Rj[7] = ax2 * ax1 * oc + ax0 * sn; Rj[8] = cs + ax2 * ax2 * oc;

            for (int r = 0; r < 3; ++r) {
                const float a0 = Roff[r * 3 + 0], a1 = Roff[r * 3 + 1], a2 = Roff[r * 3 + 2];
                rot[i][r * 3 + 0] = a0 * Rj[0] + a1 * Rj[3] + a2 * Rj[6];
                rot[i][r * 3 + 1] = a0 * Rj[1] + a1 * Rj[4] + a2 * Rj[7];
                rot[i][r * 3 + 2] = a0 * Rj[2] + a1 * Rj[5] + a2 * Rj[8];
            }
            const float aw0 = Roff[0] * ax0 + Roff[1] * ax1 + Roff[2] * ax2;
            const float aw1 = Roff[3] * ax0 + Roff[4] * ax1 + Roff[5] * ax2;
            const float aw2 = Roff[6] * ax0 + Roff[7] * ax1 + Roff[8] * ax2;
            av[i][0] = av[pi][0] + aw0 * dq;
            av[i][1] = av[pi][1] + aw1 * dq;
            av[i][2] = av[pi][2] + aw2 * dq;
        }

        // lv[i] = lv[pi] + cross(av[pi], r_off)
        const float w0 = av[pi][0], w1 = av[pi][1], w2 = av[pi][2];
        lv[i][0] = lv[pi][0] + (w1 * ro2 - w2 * ro1);
        lv[i][1] = lv[pi][1] + (w2 * ro0 - w0 * ro2);
        lv[i][2] = lv[pi][2] + (w0 * ro1 - w1 * ro0);
    }

    for (int m = 0; m < M; ++m) {
        const int idx = (int)@in8(m);
        @out0(b, m, 0) = pos[idx][0]; @out0(b, m, 1) = pos[idx][1]; @out0(b, m, 2) = pos[idx][2];
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                @out1(b, m, r, c) = rot[idx][r * 3 + c];
        @out2(b, m, 0) = lv[idx][0]; @out2(b, m, 1) = lv[idx][1]; @out2(b, m, 2) = lv[idx][2];
        @out3(b, m, 0) = av[idx][0]; @out3(b, m, 1) = av[idx][1]; @out3(b, m, 2) = av[idx][2];
    }
"""

# Shared body of one batch item `b` for Exact Reverse-Mode Analytic Backward FK!
# Recomputes lightweight forward link frames in registers/L1 (zero activation VRAM!), then sweeps i=N-1..1.
_FK_BWD_BODY = r"""
    constexpr int MAX_N = 64;
    constexpr int MAX_J = 64;
    const int N = in6_shape0;
    const int J = in4_shape1;
    const int M = in8_shape0;

    float rot[MAX_N][9];
    float r_off[MAX_N][3];
    float av[MAX_N][3];
    float ax_w[MAX_N][3];
    float Rj_all[MAX_N][9];

    // 1) Forward recompute (only quantities needed for exact reverse-mode adjoint!)
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            rot[0][r * 3 + c] = @in1(b, r, c);
    av[0][0] = @in3(b, 0); av[0][1] = @in3(b, 1); av[0][2] = @in3(b, 2);

    for (int i = 1; i < N; ++i) {
        const int pi = (int)@in6(i, 0);
        const int j  = (int)@in6(i, 1);
        const float op0 = @in7(i, 0), op1 = @in7(i, 1), op2 = @in7(i, 2);
        const float* pR = rot[pi];

        r_off[i][0] = pR[0] * op0 + pR[1] * op1 + pR[2] * op2;
        r_off[i][1] = pR[3] * op0 + pR[4] * op1 + pR[5] * op2;
        r_off[i][2] = pR[6] * op0 + pR[7] * op1 + pR[8] * op2;

        float oR[9];
        for (int k = 0; k < 9; ++k) oR[k] = @in7(i, 6 + k);
        float Roff[9];
        for (int r = 0; r < 3; ++r) {
            const float a0 = pR[r * 3 + 0], a1 = pR[r * 3 + 1], a2 = pR[r * 3 + 2];
            Roff[r * 3 + 0] = a0 * oR[0] + a1 * oR[3] + a2 * oR[6];
            Roff[r * 3 + 1] = a0 * oR[1] + a1 * oR[4] + a2 * oR[7];
            Roff[r * 3 + 2] = a0 * oR[2] + a1 * oR[5] + a2 * oR[8];
        }

        if (j < 0) {
            for (int k = 0; k < 9; ++k) rot[i][k] = Roff[k];
            av[i][0] = av[pi][0]; av[i][1] = av[pi][1]; av[i][2] = av[pi][2];
        } else {
            const float ax0 = @in7(i, 3), ax1 = @in7(i, 4), ax2 = @in7(i, 5);
            const float th = @in4(b, j);
            const float dq = @in5(b, j);
            const float cs = cosf(th);
            const float sn = sinf(th);
            const float oc = 1.0f - cs;

            float* Rj = Rj_all[i];
            Rj[0] = cs + ax0 * ax0 * oc;        Rj[1] = ax0 * ax1 * oc - ax2 * sn; Rj[2] = ax0 * ax2 * oc + ax1 * sn;
            Rj[3] = ax1 * ax0 * oc + ax2 * sn;  Rj[4] = cs + ax1 * ax1 * oc;       Rj[5] = ax1 * ax2 * oc - ax0 * sn;
            Rj[6] = ax2 * ax0 * oc - ax1 * sn;  Rj[7] = ax2 * ax1 * oc + ax0 * sn; Rj[8] = cs + ax2 * ax2 * oc;

            for (int r = 0; r < 3; ++r) {
                const float a0 = Roff[r * 3 + 0], a1 = Roff[r * 3 + 1], a2 = Roff[r * 3 + 2];
                rot[i][r * 3 + 0] = a0 * Rj[0] + a1 * Rj[3] + a2 * Rj[6];
                rot[i][r * 3 + 1] = a0 * Rj[1] + a1 * Rj[4] + a2 * Rj[7];
                rot[i][r * 3 + 2] = a0 * Rj[2] + a1 * Rj[5] + a2 * Rj[8];
            }
            ax_w[i][0] = Roff[0] * ax0 + Roff[1] * ax1 + Roff[2] * ax2;
            ax_w[i][1] = Roff[3] * ax0 + Roff[4] * ax1 + Roff[5] * ax2;
            ax_w[i][2] = Roff[6] * ax0 + Roff[7] * ax1 + Roff[8] * ax2;
            av[i][0] = av[pi][0] + ax_w[i][0] * dq;
            av[i][1] = av[pi][1] + ax_w[i][1] * dq;
            av[i][2] = av[pi][2] + ax_w[i][2] * dq;
        }
    }

    // 2) Zero cotangents & scatter tracked upstream grads (in9=g_bp, in10=g_bR, in11=g_bv, in12=g_bw)
    float gp[MAX_N][3];
    float gR[MAX_N][9];
    float gv[MAX_N][3];
    float gw[MAX_N][3];
    float gq[MAX_J];
    float gqd[MAX_J];

    for (int i = 0; i < N; ++i) {
        gp[i][0] = gp[i][1] = gp[i][2] = 0.0f;
        gv[i][0] = gv[i][1] = gv[i][2] = 0.0f;
        gw[i][0] = gw[i][1] = gw[i][2] = 0.0f;
        for (int k = 0; k < 9; ++k) gR[i][k] = 0.0f;
    }
    for (int j = 0; j < J; ++j) {
        gq[j] = 0.0f;
        gqd[j] = 0.0f;
    }
    for (int m = 0; m < M; ++m) {
        const int idx = (int)@in8(m);
        gp[idx][0] += @in9(b, m, 0);  gp[idx][1] += @in9(b, m, 1);  gp[idx][2] += @in9(b, m, 2);
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                gR[idx][r * 3 + c] += @in10(b, m, r, c);
        gv[idx][0] += @in11(b, m, 0); gv[idx][1] += @in11(b, m, 1); gv[idx][2] += @in11(b, m, 2);
        gw[idx][0] += @in12(b, m, 0); gw[idx][1] += @in12(b, m, 1); gw[idx][2] += @in12(b, m, 2);
    }

    // 3) Reverse topological adjoint sweep i = N-1 .. 1
    for (int i = N - 1; i >= 1; --i) {
        const int pi = (int)@in6(i, 0);
        const int j  = (int)@in6(i, 1);
        const float op0 = @in7(i, 0), op1 = @in7(i, 1), op2 = @in7(i, 2);

        // lv[i] = lv[pi] + cross(av[pi], r_off[i])
        const float gv0 = gv[i][0], gv1 = gv[i][1], gv2 = gv[i][2];
        const float ro0 = r_off[i][0], ro1 = r_off[i][1], ro2 = r_off[i][2];
        const float wp0 = av[pi][0], wp1 = av[pi][1], wp2 = av[pi][2];

        gv[pi][0] += gv0;
        gv[pi][1] += gv1;
        gv[pi][2] += gv2;
        // gw[pi] += cross(r_off[i], gv[i]) + gw[i]
        gw[pi][0] += (ro1 * gv2 - ro2 * gv1) + gw[i][0];
        gw[pi][1] += (ro2 * gv0 - ro0 * gv2) + gw[i][1];
        gw[pi][2] += (ro0 * gv1 - ro1 * gv0) + gw[i][2];

        // pos[i] = pos[pi] + r_off[i]
        gp[pi][0] += gp[i][0];
        gp[pi][1] += gp[i][1];
        gp[pi][2] += gp[i][2];

        // g_r_off = gp[i] + cross(gv[i], av[pi])
        const float gro0 = gp[i][0] + (gv1 * wp2 - gv2 * wp1);
        const float gro1 = gp[i][1] + (gv2 * wp0 - gv0 * wp2);
        const float gro2 = gp[i][2] + (gv0 * wp1 - gv1 * wp0);

        // gR[pi] += outer(g_r_off, off_p[i])
        gR[pi][0] += gro0 * op0; gR[pi][1] += gro0 * op1; gR[pi][2] += gro0 * op2;
        gR[pi][3] += gro1 * op0; gR[pi][4] += gro1 * op1; gR[pi][5] += gro1 * op2;
        gR[pi][6] += gro2 * op0; gR[pi][7] += gro2 * op1; gR[pi][8] += gro2 * op2;

        float gRoff[9];
        if (j < 0) {
            for (int k = 0; k < 9; ++k) gRoff[k] = gR[i][k];
        } else {
            const float ax0 = @in7(i, 3), ax1 = @in7(i, 4), ax2 = @in7(i, 5);
            const float dq = @in5(b, j);
            const float gwi0 = gw[i][0], gwi1 = gw[i][1], gwi2 = gw[i][2];

            // av[i] = av[pi] + (Roff @ ax) * dq
            gqd[j] += gwi0 * ax_w[i][0] + gwi1 * ax_w[i][1] + gwi2 * ax_w[i][2];

            // rot[i] = Roff @ Rj => d(rot[i])/dtheta = skew(ax_w) @ rot[i]
            // <gR[i], d(rot[i])/dtheta> = dot(ax_w, sum_{c=0..2} cross(rot[i][:,c], gR[i][:,c]))
            float cx = 0.0f, cy = 0.0f, cz = 0.0f;
            const float* Ri = rot[i];
            const float* Gi = gR[i];
            for (int c = 0; c < 3; ++c) {
                const float a0 = Ri[0 + c], a1 = Ri[3 + c], a2 = Ri[6 + c];
                const float g0 = Gi[0 + c], g1 = Gi[3 + c], g2 = Gi[6 + c];
                cx += a1 * g2 - a2 * g1;
                cy += a2 * g0 - a0 * g2;
                cz += a0 * g1 - a1 * g0;
            }
            gq[j] += ax_w[i][0] * cx + ax_w[i][1] * cy + ax_w[i][2] * cz;

            // gRoff = gR[i] @ Rj^T + outer(gw[i] * dq, ax)
            const float* Rj = Rj_all[i];
            const float d0 = gwi0 * dq, d1 = gwi1 * dq, d2 = gwi2 * dq;
            for (int r = 0; r < 3; ++r) {
                const float g0 = Gi[r * 3 + 0], g1 = Gi[r * 3 + 1], g2 = Gi[r * 3 + 2];
                const float dr = (r == 0) ? d0 : ((r == 1) ? d1 : d2);
                gRoff[r * 3 + 0] = (g0 * Rj[0] + g1 * Rj[1] + g2 * Rj[2]) + dr * ax0;
                gRoff[r * 3 + 1] = (g0 * Rj[3] + g1 * Rj[4] + g2 * Rj[5]) + dr * ax1;
                gRoff[r * 3 + 2] = (g0 * Rj[6] + g1 * Rj[7] + g2 * Rj[8]) + dr * ax2;
            }
        }

        // Roff = rot[pi] @ off_R[i] => gR[pi] += gRoff @ off_R[i]^T
        float oR[9];
        for (int k = 0; k < 9; ++k) oR[k] = @in7(i, 6 + k);
        for (int r = 0; r < 3; ++r) {
            const float g0 = gRoff[r * 3 + 0], g1 = gRoff[r * 3 + 1], g2 = gRoff[r * 3 + 2];
            gR[pi][r * 3 + 0] += g0 * oR[0] + g1 * oR[1] + g2 * oR[2];
            gR[pi][r * 3 + 1] += g0 * oR[3] + g1 * oR[4] + g2 * oR[5];
            gR[pi][r * 3 + 2] += g0 * oR[6] + g1 * oR[7] + g2 * oR[8];
        }
    }

    // 4) Write root & joint gradients (out0=g_p, out1=g_R, out2=g_v, out3=g_w, out4=g_q, out5=g_qd)
    @out0(b, 0) = gp[0][0]; @out0(b, 1) = gp[0][1]; @out0(b, 2) = gp[0][2];
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            @out1(b, r, c) = gR[0][r * 3 + c];
    @out2(b, 0) = gv[0][0]; @out2(b, 1) = gv[0][1]; @out2(b, 2) = gv[0][2];
    @out3(b, 0) = gw[0][0]; @out3(b, 1) = gw[0][1]; @out3(b, 2) = gw[0][2];
    for (int j = 0; j < J; ++j) {
        @out4(b, j) = gq[j];
        @out5(b, j) = gqd[j];
    }
"""

_FK_FWD_CPU_SRC = f"""
    const int B = in0_shape0;
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < B; ++b) {{
        {_FK_FWD_BODY}
    }}
"""

_FK_FWD_CUDA_SRC = f"""
    __global__ static void fused_humanoid_fk_fwd_kernel(@ARGS_DEF) {{
        @PRECALC
        const int B = in0_shape0;
        const int b = blockIdx.x * blockDim.x + threadIdx.x;
        if (b >= B) return;
        {_FK_FWD_BODY}
    }}
    const int B = in0_shape0;
    const int threads = 128;
    const int blocks = (B + threads - 1) / threads;
    if (blocks > 0) {{
        fused_humanoid_fk_fwd_kernel<<<blocks, threads>>>(@ARGS);
    }}
"""

_FK_BWD_CPU_SRC = f"""
    const int B = in0_shape0;
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < B; ++b) {{
        {_FK_BWD_BODY}
    }}
"""

_FK_BWD_CUDA_SRC = f"""
    __global__ static void fused_humanoid_fk_bwd_kernel(@ARGS_DEF) {{
        @PRECALC
        const int B = in0_shape0;
        const int b = blockIdx.x * blockDim.x + threadIdx.x;
        if (b >= B) return;
        {_FK_BWD_BODY}
    }}
    const int B = in0_shape0;
    const int threads = 128;
    const int blocks = (B + threads - 1) / threads;
    if (blocks > 0) {{
        fused_humanoid_fk_bwd_kernel<<<blocks, threads>>>(@ARGS);
    }}
"""


class FusedHumanoidFK(Function):
    """Single-kernel Jittor `jt.code` Forward & Exact Analytic Backward Humanoid Kinematics."""

    def execute(
        self,
        p: jt.Var,
        R: jt.Var,
        v: jt.Var,
        w: jt.Var,
        q: jt.Var,
        qd: jt.Var,
        tree_i: jt.Var,
        tree_f: jt.Var,
        tracked_idx: jt.Var,
    ) -> tuple[jt.Var, jt.Var, jt.Var, jt.Var]:
        B = int(p.shape[0])
        M = int(tracked_idx.shape[0])
        self.save_vars = (p, R, v, w, q, qd, tree_i, tree_f, tracked_idx)
        out_p, out_R, out_v, out_w = jt.code(
            [(B, M, 3), (B, M, 3, 3), (B, M, 3), (B, M, 3)],
            ["float32", "float32", "float32", "float32"],
            [p, R, v, w, q, qd, tree_i, tree_f, tracked_idx],
            cpu_header="#include <cmath>\n",
            cpu_src=_FK_FWD_CPU_SRC,
            cuda_header="#include <cmath>\n",
            cuda_src=_FK_FWD_CUDA_SRC,
        )
        return out_p, out_R, out_v, out_w

    def grad(
        self,
        g_bp: jt.Var | None,
        g_bR: jt.Var | None,
        g_bv: jt.Var | None,
        g_bw: jt.Var | None,
    ) -> tuple[jt.Var | None, ...]:
        p, R, v, w, q, qd, tree_i, tree_f, tracked_idx = self.save_vars
        B = int(p.shape[0])
        J = int(q.shape[1])
        M = int(tracked_idx.shape[0])
        if g_bp is None:
            g_bp = jt.zeros((B, M, 3), dtype="float32")
        if g_bR is None:
            g_bR = jt.zeros((B, M, 3, 3), dtype="float32")
        if g_bv is None:
            g_bv = jt.zeros((B, M, 3), dtype="float32")
        if g_bw is None:
            g_bw = jt.zeros((B, M, 3), dtype="float32")

        g_p, g_R, g_v, g_w, g_q, g_qd = jt.code(
            [(B, 3), (B, 3, 3), (B, 3), (B, 3), (B, J), (B, J)],
            ["float32", "float32", "float32", "float32", "float32", "float32"],
            [p, R, v, w, q, qd, tree_i, tree_f, tracked_idx, g_bp, g_bR, g_bv, g_bw],
            cpu_header="#include <cmath>\n",
            cpu_src=_FK_BWD_CPU_SRC,
            cuda_header="#include <cmath>\n",
            cuda_src=_FK_BWD_CUDA_SRC,
        )
        return g_p, g_R, g_v, g_w, g_q, g_qd, None, None, None
