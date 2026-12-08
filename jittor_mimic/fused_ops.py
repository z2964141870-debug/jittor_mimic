"""Fused Single-Kernel CUDA + OpenMP CPU Operators for SuperMimic-Jittor (`jt.code`).

Compiler profiling on RTX 3090 (`B=1536, H=24` World-Model BPTT with `FusedHumanoidFK`) showed:
  1. `nn.LayerNorm(2048) + SiLU` took ~45 ms (14% of GPU time) at 59.5 GB/s without warp shuffles.
  2. ~10,400 tiny `setitem`/`getitem`/`array(0)` kernels (~83 ms, 25%) came from `jt.concat`,
     slicing, and rolling `obs_hist` across the 24 unrolled imagination steps.
  3. ~1,150 tiny `matvec`/`mat33_mul`/`cutt_transpose` kernels (~45 ms, 14%) came from
     `goal_530`, `obs_72`, `DelayAwareWorldModel.inputs/step`, and `MorphMimicMDP`.

Every `jt.Function` in this module compiles identically on CUDA (`cuda_src`) and OpenMP CPU
(`cpu_src`) with an exact reverse-mode analytic VJP verified against Jittor autograd (`< 1e-5`).
"""

from __future__ import annotations

import jittor as jt
from jittor import Function


def _ctype(dt: str) -> str:
    if dt == "float16":
        return "jittor::float16"
    if dt == "bfloat16":
        return "jittor::bfloat16"
    return "float"


# =============================================================================
# 1. FusedBiasLayerNormSiLU: y = SiLU(gamma * LN(x + lin_bias) + beta)
#    - 1 CUDA block (512 threads for D>=1024, 256 otherwise) per row `n`
#    - Warp-shuffle (__shfl_down_sync) mean/var, register-cached values (zero spill)
#    - Supports float32 AND float16 activations (FP32 internal accumulation!)
# =============================================================================

_LN_SILU_FWD_CPU = r"""
    @alias(x, in0)
    @alias(lb, in1)
    @alias(gamma, in2)
    @alias(beta, in3)
    @alias(y, out0)
    @alias(mean_out, out1)
    @alias(rstd_out, out2)

    const int N = x_shape0;
    const int D = x_shape1;
    const float eps = 1e-5f;

    #pragma omp parallel for schedule(static)
    for (int n = 0; n < N; ++n) {
        float sum = 0.0f;
        for (int d = 0; d < D; ++d) sum += (float)@x(n, d) + (float)@lb(d);
        float mu = sum / (float)D;
        float var = 0.0f;
        for (int d = 0; d < D; ++d) {
            float diff = ((float)@x(n, d) + (float)@lb(d)) - mu;
            var += diff * diff;
        }
        float rstd = 1.0f / sqrtf(var / (float)D + eps);
        @mean_out(n) = mu;
        @rstd_out(n) = rstd;
        for (int d = 0; d < D; ++d) {
            float xhat = (((float)@x(n, d) + (float)@lb(d)) - mu) * rstd;
            float u = (float)@gamma(d) * xhat + (float)@beta(d);
            float sig = 1.0f / (1.0f + expf(-u));
            @y(n, d) = (out0_type)(u * sig);
        }
    }
"""

_LN_SILU_BWD_DX_CPU = r"""
    @alias(gy, in0)
    @alias(x, in1)
    @alias(lb, in2)
    @alias(gamma, in3)
    @alias(beta, in4)
    @alias(mean_in, in5)
    @alias(rstd_in, in6)
    @alias(gx, out0)

    const int N = x_shape0;
    const int D = x_shape1;
    #pragma omp parallel for schedule(static)
    for (int n = 0; n < N; ++n) {
        float mu = @mean_in(n);
        float rstd = @rstd_in(n);
        float c1 = 0.0f, c2 = 0.0f;
        for (int d = 0; d < D; ++d) {
            float xhat = (((float)@x(n, d) + (float)@lb(d)) - mu) * rstd;
            float g = (float)@gamma(d);
            float u = g * xhat + (float)@beta(d);
            float sig = 1.0f / (1.0f + expf(-u));
            float dsilu = sig * (1.0f + u * (1.0f - sig));
            float dxhat = ((float)@gy(n, d) * dsilu) * g;
            c1 += dxhat;
            c2 += dxhat * xhat;
        }
        c1 /= (float)D;
        c2 /= (float)D;
        for (int d = 0; d < D; ++d) {
            float xhat = (((float)@x(n, d) + (float)@lb(d)) - mu) * rstd;
            float g = (float)@gamma(d);
            float u = g * xhat + (float)@beta(d);
            float sig = 1.0f / (1.0f + expf(-u));
            float dsilu = sig * (1.0f + u * (1.0f - sig));
            float dxhat = ((float)@gy(n, d) * dsilu) * g;
            @gx(n, d) = (out0_type)(rstd * (dxhat - c1 - xhat * c2));
        }
    }
"""

_LN_SILU_BWD_DW_CPU = r"""
    @alias(gy, in0)
    @alias(x, in1)
    @alias(lb, in2)
    @alias(gamma, in3)
    @alias(beta, in4)
    @alias(mean_in, in5)
    @alias(rstd_in, in6)
    @alias(gx, in7)
    @alias(g_lb, out0)
    @alias(g_gamma, out1)
    @alias(g_beta, out2)

    const int N = x_shape0;
    const int D = x_shape1;
    #pragma omp parallel for schedule(static)
    for (int d = 0; d < D; ++d) {
        float lb_d = (float)@lb(d);
        float g_d = (float)@gamma(d);
        float b_d = (float)@beta(d);
        float sum_lb = 0.0f, sum_g = 0.0f, sum_b = 0.0f;
        for (int n = 0; n < N; ++n) {
            float xhat = (((float)@x(n, d) + lb_d) - @mean_in(n)) * @rstd_in(n);
            float u = g_d * xhat + b_d;
            float sig = 1.0f / (1.0f + expf(-u));
            float du = (float)@gy(n, d) * sig * (1.0f + u * (1.0f - sig));
            sum_g += du * xhat;
            sum_b += du;
            sum_lb += (float)@gx(n, d);
        }
        @g_lb(d) = (out0_type)sum_lb;
        @g_gamma(d) = (out1_type)sum_g;
        @g_beta(d) = (out2_type)sum_b;
    }
"""


def _make_ln_fwd_header(x_dt: str, p_dt: str) -> str:
    tx = _ctype(x_dt)
    tp = _ctype(p_dt)
    return f"""
static __global__ void fused_ln_silu_fwd_k(
    const {tx}* __restrict__ x,
    const {tp}* __restrict__ lb,
    const {tp}* __restrict__ gamma,
    const {tp}* __restrict__ beta,
    {tx}* __restrict__ y,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    int N, int D
) {{
    __shared__ float smem[32];
    const int n = blockIdx.x;
    if (n >= N) return;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = nthreads >> 5;
    const int row = n * D;

    float reg_v[8];
    float local_sum = 0.0f;
    int k = 0;
    for (int d = tid; d < D; d += nthreads) {{
        float v = (float)x[row + d] + (float)lb[d];
        if (k < 8) reg_v[k] = v;
        ++k;
        local_sum += v;
    }}
    for (int off = 16; off > 0; off >>= 1)
        local_sum += __shfl_down_sync(0xffffffff, local_sum, off);
    if (lane == 0) smem[warp] = local_sum;
    __syncthreads();
    if (warp == 0) {{
        float s = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1)
            s += __shfl_down_sync(0xffffffff, s, off);
        if (lane == 0) smem[0] = s / (float)D;
    }}
    __syncthreads();
    const float mu = smem[0];

    float local_var = 0.0f;
    k = 0;
    for (int d = tid; d < D; d += nthreads) {{
        float v = (k < 8) ? reg_v[k] : ((float)x[row + d] + (float)lb[d]);
        float diff = v - mu;
        if (k < 8) reg_v[k] = diff;
        ++k;
        local_var += diff * diff;
    }}
    for (int off = 16; off > 0; off >>= 1)
        local_var += __shfl_down_sync(0xffffffff, local_var, off);
    if (lane == 0) smem[warp] = local_var;
    __syncthreads();
    if (warp == 0) {{
        float s = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1)
            s += __shfl_down_sync(0xffffffff, s, off);
        if (lane == 0) {{
            float rstd = rsqrtf(s / (float)D + 1e-5f);
            smem[0] = rstd;
            mean_out[n] = mu;
            rstd_out[n] = rstd;
        }}
    }}
    __syncthreads();
    const float rstd = smem[0];

    k = 0;
    for (int d = tid; d < D; d += nthreads) {{
        float diff = (k < 8) ? reg_v[k] : (((float)x[row + d] + (float)lb[d]) - mu);
        ++k;
        float u = (float)gamma[d] * (diff * rstd) + (float)beta[d];
        float sig = 1.0f / (1.0f + expf(-u));
        y[row + d] = ({tx})(u * sig);
    }}
}}
"""


def _make_ln_bwd_dx_header(x_dt: str, p_dt: str) -> str:
    tx = _ctype(x_dt)
    tp = _ctype(p_dt)
    return f"""
static __global__ void fused_ln_silu_bwd_dx_k(
    const {tx}* __restrict__ gy,
    const {tx}* __restrict__ x,
    const {tp}* __restrict__ lb,
    const {tp}* __restrict__ gamma,
    const {tp}* __restrict__ beta,
    const float* __restrict__ mean_in,
    const float* __restrict__ rstd_in,
    {tx}* __restrict__ gx,
    int N, int D
) {{
    __shared__ float smem1[32];
    __shared__ float smem2[32];
    const int n = blockIdx.x;
    if (n >= N) return;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = nthreads >> 5;
    const int row = n * D;
    const float mu = mean_in[n];
    const float rstd = rstd_in[n];

    float reg_xhat[8];
    float reg_dxhat[8];
    float c1_local = 0.0f;
    float c2_local = 0.0f;
    int k = 0;
    for (int d = tid; d < D; d += nthreads) {{
        float xhat = (((float)x[row + d] + (float)lb[d]) - mu) * rstd;
        float g = (float)gamma[d];
        float u = g * xhat + (float)beta[d];
        float sig = 1.0f / (1.0f + expf(-u));
        float dsilu = sig * (1.0f + u * (1.0f - sig));
        float dxhat = ((float)gy[row + d] * dsilu) * g;
        if (k < 8) {{
            reg_xhat[k] = xhat;
            reg_dxhat[k] = dxhat;
        }}
        ++k;
        c1_local += dxhat;
        c2_local += dxhat * xhat;
    }}
    for (int off = 16; off > 0; off >>= 1) {{
        c1_local += __shfl_down_sync(0xffffffff, c1_local, off);
        c2_local += __shfl_down_sync(0xffffffff, c2_local, off);
    }}
    if (lane == 0) {{
        smem1[warp] = c1_local;
        smem2[warp] = c2_local;
    }}
    __syncthreads();
    if (warp == 0) {{
        float s1 = (lane < nwarps) ? smem1[lane] : 0.0f;
        float s2 = (lane < nwarps) ? smem2[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {{
            s1 += __shfl_down_sync(0xffffffff, s1, off);
            s2 += __shfl_down_sync(0xffffffff, s2, off);
        }}
        if (lane == 0) {{
            smem1[0] = s1 / (float)D;
            smem2[0] = s2 / (float)D;
        }}
    }}
    __syncthreads();
    const float c1 = smem1[0];
    const float c2 = smem2[0];

    k = 0;
    for (int d = tid; d < D; d += nthreads) {{
        float xhat, dxhat;
        if (k < 8) {{
            xhat = reg_xhat[k];
            dxhat = reg_dxhat[k];
        }} else {{
            xhat = (((float)x[row + d] + (float)lb[d]) - mu) * rstd;
            float g = (float)gamma[d];
            float u = g * xhat + (float)beta[d];
            float sig = 1.0f / (1.0f + expf(-u));
            float dsilu = sig * (1.0f + u * (1.0f - sig));
            dxhat = ((float)gy[row + d] * dsilu) * g;
        }}
        ++k;
        gx[row + d] = ({tx})(rstd * (dxhat - c1 - xhat * c2));
    }}
}}
"""


def _make_ln_bwd_dw_header(x_dt: str, p_dt: str) -> str:
    tx = _ctype(x_dt)
    tp = _ctype(p_dt)
    return f"""
static __global__ void fused_ln_silu_bwd_dw_k(
    const {tx}* __restrict__ gy,
    const {tx}* __restrict__ x,
    const {tp}* __restrict__ lb,
    const {tp}* __restrict__ gamma,
    const {tp}* __restrict__ beta,
    const float* __restrict__ mean_in,
    const float* __restrict__ rstd_in,
    const {tx}* __restrict__ gx,
    {tp}* __restrict__ g_lb,
    {tp}* __restrict__ g_gamma,
    {tp}* __restrict__ g_beta,
    int N, int D
) {{
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float lb_d = (float)lb[d];
    float g_d = (float)gamma[d];
    float b_d = (float)beta[d];
    float sum_lb = 0.0f, sum_g = 0.0f, sum_b = 0.0f;
    for (int n = 0; n < N; ++n) {{
        const int idx = n * D + d;
        float xhat = (((float)x[idx] + lb_d) - mean_in[n]) * rstd_in[n];
        float u = g_d * xhat + b_d;
        float sig = 1.0f / (1.0f + expf(-u));
        float du = (float)gy[idx] * sig * (1.0f + u * (1.0f - sig));
        sum_g += du * xhat;
        sum_b += du;
        sum_lb += (float)gx[idx];
    }}
    g_lb[d] = ({tp})sum_lb;
    g_gamma[d] = ({tp})sum_g;
    g_beta[d] = ({tp})sum_b;
}}
"""


class FusedBiasLayerNormSiLU(Function):
    """Single-kernel `SiLU(LayerNorm(x + lin_bias, gamma, beta))` (CUDA warp-shuffle + OpenMP CPU)."""

    def execute(self, x: jt.Var, lin_bias: jt.Var, gamma: jt.Var, beta: jt.Var) -> jt.Var:
        orig_shape = list(x.shape)
        D = int(orig_shape[-1])
        x2d = x.reshape(-1, D)
        N = int(x2d.shape[0])
        self._orig_shape = orig_shape
        self._x2d = x2d
        self._lb = lin_bias
        self._gamma = gamma
        self._beta = beta
        self._bdim = 512 if D >= 1024 else 256

        y2d, mean_v, rstd_v = jt.code(
            shapes=[(N, D), (N,), (N,)],
            dtypes=[x2d.dtype, "float32", "float32"],
            inputs=[x2d, lin_bias, gamma, beta],
            cuda_header=_make_ln_fwd_header(str(x2d.dtype), str(lin_bias.dtype)),
            cuda_src=(
                "int N = in0_shape0, D = in0_shape1;\n"
                f"if (N > 0) fused_ln_silu_fwd_k<<<N, {self._bdim}>>>(in0_p, in1_p, in2_p, in3_p, out0_p, out1_p, out2_p, N, D);\n"
            ),
            cpu_src=_LN_SILU_FWD_CPU,
        )
        self._mean = mean_v
        self._rstd = rstd_v
        return y2d.reshape(orig_shape)

    def grad(self, gy: jt.Var):
        orig_shape = self._orig_shape
        D = int(orig_shape[-1])
        gy2d = gy.reshape(-1, D)
        N = int(gy2d.shape[0])
        x2d, lb, gamma, beta = self._x2d, self._lb, self._gamma, self._beta
        mean_v, rstd_v = self._mean, self._rstd

        gx2d = jt.code(
            shape=(N, D),
            dtype=x2d.dtype,
            inputs=[gy2d, x2d, lb, gamma, beta, mean_v, rstd_v],
            cuda_header=_make_ln_bwd_dx_header(str(x2d.dtype), str(lb.dtype)),
            cuda_src=(
                "int N = in1_shape0, D = in1_shape1;\n"
                f"if (N > 0) fused_ln_silu_bwd_dx_k<<<N, {self._bdim}>>>(in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, in6_p, out0_p, N, D);\n"
            ),
            cpu_src=_LN_SILU_BWD_DX_CPU,
        )
        gx = gx2d.reshape(orig_shape)
        im = getattr(self, "input_mask", [0, 0, 0, 0])
        need_lb, need_g, need_b = (im[1] >= 0), (im[2] >= 0), (im[3] >= 0)
        if not (need_lb or need_g or need_b):
            return gx, None, None, None

        g_lb, g_gamma, g_beta = jt.code(
            shapes=[(D,), (D,), (D,)],
            dtypes=[lb.dtype, gamma.dtype, beta.dtype],
            inputs=[gy2d, x2d, lb, gamma, beta, mean_v, rstd_v, gx2d],
            cuda_header=_make_ln_bwd_dw_header(str(x2d.dtype), str(lb.dtype)),
            cuda_src=(
                "int N = in1_shape0, D = in1_shape1;\n"
                "int blocks = (D + 255) / 256;\n"
                "if (D > 0) fused_ln_silu_bwd_dw_k<<<blocks, 256>>>(in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, in6_p, in7_p, out0_p, out1_p, out2_p, N, D);\n"
            ),
            cpu_src=_LN_SILU_BWD_DW_CPU,
        )
        return (
            gx,
            g_lb if need_lb else None,
            g_gamma if need_g else None,
            g_beta if need_b else None,
        )


# =============================================================================
# 2. FusedWMPre: in_norm([p_z, mat_to_6d(H^T R), R^T v, R^T w, q, qd, a, ctx, prev_a])
#    Single kernel per pass (1 thread per env b), exact VJP wrt (p,R,v,w,q,qd,a,prev_a).
# =============================================================================

_WM_PRE_FWD_BODY = r"""
    const int J = in4_shape1;
    const int C = in7_shape1;
    float R[9];
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            R[r * 3 + c] = @in1(b, r, c);
    float v0 = @in2(b, 0), v1 = @in2(b, 1), v2 = @in2(b, 2);
    float w0 = @in3(b, 0), w1 = @in3(b, 1), w2 = @in3(b, 2);

    // yaw_mat(R): fx=R[0,0], fy=R[1,0]
    float fx = R[0], fy = R[3];
    float inv_n = 1.0f / sqrtf(fx * fx + fy * fy + 1e-9f);
    float cy = fx * inv_n, sy = fy * inv_n;

    // M = H^T @ R, first 2 columns row-major -> [M00, M01, M10, M11, M20, M21]
    float f[13];
    f[0] = @in0(b, 2);
    f[1] = cy * R[0] + sy * R[3];
    f[2] = cy * R[1] + sy * R[4];
    f[3] = -sy * R[0] + cy * R[3];
    f[4] = -sy * R[1] + cy * R[4];
    f[5] = R[6];
    f[6] = R[7];
    f[7] = R[0] * v0 + R[3] * v1 + R[6] * v2;
    f[8] = R[1] * v0 + R[4] * v1 + R[7] * v2;
    f[9] = R[2] * v0 + R[5] * v1 + R[8] * v2;
    f[10] = R[0] * w0 + R[3] * w1 + R[6] * w2;
    f[11] = R[1] * w0 + R[4] * w1 + R[7] * w2;
    f[12] = R[2] * w0 + R[5] * w1 + R[8] * w2;
    for (int i = 0; i < 13; ++i)
        @out0(b, i) = (f[i] - @in9(i)) * @in10(i);
    int off = 13;
    for (int j = 0; j < J; ++j) @out0(b, off + j) = (@in4(b, j) - @in9(off + j)) * @in10(off + j);
    off += J;
    for (int j = 0; j < J; ++j) @out0(b, off + j) = (@in5(b, j) - @in9(off + j)) * @in10(off + j);
    off += J;
    for (int j = 0; j < J; ++j) @out0(b, off + j) = (@in6(b, j) - @in9(off + j)) * @in10(off + j);
    off += J;
    for (int c = 0; c < C; ++c) @out0(b, off + c) = (@in7(b, c) - @in9(off + c)) * @in10(off + c);
    off += C;
    for (int j = 0; j < J; ++j) @out0(b, off + j) = (@in8(b, j) - @in9(off + j)) * @in10(off + j);
"""

_WM_PRE_BWD_BODY = r"""
    // in0=gy [B,D], in1=R [B,3,3], in2=v [B,3], in3=w [B,3], in4=inv_std [D]
    // out0=gp [B,3], out1=gR [B,3,3], out2=gv [B,3], out3=gw [B,3],
    // out4=gq [B,J], out5=gqd [B,J], out6=ga [B,J], out7=gprev_a [B,J]
    const int J = out4_shape1;
    const int D = in0_shape1;
    const int C = D - 13 - 4 * J;

    float R[9];
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            R[r * 3 + c] = @in1(b, r, c);
    float v0 = @in2(b, 0), v1 = @in2(b, 1), v2 = @in2(b, 2);
    float w0 = @in3(b, 0), w1 = @in3(b, 1), w2 = @in3(b, 2);

    float gf[13];
    for (int i = 0; i < 13; ++i) gf[i] = @in0(b, i) * @in4(i);

    @out0(b, 0) = 0.0f;
    @out0(b, 1) = 0.0f;
    @out0(b, 2) = gf[0];

    float fx = R[0], fy = R[3];
    float n2 = fx * fx + fy * fy + 1e-9f;
    float inv_n = 1.0f / sqrtf(n2);
    float inv_n3 = inv_n / n2;
    float cy = fx * inv_n, sy = fy * inv_n;

    float gR[9] = {0,0,0, 0,0,0, 0,0,0};
    // f[1]=cy*R0 + sy*R3, f[2]=cy*R1 + sy*R4, f[3]=-sy*R0 + cy*R3, f[4]=-sy*R1 + cy*R4, f[5]=R6, f[6]=R7
    float g_cy = gf[1]*R[0] + gf[2]*R[1] + gf[3]*R[3] + gf[4]*R[4];
    float g_sy = gf[1]*R[3] + gf[2]*R[4] - gf[3]*R[0] - gf[4]*R[1];
    gR[0] += gf[1]*cy - gf[3]*sy;
    gR[1] += gf[2]*cy - gf[4]*sy;
    gR[3] += gf[1]*sy + gf[3]*cy;
    gR[4] += gf[2]*sy + gf[4]*cy;
    gR[6] += gf[5];
    gR[7] += gf[6];
    // d(cy,sy)/d(fx,fy)
    gR[0] += (g_cy * (n2 - fx * fx) - g_sy * fx * fy) * inv_n3;
    gR[3] += (-g_cy * fx * fy + g_sy * (n2 - fy * fy)) * inv_n3;

    // R^T @ v -> gv = R @ gf[7..9], gR += v @ gf[7..9]^T
    float gvb0 = gf[7], gvb1 = gf[8], gvb2 = gf[9];
    @out2(b, 0) = R[0]*gvb0 + R[1]*gvb1 + R[2]*gvb2;
    @out2(b, 1) = R[3]*gvb0 + R[4]*gvb1 + R[5]*gvb2;
    @out2(b, 2) = R[6]*gvb0 + R[7]*gvb1 + R[8]*gvb2;
    gR[0] += v0*gvb0; gR[1] += v0*gvb1; gR[2] += v0*gvb2;
    gR[3] += v1*gvb0; gR[4] += v1*gvb1; gR[5] += v1*gvb2;
    gR[6] += v2*gvb0; gR[7] += v2*gvb1; gR[8] += v2*gvb2;

    // R^T @ w -> gw = R @ gf[10..12], gR += w @ gf[10..12]^T
    float gwb0 = gf[10], gwb1 = gf[11], gwb2 = gf[12];
    @out3(b, 0) = R[0]*gwb0 + R[1]*gwb1 + R[2]*gwb2;
    @out3(b, 1) = R[3]*gwb0 + R[4]*gwb1 + R[5]*gwb2;
    @out3(b, 2) = R[6]*gwb0 + R[7]*gwb1 + R[8]*gwb2;
    gR[0] += w0*gwb0; gR[1] += w0*gwb1; gR[2] += w0*gwb2;
    gR[3] += w1*gwb0; gR[4] += w1*gwb1; gR[5] += w1*gwb2;
    gR[6] += w2*gwb0; gR[7] += w2*gwb1; gR[8] += w2*gwb2;

    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            @out1(b, r, c) = gR[r * 3 + c];

    int off = 13;
    for (int j = 0; j < J; ++j) @out4(b, j) = @in0(b, off + j) * @in4(off + j);
    off += J;
    for (int j = 0; j < J; ++j) @out5(b, j) = @in0(b, off + j) * @in4(off + j);
    off += J;
    for (int j = 0; j < J; ++j) @out6(b, j) = @in0(b, off + j) * @in4(off + j);
    off += J + C;
    for (int j = 0; j < J; ++j) @out7(b, j) = @in0(b, off + j) * @in4(off + j);
"""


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


_WM_PRE_FWD_CUDA, _WM_PRE_FWD_CPU = _wrap_batch_kernel("fused_wm_pre_fwd_k", _WM_PRE_FWD_BODY)
_WM_PRE_BWD_CUDA, _WM_PRE_BWD_CPU = _wrap_batch_kernel("fused_wm_pre_bwd_k", _WM_PRE_BWD_BODY)


class FusedWMPre(Function):
    """Single-kernel `in_norm([invariant_features(state), action, norm_ctx, prev_action])`."""

    def execute(
        self,
        p: jt.Var, R: jt.Var, v: jt.Var, w: jt.Var, q: jt.Var, qd: jt.Var,
        action: jt.Var, norm_ctx: jt.Var, prev_action: jt.Var,
        in_mean: jt.Var, in_inv_std: jt.Var,
    ) -> jt.Var:
        B = int(p.shape[0])
        J = int(q.shape[1])
        C = int(norm_ctx.shape[1])
        D = 13 + 4 * J + C
        self._saved = (R, v, w, in_inv_std, B, J)
        return jt.code(
            shape=(B, D),
            dtype="float32",
            inputs=[p, R, v, w, q, qd, action, norm_ctx, prev_action, in_mean, in_inv_std],
            cuda_src=_WM_PRE_FWD_CUDA,
            cpu_src=_WM_PRE_FWD_CPU,
        )

    def grad(self, gy: jt.Var):
        R, v, w, in_inv_std, B, J = self._saved
        gp, gR, gv, gw, gq, gqd, ga, gprev_a = jt.code(
            shapes=[(B, 3), (B, 3, 3), (B, 3), (B, 3), (B, J), (B, J), (B, J), (B, J)],
            dtypes=["float32"] * 8,
            inputs=[gy, R, v, w, in_inv_std],
            cuda_src=_WM_PRE_BWD_CUDA,
            cpu_src=_WM_PRE_BWD_CPU,
        )
        im = getattr(self, "input_mask", [0] * 11)
        outs = [gp, gR, gv, gw, gq, gqd, ga, None, gprev_a, None, None]
        return tuple(o if im[i] >= 0 else None for i, o in enumerate(outs))


# =============================================================================
# 3. FusedWMPost: out_denorm + yaw_mat + so3_exp + SO(3) integration
#    Single kernel per pass (1 thread per env b), exact VJP wrt (p,R,v,w,q,qd,pred).
# =============================================================================

_WM_POST_FWD_BODY = r"""
    // in0=p, in1=R, in2=v, in3=w, in4=q, in5=qd, in6=pred [B,12+2J], in7=out_mean, in8=out_std
    const int J = in4_shape1;
    float R[9];
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            R[r * 3 + c] = @in1(b, r, c);

    float dp0 = @in6(b, 0) * @in8(0) + @in7(0);
    float dp1 = @in6(b, 1) * @in8(1) + @in7(1);
    float dp2 = @in6(b, 2) * @in8(2) + @in7(2);
    float ux  = @in6(b, 3) * @in8(3) + @in7(3);
    float uy  = @in6(b, 4) * @in8(4) + @in7(4);
    float uz  = @in6(b, 5) * @in8(5) + @in7(5);
    float dv0 = @in6(b, 6) * @in8(6) + @in7(6);
    float dv1 = @in6(b, 7) * @in8(7) + @in7(7);
    float dv2 = @in6(b, 8) * @in8(8) + @in7(8);
    float dw0 = @in6(b, 9) * @in8(9) + @in7(9);
    float dw1 = @in6(b, 10) * @in8(10) + @in7(10);
    float dw2 = @in6(b, 11) * @in8(11) + @in7(11);

    // yaw_mat(R)
    float fx = R[0], fy = R[3];
    float inv_n = 1.0f / sqrtf(fx * fx + fy * fy + 1e-9f);
    float cy = fx * inv_n, sy = fy * inv_n;

    @out0(b, 0) = @in0(b, 0) + (cy * dp0 - sy * dp1);
    @out0(b, 1) = @in0(b, 1) + (sy * dp0 + cy * dp1);
    @out0(b, 2) = @in0(b, 2) + dp2;

    // E = so3_exp(u) = I + A*K + B*K^2
    float th2 = ux * ux + uy * uy + uz * uz;
    float A, Bcoef;
    if (th2 < 1e-8f) {
        A = 1.0f - th2 * (1.0f / 6.0f);
        Bcoef = 0.5f - th2 * (1.0f / 24.0f);
    } else {
        float th = sqrtf(th2 + 1e-12f);
        A = sinf(th) / th;
        Bcoef = (1.0f - cosf(th)) / (th2 + 1e-12f);
    }
    float E[9];
    E[0] = 1.0f - Bcoef * (uy * uy + uz * uz);
    E[1] = -A * uz + Bcoef * ux * uy;
    E[2] =  A * uy + Bcoef * ux * uz;
    E[3] =  A * uz + Bcoef * ux * uy;
    E[4] = 1.0f - Bcoef * (ux * ux + uz * uz);
    E[5] = -A * ux + Bcoef * uy * uz;
    E[6] = -A * uy + Bcoef * ux * uz;
    E[7] =  A * ux + Bcoef * uy * uz;
    E[8] = 1.0f - Bcoef * (ux * ux + uy * uy);

    // nR = R @ E
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            @out1(b, r, c) = R[r*3+0]*E[c] + R[r*3+1]*E[3+c] + R[r*3+2]*E[6+c];

    // nv = v + R @ dv, nw = w + R @ dw
    @out2(b, 0) = @in2(b, 0) + (R[0]*dv0 + R[1]*dv1 + R[2]*dv2);
    @out2(b, 1) = @in2(b, 1) + (R[3]*dv0 + R[4]*dv1 + R[5]*dv2);
    @out2(b, 2) = @in2(b, 2) + (R[6]*dv0 + R[7]*dv1 + R[8]*dv2);

    @out3(b, 0) = @in3(b, 0) + (R[0]*dw0 + R[1]*dw1 + R[2]*dw2);
    @out3(b, 1) = @in3(b, 1) + (R[3]*dw0 + R[4]*dw1 + R[5]*dw2);
    @out3(b, 2) = @in3(b, 2) + (R[6]*dw0 + R[7]*dw1 + R[8]*dw2);

    for (int j = 0; j < J; ++j) {
        @out4(b, j) = @in4(b, j) + (@in6(b, 12 + j) * @in8(12 + j) + @in7(12 + j));
        @out5(b, j) = @in5(b, j) + (@in6(b, 12 + J + j) * @in8(12 + J + j) + @in7(12 + J + j));
    }
"""

_WM_POST_BWD_BODY = r"""
    // in0=gnp, in1=gnR, in2=gnv, in3=gnw, in4=gnq, in5=gnqd, in6=R, in7=pred, in8=out_mean, in9=out_std
    // out0=gp, out1=gR, out2=gv, out3=gw, out4=gq, out5=gqd, out6=gpred
    const int J = in4_shape1;
    float R[9], gnR[9];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            R[r * 3 + c] = @in6(b, r, c);
            gnR[r * 3 + c] = @in1(b, r, c);
        }
    }
    float gnp0 = @in0(b, 0), gnp1 = @in0(b, 1), gnp2 = @in0(b, 2);
    float gnv0 = @in2(b, 0), gnv1 = @in2(b, 1), gnv2 = @in2(b, 2);
    float gnw0 = @in3(b, 0), gnw1 = @in3(b, 1), gnw2 = @in3(b, 2);

    // Direct residual pass-through for p, v, w, q, qd
    @out0(b, 0) = gnp0; @out0(b, 1) = gnp1; @out0(b, 2) = gnp2;
    @out2(b, 0) = gnv0; @out2(b, 1) = gnv1; @out2(b, 2) = gnv2;
    @out3(b, 0) = gnw0; @out3(b, 1) = gnw1; @out3(b, 2) = gnw2;
    for (int j = 0; j < J; ++j) {
        float gq_j = @in4(b, j);
        float gqd_j = @in5(b, j);
        @out4(b, j) = gq_j;
        @out5(b, j) = gqd_j;
        @out6(b, 12 + j) = gq_j * @in9(12 + j);
        @out6(b, 12 + J + j) = gqd_j * @in9(12 + J + j);
    }

    float dp0 = @in7(b, 0) * @in9(0) + @in8(0);
    float dp1 = @in7(b, 1) * @in9(1) + @in8(1);
    float ux  = @in7(b, 3) * @in9(3) + @in8(3);
    float uy  = @in7(b, 4) * @in9(4) + @in8(4);
    float uz  = @in7(b, 5) * @in9(5) + @in8(5);
    float dv0 = @in7(b, 6) * @in9(6) + @in8(6);
    float dv1 = @in7(b, 7) * @in9(7) + @in8(7);
    float dv2 = @in7(b, 8) * @in9(8) + @in8(8);
    float dw0 = @in7(b, 9) * @in9(9) + @in8(9);
    float dw1 = @in7(b, 10) * @in9(10) + @in8(10);
    float dw2 = @in7(b, 11) * @in9(11) + @in8(11);

    // 1. np = p + H @ dp
    float fx = R[0], fy = R[3];
    float n2 = fx * fx + fy * fy + 1e-9f;
    float inv_n = 1.0f / sqrtf(n2);
    float inv_n3 = inv_n / n2;
    float cy = fx * inv_n, sy = fy * inv_n;

    float gdp0 =  cy * gnp0 + sy * gnp1;
    float gdp1 = -sy * gnp0 + cy * gnp1;
    float gdp2 = gnp2;
    @out6(b, 0) = gdp0 * @in9(0);
    @out6(b, 1) = gdp1 * @in9(1);
    @out6(b, 2) = gdp2 * @in9(2);

    float g_cy = gnp0 * dp0 + gnp1 * dp1;
    float g_sy = -gnp0 * dp1 + gnp1 * dp0;

    // 2. E = so3_exp(u), nR = R @ E
    float th2 = ux * ux + uy * uy + uz * uz;
    float A, Bcoef, dA_dth2, dB_dth2;
    if (th2 < 1e-8f) {
        A = 1.0f - th2 * (1.0f / 6.0f);
        Bcoef = 0.5f - th2 * (1.0f / 24.0f);
        dA_dth2 = -1.0f / 6.0f;
        dB_dth2 = -1.0f / 24.0f;
    } else {
        float th2e = th2 + 1e-12f;
        float th = sqrtf(th2e);
        float st = sinf(th), ct = cosf(th);
        A = st / th;
        Bcoef = (1.0f - ct) / th2e;
        dA_dth2 = (th * ct - st) / (2.0f * th * th2e);
        dB_dth2 = (0.5f * st * th - (1.0f - ct)) / (th2e * th2e);
    }
    float K[9] = {0.0f, -uz, uy,  uz, 0.0f, -ux,  -uy, ux, 0.0f};
    float K2[9] = {
        -(uy*uy + uz*uz), ux*uy, ux*uz,
        ux*uy, -(ux*ux + uz*uz), uy*uz,
        ux*uz, uy*uz, -(ux*ux + uy*uy)
    };
    float E[9];
    for (int i = 0; i < 9; ++i)
        E[i] = ((i % 4 == 0) ? 1.0f : 0.0f) + A * K[i] + Bcoef * K2[i];

    // gR = gnR @ E^T
    float gR[9];
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            gR[r*3+c] = gnR[r*3+0]*E[c*3+0] + gnR[r*3+1]*E[c*3+1] + gnR[r*3+2]*E[c*3+2];

    // Add yaw_mat contribution to gR[0,0] and gR[1,0]
    gR[0] += (g_cy * (n2 - fx * fx) - g_sy * fx * fy) * inv_n3;
    gR[3] += (-g_cy * fx * fy + g_sy * (n2 - fy * fy)) * inv_n3;

    // Add nv = v + R @ dv and nw = w + R @ dw contributions to gR, gdv, gdw
    gR[0] += gnv0*dv0 + gnw0*dw0; gR[1] += gnv0*dv1 + gnw0*dw1; gR[2] += gnv0*dv2 + gnw0*dw2;
    gR[3] += gnv1*dv0 + gnw1*dw0; gR[4] += gnv1*dv1 + gnw1*dw1; gR[5] += gnv1*dv2 + gnw1*dw2;
    gR[6] += gnv2*dv0 + gnw2*dw0; gR[7] += gnv2*dv1 + gnw2*dw1; gR[8] += gnv2*dv2 + gnw2*dw2;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            @out1(b, r, c) = gR[r*3+c];

    @out6(b, 6)  = (R[0]*gnv0 + R[3]*gnv1 + R[6]*gnv2) * @in9(6);
    @out6(b, 7)  = (R[1]*gnv0 + R[4]*gnv1 + R[7]*gnv2) * @in9(7);
    @out6(b, 8)  = (R[2]*gnv0 + R[5]*gnv1 + R[8]*gnv2) * @in9(8);
    @out6(b, 9)  = (R[0]*gnw0 + R[3]*gnw1 + R[6]*gnw2) * @in9(9);
    @out6(b, 10) = (R[1]*gnw0 + R[4]*gnw1 + R[7]*gnw2) * @in9(10);
    @out6(b, 11) = (R[2]*gnw0 + R[5]*gnw1 + R[8]*gnw2) * @in9(11);

    // gE = R^T @ gnR
    float gE[9];
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            gE[r*3+c] = R[0*3+r]*gnR[0*3+c] + R[1*3+r]*gnR[1*3+c] + R[2*3+r]*gnR[2*3+c];

    float dL_dA = 0.0f, dL_dB = 0.0f;
    for (int i = 0; i < 9; ++i) {
        dL_dA += gE[i] * K[i];
        dL_dB += gE[i] * K2[i];
    }
    // gK = A*gE + B*(gE @ K^T + K^T @ gE), and K^T = -K
    float gK[9];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            float gk_t1 = -(gE[r*3+0]*K[0*3+c] + gE[r*3+1]*K[1*3+c] + gE[r*3+2]*K[2*3+c]);
            float gk_t2 = -(K[r*3+0]*gE[0*3+c] + K[r*3+1]*gE[1*3+c] + K[r*3+2]*gE[2*3+c]);
            gK[r*3+c] = A * gE[r*3+c] + Bcoef * (gk_t1 + gk_t2);
        }
    }
    float s_th = 2.0f * (dL_dA * dA_dth2 + dL_dB * dB_dth2);
    float gux = (gK[7] - gK[5]) + s_th * ux;
    float guy = (gK[2] - gK[6]) + s_th * uy;
    float guz = (gK[3] - gK[1]) + s_th * uz;
    @out6(b, 3) = gux * @in9(3);
    @out6(b, 4) = guy * @in9(4);
    @out6(b, 5) = guz * @in9(5);
"""

_WM_POST_FWD_CUDA, _WM_POST_FWD_CPU = _wrap_batch_kernel("fused_wm_post_fwd_k", _WM_POST_FWD_BODY)
_WM_POST_BWD_CUDA, _WM_POST_BWD_CPU = _wrap_batch_kernel("fused_wm_post_bwd_k", _WM_POST_BWD_BODY)


class FusedWMPost(Function):
    """Single-kernel SO(3) world-model state integration with exact reverse-mode analytic VJP."""

    def execute(
        self,
        p: jt.Var, R: jt.Var, v: jt.Var, w: jt.Var, q: jt.Var, qd: jt.Var,
        pred: jt.Var, out_mean: jt.Var, out_std: jt.Var,
    ) -> tuple[jt.Var, jt.Var, jt.Var, jt.Var, jt.Var, jt.Var]:
        B = int(p.shape[0])
        J = int(q.shape[1])
        self._saved = (R, pred, out_mean, out_std, B, J)
        return jt.code(
            shapes=[(B, 3), (B, 3, 3), (B, 3), (B, 3), (B, J), (B, J)],
            dtypes=["float32"] * 6,
            inputs=[p, R, v, w, q, qd, pred, out_mean, out_std],
            cuda_src=_WM_POST_FWD_CUDA,
            cpu_src=_WM_POST_FWD_CPU,
        )

    def grad(self, gnp, gnR, gnv, gnw, gnq, gnqd):
        R, pred, out_mean, out_std, B, J = self._saved
        if gnp is None: gnp = jt.zeros((B, 3), dtype="float32")
        if gnR is None: gnR = jt.zeros((B, 3, 3), dtype="float32")
        if gnv is None: gnv = jt.zeros((B, 3), dtype="float32")
        if gnw is None: gnw = jt.zeros((B, 3), dtype="float32")
        if gnq is None: gnq = jt.zeros((B, J), dtype="float32")
        if gnqd is None: gnqd = jt.zeros((B, J), dtype="float32")

        gp, gR, gv, gw, gq, gqd, gpred = jt.code(
            shapes=[(B, 3), (B, 3, 3), (B, 3), (B, 3), (B, J), (B, J), (B, 12 + 2 * J)],
            dtypes=["float32"] * 7,
            inputs=[gnp, gnR, gnv, gnw, gnq, gnqd, R, pred, out_mean, out_std],
            cuda_src=_WM_POST_BWD_CUDA,
            cpu_src=_WM_POST_BWD_CPU,
        )
        im = getattr(self, "input_mask", [0] * 9)
        outs = [gp, gR, gv, gw, gq, gqd, gpred, None, None]
        return tuple(o if im[i] >= 0 else None for i, o in enumerate(outs))


# =============================================================================
# 4. FusedGoal530: build_motion_goal530 -> (goal_raw [B,530], goal_normed [B,530])
#    Single kernel per pass, exact VJP wrt robot_rot [B,3,3].
# =============================================================================

_GOAL530_FWD_BODY = r"""
    // in0=q_ref [B,K,22], in1=qd_ref [B,K,22], in2=p_k [B,K,3], in3=R_k [B,K,3,3],
    // in4=robot_rot [B,3,3], in5=g_mean [530], in6=g_inv_std [530]
    // out0=goal_raw [B, 530], out1=goal_normed [B, 530]
    const int K = in0_shape1;
    const int J = in0_shape2;
    const int F = 2 * J + 9; // 53

    float p0x = @in2(b, 0, 0), p0y = @in2(b, 0, 1);
    float fx = @in3(b, 0, 0, 0), fy = @in3(b, 0, 1, 0);
    float inv_n = 1.0f / sqrtf(fx * fx + fy * fy + 1e-9f);
    float cy = fx * inv_n, sy = fy * inv_n;

    float rr[9];
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            rr[r * 3 + c] = @in4(b, r, c);

    for (int k = 0; k < K; ++k) {
        const int base = k * F;
        for (int j = 0; j < J; ++j) {
            float qv = @in0(b, k, j);
            @out0(b, base + j) = qv;
            @out1(b, base + j) = (qv - @in5(base + j)) * @in6(base + j);
        }
        for (int j = 0; j < J; ++j) {
            float qdv = @in1(b, k, j) * 0.1f;
            int idx = base + J + j;
            @out0(b, idx) = qdv;
            @out1(b, idx) = (qdv - @in5(idx)) * @in6(idx);
        }
        float dx = @in2(b, k, 0) - p0x;
        float dy = @in2(b, k, 1) - p0y;
        float ax = cy * dx + sy * dy;
        float ay = -sy * dx + cy * dy;
        float az = @in2(b, k, 2);
        int i_a = base + 2 * J;
        @out0(b, i_a + 0) = ax; @out1(b, i_a + 0) = (ax - @in5(i_a + 0)) * @in6(i_a + 0);
        @out0(b, i_a + 1) = ay; @out1(b, i_a + 1) = (ay - @in5(i_a + 1)) * @in6(i_a + 1);
        @out0(b, i_a + 2) = az; @out1(b, i_a + 2) = (az - @in5(i_a + 2)) * @in6(i_a + 2);

        // rot6d = first 2 cols of (robot_rot^T @ R_k[k]) row-major
        int i_r = i_a + 3;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 2; ++c) {
                float val = rr[0*3+r]*@in3(b, k, 0, c) + rr[1*3+r]*@in3(b, k, 1, c) + rr[2*3+r]*@in3(b, k, 2, c);
                int idx = i_r + r * 2 + c;
                @out0(b, idx) = val;
                @out1(b, idx) = (val - @in5(idx)) * @in6(idx);
            }
        }
    }
"""

_GOAL530_BWD_BODY = r"""
    // in0=g_raw [B,530], in1=g_norm [B,530], in2=R_k [B,K,3,3], in3=g_inv_std [530]
    // out0=g_robot_rot [B,3,3]
    const int K = in2_shape1;
    const int F = in0_shape1 / K;
    const int i_r_off = F - 6;

    float gRR[9] = {0,0,0, 0,0,0, 0,0,0};
    for (int k = 0; k < K; ++k) {
        const int base = k * F + i_r_off;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 2; ++c) {
                int idx = base + r * 2 + c;
                float gv = @in0(b, idx) + @in1(b, idx) * @in3(idx);
                // val = rr[0,r]*Rk[0,c] + rr[1,r]*Rk[1,c] + rr[2,r]*Rk[2,c]
                gRR[0*3+r] += gv * @in2(b, k, 0, c);
                gRR[1*3+r] += gv * @in2(b, k, 1, c);
                gRR[2*3+r] += gv * @in2(b, k, 2, c);
            }
        }
    }
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            @out0(b, r, c) = gRR[r*3+c];
"""

_GOAL530_FWD_CUDA, _GOAL530_FWD_CPU = _wrap_batch_kernel("fused_goal530_fwd_k", _GOAL530_FWD_BODY)
_GOAL530_BWD_CUDA, _GOAL530_BWD_CPU = _wrap_batch_kernel("fused_goal530_bwd_k", _GOAL530_BWD_BODY)


class FusedGoal530(Function):
    """Single-kernel `build_motion_goal530` + `goal_norm`, returning `(goal_raw, goal_normed)`."""

    def execute(
        self,
        q_ref: jt.Var, qd_ref: jt.Var, p_k: jt.Var, R_k: jt.Var,
        robot_rot: jt.Var, g_mean: jt.Var, g_inv_std: jt.Var,
    ) -> tuple[jt.Var, jt.Var]:
        B = int(q_ref.shape[0])
        K = int(q_ref.shape[1])
        J = int(q_ref.shape[2])
        D = K * (2 * J + 9)
        self._saved = (R_k, g_inv_std, B, D)
        return jt.code(
            shapes=[(B, D), (B, D)],
            dtypes=["float32", "float32"],
            inputs=[q_ref, qd_ref, p_k, R_k, robot_rot, g_mean, g_inv_std],
            cuda_src=_GOAL530_FWD_CUDA,
            cpu_src=_GOAL530_FWD_CPU,
        )

    def grad(self, g_raw, g_norm):
        R_k, g_inv_std, B, D = self._saved
        im = getattr(self, "input_mask", [-2, -2, -2, -2, 0, -2, -2])
        if im[4] < 0:
            return None, None, None, None, None, None, None
        if g_raw is None: g_raw = jt.zeros((B, D), dtype="float32")
        if g_norm is None: g_norm = jt.zeros((B, D), dtype="float32")
        g_rr = jt.code(
            shape=(B, 3, 3),
            dtype="float32",
            inputs=[g_raw, g_norm, R_k, g_inv_std],
            cuda_src=_GOAL530_BWD_CUDA,
            cpu_src=_GOAL530_BWD_CPU,
        )
        return None, None, None, None, g_rr, None, None


# =============================================================================
# 5. FusedObs72Roll: shift obs_hist[1..H-1 -> 0..H-2] and write build_obs72 into H-1
#    Eliminates build_obs72 concat/matvec + rolling obs_hist 253us copy!
# =============================================================================

_OBS_ROLL_FWD_CUDA = r"""
    // Parallelize over (b, t_elem) with 2D-flattened B*720 threads -> fully coalesced!
    // in0=R[B,3,3], in1=w[B,3], in2=q[B,22], in3=qd[B,22], in4=prev_a[B,22],
    // in5=default_q[22], in6=enc_bias[B,22], in7=obs_hist[B,T,72]
    const int B = in7_shape0;
    const int T = in7_shape1;
    const int F = in7_shape2; // 72
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = B * T * F;
    if (idx >= total) return;
    const int f = idx % F;
    const int bt = idx / F;
    const int t = bt % T;
    const int b = bt / T;

    if (t < T - 1) {
        @out0(b, t, f) = @in7(b, t + 1, f);
    } else {
        float val;
        if (f < 22) {
            val = @in2(b, f) - @in5(f) - @in6(b, f);
        } else if (f < 44) {
            val = @in3(b, f - 22);
        } else if (f < 47) {
            int c = f - 44;
            val = @in0(b, 0, c) * @in1(b, 0) + @in0(b, 1, c) * @in1(b, 1) + @in0(b, 2, c) * @in1(b, 2);
        } else if (f < 50) {
            int c = f - 47;
            val = -@in0(b, 2, c);
        } else {
            val = @in4(b, f - 50);
        }
        @out0(b, t, f) = val;
    }
"""

_OBS_ROLL_FWD_CPU = r"""
    const int B = in7_shape0;
    const int T = in7_shape1;
    const int F = in7_shape2;
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < T - 1; ++t)
            for (int f = 0; f < F; ++f)
                @out0(b, t, f) = @in7(b, t + 1, f);
        const int t = T - 1;
        for (int j = 0; j < 22; ++j) @out0(b, t, j) = @in2(b, j) - @in5(j) - @in6(b, j);
        for (int j = 0; j < 22; ++j) @out0(b, t, 22 + j) = @in3(b, j);
        for (int c = 0; c < 3; ++c)
            @out0(b, t, 44 + c) = @in0(b, 0, c)*@in1(b, 0) + @in0(b, 1, c)*@in1(b, 1) + @in0(b, 2, c)*@in1(b, 2);
        for (int c = 0; c < 3; ++c) @out0(b, t, 47 + c) = -@in0(b, 2, c);
        for (int j = 0; j < 22; ++j) @out0(b, t, 50 + j) = @in4(b, j);
    }
"""

_OBS_ROLL_BWD_SHIFT_CUDA = r"""
    // Shift g_new_hist[b, 0..T-2, f] -> g_old_hist[b, 1..T-1, f], zero t=0
    const int B = in0_shape0, T = in0_shape1, F = in0_shape2;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * T * F) return;
    const int f = idx % F;
    const int bt = idx / F;
    const int t = bt % T;
    const int b = bt / T;
    @out0(b, t, f) = (t == 0) ? 0.0f : @in0(b, t - 1, f);
"""

_OBS_ROLL_BWD_SHIFT_CPU = r"""
    const int B = in0_shape0, T = in0_shape1, F = in0_shape2;
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < B; ++b) {
        for (int f = 0; f < F; ++f) @out0(b, 0, f) = 0.0f;
        for (int t = 1; t < T; ++t)
            for (int f = 0; f < F; ++f)
                @out0(b, t, f) = @in0(b, t - 1, f);
    }
"""

_OBS_ROLL_BWD_STATE_BODY = r"""
    // in0=g_new_hist [B,T,72], in1=R [B,3,3], in2=w [B,3]
    // out0=gR [B,3,3], out1=gw [B,3], out2=gq [B,22], out3=gqd [B,22], out4=gprev_a [B,22]
    const int t = in0_shape1 - 1;
    for (int j = 0; j < 22; ++j) {
        @out2(b, j) = @in0(b, t, j);
        @out3(b, j) = @in0(b, t, 22 + j);
        @out4(b, j) = @in0(b, t, 50 + j);
    }
    float gwb0 = @in0(b, t, 44), gwb1 = @in0(b, t, 45), gwb2 = @in0(b, t, 46);
    float gg0  = @in0(b, t, 47), gg1  = @in0(b, t, 48), gg2  = @in0(b, t, 49);
    float w0 = @in2(b, 0), w1 = @in2(b, 1), w2 = @in2(b, 2);

    @out1(b, 0) = @in1(b, 0, 0)*gwb0 + @in1(b, 0, 1)*gwb1 + @in1(b, 0, 2)*gwb2;
    @out1(b, 1) = @in1(b, 1, 0)*gwb0 + @in1(b, 1, 1)*gwb1 + @in1(b, 1, 2)*gwb2;
    @out1(b, 2) = @in1(b, 2, 0)*gwb0 + @in1(b, 2, 1)*gwb1 + @in1(b, 2, 2)*gwb2;

    @out0(b, 0, 0) = w0*gwb0; @out0(b, 0, 1) = w0*gwb1; @out0(b, 0, 2) = w0*gwb2;
    @out0(b, 1, 0) = w1*gwb0; @out0(b, 1, 1) = w1*gwb1; @out0(b, 1, 2) = w1*gwb2;
    @out0(b, 2, 0) = w2*gwb0 - gg0; @out0(b, 2, 1) = w2*gwb1 - gg1; @out0(b, 2, 2) = w2*gwb2 - gg2;
"""

_OBS_ROLL_BWD_STATE_CUDA, _OBS_ROLL_BWD_STATE_CPU = _wrap_batch_kernel("fused_obs_roll_bwd_state_k", _OBS_ROLL_BWD_STATE_BODY)


class FusedObs72Roll(Function):
    """Single-kernel `build_obs72` + rolling `obs_hist` shift `[B,10,72]`."""

    def execute(
        self,
        R: jt.Var, w: jt.Var, q: jt.Var, qd: jt.Var, prev_a: jt.Var,
        default_q: jt.Var, enc_bias: jt.Var, obs_hist: jt.Var,
    ) -> jt.Var:
        B, T, F = int(obs_hist.shape[0]), int(obs_hist.shape[1]), int(obs_hist.shape[2])
        self._saved = (R, w, B, T, F)
        total = B * T * F
        blocks = (total + 255) // 256
        return jt.code(
            shape=(B, T, F),
            dtype="float32",
            inputs=[R, w, q, qd, prev_a, default_q, enc_bias, obs_hist],
            cuda_header=_make_obs_roll_fwd_header(),
            cuda_src=(
                f"int B=in7_shape0, T=in7_shape1, F=in7_shape2;\n"
                f"int tot=B*T*F; if(tot>0) fused_obs_roll_fwd_k<<<(tot+255)/256, 256>>>(\n"
                f"  in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, in6_p, in7_p, out0_p, B, T, F);\n"
            ),
            cpu_src=_OBS_ROLL_FWD_CPU,
        )

    def grad(self, g_new_hist: jt.Var):
        R, w, B, T, F = self._saved
        im = getattr(self, "input_mask", [0, 0, 0, 0, 0, -2, -2, 0])
        gR, gw, gq, gqd, gprev_a = jt.code(
            shapes=[(B, 3, 3), (B, 3), (B, 22), (B, 22), (B, 22)],
            dtypes=["float32"] * 5,
            inputs=[g_new_hist, R, w],
            cuda_src=_OBS_ROLL_BWD_STATE_CUDA,
            cpu_src=_OBS_ROLL_BWD_STATE_CPU,
        )
        g_old_hist = None
        if im[7] >= 0:
            g_old_hist = jt.code(
                shape=(B, T, F),
                dtype="float32",
                inputs=[g_new_hist],
                cuda_header=_make_obs_roll_bwd_shift_header(),
                cuda_src=(
                    "int B=in0_shape0, T=in0_shape1, F=in0_shape2;\n"
                    "int tot=B*T*F; if(tot>0) fused_obs_roll_bwd_shift_k<<<(tot+255)/256, 256>>>(in0_p, out0_p, B, T, F);\n"
                ),
                cpu_src=_OBS_ROLL_BWD_SHIFT_CPU,
            )
        outs = [gR, gw, gq, gqd, gprev_a, None, None, g_old_hist]
        return tuple(o if im[i] >= 0 else None for i, o in enumerate(outs))


def _make_obs_roll_fwd_header() -> str:
    return """
static __global__ void fused_obs_roll_fwd_k(
    const float* __restrict__ R,
    const float* __restrict__ w,
    const float* __restrict__ q,
    const float* __restrict__ qd,
    const float* __restrict__ prev_a,
    const float* __restrict__ def_q,
    const float* __restrict__ enc_b,
    const float* __restrict__ hist,
    float* __restrict__ out,
    int B, int T, int F
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot = B * T * F;
    if (idx >= tot) return;
    const int f = idx % F;
    const int bt = idx / F;
    const int t = bt % T;
    const int b = bt / T;
    if (t < T - 1) {
        out[idx] = hist[(b * T + (t + 1)) * F + f];
    } else {
        float val;
        if (f < 22) {
            val = q[b * 22 + f] - def_q[f] - enc_b[b * 22 + f];
        } else if (f < 44) {
            val = qd[b * 22 + (f - 22)];
        } else if (f < 47) {
            int c = f - 44;
            const float* Rb = R + b * 9;
            const float* wb = w + b * 3;
            val = Rb[0 * 3 + c] * wb[0] + Rb[1 * 3 + c] * wb[1] + Rb[2 * 3 + c] * wb[2];
        } else if (f < 50) {
            int c = f - 47;
            val = -R[b * 9 + 6 + c];
        } else {
            val = prev_a[b * 22 + (f - 50)];
        }
        out[idx] = val;
    }
}
"""


def _make_obs_roll_bwd_shift_header() -> str:
    return """
static __global__ void fused_obs_roll_bwd_shift_k(
    const float* __restrict__ gnew,
    float* __restrict__ gold,
    int B, int T, int F
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot = B * T * F;
    if (idx >= tot) return;
    const int f = idx % F;
    const int bt = idx / F;
    const int t = bt % T;
    const int b = bt / T;
    gold[idx] = (t == 0) ? 0.0f : gnew[(b * T + (t - 1)) * F + f];
}
"""


# =============================================================================
# 6. FusedPolicyDecIn: concat([z [B,Z], ((obs_hist [B,T,F] - mean[F]) * inv_std[F]).reshape(B,T*F)])
#    Eliminates obs_norm + reshape + concat setitem/getitem in MorphMimicPolicy.decode!
# =============================================================================

_DEC_IN_FWD_CPU = r"""
    const int B = in0_shape0, Z = in0_shape1, T = in1_shape1, F = in1_shape2;
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < B; ++b) {
        for (int z = 0; z < Z; ++z) @out0(b, z) = @in0(b, z);
        for (int t = 0; t < T; ++t)
            for (int f = 0; f < F; ++f)
                @out0(b, Z + t * F + f) = (@in1(b, t, f) - @in2(f)) * @in3(f);
    }
"""

_DEC_IN_BWD_CPU = r"""
    const int B = out0_shape0, Z = out0_shape1, T = out1_shape1, F = out1_shape2;
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < B; ++b) {
        for (int z = 0; z < Z; ++z) @out0(b, z) = @in0(b, z);
        for (int t = 0; t < T; ++t)
            for (int f = 0; f < F; ++f)
                @out1(b, t, f) = @in0(b, Z + t * F + f) * @in1(f);
    }
"""


def _make_dec_in_fwd_header() -> str:
    return """
static __global__ void fused_dec_in_fwd_k(
    const float* __restrict__ z,
    const float* __restrict__ hist,
    const float* __restrict__ mean,
    const float* __restrict__ inv_std,
    float* __restrict__ out,
    int B, int Z, int T, int F
) {
    const int D = Z + T * F;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * D) return;
    const int d = idx % D;
    const int b = idx / D;
    if (d < Z) {
        out[idx] = z[b * Z + d];
    } else {
        const int rem = d - Z;
        const int f = rem % F;
        out[idx] = (hist[b * (T * F) + rem] - mean[f]) * inv_std[f];
    }
}
"""


def _make_dec_in_bwd_header() -> str:
    return """
static __global__ void fused_dec_in_bwd_k(
    const float* __restrict__ gy,
    const float* __restrict__ inv_std,
    float* __restrict__ gz,
    float* __restrict__ ghist,
    int B, int Z, int T, int F
) {
    const int D = Z + T * F;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * D) return;
    const int d = idx % D;
    const int b = idx / D;
    if (d < Z) {
        gz[b * Z + d] = gy[idx];
    } else {
        const int rem = d - Z;
        const int f = rem % F;
        ghist[b * (T * F) + rem] = gy[idx] * inv_std[f];
    }
}
"""


class FusedPolicyDecIn(Function):
    """Single-kernel `concat([z, obs_norm(obs_hist).reshape(B, T*F)])` -> `[B, Z + T*F]`."""

    def execute(self, z: jt.Var, obs_hist: jt.Var, obs_mean: jt.Var, obs_inv_std: jt.Var) -> jt.Var:
        B, Z = int(z.shape[0]), int(z.shape[1])
        T, F = int(obs_hist.shape[1]), int(obs_hist.shape[2])
        D = Z + T * F
        self._saved = (obs_inv_std, B, Z, T, F)
        return jt.code(
            shape=(B, D),
            dtype="float32",
            inputs=[z, obs_hist, obs_mean, obs_inv_std],
            cuda_header=_make_dec_in_fwd_header(),
            cuda_src=(
                "int B=in0_shape0, Z=in0_shape1, T=in1_shape1, F=in1_shape2;\n"
                "int tot=B*(Z+T*F); if(tot>0) fused_dec_in_fwd_k<<<(tot+255)/256, 256>>>(\n"
                "  in0_p, in1_p, in2_p, in3_p, out0_p, B, Z, T, F);\n"
            ),
            cpu_src=_DEC_IN_FWD_CPU,
        )

    def grad(self, gy: jt.Var):
        obs_inv_std, B, Z, T, F = self._saved
        gz, ghist = jt.code(
            shapes=[(B, Z), (B, T, F)],
            dtypes=["float32", "float32"],
            inputs=[gy, obs_inv_std],
            cuda_header=_make_dec_in_bwd_header(),
            cuda_src=(
                "int B=out0_shape0, Z=out0_shape1, T=out1_shape1, F=out1_shape2;\n"
                "int tot=B*(Z+T*F); if(tot>0) fused_dec_in_bwd_k<<<(tot+255)/256, 256>>>(\n"
                "  in0_p, in1_p, out0_p, out1_p, B, Z, T, F);\n"
            ),
            cpu_src=_DEC_IN_BWD_CPU,
        )
        im = getattr(self, "input_mask", [0, 0, -2, -2])
        return (gz if im[0] >= 0 else None, ghist if im[1] >= 0 else None, None, None)


