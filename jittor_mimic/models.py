"""Pure-Jittor MorphMimic / SuperMimic Policy, DelayAwareWorldModel, and Critics.

Exact architectural and numerical mirror of the PyTorch MorphMimic-Q1 networks:
  - `RunningNorm`: Welford running mean/variance normalizer (frozen buffers via `.stop_grad()`).
  - `MorphMimicPolicy`: Decoupled `MotionEncoder(530 -> z_32, tanh)` + `SharedDecoder(z_32 + obs_720 -> 22)`.
  - `DelayAwareWorldModel`: `(2048, 2048, 2048)` SiLU+LayerNorm frame-local physics predictor
    observing `[invariant_state, action, context_30, prev_action]` and integrating on SO(3).
  - `MorphMimicCritic`: LayerNorm+SiLU value network with smooth softplus `value_max` cap.
  - `AsymmetricPPOCritic`: Unbounded LayerNorm+SiLU privileged critic for Stage-2 PPO.
"""

from __future__ import annotations

from collections.abc import Sequence

import jittor as jt
from jittor import nn

from .fused_ops import FusedBiasLayerNormSiLU, FusedPolicyDecIn, FusedWMPost, FusedWMPre
from .geometry import State, invariant_features, mat33_mul, matvec, so3_exp, so3_log, transpose_last2, yaw_mat


class ELU(nn.Module):
    def __init__(self, alpha: float = 1.0) -> None:
        super().__init__()
        self.alpha = float(alpha)

    def execute(self, x: jt.Var) -> jt.Var:
        # Clamp input <= 0 before exp to prevent 0 * inf = NaN in ternary backward when x > 88.7!
        return jt.ternary(x > 0.0, x, self.alpha * (jt.exp(jt.minimum(x, 0.0)) - 1.0))


class SiLU(nn.Module):
    def execute(self, x: jt.Var) -> jt.Var:
        return x * jt.sigmoid(x)


def build_mlp(
    in_dim: int,
    hidden: Sequence[int],
    out_dim: int,
    *,
    act: str = "elu",
    layer_norm: bool = False,
) -> nn.Sequential:
    act_cls = ELU if act.lower() == "elu" else SiLU
    layers: list[nn.Module] = []
    dim = int(in_dim)
    for h in hidden:
        h_int = int(h)
        layers.append(nn.Linear(dim, h_int))
        if layer_norm:
            layers.append(nn.LayerNorm(h_int))
        layers.append(act_cls())
        dim = h_int
    layers.append(nn.Linear(dim, int(out_dim)))
    return nn.Sequential(*layers)


class RunningNorm(nn.Module):
    """Welford running normalizer matching `unisupermimic.networks.RunningNorm` bit-for-bit."""

    def __init__(self, dim: int, max_count: float = 2e8, eps: float = 1e-2) -> None:
        super().__init__()
        self.dim = int(dim)
        self.max_count = float(max_count)
        self.eps = float(eps)
        self.mean = jt.zeros((self.dim,), dtype="float32").stop_grad()
        self.var = jt.ones((self.dim,), dtype="float32").stop_grad()
        self.count = jt.zeros((1,), dtype="float32").stop_grad()

    def update(self, x: jt.Var) -> None:
        with jt.no_grad():
            if float(self.count.item()) >= self.max_count:
                return
            xf = x.reshape(-1, self.dim).float32()
            n_b = float(xf.shape[0])
            b_mean = xf.mean(dim=0)
            b_var = ((xf - b_mean) ** 2).mean(dim=0)
            c0 = self.count[0]
            total = c0 + n_b
            delta = b_mean - self.mean
            new_mean = self.mean + delta * (n_b / total)
            new_var = (self.var * c0 + b_var * n_b + (delta * delta) * (c0 * n_b / total)) / total
            self.mean = new_mean.stop_grad()
            self.var = new_var.stop_grad()
            self.count = jt.array([float(total.item())], dtype="float32").stop_grad()
            jt.sync([self.mean, self.var, self.count])

    def std(self) -> jt.Var:
        return jt.sqrt(self.var + (self.eps * self.eps))

    def inv_std(self) -> jt.Var:
        return 1.0 / jt.sqrt(self.var + (self.eps * self.eps))

    def execute(self, x: jt.Var) -> jt.Var:
        return (x - self.mean) / self.std()


def _extract_ln_silu_triples(net: nn.Sequential) -> tuple[list[tuple[nn.Linear, nn.LayerNorm]], nn.Linear] | None:
    """Detect `(Linear, LayerNorm, SiLU)* + Linear` pattern while preserving exact state_dict."""
    mods = list(net.layers.values()) if hasattr(net, "layers") else list(net.modules())[1:]
    if len(mods) < 4 or (len(mods) - 1) % 3 != 0:
        return None
    triples: list[tuple[nn.Linear, nn.LayerNorm]] = []
    for i in range(0, len(mods) - 1, 3):
        lin, ln, act = mods[i], mods[i + 1], mods[i + 2]
        if not (isinstance(lin, nn.Linear) and isinstance(ln, nn.LayerNorm) and isinstance(act, SiLU)):
            return None
        triples.append((lin, ln))
    out_lin = mods[-1]
    if not isinstance(out_lin, nn.Linear):
        return None
    return triples, out_lin


def _run_fused_ln_silu_mlp(
    net: nn.Sequential,
    x: jt.Var,
    *,
    fp16_cache: list[tuple[jt.Var, jt.Var, jt.Var, jt.Var]] | None = None,
    fp16_out: tuple[jt.Var, jt.Var] | None = None,
) -> jt.Var:
    """Execute `(Linear + Bias + LayerNorm + SiLU)* + Linear` via cuBLAS GEMM + warp-shuffle `FusedBiasLayerNormSiLU`."""
    if fp16_cache is not None and fp16_out is not None:
        h = x.cast("float16")
        for w_t16, lb, gamma, beta in fp16_cache:
            h = jt.matmul(h, w_t16)
            h = FusedBiasLayerNormSiLU.apply(h, lb, gamma, beta)
        out_wt16, out_b = fp16_out
        y = jt.matmul(h, out_wt16).float32()
        return y + out_b if out_b is not None else y

    parsed = _extract_ln_silu_triples(net)
    if parsed is None:
        return net(x)
    triples, out_lin = parsed
    h = x
    for lin, ln in triples:
        h = jt.matmul(h, lin.weight.transpose())
        lb = lin.bias if lin.bias is not None else jt.zeros((int(lin.weight.shape[0]),), dtype=h.dtype).stop_grad()
        h = FusedBiasLayerNormSiLU.apply(h, lb, ln.weight, ln.bias)
    return out_lin(h)


class MorphMimicPolicy(nn.Module):
    """Decoupled `MotionEncoder(goal_530 -> z_32, tanh)` + `SharedDecoder(z_32 + obs_720 -> 22)`."""

    def __init__(
        self,
        obs_dim: int = 72,
        goal_dim: int = 530,
        hist: int = 10,
        z_dim: int = 32,
        num_joints: int = 22,
        enc_hidden: Sequence[int] = (1024, 512, 256),
        dec_hidden: Sequence[int] = (1024, 512, 256),
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.goal_dim = int(goal_dim)
        self.hist = int(hist)
        self.z_dim = int(z_dim)
        self.num_joints = int(num_joints)
        self.enc_hidden = tuple(int(h) for h in enc_hidden)
        self.dec_hidden = tuple(int(h) for h in dec_hidden)

        self.goal_norm = RunningNorm(self.goal_dim)
        self.obs_norm = RunningNorm(self.obs_dim)
        self.enc = build_mlp(self.goal_dim, self.enc_hidden, self.z_dim, act="elu", layer_norm=False)
        self.dec = build_mlp(
            self.z_dim + self.obs_dim * self.hist,
            self.dec_hidden,
            self.num_joints,
            act="elu",
            layer_norm=False,
        )
        out_layer = list(self.dec.layers.values())[-1] if hasattr(self.dec, "layers") else list(self.dec.modules())[-1]
        if isinstance(out_layer, nn.Linear):
            with jt.no_grad():
                out_layer.weight.assign(out_layer.weight * 0.01)
                if out_layer.bias is not None:
                    out_layer.bias.assign(jt.zeros_like(out_layer.bias))
            out_layer.weight.start_grad()
            if out_layer.bias is not None:
                out_layer.bias.start_grad()

    def encode(self, goal: jt.Var) -> jt.Var:
        return jt.tanh(self.enc(self.goal_norm(goal)))

    def encode_normed(self, goal_normed: jt.Var) -> jt.Var:
        return jt.tanh(self.enc(goal_normed))

    def decode(self, latent: jt.Var, obs_hist: jt.Var) -> jt.Var:
        obs_normed = self.obs_norm(obs_hist)
        obs_flat = obs_normed.reshape(list(obs_normed.shape[:-2]) + [self.hist * self.obs_dim])
        return self.dec(jt.concat([latent, obs_flat], dim=-1))

    def decode_fused(self, latent: jt.Var, obs_hist: jt.Var, obs_inv_std: jt.Var | None = None) -> jt.Var:
        if obs_hist.ndim == 3:
            inv_s = self.obs_norm.inv_std() if obs_inv_std is None else obs_inv_std
            dec_in = FusedPolicyDecIn.apply(latent, obs_hist, self.obs_norm.mean, inv_s)
            return self.dec(dec_in)
        return self.decode(latent, obs_hist)

    def execute(self, obs_hist: jt.Var, goal: jt.Var) -> jt.Var:
        return self.decode(self.encode(goal), obs_hist)

    def forward_with_latent(self, obs_hist: jt.Var, goal: jt.Var) -> tuple[jt.Var, jt.Var]:
        z = self.encode(goal)
        return self.decode(z, obs_hist), z


class DelayAwareWorldModel(nn.Module):
    """Differentiable SO(3)-integrated frame-local World Model observing `(state, a, ctx_30, a_prev)`."""

    def __init__(
        self,
        hidden: Sequence[int] = (2048, 2048, 2048),
        num_joints: int = 22,
        context_dim: int = 30,
    ) -> None:
        super().__init__()
        self.num_joints = int(num_joints)
        self.context_dim = int(context_dim)
        self.in_dim = 13 + 4 * self.num_joints + self.context_dim
        self.out_dim = 12 + 2 * self.num_joints
        self.net = build_mlp(self.in_dim, hidden, self.out_dim, act="silu", layer_norm=True)
        out_layer = list(self.net.layers.values())[-1] if hasattr(self.net, "layers") else list(self.net.modules())[-1]
        if isinstance(out_layer, nn.Linear):
            with jt.no_grad():
                out_layer.weight.assign(jt.zeros_like(out_layer.weight))
                if out_layer.bias is not None:
                    out_layer.bias.assign(jt.zeros_like(out_layer.bias))
            out_layer.weight.start_grad()
            if out_layer.bias is not None:
                out_layer.bias.start_grad()
        self.in_norm = RunningNorm(self.in_dim)
        self.out_norm = RunningNorm(self.out_dim, eps=1e-4)
        self.use_fused: bool = True
        self._fp16_cache: list[tuple[jt.Var, jt.Var, jt.Var, jt.Var]] | None = None
        self._fp16_out: tuple[jt.Var, jt.Var] | None = None

    def set_fp16_frozen(self, enabled: bool = True) -> None:
        """Cache FP16 transposed Linear weights for frozen WM imagination (`CUBLAS_COMPUTE_32F` TensorCores!)."""
        if not enabled:
            self._fp16_cache = None
            self._fp16_out = None
            return
        parsed = _extract_ln_silu_triples(self.net)
        if parsed is None:
            return
        triples, out_lin = parsed
        self._fp16_cache = [
            (
                lin.weight.transpose().cast("float16").stop_grad(),
                (lin.bias.stop_grad() if lin.bias is not None else jt.zeros((int(lin.weight.shape[0]),), dtype="float32").stop_grad()),
                ln.weight.stop_grad(),
                ln.bias.stop_grad(),
            )
            for lin, ln in triples
        ]
        self._fp16_out = (
            out_lin.weight.transpose().cast("float16").stop_grad(),
            out_lin.bias.stop_grad() if out_lin.bias is not None else None,
        )

    def _forward_net(self, wm_in_normed: jt.Var) -> jt.Var:
        if self.use_fused:
            return _run_fused_ln_silu_mlp(
                self.net, wm_in_normed, fp16_cache=self._fp16_cache, fp16_out=self._fp16_out
            )
        return self.net(wm_in_normed)

    def inputs(
        self,
        state: State,
        action: jt.Var,
        normalized_context: jt.Var,
        prev_action: jt.Var | None = None,
    ) -> jt.Var:
        if prev_action is None:
            prev_action = jt.zeros_like(action)
        return jt.concat([invariant_features(state), action, normalized_context, prev_action], dim=-1)

    @staticmethod
    def targets(state: State, next_state: State) -> jt.Var:
        position, rotation, lin_vel, ang_vel, joint_pos, joint_vel = state
        n_pos, n_rot, n_lv, n_av, n_q, n_qd = next_state
        heading_t = transpose_last2(yaw_mat(rotation))
        rot_t = transpose_last2(rotation)
        return jt.concat(
            [
                matvec(heading_t, n_pos - position),
                so3_log(mat33_mul(rot_t, n_rot)),
                matvec(rot_t, n_lv - lin_vel),
                matvec(rot_t, n_av - ang_vel),
                n_q - joint_pos,
                n_qd - joint_vel,
            ],
            dim=-1,
        )

    def step(
        self,
        state: State,
        action: jt.Var,
        normalized_context: jt.Var,
        prev_action: jt.Var | None = None,
        *,
        in_inv_std: jt.Var | None = None,
        out_std: jt.Var | None = None,
    ) -> State:
        position, rotation, lin_vel, ang_vel, joint_pos, joint_vel = state
        if self.use_fused and position.ndim == 2:
            if prev_action is None:
                prev_action = jt.zeros_like(action)
            inv_s = self.in_norm.inv_std() if in_inv_std is None else in_inv_std
            o_std = self.out_norm.std() if out_std is None else out_std
            wm_in = FusedWMPre.apply(
                position, rotation, lin_vel, ang_vel, joint_pos, joint_vel,
                action, normalized_context, prev_action, self.in_norm.mean, inv_s,
            )
            pred = self._forward_net(wm_in)
            return FusedWMPost.apply(
                position, rotation, lin_vel, ang_vel, joint_pos, joint_vel,
                pred, self.out_norm.mean, o_std,
            )
        pred = self._forward_net(self.in_norm(self.inputs(state, action, normalized_context, prev_action=prev_action)))
        inc = pred * self.out_norm.std() + self.out_norm.mean
        J = self.num_joints
        d_pos = inc[..., 0:3]
        d_rot = inc[..., 3:6]
        d_lv = inc[..., 6:9]
        d_av = inc[..., 9:12]
        d_q = inc[..., 12 : 12 + J]
        d_qd = inc[..., 12 + J : 12 + 2 * J]

        heading = yaw_mat(rotation)
        return (
            position + matvec(heading, d_pos),
            mat33_mul(rotation, so3_exp(d_rot)),
            lin_vel + matvec(rotation, d_lv),
            ang_vel + matvec(rotation, d_av),
            joint_pos + d_q,
            joint_vel + d_qd,
        )

    @staticmethod
    def state_error(predicted_state: State, state: State) -> jt.Var:
        return DelayAwareWorldModel.targets(state, predicted_state)


class MorphMimicCritic(nn.Module):
    """LayerNorm+SiLU Critic with smooth softplus upper cap `value_max - softplus(value_max - v)`."""

    def __init__(
        self,
        in_dim: int = 690,
        hidden: Sequence[int] = (512, 512, 256),
        value_max: float = 10.0,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.value_max = float(value_max)
        self.norm = RunningNorm(self.in_dim)
        self.net = build_mlp(self.in_dim, hidden, 1, act="silu", layer_norm=True)
        self.use_fused: bool = True
        self._fp16_cache: list[tuple[jt.Var, jt.Var, jt.Var, jt.Var]] | None = None
        self._fp16_out: tuple[jt.Var, jt.Var] | None = None

    def set_fp16_frozen(self, enabled: bool = True) -> None:
        """Cache FP16 transposed Linear weights for frozen Critic evaluation."""
        if not enabled:
            self._fp16_cache = None
            self._fp16_out = None
            return
        parsed = _extract_ln_silu_triples(self.net)
        if parsed is None:
            return
        triples, out_lin = parsed
        self._fp16_cache = [
            (
                lin.weight.transpose().cast("float16").stop_grad(),
                (lin.bias.stop_grad() if lin.bias is not None else jt.zeros((int(lin.weight.shape[0]),), dtype="float32").stop_grad()),
                ln.weight.stop_grad(),
                ln.bias.stop_grad(),
            )
            for lin, ln in triples
        ]
        self._fp16_out = (
            out_lin.weight.transpose().cast("float16").stop_grad(),
            out_lin.bias.stop_grad() if out_lin.bias is not None else None,
        )

    def execute(self, x: jt.Var) -> jt.Var:
        xn = self.norm(x)
        raw = (
            _run_fused_ln_silu_mlp(self.net, xn, fp16_cache=self._fp16_cache, fp16_out=self._fp16_out).squeeze(-1)
            if self.use_fused
            else self.net(xn).squeeze(-1)
        )
        diff = self.value_max - raw
        # Numerically stable softplus(diff) = max(diff, 0) + log(1 + exp(-|diff|))
        sp = jt.maximum(diff, 0.0) + jt.log(1.0 + jt.exp(-jt.abs(diff)))
        return self.value_max - sp


class AsymmetricPPOCritic(nn.Module):
    """Unbounded LayerNorm+SiLU Privileged Critic for Stage-2 On-Policy PPO."""

    def __init__(self, in_dim: int = 697, hidden: Sequence[int] = (768, 512, 256)) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.norm = RunningNorm(self.in_dim)
        self.net = build_mlp(self.in_dim, hidden, 1, act="silu", layer_norm=True)
        self.use_fused: bool = True
        out_layer = list(self.net.layers.values())[-1] if hasattr(self.net, "layers") else list(self.net.modules())[-1]
        if isinstance(out_layer, nn.Linear):
            with jt.no_grad():
                out_layer.weight.assign(out_layer.weight * 0.1)
                if out_layer.bias is not None:
                    out_layer.bias.assign(jt.zeros_like(out_layer.bias))
            out_layer.weight.start_grad()
            if out_layer.bias is not None:
                out_layer.bias.start_grad()

    def execute(self, x: jt.Var) -> jt.Var:
        xn = self.norm(x)
        if self.use_fused:
            return _run_fused_ln_silu_mlp(self.net, xn).squeeze(-1)
        return self.net(xn).squeeze(-1)
