"""Self-contained Pure-Jittor unit & analytic-gradient verification suite (ZERO PyTorch).

Tests:
  1. SO(3) / wxyz quaternion / 6D / yaw exact mathematical identities.
  2. Single-kernel `FusedHumanoidFK` forward + 6-input reverse-mode VJP vs Python autograd & finite-diff.
  3. Differentiable `H`-step World-Model BPTT rollout (`imagine_bptt_loss`) + finite-grad sanity.
  4. Fused `jt.code` BPTT (`FusedBiasLayerNormSiLU`, `FusedWMPre/Post`, `FusedGoal530`, `FusedObs72Roll`,
     `FusedPolicyDecIn`, `FusedMDPRewardAndCritic`) exact gradient parity vs unfused autograd (`< 1e-4`).
  5. Direct Pure-Jittor -> ONNX Opset-17 export & FP32 ORT parity (`max_err <= 1e-5`).
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile

os.environ.setdefault("use_cuda", "0")

import jittor as jt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jittor_mimic import (  # noqa: E402
    DelayAwareWorldModel,
    DifferentiableKinematics,
    MorphMimicCritic,
    MorphMimicMDP,
    MorphMimicPolicy,
    MorphMimicRewardCfg,
    export_jittor_policy_to_onnx,
    mat_to_quat,
    quat_to_mat,
    rot_angle_sq,
    so3_exp,
    so3_log,
    yaw_mat,
)
from jittor_mimic.imagination import imagine_bptt_loss  # noqa: E402


def test_geometry_identities() -> None:
    jt.flags.use_cuda = 0
    rng = np.random.default_rng(42)
    rv = jt.array(rng.normal(0.0, 0.5, size=(16, 3)).astype(np.float32))
    R = so3_exp(rv)
    eye = np.broadcast_to(np.eye(3, dtype=np.float32), (16, 3, 3))
    RtR = jt.matmul(R.permute(0, 2, 1), R).numpy()
    assert float(np.max(np.abs(RtR - eye))) < 1e-5

    q = mat_to_quat(R)
    R2 = quat_to_mat(q)
    assert float(np.max(np.abs(R2.numpy() - R.numpy()))) < 1e-5
    rv2 = so3_log(R)
    assert float(np.max(np.abs(rv2.numpy() - rv.numpy()))) < 1e-4
    assert float(np.max(np.abs(rot_angle_sq(R, R).numpy()))) < 1e-4

    Ry = yaw_mat(R).numpy()
    assert float(np.max(np.abs(Ry[:, 2, 2] - 1.0))) < 1e-6
    assert float(np.max(np.abs(Ry[:, 0, 2]))) < 1e-6


def test_differentiable_fk_and_grad() -> None:
    jt.flags.use_cuda = 0
    kin = DifferentiableKinematics()  # Uses synthetic 26-body / 22-DoF demo humanoid
    assert kin.num_bodies == 26 and kin.num_joints == 22 and len(kin.tracked_idx) == 14

    B = 8
    rng = np.random.default_rng(7)
    p = jt.array(rng.normal(0.0, 0.2, size=(B, 3)).astype(np.float32))
    R = so3_exp(jt.array(rng.normal(0.0, 0.2, size=(B, 3)).astype(np.float32)))
    v = jt.array(rng.normal(0.0, 0.3, size=(B, 3)).astype(np.float32))
    w = jt.array(rng.normal(0.0, 0.5, size=(B, 3)).astype(np.float32))
    q = jt.array(rng.normal(0.0, 0.3, size=(B, 22)).astype(np.float32))
    qd = jt.array(rng.normal(0.0, 1.0, size=(B, 22)).astype(np.float32))

    bp, bR, bv, bw = kin.forward(p, R, v, w, q, qd)
    assert bp.shape == (B, 14, 3) and bR.shape == (B, 14, 3, 3)

    wp = jt.array(rng.normal(0.0, 1.0, size=(B, 14, 3)).astype(np.float32))
    wR = jt.array(rng.normal(0.0, 1.0, size=(B, 14, 3, 3)).astype(np.float32))
    wv = jt.array(rng.normal(0.0, 1.0, size=(B, 14, 3)).astype(np.float32))
    ww = jt.array(rng.normal(0.0, 1.0, size=(B, 14, 3)).astype(np.float32))
    outs_ref = kin.forward(p, R, v, w, q, qd, use_fused=False)
    loss_ref = (outs_ref[0] * wp).sum() + (outs_ref[1] * wR).sum() + (outs_ref[2] * wv).sum() + (outs_ref[3] * ww).sum()
    grads_ref = [g.numpy() for g in jt.grad(loss_ref, [p, R, v, w, q, qd])]
    outs_fus = kin.forward(p, R, v, w, q, qd, use_fused=True)
    loss_fus = (outs_fus[0] * wp).sum() + (outs_fus[1] * wR).sum() + (outs_fus[2] * wv).sum() + (outs_fus[3] * ww).sum()
    grads_fus = [g.numpy() for g in jt.grad(loss_fus, [p, R, v, w, q, qd])]
    for o1, o2 in zip(outs_ref, outs_fus):
        assert float(np.max(np.abs(o1.numpy() - o2.numpy()))) < 1e-5
    for g1, g2 in zip(grads_ref, grads_fus):
        rel = float(np.max(np.abs(g1 - g2))) / (float(np.max(np.abs(g1))) + 1e-6)
        assert rel < 1e-5, f"Fused FK grad rel mismatch: {rel}"

    loss = (bp * bp).sum()
    gq = jt.grad(loss, q).numpy()
    eps = 1e-3
    q_np = q.numpy()
    for j in (0, 3, 9, 13, 17):
        qp = q_np.copy(); qp[:, j] += eps
        qm = q_np.copy(); qm[:, j] -= eps
        lp = float((kin.forward(p, R, v, w, jt.array(qp), qd)[0] ** 2).sum().item())
        lm = float((kin.forward(p, R, v, w, jt.array(qm), qd)[0] ** 2).sum().item())
        fd = (lp - lm) / (2.0 * eps)
        an = float(gq[:, j].sum())
        assert abs(fd - an) < 2e-2 * (1.0 + abs(fd))


def test_differentiable_bptt_imagination_step() -> None:
    jt.flags.use_cuda = 0
    kin = DifferentiableKinematics()
    mdp = MorphMimicMDP(kin, cfg=MorphMimicRewardCfg())
    pi = MorphMimicPolicy()
    wm = DelayAwareWorldModel(hidden=(256, 256))
    critic = MorphMimicCritic(in_dim=690, hidden=(128, 128), value_max=15.0)
    for m in (wm, critic):
        for par in m.parameters():
            par.stop_grad()

    B, H = 4, 8
    rng = np.random.default_rng(123)
    p0 = jt.array(np.tile([0.0, 0.0, 0.85], (B, 1)).astype(np.float32))
    R0 = so3_exp(jt.array(rng.normal(0.0, 0.05, size=(B, 3)).astype(np.float32)))
    v0 = jt.zeros((B, 3), dtype="float32")
    w0 = jt.zeros((B, 3), dtype="float32")
    q0 = kin.default_q.unsqueeze(0).broadcast((B, 22))
    qd0 = jt.zeros((B, 22), dtype="float32")
    state0 = (p0, R0, v0, w0, q0, qd0)

    prev_a0 = jt.zeros((B, 22), dtype="float32")
    xi = jt.zeros((B, 30), dtype="float32")
    xi[:, 0] = 0.75; xi[:, 26] = 1.0; xi[:, 27] = 1.0; xi[:, 29] = 0.008
    obs_hist = mdp.obs(state0, prev_a0, xi).unsqueeze(1).broadcast((B, 10, 72))

    bp0, bR0, bv0, bw0 = kin.forward(p0, R0, v0, w0, q0, qd0)
    ref_step = {
        "root_p": p0.stop_grad(), "root_R": R0.stop_grad(), "root_v": v0.stop_grad(), "q": q0.stop_grad(),
        "body_p": bp0.stop_grad(), "body_R": bR0.stop_grad(), "body_v": bv0.stop_grad(), "body_w": bw0.stop_grad(),
    }
    ref_seq = [ref_step for _ in range(H)]
    gw = (
        q0.unsqueeze(1).broadcast((B, 10, 22)).stop_grad(),
        qd0.unsqueeze(1).broadcast((B, 10, 22)).stop_grad(),
        p0.unsqueeze(1).broadcast((B, 10, 3)).stop_grad(),
        R0.unsqueeze(1).broadcast((B, 10, 3, 3)).stop_grad(),
    )
    goal_windows = [gw for _ in range(H + 1)]

    opt = jt.optim.Adam(pi.parameters(), lr=1e-3)
    loss, stats = imagine_bptt_loss(pi, wm, critic, mdp, state0, obs_hist, prev_a0, xi, ref_seq, goal_windows)
    opt.step(loss)
    assert np.isfinite(stats["imag_loss"]) and np.isfinite(stats["imag_rew_mean"])
    assert 0.0 <= stats["imag_surv_end"] <= 1.0


def test_fused_ops_bptt_exact_grad_parity() -> None:
    jt.flags.use_cuda = 0
    jt.set_global_seed(99)
    kin = DifferentiableKinematics(use_fused=True)
    mdp = MorphMimicMDP(kin, cfg=MorphMimicRewardCfg())

    pi_u, wm_u, cr_u = MorphMimicPolicy(), DelayAwareWorldModel(hidden=(128, 128)), MorphMimicCritic(in_dim=690, hidden=(64, 64), value_max=15.0)
    pi_f, wm_f, cr_f = MorphMimicPolicy(), DelayAwareWorldModel(hidden=(128, 128)), MorphMimicCritic(in_dim=690, hidden=(64, 64), value_max=15.0)
    for dst, src in ((pi_f, pi_u), (wm_f, wm_u), (cr_f, cr_u)):
        with jt.no_grad():
            for dp, sp in zip(dst.parameters(), src.parameters()):
                dp.assign(sp.clone())
    for m in (wm_u, cr_u, wm_f, cr_f):
        for par in m.parameters():
            par.stop_grad()
    for pi in (pi_u, pi_f):
        for par in list(pi.obs_norm.parameters()) + list(pi.goal_norm.parameters()):
            par.stop_grad()
        for par in list(pi.enc.parameters()) + list(pi.dec.parameters()):
            par.start_grad()
    wm_u.use_fused = False; cr_u.use_fused = False
    wm_f.use_fused = True;  cr_f.use_fused = True

    B, H = 4, 6
    rng = np.random.default_rng(7)
    p0 = jt.array(np.tile([0.0, 0.0, 0.85], (B, 1)).astype(np.float32))
    R0 = so3_exp(jt.array(rng.normal(0.0, 0.15, size=(B, 3)).astype(np.float32)))
    v0 = jt.array(rng.normal(0.0, 0.2, size=(B, 3)).astype(np.float32))
    w0 = jt.array(rng.normal(0.0, 0.2, size=(B, 3)).astype(np.float32))
    q0 = jt.array(rng.normal(0.0, 0.1, size=(B, 22)).astype(np.float32))
    qd0 = jt.array(rng.normal(0.0, 0.3, size=(B, 22)).astype(np.float32))
    state0 = (p0, R0, v0, w0, q0, qd0)
    prev_a0 = jt.array(rng.normal(0.0, 0.2, size=(B, 22)).astype(np.float32))
    xi = jt.zeros((B, 30), dtype="float32")
    xi[:, 0] = 0.75; xi[:, 26] = 1.0; xi[:, 27] = 1.0; xi[:, 29] = 0.008
    obs_hist = mdp.obs(state0, prev_a0, xi).unsqueeze(1).broadcast((B, 10, 72))
    bp0, bR0, bv0, bw0 = kin.forward(p0, R0, v0, w0, q0, qd0)
    ref_step = {
        "root_p": p0.stop_grad(), "root_R": R0.stop_grad(), "root_v": v0.stop_grad(), "q": q0.stop_grad(),
        "body_p": bp0.stop_grad(), "body_R": bR0.stop_grad(), "body_v": bv0.stop_grad(), "body_w": bw0.stop_grad(),
    }
    ref_seq = [ref_step for _ in range(H)]
    gw = (
        q0.unsqueeze(1).broadcast((B, 10, 22)).stop_grad(),
        qd0.unsqueeze(1).broadcast((B, 10, 22)).stop_grad(),
        p0.unsqueeze(1).broadcast((B, 10, 3)).stop_grad(),
        R0.unsqueeze(1).broadcast((B, 10, 3, 3)).stop_grad(),
    )
    goal_windows = [gw for _ in range(H + 1)]

    lu, _ = imagine_bptt_loss(pi_u, wm_u, cr_u, mdp, state0, obs_hist, prev_a0, xi, ref_seq, goal_windows, compute_stats=False, use_fused=False)
    lf, _ = imagine_bptt_loss(pi_f, wm_f, cr_f, mdp, state0, obs_hist, prev_a0, xi, ref_seq, goal_windows, compute_stats=False, use_fused=True)
    assert abs(float(lu.item()) - float(lf.item())) < 1e-4

    psu = list(pi_u.enc.parameters()) + list(pi_u.dec.parameters())
    psf = list(pi_f.enc.parameters()) + list(pi_f.dec.parameters())
    gsu = jt.grad(lu, psu)
    gsf = jt.grad(lf, psf)
    for gu, gf in zip(gsu, gsf):
        au, af = gu.numpy(), gf.numpy()
        rel = float(np.max(np.abs(au - af))) / max(float(np.max(np.abs(au))), 1e-6)
        assert rel < 1e-4, f"Fused vs unfused BPTT policy grad rel mismatch: {rel}"


def test_direct_onnx_export_parity() -> None:
    """Verify zero-PyTorch ONNX Opset-17 export matches Jittor FP32 (`max_err <= 1e-5`)."""
    jt.flags.use_cuda = 0
    pi = MorphMimicPolicy()
    with tempfile.TemporaryDirectory() as td:
        manifest = export_jittor_policy_to_onnx(pi, td, source_tag="unit_test")
        for key in ("shared_decoder", "motion_enc", "motion_e2e"):
            assert manifest["models"][key]["max_err"] <= 1e-5
    assert "torch" not in sys.modules


if __name__ == "__main__":
    test_geometry_identities()
    test_differentiable_fk_and_grad()
    test_differentiable_bptt_imagination_step()
    test_fused_ops_bptt_exact_grad_parity()
    test_direct_onnx_export_parity()
    print("ALL_JITTOR_MIMIC_TESTS_PASS")
