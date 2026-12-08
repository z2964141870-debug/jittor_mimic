#!/usr/bin/env python3
"""Minimal End-to-End Jittor Usage Example (Zero PyTorch, Synthetic 22-DoF Humanoid).

Demonstrates the 4 core Jittor patterns from this repository in ~70 lines:
  1. Single-kernel inline `jt.code` Differentiable Forward Kinematics (`FusedHumanoidFK`)
  2. Multi-step `H=24` World-Model BPTT with fused `jt.code` LayerNorm+SiLU & MDP kernels
  3. Safe Jittor gradient rules (`clone().stop_grad()`, TensorCore flag selection)
  4. Direct Pure-Jittor -> ONNX Opset-17 export & FP32 ORT verification
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile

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
    export_jittor_policy_to_onnx,
    so3_exp,
)
from jittor_mimic.imagination import imagine_bptt_loss  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cuda", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--horizon", type=int, default=8)
    args = ap.parse_args()

    assert "torch" not in sys.modules
    jt.flags.use_cuda = int(args.cuda)
    jt.flags.use_tensorcore = 2 if args.cuda else 0  # Use tc=2 for BPTT; use tc=1 (TF32) for on-policy PPO!

    # 1. Robot-agnostic differentiable FK (uses built-in synthetic 26-body / 22-DoF demo tree; pass your own JSON!)
    kin = DifferentiableKinematics(use_fused=True)
    mdp = MorphMimicMDP(kin)
    pi = MorphMimicPolicy()
    wm = DelayAwareWorldModel(hidden=(256, 256))
    critic = MorphMimicCritic(in_dim=690, hidden=(128, 128), value_max=15.0)
    for m in (wm, critic):
        for p in m.parameters():
            p.stop_grad()

    # 2. Synthetic batch + single H-step differentiable World-Model BPTT update
    B, H = args.batch, args.horizon
    rng = np.random.default_rng(0)
    p0 = jt.array(np.tile([0.0, 0.0, 0.85], (B, 1)).astype(np.float32))
    R0 = so3_exp(jt.array(rng.normal(0.0, 0.05, size=(B, 3)).astype(np.float32)))
    v0, w0 = jt.zeros((B, 3), dtype="float32"), jt.zeros((B, 3), dtype="float32")
    q0, qd0 = jt.zeros((B, 22), dtype="float32"), jt.zeros((B, 22), dtype="float32")
    st0 = (p0, R0, v0, w0, q0, qd0)
    prev_a0 = jt.zeros((B, 22), dtype="float32")
    xi = jt.zeros((B, 30), dtype="float32")
    xi[:, 0] = 0.75; xi[:, 26] = 1.0; xi[:, 27] = 1.0; xi[:, 29] = 0.008
    obs_hist = mdp.obs(st0, prev_a0, xi).unsqueeze(1).broadcast((B, 10, 72))

    bp0, bR0, bv0, bw0 = kin.forward(p0, R0, v0, w0, q0, qd0)
    ref_step = {
        "root_p": p0.clone().stop_grad(), "root_R": R0.clone().stop_grad(),
        "root_v": v0.clone().stop_grad(), "q": q0.clone().stop_grad(),
        "body_p": bp0.clone().stop_grad(), "body_R": bR0.clone().stop_grad(),
        "body_v": bv0.clone().stop_grad(), "body_w": bw0.clone().stop_grad(),
    }
    gw = (
        q0.unsqueeze(1).broadcast((B, 10, 22)).clone().stop_grad(),
        qd0.unsqueeze(1).broadcast((B, 10, 22)).clone().stop_grad(),
        p0.unsqueeze(1).broadcast((B, 10, 3)).clone().stop_grad(),
        R0.unsqueeze(1).broadcast((B, 10, 3, 3)).clone().stop_grad(),
    )

    opt = jt.optim.Adam([p for p in pi.parameters() if not p.is_stop_grad()], lr=1e-4)
    loss, stats = imagine_bptt_loss(
        pi, wm, critic, mdp, st0, obs_hist, prev_a0, xi,
        [ref_step] * H, [gw] * (H + 1), use_fused=True,
    )
    opt.step(loss)
    print(f"[BPTT OK] loss={stats['imag_loss']:.4f}, imag_rew={stats['imag_rew_mean']:.4f}, torch={'torch' in sys.modules}")

    # 3. Direct Pure-Jittor -> ONNX Opset-17 export & FP32 ORT verification
    with tempfile.TemporaryDirectory() as td:
        manifest = export_jittor_policy_to_onnx(pi, td, source_tag="demo_synthetic")
        e2e = manifest["models"]["motion_e2e"]
        print(f"[ONNX OK] max_err={e2e['max_err']:.2e}, 1T p99={e2e['p99_ms']:.3f}ms")


if __name__ == "__main__":
    main()
