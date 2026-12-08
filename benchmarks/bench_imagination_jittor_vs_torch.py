#!/usr/bin/env python3
"""Standalone Pure-Jittor Benchmark for Differentiable Humanoid World-Model Control.

Benchmarks the core hot-path workloads on a synthetic 26-body / 22-DoF humanoid (ZERO PyTorch, ZERO private assets):
  1. Batched 14-body `FusedHumanoidFK` (forward + backward)
  2. `MorphMimicPolicy` batch=1 control inference latency
  3. Full `H=24`-step Differentiable World-Model BPTT Imagination (`forward + backward`)

Example (RTX 3090 GPU):
  use_cuda=1 .venv/bin/python benchmarks/bench_imagination_jittor_vs_torch.py \
    --batch 1536 --horizon 24 --iters 10 --cuda 1 --tensorcore 2
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def bench_jittor(
    batch_size: int,
    horizon: int,
    iters: int,
    use_cuda: bool,
    *,
    use_fused_fk: bool = True,
    use_fused_ops: bool = True,
    tensorcore: int = 2,
    fp16_wm: bool = False,
) -> dict[str, float]:
    os.environ["use_cuda"] = "1" if use_cuda else "0"
    import jittor as jt

    jt.flags.use_cuda = 1 if use_cuda else 0
    jt.flags.use_tensorcore = int(tensorcore)
    from jittor_mimic import (
        DelayAwareWorldModel,
        DifferentiableKinematics,
        MorphMimicCritic,
        MorphMimicMDP,
        MorphMimicPolicy,
        MorphMimicRewardCfg,
        so3_exp,
    )
    from jittor_mimic.imagination import imagine_bptt_loss

    kin = DifferentiableKinematics(use_fused=use_fused_fk)
    mdp = MorphMimicMDP(kin, cfg=MorphMimicRewardCfg())
    pi = MorphMimicPolicy()
    wm = DelayAwareWorldModel()
    critic = MorphMimicCritic(in_dim=690, value_max=15.0)
    wm.use_fused = use_fused_ops
    critic.use_fused = use_fused_ops
    for m in (wm, critic):
        for p in m.parameters():
            p.stop_grad()
    if fp16_wm:
        wm.set_fp16_frozen(True)
        critic.set_fp16_frozen(True)

    B = batch_size
    rng = np.random.default_rng(0)
    p0 = jt.array(np.tile([0.0, 0.0, 0.85], (B, 1)).astype(np.float32))
    R0 = so3_exp(jt.array(rng.normal(0.0, 0.05, size=(B, 3)).astype(np.float32)))
    v0 = jt.zeros((B, 3), dtype="float32")
    w0 = jt.zeros((B, 3), dtype="float32")
    q0 = kin.default_q.unsqueeze(0).broadcast((B, 22))
    qd0 = jt.zeros((B, 22), dtype="float32")
    st0 = (p0, R0, v0, w0, q0, qd0)
    prev_a0 = jt.zeros((B, 22), dtype="float32")
    xi = jt.zeros((B, 30), dtype="float32")
    xi[:, 0] = 0.75; xi[:, 26] = 1.0; xi[:, 27] = 1.0; xi[:, 29] = 0.008
    obs_hist = mdp.obs(st0, prev_a0, xi).unsqueeze(1).broadcast((B, 10, 72))
    bp0, bR0, bv0, bw0 = kin.forward(p0, R0, v0, w0, q0, qd0)
    ref_step = {
        "root_p": p0.stop_grad(), "root_R": R0.stop_grad(), "root_v": v0.stop_grad(), "q": q0.stop_grad(),
        "body_p": bp0.stop_grad(), "body_R": bR0.stop_grad(), "body_v": bv0.stop_grad(), "body_w": bw0.stop_grad(),
    }
    ref_seq = [ref_step for _ in range(horizon)]
    gw = (
        q0.unsqueeze(1).broadcast((B, 10, 22)).stop_grad(),
        qd0.unsqueeze(1).broadcast((B, 10, 22)).stop_grad(),
        p0.unsqueeze(1).broadcast((B, 10, 3)).stop_grad(),
        R0.unsqueeze(1).broadcast((B, 10, 3, 3)).stop_grad(),
    )
    goal_windows = [gw for _ in range(horizon + 1)]
    opt = jt.optim.Adam(pi.parameters(), lr=1e-4)

    # 1. FK fwd+bwd
    qg = q0.copy()
    qg.start_grad()
    jt.sync_all(True)
    for _ in range(5):
        bp, _, _, _ = kin.forward(p0, R0, v0, w0, qg, qd0)
        _ = jt.grad((bp * bp).sum(), qg)
        jt.sync_all(True)
    t0 = time.perf_counter()
    for _ in range(iters * 5):
        bp, _, _, _ = kin.forward(p0, R0, v0, w0, qg, qd0)
        g = jt.grad((bp * bp).sum(), qg)
        g.sync()
    jt.sync_all(True)
    fk_ms = (time.perf_counter() - t0) * 1000.0 / (iters * 5)

    # 2. Policy batch=1 inference
    oh1 = obs_hist[:1].stop_grad()
    g1 = jt.zeros((1, 530), dtype="float32")
    for _ in range(5):
        pi(oh1, g1).sync()
    t0 = time.perf_counter()
    for _ in range(iters * 5):
        pi(oh1, g1).sync()
    jt.sync_all(True)
    pi1_ms = (time.perf_counter() - t0) * 1000.0 / (iters * 5)

    # 3. Full H-step differentiable World-Model BPTT
    for _ in range(3):
        loss, _ = imagine_bptt_loss(
            pi, wm, critic, mdp, st0, obs_hist, prev_a0, xi, ref_seq, goal_windows,
            compute_stats=False, use_fused=use_fused_ops,
        )
        opt.step(loss)
        jt.sync_all(True)
    t0 = time.perf_counter()
    for _ in range(iters):
        loss, _ = imagine_bptt_loss(
            pi, wm, critic, mdp, st0, obs_hist, prev_a0, xi, ref_seq, goal_windows,
            compute_stats=False, use_fused=use_fused_ops,
        )
        opt.step(loss)
        jt.sync_all(True)
    bptt_ms = (time.perf_counter() - t0) * 1000.0 / iters

    return {
        "fk_fwd_bwd_ms": round(fk_ms, 3),
        "policy_b1_ms": round(pi1_ms, 3),
        "bptt_H_ms": round(bptt_ms, 2),
        "imagined_steps_per_s": int(round(B * horizon / (bptt_ms / 1000.0))),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["jittor"], default="jittor")
    ap.add_argument("--batch", type=int, default=1536)
    ap.add_argument("--horizon", type=int, default=24)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--cuda", type=int, default=1)
    ap.add_argument("--fused-fk", type=int, default=1)
    ap.add_argument("--fused-ops", type=int, default=1)
    ap.add_argument("--tensorcore", type=int, default=2)
    ap.add_argument("--fp16-wm", type=int, default=0)
    args = ap.parse_args()
    res = bench_jittor(
        args.batch, args.horizon, args.iters, bool(args.cuda),
        use_fused_fk=bool(args.fused_fk),
        use_fused_ops=bool(args.fused_ops),
        tensorcore=int(args.tensorcore),
        fp16_wm=bool(args.fp16_wm),
    )
    print(
        f"[jittor cuda={args.cuda} fk={args.fused_fk} fops={args.fused_ops} "
        f"tc={args.tensorcore} fp16wm={args.fp16_wm} B={args.batch} H={args.horizon}] {res}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
