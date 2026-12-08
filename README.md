# Jittor-Mimic

<h3 align="center">Zero-PyTorch Humanoid Whole-Body Motion Tracking & Real-Robot Deployment (Jittor + MuJoCo-Warp)</h3>

<p align="center">Language: English | <a href="README_zh.md">简体中文</a></p>

<p align="center">
  <a href="https://github.com/Jittor/jittor"><img src="https://img.shields.io/badge/Jittor-1.3.11-10B981" alt="Jittor"></a>
  <a href="https://github.com/google-deepmind/mujoco_warp"><img src="https://img.shields.io/badge/MuJoCo--Warp-3.17-2563EB" alt="MuJoCo-Warp"></a>
  <img src="https://img.shields.io/badge/PyTorch-0%25-6D28D9" alt="Zero PyTorch">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue" alt="Apache-2.0"></a>
</p>

**Jittor-Mimic** is a **0%-PyTorch** end-to-end humanoid whole-body motion tracking stack built on [Jittor](https://github.com/Jittor/jittor) and [MuJoCo-Warp](https://github.com/google-deepmind/mujoco_warp). On a single RTX 3090, it trains a 22-DoF Q1 policy from random weights to a **5-gate hardware-verified ONNX Opset-17 deploy bundle in ~2.1 hours** (`1.66×` faster end-to-end on Stage-1 World-Model online training; `5.4×–7.5×` faster on pure `H=24` BPTT).

<p align="center">
  <img src="docs/assets/architecture_pipeline.png" alt="Jittor-Mimic Pipeline" width="96%">
</p>

## Results vs PyTorch `v5.2` Real-Robot Release

Evaluated on the same frozen 500 Hz 5-sphere benchmarks (`ALL-481`, `095340`, `Q1-Bench v1`) and hardware preflight gates ([full tables & CSVs](docs/RESULTS.md)):

| Metric | `V8.1` (Old Real) | PyTorch `v5.2` (hist. `~5.6 h`) | **Pure-Jittor `v5.2` (`~2.1 h`, 0% PT)** |
| :--- | :---: | :---: | :---: |
| Stage-1 Online (`2048` envs, 500 Hz) | — | `0.97 it/s` (`85.9 m`/5k; `12.5k` cum.) | **`1.61 it/s` (`1.66×`)** (`51.7 m`/5k) |
| Stage-2 Warp PPO (`4096` envs, 500 Hz) | — | `62.9k/s` @4096 (`32.6k` @2048; `4.75k` it) | `54–59k/s` @4096 (`0.9×`, `76 m`/2.5k)* |
| Matched-Budget Total (`5k` S1 + `246M` S2) | — | `2.52 h` (`85.9 m + 65.1 m`) | **`2.13 h` (`1.18×` net)** (`51.7 m + 76.0 m`) |
| `ALL-481` Unseen (`ema`) | — | `99.8%`, `20.3 mm`, `Clip 2.0%` | **`99.4%`**, `21.5 mm`, `Clip 2.2%` |
| `095340` Real 1-Leg & Walk (18 runs) | — | `18/18` (`100%`) | **`18/18` (`100%`)** — zero falls |
| `095340` Harsh 1-Leg / Sole / Clip | — | `20.2/18.7 cm`, `0.97°`, `3.83%` | **`20.7/19.1 cm`, `0.56°`, `3.70%`** |
| `Q1-Bench v1` L1 Hard (10 clips) | — | `10/10`, `33.3 mm`, `9.4°` | `9/10`, **`31.8 mm`**, **`8.6°`** |
| `Q1-Bench v1` L2 Teleop (30 runs) | `22/30` | `30/30` (`10/10` all 3) | **`29/30`** (`10/10` Hard/Soft, `9/10` Harsh) |
| Direct ONNX Opset-17 & 5-Gate Preflight | — | `5/5 PASS` | **`5/5 PASS`** (`max_err 9e-7`, `1T 0.26 ms`) |

> **Key Takeaway — Earlier Convergence, Faster Model-Based Training, Comparable Performance**:
> - **Where Jittor wins big**: On Stage-1 World-Model BPTT (`2048` envs + 500 Hz Warp), Jittor is **`1.66×` faster end-to-end** (`51.7 m` vs `85.9 m` for equal `5k` iters; **`5.4×–7.5×`** on pure BPTT compute) and converges early to `99.4% ALL-481 / 20.4 mm`.
> - **Where Stage-2 is neck-and-neck (`*`)**: Model-free Warp PPO has no BPTT/FK backward (~75% pure Warp physics). At matched `4096` envs, Jittor runs `54–59k/s` vs PyTorch's `62.9k/s` (~10% gap due to manual D2D copy & CPU `nonzero` sync — a prime target for native `__dlpack__` support in Jittor).
> - **Net result**: With `~2.3×` fewer total iterations (`5k + 2.5k` in `~2.1 h` vs historical `12.5k + 4.75k` in `~5.6 h`), Pure-Jittor matches PyTorch `v5.2` on real-robot suites (`18/18` on `095340`, `29/30` on `Q1-Bench L2`, sharper L1 `RMSE/Ori`).

<p align="center">
  <img src="docs/assets/stage2_head_to_head.png" alt="Stage-2 PPO and Head-to-Head Results" width="96%">
</p>

## Q1 1.0× Real-Speed Demonstrations

<p align="center">
  <img src="docs/assets/q1_demo_strip.png" alt="Pure-Jittor Q1 1.0x MuJoCo Demonstrations" width="96%">
</p>

## Kernel & Compiler Speedup (RTX 3090)

Inline `jt.code` CUDA kernels (`FusedHumanoidFK`, `FusedBiasLayerNormSiLU`, `FusedMDP`) + cuBLAS TensorCore beat both PyTorch Eager TF32 (`5.4×–7.5×`) and `torch.compile` (`1.15×–1.60×`) with **`20×` faster compilation** (`3.3 s` vs `66.8 s`):

<p align="center">
  <img src="docs/assets/benchmark_rtx3090.png" alt="RTX 3090 Kernel and BPTT Speedups" width="96%">
</p>

## Quickstart

```bash
# 1. Setup (Zero PyTorch)
git clone git@github.com:z2964141870-debug/jittor_mimic.git && cd jittor_mimic
python3 -m venv .venv
.venv/bin/pip install jittor mujoco==3.17.0 mujoco-warp==3.17.0 warp-lang==1.19.0 onnx onnxruntime scipy pytest

# 2. Verify numerical parity & GPU D2D CUDA bridge
use_cuda=0 .venv/bin/python -m pytest tests/test_parity_and_bptt.py -v
use_cuda=1 .venv/bin/python tests/test_cuda_bridge.py

# 3. Train Q1 from scratch (Stage-1 -> Stage-2 TF32 PPO -> Direct ONNX Opset-17)
use_cuda=1 .venv/bin/python scripts/train_stage1_jittor.py --log-dir runs/stage1_jittor_v52 --num-envs 2048 --iters 5000
use_cuda=1 .venv/bin/python scripts/train_stage2_ppo_jittor.py --init-ckpt runs/stage1_jittor_v52/best_val.npz --init-tag raw --log-dir runs/stage2_ppo_jittor_v52_tf32 --num-envs 4096 --iters 3200 --tensorcore 1
```

## Structure & Docs

- `jittor_mimic/` — Core library: 500 Hz Warp sim (`q1_warp_sim.py`), 64-bit GPU D2D bridge (`cuda_bridge.py`), fused CUDA ops (`fused_fk.py`, `fused_ops.py`, `fused_mdp.py`), models/MDP/BPTT, and direct ONNX exporter (`export_onnx.py`).
- `scripts/` — `train_stage1_jittor.py`, `train_stage2_ppo_jittor.py`, `wrap_jittor_ckpt_for_eval.py`, `repro_jittor_compiler_findings.py`.
- `results/` — Compact CSV tables (`stage1_val_curve.csv`, `stage2_val_curve.csv`, `q1_bench_v1_summary.csv`, `eval_095340_summary.csv`, `rtx3090_kernel_bench.csv`).
- `docs/` — [Experimental Results](docs/RESULTS.md) · [Jittor 1.3.11 Compiler & PPO Notes](docs/COMPILER_NOTES.md).

Licensed under [Apache-2.0](LICENSE).
