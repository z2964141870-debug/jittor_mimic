# Experimental Results & Evaluation Tables

All numbers are measured on a **single NVIDIA RTX 3090 (24 GiB)** with **0% PyTorch** in training, 500 Hz physics simulation, validation, and ONNX export (`assert "torch" not in sys.modules`). Structured source tables are stored in [`results/`](../results/).

---

## 1. End-to-End Q1 Release: Pure-Jittor vs PyTorch `v5.2`

Both policies are evaluated on the exact same frozen 500 Hz 5-sphere MuJoCo benchmarks (`ALL-481`, `095340`, `Q1-Bench v1`) and 5-gate hardware preflight.

| Metric | `V8.1` (Legacy Real) | PyTorch `v5.2` (`~6.0 h`) | **Pure-Jittor `v5.2` (`~2.1 h`)** | Data |
| :--- | :---: | :---: | :---: | :--- |
| Stage-1 Online Speed (`2048` envs) | — | `0.97 it/s` (`12.5k` cum.) | **`1.61 it/s` (`1.66×`)** (`5k` = `51.8 m`) | [stage1_val_curve.csv](../results/stage1_val_curve.csv) |
| Stage-2 PPO Speed (500 Hz Warp) | — | `32.6k steps/s` (`4,750` it) | **`54–59k steps/s` (`~1.7×`)** (`2,500` it = `76 m`) | [stage2_val_curve.csv](../results/stage2_val_curve.csv) |
| `ALL-481` Unseen (`ema`) | — | `99.8%` (`20.3 mm`, `Clip 2.0%`) | **`99.4%`** (`21.5 mm`, `Clip 2.2%`) | [stage2_val_curve.csv](../results/stage2_val_curve.csv) |
| `095340` Real 1-Leg & Walk (18 runs) | — | `18/18` (`100%`) | **`18/18` (`100%`)** | [eval_095340_summary.csv](../results/eval_095340_summary.csv) |
| `095340` Hard 1-Leg Max / p90 | — | `20.9 / 19.5 cm` | **`21.0 / 19.5 cm`** | [eval_095340_summary.csv](../results/eval_095340_summary.csv) |
| `095340` Harsh 1-Leg / Sole / Clip | — | `20.2/18.7 cm`, `0.97°`, `3.83%` | **`20.7/19.1 cm`, `0.56°`, `3.70%`** | [eval_095340_summary.csv](../results/eval_095340_summary.csv) |
| `Q1-Bench v1` L1 Hard (10 clips) | — | `10/10`, `33.3 mm`, `9.4°` | `9/10`, **`31.8 mm`**, **`8.6°`** | [q1_bench_v1_summary.csv](../results/q1_bench_v1_summary.csv) |
| `Q1-Bench v1` L2 Teleop (30 runs) | `22/30` (`73%`) | `30/30` (`10/10` all 3) | **`29/30`** (`10/10` Hard/Soft, `9/10` Harsh) | [q1_bench_v1_summary.csv](../results/q1_bench_v1_summary.csv) |
| Hardware 5-Gate Preflight (ORT + NumPy) | — | `5/5 PASS` | **`5/5 PASS`** (`IK+ONNX p99 = 1.18 ms`, `0` >30 ms) | Direct Opset-17 |

![Stage-2 PPO Convergence & Head-to-Head Evaluation](assets/stage2_head_to_head.png)

> **Earlier Convergence, Faster Training, Comparable Performance**: Pure-Jittor used **`~2.3×` fewer total iterations** (`5k + 2.5k` in `~2.1 h` vs PyTorch `v5.2`'s `12.5k + 4.75k` in `~6.0 h`), ran `1.66×–1.75×` faster per step, converged to `99.4% ALL-481 / 20.4 mm` in just `51.8 min` in Stage-1, and matched PyTorch `v5.2` across real-robot suites (beating it on L1 `RMSE/Ori` and `095340 Harsh_Stress`). The 2 missed edge clips (`L1 squat_expressive`, `L2 Harsh 100238_pico_seg3_walk`) correspond to the smaller iteration budget rather than a framework gap.

---

## 2. Controlled A/B Training Parity (`36.9M` Imagined Steps, Identical Random Init)

| Backend | Wall-Clock (RTX 3090) | Throughput | Real 500 Hz `VAL-128` Surv | PosRMSE | `dAct` | Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| PyTorch Eager TF32 | `644.6 s` | `57.2k steps/s` | `51.56%` | `24.37 mm` | `0.158` | `46.95` |
| **Jittor (Fused + TC)** | **`111.7 s` (`5.77×`)** | **`337.8k steps/s`** | **`51.56%`** | **`23.82 mm`** | **`0.158`** | **`46.85`** |

---

## 3. Kernel & Physics Microbenchmarks (`B=1536, H=24` BPTT)

Full table in [`results/rtx3090_kernel_bench.csv`](../results/rtx3090_kernel_bench.csv).

| Component / Mode | Measured Latency / Throughput | Parity / Speedup |
| :--- | :---: | :--- |
| `FusedHumanoidFK` (26-link `fwd+bwd`) | **`0.208 ms`** (vs PyTorch `13.58 ms`) | **`65.3×`**, VJP rel err `< 4.2e-7` |
| `H=24` World-Model BPTT (`BF16-TC` / `FP16-WM`) | **`111.2 / 94.7 ms`** (`3.3 s` compile) | **`6.40×–7.51×`** vs Eager; **`1.36×–1.60×`** vs `torch.compile` (`66.8 s`) |
| `cuda_bridge.py` (4,096 envs GPU D2D) | **`40–52 µs`** | Bit-exact `diff = 0.0` |
| `Q1FaithfulWarpSimJittor` (4,096 envs, 500 Hz) | **`251.5k` 50 Hz steps/s** (`16.3 ms/step`) | 200-substep `qpos diff = 4.3e-7` |
| Direct Pure-Jittor → ONNX Opset-17 | 1-core CPU **`p99 = 0.222 ms`** | `max_err = 9e-7` (ORT & pure NumPy) |
