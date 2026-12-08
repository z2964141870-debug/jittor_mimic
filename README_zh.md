# Jittor-Mimic

<h3 align="center">零 PyTorch 人形机器人全身动作跟踪训练与真机部署框架（Jittor + MuJoCo-Warp）</h3>

<p align="center">语言：简体中文 | <a href="README.md">English</a></p>

<p align="center">
  <a href="https://github.com/Jittor/jittor"><img src="https://img.shields.io/badge/Jittor-1.3.11-10B981" alt="Jittor"></a>
  <a href="https://github.com/google-deepmind/mujoco_warp"><img src="https://img.shields.io/badge/MuJoCo--Warp-3.17-2563EB" alt="MuJoCo-Warp"></a>
  <img src="https://img.shields.io/badge/PyTorch依赖-0%25-6D28D9" alt="零 PyTorch">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue" alt="Apache-2.0"></a>
</p>

**Jittor-Mimic** 是一套**全程零 PyTorch 依赖**的人形机器人全身控制训练与真机部署栈，基于 [Jittor](https://github.com/Jittor/jittor) 与 [MuJoCo-Warp](https://github.com/google-deepmind/mujoco_warp) 构建。在单张 RTX 3090 上，可从完全随机权重起步约 **2.1 小时**训出通过 **5/5 真机安全门禁**的 Q1 ONNX 部署包（Stage-1 在线世界模型实训整段快 `1.66×`，核心 `H=24` BPTT 快 `5.4×–7.5×`）。

<p align="center">
  <img src="docs/assets/architecture_pipeline.png" alt="Jittor-Mimic 全流程架构" width="96%">
</p>

## 与现行 PyTorch `v5.2` 真机版实测对照

在同一套冻结 500 Hz 五球真机基准（`ALL-481`、`095340`、`Q1-Bench v1`）与真机安全门禁下实测（[详细数据与 CSV 表格](docs/RESULTS.md)）：

| 指标 | 旧真机 `V8.1` | PyTorch `v5.2`（历史累计 `~5.6 h`） | **纯 Jittor `v5.2`（`~2.1 h`，零 PT）** |
| :--- | :---: | :---: | :---: |
| Stage-1 在线训（`2048` 环境，500 Hz） | — | `0.97 it/s`（`85.9 m`/5k；累计 12.5k） | **`1.61 it/s`（`1.66×`）**（`51.7 m`/5k） |
| Stage-2 Warp PPO（`4096` 环境，500 Hz） | — | `62.9k/s` @4096（`32.6k` @2048；4.75k 轮） | `54–59k/s` @4096（`0.9×`，`76 m`/2.5k）* |
| 同配置同预算换算（`5k` S1 + `246M` S2） | — | `2.52 h`（`85.9 m + 65.1 m`） | **`2.13 h`（净快 `1.18×`）**（`51.7 m + 76.0 m`） |
| `ALL-481` 未见集（`ema`） | — | `99.8%`，`20.3 mm`，`Clip 2.0%` | **`99.4%`**，`21.5 mm`，`Clip 2.2%` |
| `095340` 单腿 & 行走（18 组） | — | `18/18`（100%） | **`18/18`（100%）**，零摔倒 |
| `095340` 高压（单腿 / 脚底 / 削顶） | — | `20.2/18.7 cm`，`0.97°`，`3.83%` | **`20.7/19.1 cm`，`0.56°`，`3.70%`** |
| `Q1-Bench v1` L1 硬地（10 条） | — | `10/10`，`33.3 mm`，`9.4°` | `9/10`，**`31.8 mm`**，**`8.6°`** |
| `Q1-Bench v1` L2 真机遥操（30 组） | `22/30` | `30/30`（硬/软/高压全 `10/10`） | **`29/30`**（硬/软 `10/10`，高压 `9/10`） |
| 直出 ONNX Opset-17 & 5 项门禁 | — | `5/5 通过` | **`5/5 通过`**（误差 `9e-7`，单核 `0.26 ms`） |

> **核心结论——收敛更早、模型法训练更快、真机性能相当**：
> - **加速主要来自 Stage-1（世界模型 + 可微 FK）**：同 `2048` 环境、同跑 `5k` 轮，算上 500 Hz 物理仿真依然净快 **`1.66×`**（`51.7 m` vs `85.9 m`；纯计算部分快 **`5.4×–7.5×`**），且从零仅 52 分钟就收敛到 `99.4% ALL-481 / 20.4 mm`。
> - **Stage-2 纯 PPO 同配置基本持平（`*`）**：无模型 PPO 不含 BPTT 与 FK 反传（约 75% 耗时在 Warp 物理仿真）；同为 `4096` 环境时，Jittor `54–59k/s` 略慢于 PyTorch `62.9k/s`（约 10% 差距来自手写 D2D 拷贝与 CPU `nonzero` 同步，也是后续推进 Jittor 原生 `__dlpack__` 零拷贝的明确切入点）。
> - **总体表现**：纯 Jittor 仅用约一半总迭代预算（`5k + 2.5k` 轮 / `~2.1 h` vs 历史 `12.5k + 4.75k` 轮 / `~5.6 h`），真机评测已与 PyTorch `v5.2` 相当（`095340` `18/18` 全过且高压反超、`L1` 精度更优、`L2` `29/30`）。

<p align="center">
  <img src="docs/assets/stage2_head_to_head.png" alt="Stage-2 收敛曲线与实测对比" width="96%">
</p>

## Q1 1.0× 实速仿真演示

<p align="center">
  <img src="docs/assets/q1_demo_strip.png" alt="纯 Jittor Q1 1.0x 实速仿真对比" width="96%">
</p>

## 算子与编译器加速（RTX 3090）

内联 `jt.code` 融合 CUDA 核（`FusedHumanoidFK`、`FusedBiasLayerNormSiLU`、`FusedMDP`）配合 TensorCore 调度，相比 PyTorch Eager 提速 **`5.4×–7.5×`**，超过 `torch.compile` **`1.15×–1.60×`** 且编译时间缩短 **`20×`**（`3.3 s` vs `66.8 s`）：

<p align="center">
  <img src="docs/assets/benchmark_rtx3090.png" alt="RTX 3090 算子与 BPTT 加速图" width="96%">
</p>

## 快速开始

```bash
# 1. 环境安装（零 PyTorch）
git clone git@github.com:z2964141870-debug/jittor_mimic.git && cd jittor_mimic
python3 -m venv .venv
.venv/bin/pip install jittor mujoco==3.17.0 mujoco-warp==3.17.0 warp-lang==1.19.0 onnx onnxruntime scipy pytest

# 2. 运行数值精度单测与显存直拷验证
use_cuda=0 .venv/bin/python -m pytest tests/test_parity_and_bptt.py -v
use_cuda=1 .venv/bin/python tests/test_cuda_bridge.py

# 3. 从零启动 Q1 两阶段训练并自动直出 ONNX Opset-17
use_cuda=1 .venv/bin/python scripts/train_stage1_jittor.py --log-dir runs/stage1_jittor_v52 --num-envs 2048 --iters 5000
use_cuda=1 .venv/bin/python scripts/train_stage2_ppo_jittor.py --init-ckpt runs/stage1_jittor_v52/best_val.npz --init-tag raw --log-dir runs/stage2_ppo_jittor_v52_tf32 --num-envs 4096 --iters 3200 --tensorcore 1
```

## 目录与文档

- `jittor_mimic/` — 核心库：500 Hz Warp 仿真（`q1_warp_sim.py`）、64 位显存直拷（`cuda_bridge.py`）、融合 CUDA 核（`fused_fk.py`、`fused_ops.py`、`fused_mdp.py`）、模型/MDP/BPTT 及 ONNX 直出器（`export_onnx.py`）。
- `scripts/` — `train_stage1_jittor.py`、`train_stage2_ppo_jittor.py`、`wrap_jittor_ckpt_for_eval.py`、`repro_jittor_compiler_findings.py`。
- `results/` — 精简原始实测数据表（`stage1_val_curve.csv`、`stage2_val_curve.csv`、`q1_bench_v1_summary.csv`、`eval_095340_summary.csv`、`rtx3090_kernel_bench.csv`）。
- `docs/` — [实测数据汇总](docs/RESULTS.md) · [Jittor 1.3.11 编译器与 PPO 踩坑笔记](docs/COMPILER_NOTES.md)。

开源协议：[Apache-2.0](LICENSE)。
