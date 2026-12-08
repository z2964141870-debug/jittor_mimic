#!/usr/bin/env python3
"""Minimal reproducible diagnostics for upstream Jittor 1.3.11 compiler/cuBLAS findings.

Prepared for Tsinghua Jittor compiler team collaboration (SuperMimic-Jittor).
Run with:
  use_cuda=1 .venv/bin/python scripts/repro_jittor_compiler_findings.py
"""

from __future__ import annotations

import os
import time

os.environ.setdefault("use_cuda", "1")
import jittor as jt  # noqa: E402


def main() -> int:
    jt.flags.use_cuda = 1
    print(f"Jittor version: {jt.__version__} | default use_tensorcore={jt.flags.use_tensorcore} | default amp={jt.flags.auto_mixed_precision_level}\n")

    # Finding 1: FP32 Linear GEMM throughput across use_tensorcore={0,1,2,3} vs FP16(tc=0)
    print("=== Finding 1: cuBLAS TensorCore Throughput (Linear 1536x2048 -> 2048) ===")
    for tc in (0, 1, 2, 3):
        jt.flags.use_tensorcore = tc
        lin = jt.nn.Linear(2048, 2048)
        x = jt.randn((1536, 2048))
        for _ in range(5):
            lin(x).sync()
        jt.sync_all(True)
        t0 = time.perf_counter()
        for _ in range(50):
            lin(x).sync()
        jt.sync_all(True)
        ms = (time.perf_counter() - t0) * 1000.0 / 50
        tflops = (2 * 1536 * 2048 * 2048) / (ms * 1e-3) / 1e12
        print(f"  FP32 Linear use_tensorcore={tc}: {ms:.3f} ms ({tflops:.2f} TFLOP/s)")

    jt.flags.use_tensorcore = 0
    lin16 = jt.nn.Linear(2048, 2048)
    lin16.weight = lin16.weight.cast("float16")
    lin16.bias = lin16.bias.cast("float16")
    x16 = jt.randn((1536, 2048)).cast("float16")
    for _ in range(5):
        lin16(x16).sync()
    jt.sync_all(True)
    t0 = time.perf_counter()
    for _ in range(50):
        lin16(x16).sync()
    jt.sync_all(True)
    ms16 = (time.perf_counter() - t0) * 1000.0 / 50
    tflops16 = (2 * 1536 * 2048 * 2048) / (ms16 * 1e-3) / 1e12
    print(f"  FP16 Linear use_tensorcore=0 (CUBLAS_COMPUTE_32F + TENSOR_OP): {ms16:.3f} ms ({tflops16:.2f} TFLOP/s)\n")

    # Finding 2: cublas_matmul_op.cc:98-100 bfloat16 + use_tensorcore=1 bug
    print("=== Finding 2: bfloat16 Linear with use_tensorcore=1 (cublas_matmul_op.cc:98-100) ===")
    try:
        jt.flags.use_tensorcore = 1
        lin_bf = jt.nn.Linear(256, 256)
        lin_bf.weight = lin_bf.weight.cast("bfloat16")
        lin_bf.bias = lin_bf.bias.cast("bfloat16")
        x_bf = jt.randn((64, 256)).cast("bfloat16")
        lin_bf(x_bf).sync()
        print("  PASSED (fixed in this Jittor build!)")
    except Exception as e:
        print(f"  REPRODUCED ERROR: {type(e).__name__}: {str(e).splitlines()[-1]}")

    # Finding 3: auto_mixed_precision_level=4 var_relay.cc:48 size mismatch crash on nn.Linear
    print("\n=== Finding 3: auto_mixed_precision_level=4 on FP32 nn.Linear (var_relay.cc:48) ===")
    try:
        jt.flags.use_tensorcore = 0
        jt.flags.auto_mixed_precision_level = 4
        lin = jt.nn.Linear(2048, 2048)
        x = jt.randn((1536, 2048))
        lin(x).sync()
        print("  PASSED (fixed in this Jittor build!)")
    except Exception as e:
        lines = [ln for ln in str(e).splitlines() if "Reason:" in ln or "var_relay" in ln]
        msg = lines[-1] if lines else str(e).splitlines()[-1]
        print(f"  REPRODUCED ERROR: {msg}")
    finally:
        jt.flags.auto_mixed_precision_level = 0
        jt.flags.use_tensorcore = 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
