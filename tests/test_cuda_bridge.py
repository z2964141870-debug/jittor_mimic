"""Verify GPU Device-to-Device CUDA pointer bridge (`cuda_bridge.py`) on RTX 3090."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import time

os.environ.setdefault("use_cuda", "1")

import jittor as jt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jittor_mimic.cuda_bridge import copy_to_cuda_array, from_cuda_array, jittor_var_cuda_ptr  # noqa: E402


class _MockWarpCudaArray:
    """Minimal __cuda_array_interface__ wrapper around a materialized GPU buffer (same protocol as MuJoCo-Warp `wp.array`)."""

    def __init__(self, backing_var: jt.Var) -> None:
        self._var = backing_var
        self._ptr = jittor_var_cuda_ptr(backing_var)
        self.__cuda_array_interface__ = {
            "shape": tuple(int(s) for s in backing_var.shape),
            "typestr": "<f4",
            "data": (self._ptr, False),
            "version": 3,
        }


def test_cuda_d2d_bridge_roundtrip() -> None:
    if not jt.has_cuda:
        return
    jt.flags.use_cuda = 1
    rng = np.random.default_rng(7)
    N, D = 4096, 29  # Exact Q1 qpos shape at 4096 parallel envs!
    src_np = rng.normal(0.0, 1.0, size=(N, D)).astype(np.float32)
    src_buf = jt.array(src_np)
    mock_warp_qpos = _MockWarpCudaArray(src_buf)

    # 1) Device-to-Device import (MuJoCo-Warp -> Jittor)
    imp = from_cuda_array(mock_warp_qpos)
    diff_in = float(np.max(np.abs(imp.numpy() - src_np)))
    assert diff_in == 0.0, f"D2D import mismatch: {diff_in}"

    # 2) Device-to-Device export (Jittor -> MuJoCo-Warp ctrl buffer)
    dst_buf = jt.zeros((N, 22), dtype="float32")
    mock_warp_ctrl = _MockWarpCudaArray(dst_buf)
    act_np = rng.normal(0.0, 0.5, size=(N, 22)).astype(np.float32)
    act_jt = jt.array(act_np)
    copy_to_cuda_array(act_jt, mock_warp_ctrl)
    diff_out = float(np.max(np.abs(dst_buf.numpy() - act_np)))
    assert diff_out == 0.0, f"D2D export mismatch: {diff_out}"

    # 3) Measure D2D round-trip latency at 4096 envs (qpos[4096,29] + ctrl[4096,22] = 835 KB)
    for _ in range(5):
        _ = from_cuda_array(mock_warp_qpos)
        copy_to_cuda_array(act_jt, mock_warp_ctrl)
    jt.sync_all(True)
    t0 = time.perf_counter()
    IT = 50
    for _ in range(IT):
        _ = from_cuda_array(mock_warp_qpos)
        copy_to_cuda_array(act_jt, mock_warp_ctrl)
    jt.sync_all(True)
    us = (time.perf_counter() - t0) * 1e6 / IT
    print(f"[CUDA D2D Bridge 4096 envs qpos+ctrl] bit-exact (diff=0.0) | round-trip = {us:.1f} us", flush=True)


if __name__ == "__main__":
    test_cuda_d2d_bridge_roundtrip()
    print("CUDA_BRIDGE_PASS")
