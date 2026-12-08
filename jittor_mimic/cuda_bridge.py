"""Zero-CPU-Roundtrip GPU Simulator Bridge (`MuJoCo-Warp` / `__cuda_array_interface__` <-> Jittor).

In humanoid RL (e.g., MuJoCo-Warp 500 Hz rigid-body simulation + Jittor policy/world-model training),
copying `qpos / qvel / ctrl` through host RAM (`GPU -> CPU -> GPU`) destroys throughput.
This module provides direct GPU device-to-device (`cudaMemcpy(..., cudaMemcpyDeviceToDevice)`)
transfers between any object exposing `__cuda_array_interface__` (MuJoCo-Warp `wp.array`, CuPy array,
etc.) and `jittor.Var` using Jittor's inline `jt.code` CUDA engine — ZERO CPU staging buffers,
ZERO PyTorch dependency, and immune to Jittor's `auto_convert_64_to_32` flag (64-bit CUDA device
addresses are transported as `[lo_u32, hi_u32]`).
"""

from __future__ import annotations

from typing import Any

import jittor as jt
import numpy as np


def _ptr_to_u32_pair(dev_ptr: int) -> jt.Var:
    lo = np.uint32(dev_ptr & 0xFFFFFFFF)
    hi = np.uint32((dev_ptr >> 32) & 0xFFFFFFFF)
    return jt.array(np.array([lo, hi], dtype=np.uint32)).stop_grad()


def _parse_cuda_array_interface(obj: Any) -> tuple[int, tuple[int, ...], str]:
    iface = getattr(obj, "__cuda_array_interface__", None)
    if iface is None:
        raise TypeError(f"{type(obj).__name__} does not expose __cuda_array_interface__")
    ptr = int(iface["data"][0])
    shape = tuple(int(s) for s in iface["shape"])
    typestr = str(iface["typestr"])
    if typestr in ("<f4", "|f4", "f4"):
        dtype = "float32"
        itemsize = 4
    elif typestr in ("<i4", "|i4", "i4"):
        dtype = "int32"
        itemsize = 4
    else:
        raise NotImplementedError(f"Only float32/int32 CUDA buffers supported, got typestr={typestr!r}")
    strides = iface.get("strides")
    if strides is not None:
        exp = itemsize
        for s, st in zip(reversed(shape), reversed(strides)):
            if s > 1 and int(st) != exp:
                raise ValueError(
                    f"Non-contiguous CUDA array (shape={shape}, strides={strides}); call .contiguous() first"
                )
            exp *= max(s, 1)
    return ptr, shape, dtype


def read_cuda_ptr_f32(dev_ptr: int, shape: tuple[int, ...]) -> jt.Var:
    """Copy a contiguous float32 CUDA buffer directly into a `jittor.Var` purely on GPU (D2D)."""
    if not jt.flags.use_cuda:
        raise RuntimeError("read_cuda_ptr_f32 requires jt.flags.use_cuda = 1")
    numel = int(np.prod(shape))
    ptr_var = _ptr_to_u32_pair(dev_ptr)
    out = jt.code(
        (numel,),
        "float32",
        [ptr_var],
        cuda_header="#include <cuda_runtime.h>\n#include <cstdint>\n",
        cuda_src="""
            uint32_t hl[2] = {0, 0};
            cudaMemcpy(hl, in0_p, 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost);
            uintptr_t addr = (static_cast<uintptr_t>(hl[1]) << 32) | static_cast<uintptr_t>(hl[0]);
            const float* src = reinterpret_cast<const float*>(addr);
            cudaMemcpy(out_p, src, (size_t)(out_shape0) * sizeof(float), cudaMemcpyDeviceToDevice);
        """,
    )
    return out.reshape(list(shape)).stop_grad()


def read_cuda_ptr_i32(dev_ptr: int, shape: tuple[int, ...]) -> jt.Var:
    """Copy a contiguous int32 CUDA buffer directly into a `jittor.Var` purely on GPU (D2D)."""
    if not jt.flags.use_cuda:
        raise RuntimeError("read_cuda_ptr_i32 requires jt.flags.use_cuda = 1")
    numel = int(np.prod(shape))
    ptr_var = _ptr_to_u32_pair(dev_ptr)
    out = jt.code(
        (numel,),
        "int32",
        [ptr_var],
        cuda_header="#include <cuda_runtime.h>\n#include <cstdint>\n",
        cuda_src="""
            uint32_t hl[2] = {0, 0};
            cudaMemcpy(hl, in0_p, 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost);
            uintptr_t addr = (static_cast<uintptr_t>(hl[1]) << 32) | static_cast<uintptr_t>(hl[0]);
            const int32_t* src = reinterpret_cast<const int32_t*>(addr);
            cudaMemcpy(out_p, src, (size_t)(out_shape0) * sizeof(int32_t), cudaMemcpyDeviceToDevice);
        """,
    )
    return out.reshape(list(shape)).stop_grad()


def write_cuda_ptr_f32(var: jt.Var, dev_ptr: int) -> jt.Var:
    """Write a float32 `jittor.Var` directly into an external CUDA device buffer purely on GPU (D2D)."""
    if not jt.flags.use_cuda:
        raise RuntimeError("write_cuda_ptr_f32 requires jt.flags.use_cuda = 1")
    flat = var.reshape(-1).float32()
    ptr_var = _ptr_to_u32_pair(dev_ptr)
    ack = jt.code(
        (1,),
        "int32",
        [flat, ptr_var],
        cuda_header="#include <cuda_runtime.h>\n#include <cstdint>\n",
        cuda_src="""
            uint32_t hl[2] = {0, 0};
            cudaMemcpy(hl, in1_p, 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost);
            uintptr_t addr = (static_cast<uintptr_t>(hl[1]) << 32) | static_cast<uintptr_t>(hl[0]);
            float* dst = reinterpret_cast<float*>(addr);
            cudaMemcpy(dst, in0_p, (size_t)(in0_shape0) * sizeof(float), cudaMemcpyDeviceToDevice);
            int32_t ok = 1;
            cudaMemcpy(out_p, &ok, sizeof(int32_t), cudaMemcpyHostToDevice);
        """,
    )
    ack.sync()
    return ack


def write_cuda_ptr_i32(var: jt.Var, dev_ptr: int) -> jt.Var:
    """Write an int32 `jittor.Var` directly into an external CUDA device buffer purely on GPU (D2D)."""
    if not jt.flags.use_cuda:
        raise RuntimeError("write_cuda_ptr_i32 requires jt.flags.use_cuda = 1")
    flat = var.reshape(-1).int32()
    ptr_var = _ptr_to_u32_pair(dev_ptr)
    ack = jt.code(
        (1,),
        "int32",
        [flat, ptr_var],
        cuda_header="#include <cuda_runtime.h>\n#include <cstdint>\n",
        cuda_src="""
            uint32_t hl[2] = {0, 0};
            cudaMemcpy(hl, in1_p, 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost);
            uintptr_t addr = (static_cast<uintptr_t>(hl[1]) << 32) | static_cast<uintptr_t>(hl[0]);
            int32_t* dst = reinterpret_cast<int32_t*>(addr);
            cudaMemcpy(dst, in0_p, (size_t)(in0_shape0) * sizeof(int32_t), cudaMemcpyDeviceToDevice);
            int32_t ok = 1;
            cudaMemcpy(out_p, &ok, sizeof(int32_t), cudaMemcpyHostToDevice);
        """,
    )
    ack.sync()
    return ack


def from_cuda_array(obj: Any) -> jt.Var:
    """Device-to-device import of any `__cuda_array_interface__` float32/int32 array (e.g. `wp.array`) into Jittor."""
    ptr, shape, dtype = _parse_cuda_array_interface(obj)
    if dtype == "float32":
        return read_cuda_ptr_f32(ptr, shape)
    return read_cuda_ptr_i32(ptr, shape)


def copy_to_cuda_array(var: jt.Var, dst_obj: Any) -> None:
    """Device-to-device export of a `jittor.Var` directly into an external `__cuda_array_interface__` buffer."""
    ptr, shape, dtype = _parse_cuda_array_interface(dst_obj)
    if tuple(int(s) for s in var.shape) != shape:
        raise ValueError(f"Shape mismatch: var={tuple(var.shape)} vs dst={shape}")
    if dtype == "float32":
        write_cuda_ptr_f32(var, ptr)
    else:
        write_cuda_ptr_i32(var, ptr)


def jittor_var_cuda_ptr(var: jt.Var) -> int:
    """Return the exact 64-bit GPU device pointer address of a materialized `jittor.Var`."""
    if not jt.flags.use_cuda:
        raise RuntimeError("jittor_var_cuda_ptr requires jt.flags.use_cuda = 1")
    var.sync()
    ptr_out = jt.code(
        (2,),
        "uint32",
        [var],
        cuda_header="#include <cuda_runtime.h>\n#include <cstdint>\n",
        cuda_src="""
            uintptr_t addr = reinterpret_cast<uintptr_t>(in0_p);
            uint32_t hl[2] = {
                static_cast<uint32_t>(addr & 0xFFFFFFFFULL),
                static_cast<uint32_t>((addr >> 32) & 0xFFFFFFFFULL)
            };
            cudaMemcpy(out_p, hl, 2 * sizeof(uint32_t), cudaMemcpyHostToDevice);
        """,
    )
    arr = ptr_out.numpy()
    return int(arr[0]) | (int(arr[1]) << 32)
