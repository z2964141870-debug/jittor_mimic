"""Checkpoint conversion utilities: PyTorch `MorphMimic` (`.pt` / `.npz`) <-> Jittor Modules."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jittor as jt
import numpy as np


def _normalize_key(k: str) -> str:
    """Map PyTorch `Sequential` key (`enc.0.weight`) cleanly to Jittor `Sequential` (`enc.layers.0.weight` or `enc.0.weight`)."""
    return k


def load_numpy_state_dict_into_jittor(module: jt.nn.Module, np_sd: dict[str, np.ndarray], *, strict: bool = True) -> None:
    """Load a `{name: np.ndarray}` dictionary (exported from PyTorch `.pt`) into a Jittor Module."""
    jt_sd = module.state_dict()
    mapped: dict[str, np.ndarray] = {}
    missing = []
    for jt_k, jt_v in jt_sd.items():
        # Match direct name OR strip `.layers.` (PyTorch nn.Sequential omits `.layers.`)
        alt_k = jt_k.replace(".layers.", ".")
        if jt_k in np_sd:
            arr = np_sd[jt_k]
        elif alt_k in np_sd:
            arr = np_sd[alt_k]
        else:
            missing.append(jt_k)
            continue
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim == 0 and tuple(jt_v.shape) == (1,):
            arr = arr.reshape(1)
        assert tuple(arr.shape) == tuple(jt_v.shape), (
            f"Shape mismatch on {jt_k}: got {arr.shape}, expected {tuple(jt_v.shape)}"
        )
        mapped[jt_k] = arr

    if strict and missing:
        raise KeyError(f"Missing keys when loading into Jittor module: {missing}")

    # Apply directly into state_dict Vars (preserving exact stop_grad / trainable state!)
    for jt_k, arr in mapped.items():
        was_stop = jt_sd[jt_k].is_stop_grad()
        jt_sd[jt_k].assign(jt.array(arr, dtype="float32"))
        if was_stop:
            jt_sd[jt_k].stop_grad()
        else:
            jt_sd[jt_k].start_grad()


def save_jittor_npz(path: str | Path, module: jt.nn.Module) -> None:
    """Save a Jittor Module's parameters & buffers to portable `.npz`."""
    sd = {k: v.numpy().astype(np.float32) for k, v in module.state_dict().items()}
    np.savez(Path(path), **sd)


def export_torch_ckpt_to_npz(pt_path: str | Path, out_dir: str | Path, *, tag: str = "ema") -> dict[str, Any]:
    """Helper (requires torch in caller env) exporting `pi`, `wm`, and `critic` from a `.pt` ckpt to `.npz`."""
    import torch

    ck = torch.load(Path(pt_path), map_location="cpu", weights_only=False)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pi_key = "pi_ema" if (tag == "ema" and "pi_ema" in ck) else "pi"
    summary: dict[str, Any] = {"policy_arch": ck.get("policy_arch", {}), "files": {}}
    for name, src_k in (("policy", pi_key), ("world_model", "wm"), ("critic", "critic")):
        if src_k in ck:
            sd_np = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in ck[src_k].items()}
            fp = out / f"{name}.npz"
            np.savez(fp, **sd_np)
            summary["files"][name] = str(fp)
    return summary
