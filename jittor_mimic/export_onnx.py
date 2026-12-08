"""Direct Pure-Jittor -> ONNX Opset-17 Exporter (ZERO PyTorch dependency).

Builds exact `onnx.ModelProto` (Opset-17, compatible with BOTH `onnxruntime` AND pure-NumPy
inference runtimes) directly from a pure-Jittor `MorphMimicPolicy` state dict:
  1. `humanoid_policy_shared_decoder.onnx`: `(z_32, obs_history) -> action`
  2. `humanoid_policy_motion_enc.onnx`:      `(motion_goal_530) -> z_32`
  3. `humanoid_policy_motion_e2e.onnx`:      `(obs_history, motion_goal_530) -> action`

Also runs strict verification gates:
  - Static random-batch parity (`|Jittor - ORT| <= 1e-5`)
  - Single-core (`intra=1, inter=1`) batch=1 latency benchmark (`p99 < 4.5 ms`)
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import jittor as jt
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

from .mdp import HIST_LEN, MOTION_GOAL_DIM, NUM_J_DEFAULT, OBS72_DIM
from .models import MorphMimicPolicy


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_linear_chain(sd: dict[str, np.ndarray], prefix: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """Extract ordered `(weight [out, in], bias [out])` pairs from Sequential `enc` or `dec`."""
    indexed: dict[int, dict[str, np.ndarray]] = {}
    for k, v in sd.items():
        nk = k.replace(".layers.", ".")
        if not nk.startswith(prefix + "."):
            continue
        parts = nk.split(".")
        if len(parts) == 3 and parts[1].isdigit() and parts[2] in ("weight", "bias"):
            idx = int(parts[1])
            indexed.setdefault(idx, {})[parts[2]] = np.asarray(v, dtype=np.float32)
    out = []
    for idx in sorted(indexed.keys()):
        d = indexed[idx]
        if "weight" in d:
            b = d.get("bias", np.zeros((d["weight"].shape[0],), dtype=np.float32))
            out.append((d["weight"], b))
    return out


def _add_running_norm_nodes(
    prefix: str,
    x_name: str,
    mean: np.ndarray,
    var: np.ndarray,
    eps: float,
    nodes: list[onnx.NodeProto],
    inits: list[onnx.TensorProto],
) -> str:
    std = np.sqrt(np.asarray(var, dtype=np.float32) + float(eps) * float(eps)).astype(np.float32)
    mean_f = np.asarray(mean, dtype=np.float32)
    m_name = f"{prefix}_mean"
    s_name = f"{prefix}_std"
    inits.append(numpy_helper.from_array(mean_f, name=m_name))
    inits.append(numpy_helper.from_array(std, name=s_name))
    sub_out = f"{prefix}_centered"
    div_out = f"{prefix}_normed"
    nodes.append(helper.make_node("Sub", [x_name, m_name], [sub_out]))
    nodes.append(helper.make_node("Div", [sub_out, s_name], [div_out]))
    return div_out


def _add_elu_mlp_nodes(
    prefix: str,
    x_name: str,
    layers: list[tuple[np.ndarray, np.ndarray]],
    nodes: list[onnx.NodeProto],
    inits: list[onnx.TensorProto],
    *,
    final_name: str | None = None,
) -> str:
    cur = x_name
    n_layers = len(layers)
    for i, (W, b) in enumerate(layers):
        w_name = f"{prefix}_w{i}"
        b_name = f"{prefix}_b{i}"
        inits.append(numpy_helper.from_array(W.astype(np.float32), name=w_name))
        inits.append(numpy_helper.from_array(b.astype(np.float32), name=b_name))
        is_last = (i == n_layers - 1)
        lin_out = final_name if (is_last and final_name is not None) else f"{prefix}_lin{i}"
        nodes.append(
            helper.make_node("Gemm", [cur, w_name, b_name], [lin_out], alpha=1.0, beta=1.0, transA=0, transB=1)
        )
        cur = lin_out
        if not is_last:
            act_out = f"{prefix}_elu{i}"
            nodes.append(helper.make_node("Elu", [cur], [act_out], alpha=1.0))
            cur = act_out
    return cur


def _build_motion_enc_onnx(sd: dict[str, np.ndarray], goal_dim: int, z_dim: int) -> onnx.ModelProto:
    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = []
    enc_layers = _extract_linear_chain(sd, "enc")
    gn = _add_running_norm_nodes("goal_norm", "motion_goal_530", sd["goal_norm.mean"], sd["goal_norm.var"], 1e-2, nodes, inits)
    pre_tanh = _add_elu_mlp_nodes("enc", gn, enc_layers, nodes, inits)
    nodes.append(helper.make_node("Tanh", [pre_tanh], ["z_32"]))
    graph = helper.make_graph(
        nodes,
        "humanoid_policy_motion_enc_jittor",
        [helper.make_tensor_value_info("motion_goal_530", TensorProto.FLOAT, ["batch", goal_dim])],
        [helper.make_tensor_value_info("z_32", TensorProto.FLOAT, ["batch", z_dim])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def _build_shared_decoder_onnx(
    sd: dict[str, np.ndarray], hist: int, obs_dim: int, z_dim: int, num_joints: int
) -> onnx.ModelProto:
    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = []
    dec_layers = _extract_linear_chain(sd, "dec")
    on = _add_running_norm_nodes("obs_norm", "obs_history", sd["obs_norm.mean"], sd["obs_norm.var"], 1e-2, nodes, inits)
    nodes.append(helper.make_node("Flatten", [on], ["obs_flat"], axis=1))
    nodes.append(helper.make_node("Concat", ["z_32", "obs_flat"], ["dec_in"], axis=1))
    _add_elu_mlp_nodes("dec", "dec_in", dec_layers, nodes, inits, final_name="action")
    graph = helper.make_graph(
        nodes,
        "humanoid_policy_shared_decoder_jittor",
        [
            helper.make_tensor_value_info("z_32", TensorProto.FLOAT, ["batch", z_dim]),
            helper.make_tensor_value_info("obs_history", TensorProto.FLOAT, ["batch", hist, obs_dim]),
        ],
        [helper.make_tensor_value_info("action", TensorProto.FLOAT, ["batch", num_joints])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def _build_motion_e2e_onnx(
    sd: dict[str, np.ndarray], hist: int, obs_dim: int, goal_dim: int, num_joints: int
) -> onnx.ModelProto:
    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = []
    enc_layers = _extract_linear_chain(sd, "enc")
    dec_layers = _extract_linear_chain(sd, "dec")
    gn = _add_running_norm_nodes("goal_norm", "motion_goal_530", sd["goal_norm.mean"], sd["goal_norm.var"], 1e-2, nodes, inits)
    pre_tanh = _add_elu_mlp_nodes("enc", gn, enc_layers, nodes, inits)
    nodes.append(helper.make_node("Tanh", [pre_tanh], ["z_32"]))
    on = _add_running_norm_nodes("obs_norm", "obs_history", sd["obs_norm.mean"], sd["obs_norm.var"], 1e-2, nodes, inits)
    nodes.append(helper.make_node("Flatten", [on], ["obs_flat"], axis=1))
    nodes.append(helper.make_node("Concat", ["z_32", "obs_flat"], ["dec_in"], axis=1))
    _add_elu_mlp_nodes("dec", "dec_in", dec_layers, nodes, inits, final_name="action")
    graph = helper.make_graph(
        nodes,
        "humanoid_policy_motion_e2e_jittor",
        [
            helper.make_tensor_value_info("obs_history", TensorProto.FLOAT, ["batch", hist, obs_dim]),
            helper.make_tensor_value_info("motion_goal_530", TensorProto.FLOAT, ["batch", goal_dim]),
        ],
        [helper.make_tensor_value_info("action", TensorProto.FLOAT, ["batch", num_joints])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def _verify_onnx_against_jittor(
    onnx_path: Path,
    ref_fn: Any,
    in_names: list[str],
    shapes: list[tuple[int, ...]],
) -> dict[str, float | str]:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(2026)
    batch_in = [rng.normal(size=(32, *sh)).astype(np.float32) for sh in shapes]
    old_tc = int(jt.flags.use_tensorcore)
    try:
        jt.flags.use_tensorcore = 0
        with jt.no_grad():
            ref = ref_fn(*[jt.array(x) for x in batch_in]).numpy()
    finally:
        jt.flags.use_tensorcore = old_tc
    got = sess.run(None, {n: x for n, x in zip(in_names, batch_in)})[0]
    max_err = float(np.max(np.abs(ref - got)))
    assert max_err <= 1e-5, f"{onnx_path.name} parity FAILED: max_err={max_err:.3e}"

    one_in = {n: x[:1] for n, x in zip(in_names, batch_in)}
    for _ in range(20):
        sess.run(None, one_in)
    ts = []
    for _ in range(300):
        t0 = time.perf_counter()
        sess.run(None, one_in)
        ts.append((time.perf_counter() - t0) * 1000.0)
    p50, p99 = float(np.median(ts)), float(np.percentile(ts, 99))
    assert p99 < 4.5, f"{onnx_path.name} 1T p99={p99:.3f}ms >= 4.5ms"
    print(f"  [JITTOR->ONNX OK] {onnx_path.name:42s} | max_err={max_err:.2e} | 1T p50={p50:.3f}ms p99={p99:.3f}ms", flush=True)
    return {"sha256": _sha256(onnx_path), "max_err": max_err, "p50_ms": round(p50, 4), "p99_ms": round(p99, 4)}


def export_jittor_policy_to_onnx(
    pi: MorphMimicPolicy,
    out_dir: str | Path,
    *,
    source_tag: str = "jittor_full_pipeline",
) -> dict[str, Any]:
    """Export pure-Jittor `MorphMimicPolicy` directly to Opset-17 ONNX models + verify parity & latency."""
    # NOTE: Do NOT call `pi.eval()` in Jittor (mutates param `stop_grad()` in-place).
    sd = {k: v.numpy().astype(np.float32) for k, v in pi.state_dict().items()}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    p_dec = out / "humanoid_policy_shared_decoder.onnx"
    p_enc = out / "humanoid_policy_motion_enc.onnx"
    p_e2e = out / "humanoid_policy_motion_e2e.onnx"

    onnx.save(_build_shared_decoder_onnx(sd, pi.hist, pi.obs_dim, pi.z_dim, pi.num_joints), str(p_dec))
    onnx.save(_build_motion_enc_onnx(sd, pi.goal_dim, pi.z_dim), str(p_enc))
    onnx.save(_build_motion_e2e_onnx(sd, pi.hist, pi.obs_dim, pi.goal_dim, pi.num_joints), str(p_e2e))

    manifest: dict[str, Any] = {
        "exporter": "jittor_mimic.export_onnx (pure ONNX Opset-17, zero PyTorch)",
        "source_tag": source_tag,
        "policy_arch": {
            "obs_dim": pi.obs_dim,
            "goal_dim": pi.goal_dim,
            "hist": pi.hist,
            "z_dim": pi.z_dim,
            "num_joints": pi.num_joints,
            "enc_hidden": list(pi.enc_hidden),
            "dec_hidden": list(pi.dec_hidden),
        },
        "models": {},
    }
    manifest["models"]["shared_decoder"] = _verify_onnx_against_jittor(
        p_dec, lambda z, oh: pi.decode(z, oh), ["z_32", "obs_history"], [(pi.z_dim,), (pi.hist, pi.obs_dim)]
    )
    manifest["models"]["motion_enc"] = _verify_onnx_against_jittor(
        p_enc, lambda g: pi.encode(g), ["motion_goal_530"], [(pi.goal_dim,)]
    )
    manifest["models"]["motion_e2e"] = _verify_onnx_against_jittor(
        p_e2e, lambda oh, g: pi(oh, g), ["obs_history", "motion_goal_530"], [(pi.hist, pi.obs_dim), (pi.goal_dim,)]
    )
    with open(out / "export_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest
