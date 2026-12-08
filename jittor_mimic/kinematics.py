"""Robot-agnostic Pure-Jittor Differentiable Humanoid Forward Kinematics.

Loads any humanoid kinematic tree from a lightweight JSON descriptor (or builds a synthetic
26-body / 22-DoF demo humanoid tree with ZERO external robot assets or MuJoCo runtime dependency).
Backpropagates exact analytic gradients `d(body_pos, body_R, body_v, body_w)/d(q, qd, p, R)`.
"""

from __future__ import annotations

from collections.abc import Sequence
import json
from pathlib import Path
from typing import Any

import jittor as jt
import numpy as np

from .fused_fk import FusedHumanoidFK
from .geometry import axis_angle_to_mat, cross3, mat33_mul, matvec, quat_to_mat

DEMO_TRACKED_BODIES: tuple[str, ...] = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)


def make_demo_humanoid_kin_config() -> dict[str, Any]:
    """Build a synthetic 26-body / 22-DoF generic humanoid kinematic tree for demos, tests & benchmarks."""
    # (name, parent_idx, joint_idx, off_p [x,y,z], axis [x,y,z])
    spec = [
        ("pelvis",                  -1, -1, [0.00,  0.00,  0.00], [0.0, 0.0, 0.0]),
        ("left_hip_pitch_link",      0,  0, [0.00,  0.10, -0.05], [0.0, 1.0, 0.0]),
        ("left_hip_roll_link",       1,  1, [0.00,  0.00, -0.04], [1.0, 0.0, 0.0]),
        ("left_hip_yaw_link",        2,  2, [0.00,  0.00, -0.06], [0.0, 0.0, 1.0]),
        ("left_knee_link",           3,  3, [0.00,  0.00, -0.35], [0.0, 1.0, 0.0]),
        ("left_ankle_pitch_link",    4,  4, [0.00,  0.00, -0.35], [0.0, 1.0, 0.0]),
        ("left_ankle_roll_link",     5,  5, [0.00,  0.00, -0.04], [1.0, 0.0, 0.0]),
        ("right_hip_pitch_link",     0,  6, [0.00, -0.10, -0.05], [0.0, 1.0, 0.0]),
        ("right_hip_roll_link",      7,  7, [0.00,  0.00, -0.04], [1.0, 0.0, 0.0]),
        ("right_hip_yaw_link",       8,  8, [0.00,  0.00, -0.06], [0.0, 0.0, 1.0]),
        ("right_knee_link",          9,  9, [0.00,  0.00, -0.35], [0.0, 1.0, 0.0]),
        ("right_ankle_pitch_link",  10, 10, [0.00,  0.00, -0.35], [0.0, 1.0, 0.0]),
        ("right_ankle_roll_link",   11, 11, [0.00,  0.00, -0.04], [1.0, 0.0, 0.0]),
        ("waist_yaw_link",           0, 12, [0.00,  0.00,  0.10], [0.0, 0.0, 1.0]),
        ("torso_link",              13, 13, [0.00,  0.00,  0.12], [0.0, 1.0, 0.0]),
        ("head_link",               14, -1, [0.00,  0.00,  0.28], [0.0, 0.0, 0.0]),
        ("left_shoulder_pitch_link",14, 14, [0.00,  0.18,  0.20], [0.0, 1.0, 0.0]),
        ("left_shoulder_roll_link", 16, 15, [0.00,  0.04,  0.00], [1.0, 0.0, 0.0]),
        ("left_shoulder_yaw_link",  17, 16, [0.00,  0.00, -0.12], [0.0, 0.0, 1.0]),
        ("left_elbow_link",         18, 17, [0.00,  0.00, -0.15], [0.0, 1.0, 0.0]),
        ("left_wrist_yaw_link",     19, -1, [0.00,  0.00, -0.22], [0.0, 0.0, 1.0]),
        ("right_shoulder_pitch_link",14,18, [0.00, -0.18,  0.20], [0.0, 1.0, 0.0]),
        ("right_shoulder_roll_link",21, 19, [0.00, -0.04,  0.00], [1.0, 0.0, 0.0]),
        ("right_shoulder_yaw_link", 22, 20, [0.00,  0.00, -0.12], [0.0, 0.0, 1.0]),
        ("right_elbow_link",        23, 21, [0.00,  0.00, -0.15], [0.0, 1.0, 0.0]),
        ("right_wrist_yaw_link",    24, -1, [0.00,  0.00, -0.22], [0.0, 0.0, 1.0]),
    ]
    n_b = len(spec)
    n_j = 22
    return {
        "bodies": [s[0] for s in spec],
        "parent": [s[1] for s in spec],
        "joint_idx": [s[2] for s in spec],
        "off_p": [s[3] for s in spec],
        "axes": [s[4] for s in spec],
        "off_q_wxyz": [[1.0, 0.0, 0.0, 0.0] for _ in range(n_b)],
        "joint_names": [f"joint_{i:02d}" for i in range(n_j)],
        "q_lo": [-1.5] * n_j,
        "q_hi": [1.5] * n_j,
        "default_q": [0.0] * n_j,
    }


class DifferentiableKinematics:
    """Batched differentiable FK returning world-frame poses & spatial velocities for tracked bodies."""

    def __init__(
        self,
        kin_json: str | Path | dict[str, Any] | None = None,
        tracked: Sequence[str] = DEMO_TRACKED_BODIES,
        *,
        use_fused: bool = True,
    ) -> None:
        if kin_json is None:
            cfg = make_demo_humanoid_kin_config()
        elif isinstance(kin_json, dict):
            cfg = kin_json
        else:
            cfg = json.loads(Path(kin_json).read_text(encoding="utf-8"))
        self.joint_names: list[str] = list(cfg["joint_names"])
        self.body_names: list[str] = list(cfg["bodies"])
        self.parent: list[int] = [int(x) for x in cfg["parent"]]
        self.joint_idx: list[int] = [int(x) for x in cfg["joint_idx"]]
        self.num_bodies = len(self.body_names)
        self.num_joints = len(self.joint_names)
        self.tracked_idx = [self.body_names.index(name) for name in tracked]
        self.use_fused = bool(use_fused)

        axes_np = np.asarray(cfg["axes"], dtype=np.float32)
        off_p_np = np.asarray(cfg["off_p"], dtype=np.float32)
        off_q_arr = jt.array(cfg["off_q_wxyz"], dtype="float32")
        off_R_arr = quat_to_mat(off_q_arr)
        off_R_np = off_R_arr.numpy().astype(np.float32)

        axes_arr = jt.array(axes_np, dtype="float32")
        off_p_arr = jt.array(off_p_np, dtype="float32")

        self.axes_list: list[jt.Var] = [axes_arr[i].stop_grad() for i in range(self.num_bodies)]
        self.off_p_list: list[jt.Var] = [off_p_arr[i].stop_grad() for i in range(self.num_bodies)]
        self.off_R_list: list[jt.Var] = [off_R_arr[i].stop_grad() for i in range(self.num_bodies)]
        self.q_lo = jt.array(cfg["q_lo"], dtype="float32").stop_grad()
        self.q_hi = jt.array(cfg["q_hi"], dtype="float32").stop_grad()
        self.default_q = jt.array(cfg["default_q"], dtype="float32").stop_grad()

        # Packed constant tables for single-kernel FusedHumanoidFK (`jt.code`)
        self._can_fuse = (
            self.num_bodies <= 64
            and self.num_joints <= 64
            and all(0 <= self.parent[i] < i for i in range(1, self.num_bodies))
        )
        tree_i_np = np.stack([np.asarray(self.parent, dtype=np.int32), np.asarray(self.joint_idx, dtype=np.int32)], axis=-1)
        tree_f_np = np.concatenate([off_p_np, axes_np, off_R_np.reshape(self.num_bodies, 9)], axis=-1)
        self._tree_i = jt.array(tree_i_np).stop_grad()
        self._tree_f = jt.array(tree_f_np).stop_grad()
        self._tracked_idx_var = jt.array(np.asarray(self.tracked_idx, dtype=np.int32)).stop_grad()
        self._all_idx_var = jt.array(np.arange(self.num_bodies, dtype=np.int32)).stop_grad()

    def forward(
        self,
        p: jt.Var,
        R: jt.Var,
        v: jt.Var,
        w: jt.Var,
        q: jt.Var,
        qd: jt.Var,
        *,
        all_bodies: bool = False,
        use_fused: bool | None = None,
    ) -> tuple[jt.Var, jt.Var, jt.Var, jt.Var]:
        """Compute `(body_p [..., M, 3], body_R [..., M, 3, 3], body_v [..., M, 3], body_w [..., M, 3])`."""
        fused = (self.use_fused if use_fused is None else bool(use_fused)) and self._can_fuse
        if fused:
            lead = list(p.shape[:-1])
            B = int(np.prod(lead)) if lead else 1
            idx_v = self._all_idx_var if all_bodies else self._tracked_idx_var
            M = int(idx_v.shape[0])
            bp, bR, bv, bw = FusedHumanoidFK.apply(
                p.reshape(B, 3).float32(),
                R.reshape(B, 3, 3).float32(),
                v.reshape(B, 3).float32(),
                w.reshape(B, 3).float32(),
                q.reshape(B, self.num_joints).float32(),
                qd.reshape(B, self.num_joints).float32(),
                self._tree_i,
                self._tree_f,
                idx_v,
            )
            return (
                bp.reshape(lead + [M, 3]),
                bR.reshape(lead + [M, 3, 3]),
                bv.reshape(lead + [M, 3]),
                bw.reshape(lead + [M, 3]),
            )

        positions: list[jt.Var] = [p]
        rotations: list[jt.Var] = [R]
        lin_vels: list[jt.Var] = [v]
        ang_vels: list[jt.Var] = [w]

        for idx in range(1, self.num_bodies):
            p_idx = self.parent[idx]
            j_idx = self.joint_idx[idx]
            parent_R = rotations[p_idx]
            parent_p = positions[p_idx]
            pos = parent_p + matvec(parent_R, self.off_p_list[idx])
            off_R = mat33_mul(parent_R, self.off_R_list[idx])

            if j_idx < 0:
                rot = off_R
                ang_v = ang_vels[p_idx]
            else:
                rot = mat33_mul(off_R, axis_angle_to_mat(self.axes_list[idx], q[..., j_idx]))
                axis_w = matvec(off_R, self.axes_list[idx])
                ang_v = ang_vels[p_idx] + axis_w * qd[..., j_idx : j_idx + 1]

            lin_v = lin_vels[p_idx] + cross3(ang_vels[p_idx], pos - parent_p)
            positions.append(pos)
            rotations.append(rot)
            lin_vels.append(lin_v)
            ang_vels.append(ang_v)

        sel = range(self.num_bodies) if all_bodies else self.tracked_idx
        return (
            jt.stack([positions[i] for i in sel], dim=-2),
            jt.stack([rotations[i] for i in sel], dim=-3),
            jt.stack([lin_vels[i] for i in sel], dim=-2),
            jt.stack([ang_vels[i] for i in sel], dim=-2),
        )
