"""Pure-Jittor batched SO(3) / quaternion (wxyz) geometry for Differentiable Humanoid Control.

Written with pure elementwise + batched-matmul meta-operators so Jittor's JIT compiler
automatically fuses entire rotation/kinematics/reward graphs into minimal CUDA/C++ kernels.
"""

from __future__ import annotations

import jittor as jt

State = tuple[jt.Var, jt.Var, jt.Var, jt.Var, jt.Var, jt.Var]


def normalize(x: jt.Var, dim: int = -1, eps: float = 1e-12) -> jt.Var:
    norm = jt.sqrt((x * x).sum(dim=dim, keepdims=True).maximum(eps * eps))
    return x / norm


def cross3(a: jt.Var, b: jt.Var) -> jt.Var:
    """Exact differentiable 3D cross product `(..., 3) x (..., 3) -> (..., 3)`."""
    ax, ay, az = a[..., 0], a[..., 1], a[..., 2]
    bx, by, bz = b[..., 0], b[..., 1], b[..., 2]
    return jt.stack(
        [
            ay * bz - az * by,
            az * bx - ax * bz,
            ax * by - ay * bx,
        ],
        dim=-1,
    )


def quat_to_mat(q: jt.Var) -> jt.Var:
    """Convert unit quaternion `(..., 4)` (`wxyz`) to rotation matrix `(..., 3, 3)`."""
    q = normalize(q, dim=-1)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    out = jt.stack(
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
        dim=-1,
    )
    return out.reshape(list(q.shape[:-1]) + [3, 3])


def mat_to_quat(m: jt.Var) -> jt.Var:
    """Convert rotation matrix `(..., 3, 3)` to canonical-hemisphere `wxyz` quaternion `(..., 4)`."""
    m00, m01, m02 = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
    m10, m11, m12 = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
    m20, m21, m22 = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]

    qw = jt.sqrt((1.0 + m00 + m11 + m22).maximum(1e-10)) * 0.5
    qx = jt.sqrt((1.0 + m00 - m11 - m22).maximum(1e-10)) * 0.5
    qy = jt.sqrt((1.0 - m00 + m11 - m22).maximum(1e-10)) * 0.5
    qz = jt.sqrt((1.0 - m00 - m11 + m22).maximum(1e-10)) * 0.5

    c0 = jt.stack([qw, (m21 - m12) / (4.0 * qw), (m02 - m20) / (4.0 * qw), (m10 - m01) / (4.0 * qw)], dim=-1)
    c1 = jt.stack([(m21 - m12) / (4.0 * qx), qx, (m01 + m10) / (4.0 * qx), (m02 + m20) / (4.0 * qx)], dim=-1)
    c2 = jt.stack([(m02 - m20) / (4.0 * qy), (m01 + m10) / (4.0 * qy), qy, (m12 + m21) / (4.0 * qy)], dim=-1)
    c3 = jt.stack([(m10 - m01) / (4.0 * qz), (m02 + m20) / (4.0 * qz), (m12 + m21) / (4.0 * qz), qz], dim=-1)

    # Branchless max-pivot selection (fuses cleanly into a single Jittor kernel!)
    m_w = (qw >= qx) & (qw >= qy) & (qw >= qz)
    m_x = jt.logical_not(m_w) & (qx >= qy) & (qx >= qz)
    m_y = jt.logical_not(m_w) & jt.logical_not(m_x) & (qy >= qz)
    q = jt.ternary(
        m_w.unsqueeze(-1),
        c0,
        jt.ternary(m_x.unsqueeze(-1), c1, jt.ternary(m_y.unsqueeze(-1), c2, c3)),
    )
    q = normalize(q, dim=-1)
    sign = jt.ternary(q[..., :1] < 0.0, jt.array(-1.0, dtype=q.dtype), jt.array(1.0, dtype=q.dtype))
    return q * sign


def axis_angle_to_mat(axis: jt.Var, angle: jt.Var) -> jt.Var:
    """Rodrigues formula for fixed axis `(3,)` or `(..., 3)` and batched angle `(...)`."""
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    c = jt.cos(angle)
    s = jt.sin(angle)
    comp = 1.0 - c
    out = jt.stack(
        [
            c + x * x * comp,
            x * y * comp - z * s,
            x * z * comp + y * s,
            y * x * comp + z * s,
            c + y * y * comp,
            y * z * comp - x * s,
            z * x * comp - y * s,
            z * y * comp + x * s,
            c + z * z * comp,
        ],
        dim=-1,
    )
    return out.reshape(list(angle.shape) + [3, 3])


def skew(v: jt.Var) -> jt.Var:
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    zero = jt.zeros_like(x)
    return jt.stack([zero, -z, y, z, zero, -x, -y, x, zero], dim=-1).reshape(list(v.shape[:-1]) + [3, 3])


def so3_exp(v: jt.Var) -> jt.Var:
    """Exact differentiable exponential map `so(3) -> SO(3)` with small-angle Taylor guard."""
    theta2 = (v * v).sum(dim=-1, keepdims=True)
    theta = jt.sqrt(theta2 + 1e-12)
    small = theta2 < 1e-8
    a = jt.ternary(small, 1.0 - theta2 / 6.0, jt.sin(theta) / theta)
    b = jt.ternary(small, 0.5 - theta2 / 24.0, (1.0 - jt.cos(theta)) / (theta2 + 1e-12))
    K = skew(v)
    eye = jt.init.eye(3, dtype=v.dtype).broadcast(K.shape)
    return eye + a.unsqueeze(-1) * K + b.unsqueeze(-1) * mat33_mul(K, K)


def quat_to_rotvec(q: jt.Var) -> jt.Var:
    sign = jt.ternary(q[..., :1] < 0.0, jt.array(-1.0, dtype=q.dtype), jt.array(1.0, dtype=q.dtype))
    q = q * sign
    vec = q[..., 1:]
    sin_half = jt.sqrt((vec * vec).sum(dim=-1, keepdims=True) + 1e-24)
    half = jt.atan2(sin_half, q[..., :1])
    scale = jt.ternary(
        sin_half < 1e-6,
        2.0 / q[..., :1].maximum(1e-6),
        2.0 * half / (sin_half + 1e-12),
    )
    return vec * scale


def so3_log(R: jt.Var) -> jt.Var:
    return quat_to_rotvec(mat_to_quat(R))


def rot_angle_sq(first: jt.Var, second: jt.Var) -> jt.Var:
    """Squared geodesic rotation angle between `(..., 3, 3)` matrices."""
    trace = (first * second).sum(dims=(-1, -2))
    cosine = ((trace - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    ang = jt.acos(cosine)
    return ang * ang


def yaw_mat(R: jt.Var) -> jt.Var:
    """Extract pure Z-yaw rotation matrix `(..., 3, 3)`."""
    fx, fy = R[..., 0, 0], R[..., 1, 0]
    norm = jt.sqrt(fx * fx + fy * fy + 1e-9)
    c, s = fx / norm, fy / norm
    z = jt.zeros_like(c)
    o = jt.ones_like(c)
    return jt.stack([c, -s, z, s, c, z, z, z, o], dim=-1).reshape(list(R.shape[:-2]) + [3, 3])


def mat_to_6d(R: jt.Var) -> jt.Var:
    """First two columns flattened row-major matching PyTorch `R[..., :, :2].reshape(..., 6)`."""
    return R[..., :, :2].reshape(list(R.shape[:-2]) + [6])


def transpose_last2(m: jt.Var) -> jt.Var:
    dims = list(range(len(m.shape)))
    dims[-1], dims[-2] = dims[-2], dims[-1]
    return m.permute(*dims)


def matvec(R: jt.Var, v: jt.Var) -> jt.Var:
    """Fused broadcast-safe `(..., 3, 3) @ (..., 3) -> (..., 3)` (avoids tiny cuBLAS overhead!)."""
    return (R * v.unsqueeze(-2)).sum(dim=-1)


def mat33_mul(A: jt.Var, B: jt.Var) -> jt.Var:
    """Fused broadcast-safe `(..., 3, 3) @ (..., 3, 3) -> (..., 3, 3)` meta-op for Jittor JIT."""
    return (A.unsqueeze(-1) * B.unsqueeze(-3)).sum(dim=-2)


def flatten_state(state: State) -> jt.Var:
    position, rotation, lin_vel, ang_vel, joint_pos, joint_vel = state
    return jt.concat([position, mat_to_quat(rotation), lin_vel, ang_vel, joint_pos, joint_vel], dim=-1)


def unflatten_state(value: jt.Var) -> State:
    num_joints = (int(value.shape[-1]) - 13) // 2
    j_end = 13 + num_joints
    return (
        value[..., 0:3],
        quat_to_mat(value[..., 3:7]),
        value[..., 7:10],
        value[..., 10:13],
        value[..., 13:j_end],
        value[..., j_end:],
    )


def invariant_features(state: State) -> jt.Var:
    """Heading-invariant root + local velocity + joint state `(..., 13 + 2J)`."""
    position, rotation, lin_vel, ang_vel, joint_pos, joint_vel = state
    heading_t = transpose_last2(yaw_mat(rotation))
    rot_t = transpose_last2(rotation)
    return jt.concat(
        [
            position[..., 2:3],
            mat_to_6d(mat33_mul(heading_t, rotation)),
            matvec(rot_t, lin_vel),
            matvec(rot_t, ang_vel),
            joint_pos,
            joint_vel,
        ],
        dim=-1,
    )
