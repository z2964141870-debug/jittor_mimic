"""Generic Pure-Jittor Differentiable Humanoid MDP: proprioception `obs_72`, preview `goal_530`, and fused reward."""

from __future__ import annotations

from dataclasses import dataclass

import jittor as jt

from .fused_mdp import FusedMDPRewardAndCritic
from .geometry import State, invariant_features, mat33_mul, mat_to_6d, matvec, rot_angle_sq, transpose_last2, yaw_mat
from .kinematics import DifferentiableKinematics

NUM_J_DEFAULT = 22
OBS72_DIM = 72
HIST_LEN = 10
GOAL_K = 10
MOTION_GOAL_FRAME_DIM = 53
MOTION_GOAL_DIM = GOAL_K * MOTION_GOAL_FRAME_DIM  # 530
CTRL_DT = 0.02

DEFAULT_Q_22: tuple[float, ...] = (0.0,) * NUM_J_DEFAULT
DEFAULT_BODY_WEIGHTS: tuple[float, ...] = (1.0,) * 14
OBS72_NOISE_TUPLE: tuple[float, ...] = (
    (0.01,) * 22 + (0.50,) * 22 + (0.20,) * 3 + (0.05,) * 3 + (0.00,) * 22
)


def build_obs72(
    state: State,
    prev_action: jt.Var,
    default_q: jt.Var,
    encoder_bias: jt.Var | None = None,
) -> jt.Var:
    """Pure proprioception `(..., 72)`: `[q_rel(22), qd(22), omega_body(3), gravity_body(3), prev_act(22)]`."""
    _, rotation, _, angular_velocity, joint_pos, joint_vel = state
    q_rel = joint_pos - default_q
    if encoder_bias is not None:
        q_rel = q_rel - encoder_bias
    w_body = matvec(transpose_last2(rotation), angular_velocity)
    gravity = -rotation[..., 2, :]
    return jt.concat([q_rel, joint_vel, w_body, gravity, prev_action], dim=-1)


def build_motion_goal530(
    q_ref: jt.Var,
    qd_ref: jt.Var,
    p_k: jt.Var,
    R_k: jt.Var,
    robot_rot: jt.Var,
) -> jt.Var:
    """Build 530D (`K=10 x 53D`) future-preview goal from `[B, K, ...]` windows and `robot_rot [B, 3, 3]`."""
    p0 = p_k[:, 0:1, :]
    R0 = R_k[:, 0, :, :]
    h0_t = transpose_last2(yaw_mat(R0)).unsqueeze(1)
    dp_h = matvec(h0_t, p_k - p0)
    anchor_xyz = jt.concat([dp_h[..., :2], p_k[..., 2:3]], dim=-1)

    robot_rt = transpose_last2(robot_rot).unsqueeze(1)
    rot6d = mat_to_6d(mat33_mul(robot_rt, R_k))
    feat = jt.concat([q_ref, qd_ref * 0.1, anchor_xyz, rot6d], dim=-1)
    return feat.reshape(int(q_ref.shape[0]), -1)


@dataclass
class MorphMimicRewardCfg:
    """Generic configurable reward scales (tune per target embodiment)."""

    body_pos_std_coarse: float = 0.25
    body_pos_std_fine: float = 0.08
    body_ori_std_coarse: float = 0.40
    body_ori_std_fine: float = 0.15
    body_linvel_std: float = 0.50
    body_angvel_std: float = 2.00
    root_z_std: float = 0.10
    root_vxy_std: float = 0.25
    root_ori_std: float = 0.30
    w_action_rate: float = -0.10
    w_slew_excess: float = -1.0
    slew_thresh: float = 0.40
    w_ank_qd: float = 0.0
    w_feet_pos: float = 1.0
    w_foot_dz: float = 1.0
    w_q_track: float = 0.5
    w_joint_limit: float = -1.0
    soft_limit_factor: float = 0.90
    term_height: float = 0.25
    term_tilt: float = 0.80


class MorphMimicMDP:
    """Differentiable Jittor MDP for World-Model BPTT & RL whole-body tracking."""

    def __init__(
        self,
        kin: DifferentiableKinematics,
        default_q: jt.Var | None = None,
        cfg: MorphMimicRewardCfg | None = None,
        body_weights: tuple[float, ...] = DEFAULT_BODY_WEIGHTS,
    ) -> None:
        self.kin = kin
        self.cfg = MorphMimicRewardCfg() if cfg is None else cfg
        self.ctrl_dt = CTRL_DT
        self.default_q = (
            jt.array(DEFAULT_Q_22, dtype="float32").stop_grad()
            if default_q is None
            else default_q.stop_grad()
        )
        self.max_step_reward = (
            5.5 + self.cfg.w_feet_pos + self.cfg.w_foot_dz + self.cfg.w_q_track
        ) * self.ctrl_dt

        bw = jt.array(body_weights, dtype="float32")
        self.body_weights = (bw / bw.sum()).stop_grad()
        mid = 0.5 * (kin.q_lo + kin.q_hi)
        half = 0.5 * (kin.q_hi - kin.q_lo)
        self.soft_lo = (mid - half * self.cfg.soft_limit_factor).stop_grad()
        self.soft_hi = (mid + half * self.cfg.soft_limit_factor).stop_grad()
        self.obs_noise = jt.array(OBS72_NOISE_TUPLE, dtype="float32").stop_grad()
        c = self.cfg
        self._cfg_vec = jt.array(
            [
                1.0 / (c.body_pos_std_coarse ** 2),
                1.0 / (c.body_pos_std_fine ** 2),
                1.0 / (c.body_ori_std_coarse ** 2),
                1.0 / (c.body_ori_std_fine ** 2),
                1.0 / (c.body_linvel_std ** 2),
                1.0 / (c.body_angvel_std ** 2),
                1.0 / (c.root_z_std ** 2),
                1.0 / (c.root_vxy_std ** 2),
                1.0 / (c.root_ori_std ** 2),
                c.w_action_rate,
                c.w_slew_excess,
                c.slew_thresh,
                c.w_ank_qd,
                c.w_feet_pos,
                c.w_foot_dz,
                c.w_q_track,
                c.w_joint_limit,
                self.ctrl_dt,
                c.term_height,
                c.term_tilt,
            ],
            dtype="float32",
        ).stop_grad()

    def reward_done_and_critic_features(
        self,
        state: State,
        ref: dict[str, jt.Var],
        action: jt.Var,
        prev_action: jt.Var,
        norm_ctx: jt.Var,
        goal_530: jt.Var,
    ) -> tuple[jt.Var, jt.Var, jt.Var]:
        """Single-kernel `FusedHumanoidFK` + `FusedMDPRewardAndCritic` (collapses ~126 autograd ops -> 2 kernels!)."""
        p, R, v, w, q, qd = state
        bp, bR, bv, bw = self.kin.forward(p, R, v, w, q, qd)
        return FusedMDPRewardAndCritic.apply(
            p, R, v, w, q, qd, bp, bR, bv, bw, action, prev_action, goal_530,
            ref["root_p"], ref["root_R"], ref["root_v"], ref["q"],
            ref["body_p"], ref["body_R"], ref["body_v"], ref["body_w"],
            norm_ctx, self.body_weights, self.soft_lo, self.soft_hi, self._cfg_vec,
        )

    def normalize_context(self, xi_30: jt.Var) -> jt.Var:
        fric = (xi_30[..., 0:1] - 0.75) / 0.45
        enc = xi_30[..., 1:23] / 0.01
        com = xi_30[..., 23:26] / 0.05
        kp = (xi_30[..., 26:27] - 1.0) / 0.15
        kd = (xi_30[..., 27:28] - 1.0) / 0.15
        mass = xi_30[..., 28:29] / 1.5
        delay = (xi_30[..., 29:30] - 0.008) / 0.005
        return jt.concat([fric, enc, com, kp, kd, mass, delay], dim=-1)

    def obs(self, state: State, prev_action: jt.Var, xi_30: jt.Var, imu_bias_R: jt.Var | None = None) -> jt.Var:
        if imu_bias_R is not None:
            s_biased = (state[0], mat33_mul(state[1], imu_bias_R), state[2], state[3], state[4], state[5])
            return build_obs72(s_biased, prev_action, self.default_q, encoder_bias=xi_30[..., 1:23])
        return build_obs72(state, prev_action, self.default_q, encoder_bias=xi_30[..., 1:23])

    def add_obs_noise(self, obs: jt.Var) -> jt.Var:
        return obs + (2.0 * jt.rand(obs.shape, dtype="float32") - 1.0) * self.obs_noise

    def add_goal_noise(self, goal_530: jt.Var, scale: float = 1.0) -> jt.Var:
        if scale <= 0.0:
            return goal_530
        B = int(goal_530.shape[0])
        g = goal_530.reshape(B, GOAL_K, MOTION_GOAL_FRAME_DIM)
        s = float(scale)
        q_p = g[..., 0:22] + jt.randn((B, GOAL_K, 22), dtype="float32") * (0.015 * s)
        qd_p = g[..., 22:44] + jt.randn((B, GOAL_K, 22), dtype="float32") * (0.05 * s)
        xyz_p = g[..., 44:47] + jt.randn((B, GOAL_K, 3), dtype="float32") * (0.008 * s)
        r6_p = g[..., 47:53] + jt.randn((B, GOAL_K, 6), dtype="float32") * (0.025 * s)
        return jt.concat([q_p, qd_p, xyz_p, r6_p], dim=-1).reshape(B, MOTION_GOAL_DIM)

    def reward_and_done(
        self,
        state: State,
        ref: dict[str, jt.Var],
        action: jt.Var,
        prev_action: jt.Var,
        *,
        soft_term: bool = True,
    ) -> tuple[jt.Var, jt.Var, dict[str, jt.Var]]:
        """Reference unfused differentiable step reward + soft/hard termination."""
        cfg = self.cfg
        position, rotation, linear_velocity, angular_velocity, joint_pos, joint_vel = state
        body_p, body_R, body_v, body_w = self.kin.forward(
            position, rotation, linear_velocity, angular_velocity, joint_pos, joint_vel
        )
        ref_p, ref_R = ref["root_p"], ref["root_R"]

        delta_R = yaw_mat(mat33_mul(rotation, transpose_last2(ref_R)))
        anchor = jt.concat([position[..., :2], ref_p[..., 2:3]], dim=-1)
        dR_b = delta_R.unsqueeze(-3)
        ref_body_p = anchor.unsqueeze(-2) + matvec(dR_b, ref["body_p"] - ref_p.unsqueeze(-2))
        ref_body_R = mat33_mul(dR_b, ref["body_R"])
        ref_body_v = matvec(dR_b, ref["body_v"])
        ref_body_w = matvec(dR_b, ref["body_w"])

        bw = self.body_weights
        e_pos = (((ref_body_p - body_p) ** 2).sum(dim=-1) * bw).sum(dim=-1)
        e_ori = (rot_angle_sq(ref_body_R, body_R) * bw).sum(dim=-1)
        e_linvel = (((ref_body_v - body_v) ** 2).sum(dim=-1) * bw).sum(dim=-1)
        e_angvel = (((ref_body_w - body_w) ** 2).sum(dim=-1) * bw).sum(dim=-1)

        e_root_z = (ref_p[..., 2] - position[..., 2]) ** 2
        v_rob_h = matvec(transpose_last2(yaw_mat(rotation)), linear_velocity)
        v_ref_h = matvec(transpose_last2(yaw_mat(ref_R)), ref["root_v"])
        e_root_vxy = ((v_ref_h[..., :2] - v_rob_h[..., :2]) ** 2).sum(dim=-1)
        e_root_R = rot_angle_sq(ref_R, rotation)

        r_pos = 0.55 * jt.exp(-e_pos / (cfg.body_pos_std_coarse ** 2)) + 0.45 * jt.exp(-e_pos / (cfg.body_pos_std_fine ** 2))
        r_ori = 0.55 * jt.exp(-e_ori / (cfg.body_ori_std_coarse ** 2)) + 0.45 * jt.exp(-e_ori / (cfg.body_ori_std_fine ** 2))
        r_linvel = jt.exp(-e_linvel / (cfg.body_linvel_std ** 2))
        r_angvel = jt.exp(-e_angvel / (cfg.body_angvel_std ** 2))
        r_root_z = 0.5 * jt.exp(-e_root_z / (cfg.root_z_std ** 2))
        r_root_vxy = 0.5 * jt.exp(-e_root_vxy / (cfg.root_vxy_std ** 2))
        r_root_R = 0.5 * jt.exp(-e_root_R / (cfg.root_ori_std ** 2))
        tracking = r_pos + r_ori + r_linvel + r_angvel + r_root_z + r_root_vxy + r_root_R

        if cfg.w_feet_pos > 0.0 or cfg.w_foot_dz > 0.0 or cfg.w_q_track > 0.0:
            sim_feet_p = jt.stack([body_p[..., 3, :], body_p[..., 6, :]], dim=-2)
            ref_feet_p = jt.stack([ref_body_p[..., 3, :], ref_body_p[..., 6, :]], dim=-2)
            if cfg.w_feet_pos > 0.0:
                e_feet = ((ref_feet_p - sim_feet_p) ** 2).sum(dim=-1).mean(dim=-1)
                r_feet = 0.50 * jt.exp(-e_feet / (0.12 ** 2)) + 0.50 * jt.exp(-e_feet / (0.045 ** 2))
                tracking = tracking + cfg.w_feet_pos * r_feet
            if cfg.w_foot_dz > 0.0:
                sim_dz = sim_feet_p[..., 0, 2] - sim_feet_p[..., 1, 2]
                ref_dz = ref_feet_p[..., 0, 2] - ref_feet_p[..., 1, 2]
                tracking = tracking + cfg.w_foot_dz * jt.exp(-((sim_dz - ref_dz) ** 2) / (0.040 ** 2))
            if cfg.w_q_track > 0.0:
                e_q = ((ref["q"] - joint_pos) ** 2).mean(dim=-1)
                tracking = tracking + cfg.w_q_track * jt.exp(-e_q / (0.35 ** 2))

        da = action - prev_action
        action_rate = (da * da).sum(dim=-1)
        slew_excess = (jt.maximum(jt.abs(da) - cfg.slew_thresh, 0.0) ** 2).sum(dim=-1)
        ank_qd_pen = joint_vel[..., 4] ** 2 + joint_vel[..., 5] ** 2 + joint_vel[..., 10] ** 2 + joint_vel[..., 11] ** 2
        joint_limit = (jt.maximum(joint_pos - self.soft_hi, 0.0) + jt.maximum(self.soft_lo - joint_pos, 0.0)).sum(dim=-1)

        reward = (
            tracking + cfg.w_action_rate * action_rate + cfg.w_slew_excess * slew_excess
            + cfg.w_ank_qd * ank_qd_pen + cfg.w_joint_limit * joint_limit
        ) * self.ctrl_dt

        e_h = jt.abs(ref_p[..., 2] - position[..., 2])
        e_t = jt.abs(ref_R[..., 2, 2] - rotation[..., 2, 2])
        if soft_term:
            alive = (1.0 - jt.sigmoid((e_h - cfg.term_height) / 0.02)) * (1.0 - jt.sigmoid((e_t - cfg.term_tilt) / 0.04))
            done = 1.0 - alive
        else:
            done = ((e_h > cfg.term_height) | (e_t > cfg.term_tilt)).float32()

        return reward, done, {"r_track": tracking * self.ctrl_dt, "body_p": body_p, "e_pos": e_pos, "e_ori": e_ori}

    def critic_features(
        self,
        state: State,
        ref: dict[str, jt.Var],
        norm_ctx: jt.Var,
        goal_530: jt.Var,
        *,
        body_p: jt.Var | None = None,
    ) -> jt.Var:
        position, rotation, linear_velocity, angular_velocity, joint_pos, joint_vel = state
        heading_t = transpose_last2(yaw_mat(rotation))
        ref_p, ref_R = ref["root_p"], ref["root_R"]
        if body_p is None:
            body_p = self.kin.forward(position, rotation, linear_velocity, angular_velocity, joint_pos, joint_vel)[0]
        delta_R = yaw_mat(mat33_mul(rotation, transpose_last2(ref_R)))
        anchor = jt.concat([position[..., :2], ref_p[..., 2:3]], dim=-1)
        ref_body_p = anchor.unsqueeze(-2) + matvec(delta_R.unsqueeze(-3), ref["body_p"] - ref_p.unsqueeze(-2))
        body_err = matvec(heading_t.unsqueeze(-3), ref_body_p - body_p)
        body_err = body_err.reshape(list(body_err.shape[:-2]) + [42])
        root_err = matvec(heading_t, ref_p - position)
        rel_rot = mat_to_6d(mat33_mul(transpose_last2(rotation), ref_R))
        return jt.concat(
            [invariant_features(state), ref["q"] - joint_pos, body_err, root_err, rel_rot, norm_ctx, goal_530],
            dim=-1,
        )
