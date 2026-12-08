"""Differentiable H-Step World-Model BPTT Imagination Engine (Jittor Fused-Kernel Showcase).

Unrolls `MorphMimicPolicy` + `DelayAwareWorldModel` + `FusedHumanoidFK` + `FusedMDPRewardAndCritic`
+ `FusedGoal530` + `FusedObs72Roll` + `FusedBiasLayerNormSiLU` for `H` steps (`H=24` = 0.48 s),
evaluates the Critic in ONE batched GEMM across all `H` steps, computes analytic TD(lambda) returns,
and keeps the ENTIRE forward + backward + Adam graph lazy (ZERO premature `.item()` syncs!).
"""

from __future__ import annotations

import jittor as jt

from .fused_ops import FusedGoal530, FusedObs72Roll
from .geometry import State
from .mdp import MorphMimicMDP, build_motion_goal530
from .models import DelayAwareWorldModel, MorphMimicCritic, MorphMimicPolicy


def imagine_bptt_loss(
    pi: MorphMimicPolicy,
    wm: DelayAwareWorldModel,
    critic: MorphMimicCritic,
    mdp: MorphMimicMDP,
    init_state: State,
    init_obs_hist: jt.Var,
    init_prev_action: jt.Var,
    xi_30: jt.Var,
    ref_seq: list[dict[str, jt.Var]],
    goal_windows: list[tuple[jt.Var, jt.Var, jt.Var, jt.Var]],
    *,
    gamma: float = 0.99,
    lam: float = 0.95,
    critic_weight: float = 1.0,
    slew_clip: float = 0.0,
    compute_stats: bool = True,
    use_fused: bool = True,
) -> tuple[jt.Var, dict[str, float]]:
    """Run differentiable `H`-step imagination rollout & return analytic BPTT policy loss `-mean(G_0)`.

    When `compute_stats=False`, returns ZERO CPU-GPU syncs so `opt.step(loss)` executes the entire
    forward + reverse-mode BPTT + Adam update in a single unified Jittor graph!
    """
    H = len(ref_seq)
    B = int(init_state[0].shape[0])
    norm_ctx = mdp.normalize_context(xi_30).stop_grad()
    state = init_state
    obs_hist = init_obs_hist
    prev_act = init_prev_action

    rews: list[jt.Var] = []
    dones: list[jt.Var] = []

    if use_fused:
        # Precompute static RunningNorm inv_std / std vectors ONCE outside the H-step loop!
        g_mean = pi.goal_norm.mean.stop_grad()
        g_inv_std = pi.goal_norm.inv_std().stop_grad()
        obs_inv_std = pi.obs_norm.inv_std().stop_grad()
        wm_in_inv_std = wm.in_norm.inv_std().stop_grad()
        wm_out_std = wm.out_norm.std().stop_grad()
        enc_bias = xi_30[..., 1:23].stop_grad()

        q_w0, qd_w0, p_w0, R_w0 = goal_windows[0]
        _, goal_norm = FusedGoal530.apply(q_w0, qd_w0, p_w0, R_w0, state[1], g_mean, g_inv_std)
        c_ins: list[jt.Var] = []

        for t in range(H):
            z = pi.encode_normed(goal_norm)
            act_raw = pi.decode_fused(z, obs_hist, obs_inv_std=obs_inv_std).clamp(-4.0, 4.0)
            act = (
                prev_act + (act_raw - prev_act).clamp(-slew_clip, slew_clip)
                if slew_clip > 0.0
                else act_raw
            )
            next_state = wm.step(
                state, act, norm_ctx, prev_action=prev_act,
                in_inv_std=wm_in_inv_std, out_std=wm_out_std,
            )

            # Next step's goal (used BOTH by critic_features[t] AND by policy[t+1]!)
            q_wn, qd_wn, p_wn, R_wn = goal_windows[t + 1]
            goal_next_raw, goal_next_norm = FusedGoal530.apply(
                q_wn, qd_wn, p_wn, R_wn, next_state[1], g_mean, g_inv_std
            )

            rew, done, c_in_t = mdp.reward_done_and_critic_features(
                next_state, ref_seq[t], act_raw, prev_act, norm_ctx, goal_next_raw
            )

            if t < H - 1:
                obs_hist = FusedObs72Roll.apply(
                    next_state[1], next_state[3], next_state[4], next_state[5],
                    act, mdp.default_q, enc_bias, obs_hist,
                )

            rews.append(rew)
            dones.append(done)
            c_ins.append(c_in_t)
            prev_act = act
            state = next_state
            goal_norm = goal_next_norm

        if critic_weight <= 0.0:
            ret = jt.zeros_like(rews[0])
            for t in range(H - 1, -1, -1):
                ret = rews[t] + gamma * (1.0 - dones[t]) * ret
        elif lam >= 0.999:
            ret = critic(c_ins[-1]) * float(critic_weight)
            for t in range(H - 1, -1, -1):
                ret = rews[t] + gamma * (1.0 - dones[t]) * ret
        else:
            v_all = critic(jt.concat(c_ins, dim=0)).reshape(H, B) * float(critic_weight)
            ret = v_all[H - 1]
            one_minus_lam = 1.0 - lam
            for t in range(H - 1, -1, -1):
                ret = rews[t] + gamma * (1.0 - dones[t]) * (one_minus_lam * v_all[t] + lam * ret)
    else:
        states: list[State] = []
        body_ps: list[jt.Var] = []
        goals: list[jt.Var] = []

        for t in range(H):
            q_w, qd_w, p_w, R_w = goal_windows[t]
            goal = build_motion_goal530(q_w, qd_w, p_w, R_w, state[1])
            goals.append(goal)

            act = pi(obs_hist, goal).clamp(-4.0, 4.0)
            next_state = wm.step(state, act, norm_ctx, prev_action=prev_act)
            rew, done, terms = mdp.reward_and_done(next_state, ref_seq[t], act, prev_act, soft_term=True)

            next_obs = mdp.obs(next_state, act, xi_30)
            obs_hist = jt.concat([obs_hist[:, 1:, :], next_obs.unsqueeze(1)], dim=1)

            rews.append(rew)
            dones.append(done)
            states.append(next_state)
            body_ps.append(terms["body_p"])
            prev_act = act
            state = next_state

        q_wH, qd_wH, p_wH, R_wH = goal_windows[H]
        goal_H = build_motion_goal530(q_wH, qd_wH, p_wH, R_wH, state[1])

        if lam >= 0.999:
            c_in_H = mdp.critic_features(states[-1], ref_seq[-1], norm_ctx, goal_H, body_p=body_ps[-1])
            ret = critic(c_in_H)
            for t in range(H - 1, -1, -1):
                ret = rews[t] + gamma * (1.0 - dones[t]) * ret
        else:
            c_ins_u = [
                mdp.critic_features(states[t], ref_seq[t], norm_ctx, goals[t + 1] if t < H - 1 else goal_H, body_p=body_ps[t])
                for t in range(H)
            ]
            v_all = critic(jt.concat(c_ins_u, dim=0)).reshape(H, B)
            ret = v_all[H - 1]
            one_minus_lam = 1.0 - lam
            for t in range(H - 1, -1, -1):
                ret = rews[t] + gamma * (1.0 - dones[t]) * (one_minus_lam * v_all[t] + lam * ret)

    loss = -ret.mean()
    if not compute_stats:
        return loss, {}

    surv_prod = jt.ones_like(rews[0])
    for t in range(H):
        surv_prod = surv_prod * (1.0 - dones[t])
    stats = {
        "imag_loss": float(loss.item()),
        "imag_rew_mean": float(jt.stack(rews, dim=0).mean().item()),
        "imag_surv_end": float(surv_prod.mean().item()),
    }
    return loss, stats
