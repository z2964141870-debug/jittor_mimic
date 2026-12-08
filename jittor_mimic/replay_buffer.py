"""Pure-Jittor GPU-Resident Delay-Aware Replay Buffer for Online World-Model Stage-1 Training.

Uses zero-recompilation GPU D2D row writes (`cuda_bridge.write_cuda_ptr_*`) directly into
preallocated contiguous `[T, N, ...]` GPU buffers so `add()` NEVER triggers per-row Jittor
`setitem` kernel recompilations across `ptr = 0 .. T-1`.
"""

from __future__ import annotations

import jittor as jt
import numpy as np

from .cuda_bridge import jittor_var_cuda_ptr, write_cuda_ptr_f32, write_cuda_ptr_i32


class JittorDelayAwareReplayBuffer:
    """Ring buffer on GPU storing `[T, N, ...]` transitions (`s, s1, a, a_prev, xi, f, ep_step, done`)."""

    def __init__(
        self,
        T: int,
        N: int,
        *,
        num_joints: int = 22,
        context_dim: int = 30,
        seed: int = 42,
    ) -> None:
        self.T = int(T)
        self.N = int(N)
        self.num_joints = int(num_joints)
        self.context_dim = int(context_dim)
        state_dim = 13 + 2 * self.num_joints  # 57

        self.data: dict[str, jt.Var] = {
            "s": jt.zeros((self.T, self.N, state_dim), dtype="float32").stop_grad(),
            "s1": jt.zeros((self.T, self.N, state_dim), dtype="float32").stop_grad(),
            "a": jt.zeros((self.T, self.N, self.num_joints), dtype="float32").stop_grad(),
            "a_prev": jt.zeros((self.T, self.N, self.num_joints), dtype="float32").stop_grad(),
            "xi": jt.zeros((self.T, self.N, self.context_dim), dtype="float32").stop_grad(),
            "f": jt.zeros((self.T, self.N), dtype="int32").stop_grad(),
            "ep_step": jt.zeros((self.T, self.N), dtype="int32").stop_grad(),
            "done": jt.zeros((self.T, self.N), dtype="float32").stop_grad(),
        }
        jt.sync(list(self.data.values()))
        # Cache pinned GPU base pointer & per-row byte stride for zero-recompilation D2D writes
        self._ptrs: dict[str, int] = {}
        self._row_bytes: dict[str, int] = {}
        self._is_int: dict[str, bool] = {}
        for k, var in self.data.items():
            self._ptrs[k] = jittor_var_cuda_ptr(var)
            row_elems = int(np.prod(var.shape[1:]))
            self._row_bytes[k] = row_elems * 4
            self._is_int[k] = (k in ("f", "ep_step"))

        self.ptr = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def _row_np(self, ages: np.ndarray) -> np.ndarray:
        oldest = (self.ptr - self.size) % self.T
        return ((oldest + ages) % self.T).astype(np.int32)

    def add(self, tr: dict[str, jt.Var]) -> None:
        p = self.ptr
        with jt.no_grad():
            for k in self.data:
                v = tr[k].stop_grad()
                dst_ptr = self._ptrs[k] + p * self._row_bytes[k]
                if self._is_int[k]:
                    write_cuda_ptr_i32(v.int32(), dst_ptr)
                else:
                    write_cuda_ptr_f32(v.float32(), dst_ptr)
        self.ptr = (self.ptr + 1) % self.T
        self.size = min(self.size + 1, self.T)

    def sample_windows(self, B: int, k: int) -> dict[str, jt.Var]:
        """Sample `[B, k, ...]` contiguous trajectories + `mask [B, k]` breaking cleanly on `done`."""
        if not 1 <= k <= self.size:
            raise ValueError(f"window length k={k} must be in [1, {self.size}]")
        start = self.rng.integers(0, self.size - k + 1, size=(B,), dtype=np.int64)
        env = self.rng.integers(0, self.N, size=(B,), dtype=np.int64)
        ages = start[:, None] + np.arange(k, dtype=np.int64)[None, :]
        rows = self._row_np(ages)
        envs = np.broadcast_to(env[:, None], rows.shape).astype(np.int32)

        r_jt = jt.array(rows).stop_grad()
        e_jt = jt.array(envs).stop_grad()
        with jt.no_grad():
            out = {key: self.data[key][r_jt, e_jt].stop_grad() for key in ("s", "s1", "a", "a_prev", "xi", "done")}
            done = out["done"]
            masks = [jt.ones((B,), dtype="float32").stop_grad()]
            alive = masks[0]
            for j in range(k - 1):
                alive = alive * (1.0 - done[:, j])
                masks.append(alive)
            out["mask"] = jt.stack(masks, dim=1).stop_grad()
        return out

    def sample_starts(self, B: int, hist: int) -> tuple[dict[str, jt.Var], dict[str, jt.Var]]:
        """Sample imagination start states + oldest-first, episode-boundary-padded `hist`-step histories."""
        if self.size == 0:
            raise ValueError("cannot sample from empty replay buffer")
        age = self.rng.integers(0, self.size, size=(B,), dtype=np.int64)
        env = self.rng.integers(0, self.N, size=(B,), dtype=np.int64)
        row = self._row_np(age)

        r_jt = jt.array(row).stop_grad()
        e_jt = jt.array(env.astype(np.int32)).stop_grad()
        with jt.no_grad():
            ep_step = self.data["ep_step"][r_jt, e_jt].numpy().astype(np.int64)
            back = np.arange(hist - 1, -1, -1, dtype=np.int64)[None, :]
            back = np.minimum(back, ep_step[:, None])
            back = np.minimum(back, age[:, None])
            h_rows = self._row_np(age[:, None] - back)
            h_envs = np.broadcast_to(env[:, None], h_rows.shape).astype(np.int32)

            hr_jt = jt.array(h_rows).stop_grad()
            he_jt = jt.array(h_envs).stop_grad()
            start = {key: self.data[key][r_jt, e_jt].stop_grad() for key in ("s", "a_prev", "xi", "f")}
            history = {key: self.data[key][hr_jt, he_jt].stop_grad() for key in ("s", "a_prev", "xi", "f")}
        return start, history
