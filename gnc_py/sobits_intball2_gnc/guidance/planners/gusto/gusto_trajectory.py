#!/usr/bin/env python3
"""Sampled piecewise-constant-acceleration trajectory for the GuSTO planner."""

import numpy as np


class GustoTrajectory:
    """Sampled trajectory matching the GuSTO adapter output grid.

    Stores timestamps ``t`` (``(N,)``), linear-interpolated ``pos`` / ``vel``
    (``(N, 3)``), and per-interval constant acceleration ``acc`` (``(N - 1, 3)``,
    equal to ``force / mass``).
    """

    def __init__(self, t, pos, vel, acc):
        t_arr = np.asarray(t, dtype=float)
        if (
            t_arr.ndim != 1
            or t_arr.size < 2
            or not np.all(np.isfinite(t_arr))
            or abs(float(t_arr[0])) > 1e-12
            or not np.all(np.diff(t_arr) > 0.0)
        ):
            raise ValueError("t must be a strictly increasing 1D finite array starting at 0.0 with len >= 2")

        n = t_arr.size
        pos_arr = np.asarray(pos, dtype=float)
        vel_arr = np.asarray(vel, dtype=float)
        acc_arr = np.asarray(acc, dtype=float)
        if pos_arr.shape != (n, 3) or not np.all(np.isfinite(pos_arr)):
            raise ValueError(f"pos must have finite shape ({n}, 3), got {pos_arr.shape}")
        if vel_arr.shape != (n, 3) or not np.all(np.isfinite(vel_arr)):
            raise ValueError(f"vel must have finite shape ({n}, 3), got {vel_arr.shape}")
        if acc_arr.shape != (n - 1, 3) or not np.all(np.isfinite(acc_arr)):
            raise ValueError(f"acc must have finite shape ({n - 1}, 3), got {acc_arr.shape}")

        self.t = t_arr.copy()
        self.t[0] = 0.0
        self.pos = pos_arr.copy()
        self.vel = vel_arr.copy()
        self.acc = acc_arr.copy()
        self._duration = float(self.t[-1])

    @classmethod
    def from_knots(
        cls,
        X,
        V,
        A,
        kdt: float,
        plan_dt: float = 0.05,
    ) -> "GustoTrajectory":
        """Evaluate double-integrator knot states on the ``plan_dt`` output grid."""
        X_arr = np.asarray(X, dtype=float)
        V_arr = np.asarray(V, dtype=float)
        A_arr = np.asarray(A, dtype=float)
        kdt_f = float(kdt)
        plan_dt_f = float(plan_dt)
        n_knots = len(A_arr)
        if n_knots < 1 or kdt_f <= 0.0 or plan_dt_f <= 0.0:
            raise ValueError("n_knots must be >= 1 and kdt, plan_dt must be > 0")
        if (
            X_arr.shape != (n_knots + 1, 3)
            or V_arr.shape != (n_knots + 1, 3)
            or A_arr.shape != (n_knots, 3)
        ):
            raise ValueError("X, V, A shapes must match (n_knots + 1, 3) and (n_knots, 3)")

        total = n_knots * kdt_f
        n_steps = max(1, int(round(total / plan_dt_f)))
        t = np.arange(n_steps + 1, dtype=float) * plan_dt_f
        t[-1] = total
        k = np.minimum((t / kdt_f).astype(int), n_knots - 1)
        s = t - k * kdt_f
        pos = X_arr[k] + V_arr[k] * s[:, None] + 0.5 * A_arr[k] * (s[:, None] ** 2)
        vel = V_arr[k] + A_arr[k] * s[:, None]
        acc = A_arr[k[:-1]].copy()
        return cls(t, pos, vel, acc)

    @property
    def duration(self) -> float:
        """Total trajectory duration [s]."""
        return self._duration

    def sample_many(self, times):
        """Sample ``(pos, vel, acc)`` at an array of timestamps, each ``(M, 3)``."""
        t_arr = np.asarray(times, dtype=float)
        if t_arr.ndim != 1:
            raise ValueError("times must be a 1D array")
        if t_arr.size == 0:
            empty = np.zeros((0, 3), dtype=float)
            return empty, empty.copy(), empty.copy()

        t_clamped = np.clip(t_arr, 0.0, self._duration)
        idx = np.clip(
            np.searchsorted(self.t, t_clamped, side="right") - 1,
            0,
            len(self.t) - 2,
        )
        t0 = self.t[idx]
        dt = self.t[idx + 1] - t0
        alpha = ((t_clamped - t0) / dt)[:, None]
        pos = self.pos[idx] + alpha * (self.pos[idx + 1] - self.pos[idx])
        vel = self.vel[idx] + alpha * (self.vel[idx + 1] - self.vel[idx])
        acc = self.acc[idx].copy()
        return pos, vel, acc

    def sample(self, t: float):
        """Sample ``(pos, vel, acc)`` at scalar ``t`` clipped to ``[0, duration]``."""
        pos, vel, acc = self.sample_many([float(t)])
        return pos[0], vel[0], acc[0]

    def slice_from(self, t: float) -> "GustoTrajectory":
        """Build an exact GustoTrajectory for the remaining portion from ``t``."""
        t_clamped = float(np.clip(t, 0.0, self._duration))
        s = int(np.clip(
            np.searchsorted(self.t, t_clamped, side="right") - 1,
            0,
            len(self.t) - 2,
        ))
        rem_step = float(self.t[s + 1] - t_clamped)
        if rem_step <= 1e-9 and s + 1 < len(self.t) - 1:
            s += 1
            t_clamped = float(self.t[s])
        if self._duration - t_clamped <= 1e-9:
            rem = max(self._duration - t_clamped, 1e-9)
            p_end = self.pos[-1]
            v_end = self.vel[-1]
            return GustoTrajectory(
                np.array([0.0, rem], dtype=float),
                np.vstack([p_end, p_end]),
                np.vstack([v_end, v_end]),
                self.acc[-1:].copy(),
            )
        if t_clamped <= self.t[s] + 1e-12:
            tail_t = self.t[s:] - self.t[s]
            tail_t[0] = 0.0
            return GustoTrajectory(tail_t, self.pos[s:], self.vel[s:], self.acc[s:])
        p0, v0, _ = self.sample(t_clamped)
        tail_t = np.concatenate(([0.0], self.t[s + 1:] - t_clamped))
        tail_pos = np.vstack([p0[None, :], self.pos[s + 1:]])
        tail_vel = np.vstack([v0[None, :], self.vel[s + 1:]])
        return GustoTrajectory(tail_t, tail_pos, tail_vel, self.acc[s:])
