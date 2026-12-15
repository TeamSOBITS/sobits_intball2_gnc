#!/usr/bin/env python3
"""Piecewise-quintic MINCO trajectory representation for the GCOPTER planner."""

import numpy as np


def _shift_quintic_coeffs(seg_coeffs: np.ndarray, tau0: float) -> np.ndarray:
    """Re-expand quintic segment coeffs (3, 6) about tau = tau0 + u."""
    if tau0 <= 0.0:
        return seg_coeffs.copy()
    t = float(tau0)
    t2 = t * t
    t3 = t2 * t
    t4 = t3 * t
    t5 = t4 * t
    c0, c1, c2, c3, c4, c5 = (seg_coeffs[:, k] for k in range(6))
    return np.stack([
        c0 + c1 * t + c2 * t2 + c3 * t3 + c4 * t4 + c5 * t5,
        c1 + 2.0 * c2 * t + 3.0 * c3 * t2 + 4.0 * c4 * t3 + 5.0 * c5 * t4,
        c2 + 3.0 * c3 * t + 6.0 * c4 * t2 + 10.0 * c5 * t3,
        c3 + 4.0 * c4 * t + 10.0 * c5 * t2,
        c4 + 5.0 * c5 * t,
        c5,
    ], axis=1)


class GcopterTrajectory:
    """Piecewise quintic trajectory stored as per-segment ascending-power coeffs.

    Args:
        coeffs: shape ``(n_segments, 3, 6)``, ascending powers of local time
            ``tau in [0, T_s]`` (``coeffs[s, axis, k] * tau**k``).
        durations: shape ``(n_segments,)``, strictly positive segment durations [s].
    """

    def __init__(self, coeffs, durations):
        durations_arr = np.asarray(durations, dtype=float)
        if (
            durations_arr.ndim != 1
            or durations_arr.size < 1
            or not np.all(np.isfinite(durations_arr))
            or not np.all(durations_arr > 0.0)
        ):
            raise ValueError("durations must be a non-empty 1D array of positive finite values")

        coeffs_arr = np.asarray(coeffs, dtype=float)
        expected_shape = (durations_arr.size, 3, 6)
        if coeffs_arr.shape != expected_shape or not np.all(np.isfinite(coeffs_arr)):
            raise ValueError(f"coeffs must have finite shape {expected_shape}, got {coeffs_arr.shape}")

        self.coeffs = coeffs_arr.copy()
        self.durations = durations_arr.copy()
        self._cum_times = np.concatenate(([0.0], np.cumsum(self.durations)))
        self._duration = float(self._cum_times[-1])

    @property
    def duration(self) -> float:
        """Total trajectory duration [s]."""
        return self._duration

    def _locate(self, times):
        t = np.clip(np.asarray(times, dtype=float), 0.0, self._duration)
        idx = np.clip(
            np.searchsorted(self._cum_times, t, side="right") - 1,
            0,
            len(self.durations) - 1,
        )
        tau = t - self._cum_times[idx]
        return idx, tau

    def sample_many(self, times):
        """Sample ``(pos, vel, acc)`` at an array of timestamps, each ``(N, 3)``."""
        t_arr = np.asarray(times, dtype=float)
        if t_arr.ndim != 1:
            raise ValueError("times must be a 1D array")
        if t_arr.size == 0:
            empty = np.zeros((0, 3), dtype=float)
            return empty, empty.copy(), empty.copy()

        idx, tau = self._locate(t_arr)
        cf = self.coeffs[idx]
        ones = np.ones_like(tau)
        zeros = np.zeros_like(tau)
        pw = np.stack([ones, tau, tau ** 2, tau ** 3, tau ** 4, tau ** 5], axis=1)
        vw = np.stack([zeros, ones, 2.0 * tau, 3.0 * tau ** 2, 4.0 * tau ** 3, 5.0 * tau ** 4], axis=1)
        aw = np.stack([zeros, zeros, 2.0 * ones, 6.0 * tau, 12.0 * tau ** 2, 20.0 * tau ** 3], axis=1)
        pos = np.einsum("nk,njk->nj", pw, cf)
        vel = np.einsum("nk,njk->nj", vw, cf)
        acc = np.einsum("nk,njk->nj", aw, cf)
        return pos, vel, acc

    def sample(self, t: float):
        """Sample ``(pos, vel, acc)`` at scalar ``t`` clipped to ``[0, duration]``."""
        pos, vel, acc = self.sample_many([float(t)])
        return pos[0], vel[0], acc[0]

    def sample_jerk_many(self, times) -> np.ndarray:
        """Sample jerk ``(N, 3)`` at an array of timestamps clipped to ``[0, duration]``."""
        t_arr = np.asarray(times, dtype=float)
        if t_arr.ndim != 1:
            raise ValueError("times must be a 1D array")
        if t_arr.size == 0:
            return np.zeros((0, 3), dtype=float)

        idx, tau = self._locate(t_arr)
        cf = self.coeffs[idx]
        jw = np.stack([6.0 * np.ones_like(tau), 24.0 * tau, 60.0 * (tau ** 2)], axis=1)
        return np.einsum("nk,njk->nj", jw, cf[:, :, 3:6])

    def sample_jerk(self, t: float):
        """Sample jerk ``(3,)`` at scalar ``t`` clipped to ``[0, duration]``."""
        return self.sample_jerk_many([float(t)])[0]

    def slice_from(self, t: float) -> "GcopterTrajectory":
        """Build an exact GcopterTrajectory for the remaining portion from ``t``."""
        t_clamped = float(np.clip(t, 0.0, self._duration))
        s = int(np.clip(
            np.searchsorted(self._cum_times, t_clamped, side="right") - 1,
            0,
            len(self.durations) - 1,
        ))
        tau0 = float(t_clamped - self._cum_times[s])
        rem_seg = float(self.durations[s] - tau0)
        if rem_seg <= 1e-9 and s + 1 < len(self.durations):
            s += 1
            tau0 = 0.0
            rem_seg = float(self.durations[s])
        rem_seg = max(rem_seg, 1e-9)
        shifted = _shift_quintic_coeffs(self.coeffs[s], tau0)
        tail_coeffs = np.concatenate([shifted[None, :, :], self.coeffs[s + 1:]], axis=0)
        tail_durations = np.concatenate([[rem_seg], self.durations[s + 1:]])
        return GcopterTrajectory(tail_coeffs, tail_durations)
