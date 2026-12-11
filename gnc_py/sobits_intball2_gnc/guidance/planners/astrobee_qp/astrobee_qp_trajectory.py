#!/usr/bin/env python3
"""Piecewise degree-7 polynomial trajectory representation for Astrobee-QP."""

import math
import numpy as np


_BINOM8 = np.array(
    [[math.comb(j, k) if k <= j else 0 for j in range(8)] for k in range(8)],
    dtype=float,
)


def _shift_poly7_coeffs(seg_coeffs: np.ndarray, tau0: float) -> np.ndarray:
    """Re-expand degree-7 segment coeffs (3, 8) about tau = tau0 + u."""
    if tau0 <= 0.0:
        return seg_coeffs.copy()
    t = float(tau0)
    out = np.zeros_like(seg_coeffs)
    for k in range(8):
        for j in range(k, 8):
            out[:, k] += seg_coeffs[:, j] * (_BINOM8[k, j] * (t ** (j - k)))
    return out


class AstrobeeQpTrajectory:
    """Piecewise degree-7 trajectory stored as per-segment ascending-power coeffs.

    Args:
        coeffs: shape ``(n_segments, 3, 8)``, ascending powers of local time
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
        expected_shape = (durations_arr.size, 3, 8)
        if coeffs_arr.shape != expected_shape or not np.all(np.isfinite(coeffs_arr)):
            raise ValueError(
                f"coeffs must have finite shape {expected_shape}, got {coeffs_arr.shape}"
            )

        self.coeffs = coeffs_arr.copy()
        self.durations = durations_arr.copy()
        self._cum_times = np.concatenate(([0.0], np.cumsum(self.durations)))
        self._duration = float(self._cum_times[-1])

    @classmethod
    def from_normalized_coeffs(cls, coeffs_norm, durations) -> "AstrobeeQpTrajectory":
        """Build from normalized ``(3, n_seg, 8)`` coefficients in ``tau in [0, 1]``."""
        durations_arr = np.asarray(durations, dtype=float)
        c_norm = np.asarray(coeffs_norm, dtype=float)
        n_seg = durations_arr.size
        if c_norm.shape != (3, n_seg, 8):
            raise ValueError(f"coeffs_norm must have shape (3, {n_seg}, 8), got {c_norm.shape}")
        c_phys = np.empty((n_seg, 3, 8), dtype=float)
        powers = np.arange(8, dtype=float)
        for s in range(n_seg):
            inv_t = float(durations_arr[s]) ** (-powers)
            c_phys[s] = c_norm[:, s, :] * inv_t[None, :]
        return cls(c_phys, durations_arr)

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
        t2 = tau * tau
        t3 = t2 * tau
        t4 = t3 * tau
        t5 = t4 * tau
        t6 = t5 * tau
        t7 = t6 * tau
        pw = np.stack([ones, tau, t2, t3, t4, t5, t6, t7], axis=1)
        vw = np.stack(
            [zeros, ones, 2.0 * tau, 3.0 * t2, 4.0 * t3, 5.0 * t4, 6.0 * t5, 7.0 * t6],
            axis=1,
        )
        aw = np.stack(
            [zeros, zeros, 2.0 * ones, 6.0 * tau, 12.0 * t2, 20.0 * t3, 30.0 * t4, 42.0 * t5],
            axis=1,
        )
        pos = np.einsum("nk,njk->nj", pw, cf)
        vel = np.einsum("nk,njk->nj", vw, cf)
        acc = np.einsum("nk,njk->nj", aw, cf)
        return pos, vel, acc

    def sample(self, t: float):
        """Sample ``(pos, vel, acc)`` at scalar ``t`` clipped to ``[0, duration]``."""
        pos, vel, acc = self.sample_many([float(t)])
        return pos[0], vel[0], acc[0]

    def slice_from(self, t: float) -> "AstrobeeQpTrajectory":
        """Build an exact AstrobeeQpTrajectory for the remaining portion from ``t``."""
        t_clamped = float(np.clip(t, 0.0, self._duration))
        s = int(
            np.clip(
                np.searchsorted(self._cum_times, t_clamped, side="right") - 1,
                0,
                len(self.durations) - 1,
            )
        )
        tau0 = float(t_clamped - self._cum_times[s])
        rem_seg = float(self.durations[s] - tau0)
        if rem_seg <= 1e-9 and s + 1 < len(self.durations):
            s += 1
            tau0 = 0.0
            rem_seg = float(self.durations[s])
        rem_seg = max(rem_seg, 1e-9)
        shifted = _shift_poly7_coeffs(self.coeffs[s], tau0)
        tail_coeffs = np.concatenate([shifted[None, :, :], self.coeffs[s + 1 :]], axis=0)
        tail_durations = np.concatenate([[rem_seg], self.durations[s + 1 :]])
        return AstrobeeQpTrajectory(tail_coeffs, tail_durations)
