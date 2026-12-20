#!/usr/bin/env python3
"""Lightweight model-based Smith-Predictor translational state delay compensator.

When actuation or sensing introduces an effective loop latency ``tau`` [s]
(``delay_compensation_s``), commands already dispatched during ``[t - tau, t]``
are still in flight and will act on the vehicle over the next ``tau`` seconds
before the command computed at ``t`` takes effect.

Integrating those buffered applied world-frame accelerations (plus optional
disturbance acceleration ``d_hat``) forward over
``[t - tau, t]`` via exact piecewise-constant kinematics yields the predicted
state ``(pos_pred, vel_pred)`` at ``t + tau``:

    pos_pred += vel_pred * dt_i + 0.5 * a_i * dt_i^2
    vel_pred += a_i * dt_i
"""
from __future__ import annotations

from collections import deque
import math

import numpy as np

DEFAULT_DELAY_COMPENSATION_S = 0.0
MAX_DELAY_COMPENSATION_S = 0.25
_HISTORY_MARGIN_S = 0.5


def validate_delay_compensation_s(delay_s: float) -> float:
    val = float(delay_s)
    if isinstance(delay_s, bool) or not math.isfinite(val) or not (0.0 <= val <= MAX_DELAY_COMPENSATION_S):
        raise ValueError(
            "delay_compensation_s must be finite and in [0.0, %.2f] (got %r)"
            % (MAX_DELAY_COMPENSATION_S, delay_s)
        )
    return val


class StateDelayPredictor:
    """Smith-Predictor style translational state predictor for latency compensation."""

    def __init__(
        self,
        delay_s: float = DEFAULT_DELAY_COMPENSATION_S,
        *,
        history_margin_s: float = _HISTORY_MARGIN_S,
    ) -> None:
        self._delay_s = validate_delay_compensation_s(delay_s)
        margin = float(history_margin_s)
        if not math.isfinite(margin) or margin < 0.0:
            raise ValueError("history_margin_s must be finite and >= 0 (got %r)" % (history_margin_s,))
        self._history_margin_s = margin
        self._buf: deque[tuple[float, np.ndarray]] = deque()

        self._predict_count = 0
        self._max_pos_shift = 0.0
        self._max_vel_shift = 0.0

    @property
    def delay_s(self) -> float:
        return self._delay_s

    @property
    def enabled(self) -> bool:
        return self._delay_s > 0.0

    def set_delay_s(self, delay_s: float) -> None:
        self._delay_s = validate_delay_compensation_s(delay_s)
        if self._delay_s == 0.0:
            self._buf.clear()

    def reset(self) -> None:
        """Clear buffered acceleration history."""
        self._buf.clear()

    def reset_diagnostics(self) -> None:
        self._predict_count = 0
        self._max_pos_shift = 0.0
        self._max_vel_shift = 0.0

    def record(self, stamp: float, accel_world) -> None:
        """Record an applied world-frame translational acceleration at ``stamp``."""
        t = float(stamp)
        a = np.asarray(accel_world, dtype=float).reshape(3)
        if not (math.isfinite(t) and np.all(np.isfinite(a))):
            return

        if self._buf:
            last_t = self._buf[-1][0]
            if t < last_t - 1e-9:
                # Clock rewind: drop stale future history.
                self._buf.clear()
            elif abs(t - last_t) <= 1e-9:
                self._buf[-1] = (t, a.copy())
                return

        self._buf.append((t, a.copy()))
        cutoff = t - self._delay_s - self._history_margin_s
        # Keep at least one sample at or before cutoff when available.
        while len(self._buf) >= 2 and self._buf[1][0] <= cutoff:
            self._buf.popleft()

    def predict(self, stamp: float, pos, vel, d_hat=None) -> tuple[np.ndarray, np.ndarray]:
        """Predict translational state ``(pos_pred, vel_pred)`` at ``stamp + delay_s``."""
        pos0 = np.asarray(pos, dtype=float).reshape(3)
        vel0 = np.asarray(vel, dtype=float).reshape(3)
        pos_pred = pos0.copy()
        vel_pred = vel0.copy()

        t_end = float(stamp)
        if self._delay_s <= 0.0 or not math.isfinite(t_end):
            return pos_pred, vel_pred

        d_accel = (
            np.zeros(3, dtype=float)
            if d_hat is None
            else np.asarray(d_hat, dtype=float).reshape(3)
        )
        if not np.all(np.isfinite(d_accel)):
            d_accel = np.zeros(3, dtype=float)

        t_start = t_end - self._delay_s

        if not self._buf:
            # Empty buffer: integrate pure coasting (+ disturbance accel if provided).
            dt = self._delay_s
            pos_pred = pos_pred + vel_pred * dt + 0.5 * d_accel * (dt * dt)
            vel_pred = vel_pred + d_accel * dt
        else:
            # Handle any leading gap before the earliest buffered command.
            first_t = self._buf[0][0]
            if first_t > t_start:
                seg_end = min(first_t, t_end)
                dt_gap = seg_end - t_start
                if dt_gap > 0.0:
                    pos_pred = pos_pred + vel_pred * dt_gap + 0.5 * d_accel * (dt_gap * dt_gap)
                    vel_pred = vel_pred + d_accel * dt_gap

            n = len(self._buf)
            for i in range(n):
                t_i, a_i = self._buf[i]
                t_next = self._buf[i + 1][0] if i + 1 < n else t_end
                seg_start = max(t_start, t_i)
                seg_end = min(t_end, t_next)
                dt_i = seg_end - seg_start
                if dt_i <= 0.0:
                    continue
                a_tot = a_i + d_accel
                pos_pred = pos_pred + vel_pred * dt_i + 0.5 * a_tot * (dt_i * dt_i)
                vel_pred = vel_pred + a_tot * dt_i

        self._predict_count += 1
        pos_shift = float(np.linalg.norm(pos_pred - pos0))
        vel_shift = float(np.linalg.norm(vel_pred - vel0))
        if pos_shift > self._max_pos_shift:
            self._max_pos_shift = pos_shift
        if vel_shift > self._max_vel_shift:
            self._max_vel_shift = vel_shift

        return pos_pred, vel_pred

    def diagnostics(self) -> dict:
        return {
            "delay_s": float(self._delay_s),
            "buffer_len": len(self._buf),
            "predict_count": int(self._predict_count),
            "max_pos_shift": float(self._max_pos_shift),
            "max_vel_shift": float(self._max_vel_shift),
        }
