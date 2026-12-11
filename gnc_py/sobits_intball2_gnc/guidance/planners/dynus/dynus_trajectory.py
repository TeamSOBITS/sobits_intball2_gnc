#!/usr/bin/env python3
"""Piecewise cubic Bezier + optional attitude trajectory for DYNUS."""
from __future__ import annotations

from typing import Optional

import numpy as np

from sobits_intball2_gnc.guidance.utils.attitude_reference import IDENTITY_QUAT, _slerp


class DynusTrajectory:
    """Piecewise cubic Bezier trajectory with optional SLERP attitude sampling.

    Satisfies the ``LocalPlan`` trajectory contract (``duration``, ``sample``,
    ``sample_many``, ``slice_from``) and additionally provides ``sample_quat(t)``
    when precomputed attitude quaternions are attached.
    """

    def __init__(
        self,
        bezier_cps,
        seg_times,
        quat_times: Optional[np.ndarray] = None,
        quats: Optional[np.ndarray] = None,
        t_offset: float = 0.0,
    ) -> None:
        times_arr = np.asarray(seg_times, dtype=float)
        if (
            times_arr.ndim != 1
            or times_arr.size < 1
            or not np.all(np.isfinite(times_arr))
            or not np.all(times_arr > 0.0)
        ):
            raise ValueError("seg_times must be a non-empty 1D array of positive finite values")

        n_seg = int(times_arr.size)
        cps_arr = np.asarray(bezier_cps, dtype=float).reshape(n_seg, 4, 3)
        if not np.all(np.isfinite(cps_arr)):
            raise ValueError("bezier_cps must be finite with shape (n_seg, 4, 3)")

        self._cps = cps_arr.copy()
        self._seg_times = times_arr.copy()
        self._cum = np.concatenate(([0.0], np.cumsum(self._seg_times)))
        self._raw_duration = float(self._cum[-1])
        self._t_offset = float(np.clip(t_offset, 0.0, self._raw_duration))
        self._duration = max(0.0, self._raw_duration - self._t_offset)

        if quats is not None:
            q_arr = np.asarray(quats, dtype=float)
            if q_arr.ndim != 2 or q_arr.shape[1] != 4 or q_arr.shape[0] < 1 or not np.all(np.isfinite(q_arr)):
                raise ValueError("quats must be a finite (K, 4) array")
            norms = np.linalg.norm(q_arr, axis=1, keepdims=True)
            q_arr = q_arr / np.maximum(norms, 1e-12)
            if quat_times is None:
                qt_arr = np.linspace(0.0, self._raw_duration, q_arr.shape[0])
            else:
                qt_arr = np.asarray(quat_times, dtype=float)
                if qt_arr.ndim != 1 or qt_arr.shape[0] != q_arr.shape[0] or not np.all(np.isfinite(qt_arr)):
                    raise ValueError("quat_times must be a finite 1D array matching quats")
            self._quat_times: Optional[np.ndarray] = qt_arr.copy()
            self._quats: Optional[np.ndarray] = q_arr.copy()
        else:
            self._quat_times = None
            self._quats = None

    @classmethod
    def hold(
        cls,
        pos: np.ndarray,
        quat: Optional[np.ndarray] = None,
        dt: float = 0.05,
    ) -> "DynusTrajectory":
        p = np.asarray(pos, dtype=float).reshape(3)
        cps = np.broadcast_to(p, (1, 4, 3)).copy()
        dur = max(float(dt), 1e-3)
        if quat is not None:
            q = np.asarray(quat, dtype=float).reshape(4)
            q = q / max(float(np.linalg.norm(q)), 1e-12)
            return cls(
                cps,
                [dur],
                quat_times=np.array([0.0, dur], dtype=float),
                quats=np.array([q, q], dtype=float),
            )
        return cls(cps, [dur])

    @property
    def duration(self) -> float:
        return self._duration

    @property
    def has_quats(self) -> bool:
        return self._quats is not None

    def _eval_raw(self, t_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t_c = np.clip(t_raw, 0.0, self._raw_duration)
        n_seg = len(self._seg_times)
        seg = np.clip(np.searchsorted(self._cum[1:], t_c, side="right"), 0, n_seg - 1)
        T = self._seg_times[seg]
        u = np.clip((t_c - self._cum[seg]) / np.maximum(T, 1e-9), 0.0, 1.0)
        om = 1.0 - u

        c0 = self._cps[seg, 0, :]
        c1 = self._cps[seg, 1, :]
        c2 = self._cps[seg, 2, :]
        c3 = self._cps[seg, 3, :]

        u1 = u[:, None]
        om1 = om[:, None]
        T1 = T[:, None]

        pos = (
            (om1 ** 3) * c0
            + 3.0 * (om1 ** 2) * u1 * c1
            + 3.0 * om1 * (u1 ** 2) * c2
            + (u1 ** 3) * c3
        )
        vel = (3.0 / T1) * (
            (om1 ** 2) * (c1 - c0)
            + 2.0 * om1 * u1 * (c2 - c1)
            + (u1 ** 2) * (c3 - c2)
        )
        acc = (6.0 / (T1 * T1)) * (
            om1 * (c2 - 2.0 * c1 + c0) + u1 * (c3 - 2.0 * c2 + c1)
        )
        return pos, vel, acc

    def sample_many(self, times) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t_arr = np.asarray(times, dtype=float)
        if t_arr.ndim != 1:
            raise ValueError("times must be a 1D array")
        if t_arr.size == 0:
            empty = np.zeros((0, 3), dtype=float)
            return empty, empty.copy(), empty.copy()
        t_raw = np.clip(t_arr, 0.0, self._duration) + self._t_offset
        return self._eval_raw(t_raw)

    def sample(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pos, vel, acc = self.sample_many([float(t)])
        return pos[0], vel[0], acc[0]

    def sample_quat(self, t: float) -> np.ndarray:
        """SLERP-interpolate the precomputed attitude quaternion at ``t``."""
        if self._quats is None or self._quat_times is None:
            return IDENTITY_QUAT.copy()
        t_raw = float(np.clip(float(t), 0.0, self._duration)) + self._t_offset
        qt = self._quat_times
        qs = self._quats
        if len(qt) == 1 or t_raw <= qt[0]:
            return qs[0].copy()
        if t_raw >= qt[-1]:
            return qs[-1].copy()
        hi = int(np.searchsorted(qt, t_raw, side="right"))
        hi = min(max(hi, 1), len(qt) - 1)
        lo = hi - 1
        dt = float(qt[hi] - qt[lo])
        alpha = float(np.clip((t_raw - qt[lo]) / dt, 0.0, 1.0)) if dt > 1e-12 else 0.0
        q0 = qs[lo]
        q1 = qs[hi]
        if float(np.dot(q0, q1)) < 0.0:
            q1 = -q1
        q = _slerp(q0, q1, alpha)
        return np.asarray(q / max(float(np.linalg.norm(q)), 1e-12), dtype=float)

    def slice_from(self, t: float) -> "DynusTrajectory":
        """Return the remaining portion of the trajectory from ``t`` onward."""
        t_cut = float(np.clip(float(t), 0.0, self._duration))
        rem = self._duration - t_cut
        if rem <= 1e-6:
            p_end, _, _ = self.sample(self._duration)
            q_end = self.sample_quat(self._duration) if self.has_quats else None
            return DynusTrajectory.hold(p_end, quat=q_end, dt=1e-3)
        return DynusTrajectory(
            self._cps,
            self._seg_times,
            quat_times=self._quat_times,
            quats=self._quats,
            t_offset=self._t_offset + t_cut,
        )
