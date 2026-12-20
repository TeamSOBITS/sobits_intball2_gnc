#!/usr/bin/env python3
"""Heading and body-angular-rate alignment subcontroller (ROS-agnostic, pure).

Extracts the attitude-facing logic previously inline in
:class:`ReplanTrajectoryTracker`:
- shortest-arc body angular rate computation with spike clamping,
- SLERP angular-rate limiting,
- low-speed lookahead heading estimation,
- ``q_plan`` / ``fov_alignment`` / velocity-facing quaternion selection.
"""
from __future__ import annotations

import numpy as np

from sobits_intball2_gnc.control.utils.quat_math import (
    geodesic_angle,
    quat_conj,
    quat_log,
    quat_mul,
    slerp,
)
from sobits_intball2_gnc.guidance.utils.attitude_reference import compute_q_des

_ZERO3 = np.zeros(3)
_FACING_MIN_SPEED = 0.01
LOW_SPEED_YAW_LOOKAHEAD_S = 0.5
LOW_SPEED_YAW_MIN_DISP_M = 0.1
LOW_SPEED_YAW_SPEED_THRESH_MPS = 0.05
_DT_EPS = 1e-6


def body_angular_rate(q_prev, q_curr, dt, max_rate, eps=_DT_EPS):
    """Compute body-frame angular velocity from ``q_prev -> q_curr`` over ``dt``.

    Boundary guards:
    - ``dt <= eps`` (or non-finite): returns zero vector.
    - Shortest-arc double-cover check: flips ``q_curr`` if ``dot(q_prev, q_curr) < 0``.
    - Plan-switch spike clamp: caps ``||omega||`` to ``max_rate`` when positive.
    """
    if not np.isfinite(dt) or dt <= eps:
        return _ZERO3.copy()
    q0 = np.asarray(q_prev, dtype=float).reshape(-1)
    q1 = np.asarray(q_curr, dtype=float).reshape(-1)
    if q0.size != 4 or q1.size != 4 or not (np.all(np.isfinite(q0)) and np.all(np.isfinite(q1))):
        return _ZERO3.copy()
    n0 = float(np.linalg.norm(q0))
    n1 = float(np.linalg.norm(q1))
    if n0 <= 1e-12 or n1 <= 1e-12:
        return _ZERO3.copy()
    q0 = q0 / n0
    q1 = q1 / n1
    if float(np.dot(q0, q1)) < 0.0:
        q1 = -q1
    dq = quat_mul(quat_conj(q0), q1)
    omega = quat_log(dq) / float(dt)
    nrm = float(np.linalg.norm(omega))
    if not np.isfinite(nrm):
        return _ZERO3.copy()
    if max_rate is not None and np.isfinite(max_rate) and max_rate > 0.0 and nrm > max_rate:
        omega = omega * (float(max_rate) / nrm)
    return omega


def rate_limit_quat(q_prev, q_target, dt, max_rate):
    """Smoothly SLERP ``q_prev -> q_target`` capped at ``max_rate * dt`` [rad]."""
    q0 = np.asarray(q_prev, dtype=float).reshape(-1)
    q1 = np.asarray(q_target, dtype=float).reshape(-1)
    if q0.size != 4 or not np.all(np.isfinite(q0)):
        return np.asarray(q_target, dtype=float).copy()
    n0 = float(np.linalg.norm(q0))
    if n0 <= 1e-12:
        return np.asarray(q_target, dtype=float).copy()
    q0 = q0 / n0
    if q1.size != 4 or not np.all(np.isfinite(q1)):
        return q0
    n1 = float(np.linalg.norm(q1))
    if n1 <= 1e-12:
        return q0
    q1 = q1 / n1
    if float(np.dot(q0, q1)) < 0.0:
        q1 = -q1
    if max_rate is None or not np.isfinite(max_rate) or max_rate <= 0.0:
        return q1
    if not np.isfinite(dt) or dt <= _DT_EPS:
        return q0
    ang = float(geodesic_angle(q0, q1))
    max_ang = float(max_rate) * float(dt)
    if not np.isfinite(ang) or ang <= max_ang or ang < 1e-12:
        return q1
    return np.asarray(slerp(q0, q1, max_ang / ang), dtype=float)


class HeadingAligner:
    """Computes desired heading quaternions and body angular rates."""

    def __init__(
        self,
        goal: np.ndarray,
        forward_axis: np.ndarray,
        goal_facing_hold_m: float,
        max_rate_rad_s: float,
        *,
        smooth_low_speed_heading: bool = False,
        fov_alignment_enabled: bool = False,
        fov_min_speed_mps: float = 0.02,
    ) -> None:
        self._goal = np.asarray(goal, dtype=float)
        self._forward_axis = np.asarray(forward_axis, dtype=float)
        self._hold_m = float(goal_facing_hold_m)
        self._max_rate = float(max_rate_rad_s)
        self._smooth_low_speed_heading = bool(smooth_low_speed_heading)
        self._fov_alignment_enabled = bool(fov_alignment_enabled)
        self._fov_min_speed_mps = float(fov_min_speed_mps)

    def facing_min_speed(self) -> float:
        if self._fov_alignment_enabled:
            return self._fov_min_speed_mps
        return max(_FACING_MIN_SPEED, 0.02) if self._smooth_low_speed_heading else _FACING_MIN_SPEED

    def low_speed_lookahead_disp(self, traj, tau: float, p_curr):
        """Return lookahead displacement over ``LOW_SPEED_YAW_LOOKAHEAD_S`` when ``||dp|| > LOW_SPEED_YAW_MIN_DISP_M``."""
        if traj is None:
            return None
        p_arr = np.asarray(p_curr, dtype=float).reshape(3)
        if not np.all(np.isfinite(p_arr)):
            return None
        dur = float(getattr(traj, "duration", 0.0))
        if not np.isfinite(dur):
            return None
        t_probe = min(dur, max(0.0, float(tau)) + LOW_SPEED_YAW_LOOKAHEAD_S)
        p_probe, _v_probe, _ = traj.sample(t_probe)
        p_probe_arr = np.asarray(p_probe, dtype=float).reshape(3)
        if not np.all(np.isfinite(p_probe_arr)):
            return None
        dp = p_probe_arr - p_arr
        dpn = float(np.linalg.norm(dp))
        if np.isfinite(dpn) and dpn > LOW_SPEED_YAW_MIN_DISP_M:
            return dp
        return None

    def low_speed_lookahead_dir(self, traj, tau: float, p_curr):
        """Return unit lookahead heading over ``LOW_SPEED_YAW_LOOKAHEAD_S`` when displacement > ``LOW_SPEED_YAW_MIN_DISP_M``."""
        dp = self.low_speed_lookahead_disp(traj, tau, p_curr)
        if dp is None:
            return None
        dpn = float(np.linalg.norm(dp))
        if np.isfinite(dpn) and dpn > 0.0:
            return dp / dpn
        return None

    def intended_travel_direction(self, traj, tau: float, p_curr, v_ref):
        v_arr = np.asarray(v_ref, dtype=float).reshape(3)
        if not np.all(np.isfinite(v_arr)):
            return None
        vn = float(np.linalg.norm(v_arr))
        if vn >= LOW_SPEED_YAW_SPEED_THRESH_MPS:
            return v_arr / vn
        lookahead = self.low_speed_lookahead_dir(traj, tau, p_curr)
        if lookahead is not None:
            return lookahead
        p_arr = np.asarray(p_curr, dtype=float).reshape(3)
        if not np.all(np.isfinite(p_arr)):
            return None
        if traj is not None:
            dur = float(getattr(traj, "duration", 0.0))
            if np.isfinite(dur):
                for look_dt in (0.1, 0.25, 0.5, 1.0, 2.0):
                    t_probe = min(dur, max(0.0, float(tau)) + look_dt)
                    p_probe, v_probe, _ = traj.sample(t_probe)
                    vp = np.asarray(v_probe, dtype=float).reshape(3)
                    if np.all(np.isfinite(vp)):
                        vpn = float(np.linalg.norm(vp))
                        if vpn >= self._fov_min_speed_mps:
                            return vp / vpn
                    p_probe_arr = np.asarray(p_probe, dtype=float).reshape(3)
                    if np.all(np.isfinite(p_probe_arr)):
                        dp = p_probe_arr - p_arr
                        dpn = float(np.linalg.norm(dp))
                        if dpn >= 0.02:
                            return dp / dpn
        dg = self._goal - p_arr
        dgn = float(np.linalg.norm(dg))
        if dgn > self._hold_m and dgn > 1e-3:
            return dg / dgn
        return None

    def facing(self, q_curr, v_ref, p, rate_limited: bool, dt: float = 0.0, force_full_rate: bool = False):
        min_spd = 1e-6 if force_full_rate else self.facing_min_speed()
        if (
            np.linalg.norm(v_ref) < min_spd
            or np.linalg.norm(self._goal - p) <= self._hold_m
        ):
            return q_curr
        return np.asarray(
            compute_q_des(
                v_ref,
                q_curr,
                (min_spd if (self._smooth_low_speed_heading and not force_full_rate) else 1e-6),
                forward_axis=self._forward_axis,
                dt=(dt if rate_limited else None),
                max_angular_rate=(self._max_rate if rate_limited else None),
                smooth_low_speed_heading=(self._smooth_low_speed_heading and not force_full_rate),
                low_speed_full_rate=bool(force_full_rate or self._fov_alignment_enabled),
            ),
            dtype=float,
        )

    def select_velocity_heading_vec(self, traj, tau: float, p_ref, v_ref):
        """Return the heading vector for standard velocity-facing mode, or None to hold."""
        v_arr = np.asarray(v_ref, dtype=float).reshape(3)
        v_finite = bool(np.all(np.isfinite(v_arr)))
        v_norm = float(np.linalg.norm(v_arr)) if v_finite else 0.0
        if not v_finite:
            return None
        if v_norm < LOW_SPEED_YAW_SPEED_THRESH_MPS:
            dp = self.low_speed_lookahead_disp(traj, tau, p_ref)
            if dp is not None:
                return dp / LOW_SPEED_YAW_LOOKAHEAD_S
            if v_norm >= self.facing_min_speed():
                return v_arr
            return None
        return v_arr
