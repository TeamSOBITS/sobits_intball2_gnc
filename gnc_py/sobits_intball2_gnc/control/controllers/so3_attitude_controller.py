#!/usr/bin/env python3
"""Geometric SO(3) attitude controller (Lee et al.) for Int-Ball2.

Avoids quaternion double-cover sign-flip discontinuities (``q`` and ``-q`` map to
the identical rotation matrix ``R(q)``) and matches ``JaxaAttitudeController``
in sign, frame convention, and small-angle gain:

    R = R(q),  R_d = R(q_ref),  R_e = R_d^T R
    e_R = 0.5 * vee(R_e - R_e^T)
    e_w = w - R_e^T w_ref
    tau = I_s (-k_p e_R - k_d e_w) + w x (I_s w)

Because ``e_R = 0.5 * vee(R_e - R_e^T) = sin(theta) * u`` for rotation error
angle ``theta in [0, pi]`` around unit axis ``u``, the proportional restoring
torque peaks at ``theta = 90 deg`` (``sin(pi/2) = 1``) and decreases
monotonically for ``90 deg < theta < 180 deg``. This yields gentler slews from
large errors than quaternion ``2 * sin(theta/2)`` feedback while remaining
smooth across ``180 deg`` without double-cover sign flips.

Near the exact 180-degree antipodal configuration (``tr(R_e) < -0.9999`` and
``||e_R|| < 1e-3``, i.e. ``|pi - theta| < ~0.057 deg`` where ``sin(theta)``
vanishes), the rotation axis ``u`` is extracted from ``(R_e + I) / 2`` and used
as ``e_R`` so the controller escapes the unstable equilibrium cleanly without a
zero-torque deadlock.

Optionally caps ``||tau|| <= max_torque_norm`` (direction-preserving) so large
attitude errors do not starve translational thrust.
"""
from __future__ import annotations

import math

import numpy as np

from sobits_intball2_gnc.control.controllers.jaxa_control_params import inertia_rows

DEFAULT_SO3_ATTITUDE_ENABLED = False
DEFAULT_SO3_MAX_TORQUE = 0.0

_ANTIPODAL_TRACE_THRESH = -0.9999
_ANTIPODAL_ERR_NORM_THRESH = 1e-3


def validate_so3_max_torque(max_torque_norm: float) -> float:
    val = float(max_torque_norm)
    if isinstance(max_torque_norm, bool) or not math.isfinite(val) or val < 0.0:
        raise ValueError(
            "so3_max_torque must be finite and >= 0 (got %r)" % (max_torque_norm,)
        )
    return val


def _parse_inertia(inertia) -> np.ndarray:
    arr = np.asarray(inertia, dtype=float)
    if arr.ndim == 0:
        mat = np.eye(3, dtype=float) * float(arr)
    elif arr.shape == (3,):
        mat = np.diag(arr)
    elif arr.shape == (9,):
        mat = arr.reshape(3, 3)
    elif arr.shape == (3, 3):
        mat = arr.copy()
    else:
        raise ValueError(
            "inertia must be scalar, (3,), (9,), or (3, 3) (got shape %r)" % (arr.shape,)
        )
    if not np.all(np.isfinite(mat)):
        raise ValueError("inertia must be finite")
    return mat


def quat_to_rotmat(q) -> np.ndarray:
    """Convert quaternion ``[x, y, z, w]`` (Hamilton) to 3x3 rotation matrix ``R(q)``."""
    qv = np.asarray(q, dtype=float).reshape(4)
    norm = float(np.linalg.norm(qv))
    if not math.isfinite(norm) or norm <= 1e-12:
        return np.eye(3, dtype=float)
    x, y, z, w = qv / norm
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=float,
    )


def _antipodal_escape_axis(R_e: np.ndarray) -> np.ndarray:
    """Extract a unit rotation axis from ``R_e`` near a 180-degree rotation.

    For a pi rotation around unit axis ``u``, ``(R_e + I) / 2 = u u^T``.
    Picking the column with the largest diagonal entry yields ``u`` stably.
    """
    M = 0.5 * (R_e + np.eye(3, dtype=float))
    diag = np.diag(M)
    idx = int(np.argmax(diag))
    axis = M[:, idx].copy()
    norm = float(np.linalg.norm(axis))
    if norm > 1e-12:
        return axis / norm
    # Fallback unit axis if numerical noise collapsed all columns.
    return np.array([1.0, 0.0, 0.0], dtype=float)


class SO3AttitudeController:
    """Geometric SO(3) attitude controller matching ``JaxaAttitudeController`` API."""

    def __init__(
        self,
        inertia,
        kp: float,
        kd: float,
        max_torque_norm: float = DEFAULT_SO3_MAX_TORQUE,
    ) -> None:
        self._inertia = _parse_inertia(inertia)
        kp_f = float(kp)
        kd_f = float(kd)
        if isinstance(kp, bool) or not math.isfinite(kp_f) or kp_f < 0.0:
            raise ValueError("SO3AttitudeController: kp must be finite and >= 0 (got %r)" % (kp,))
        if isinstance(kd, bool) or not math.isfinite(kd_f) or kd_f <= 0.0:
            raise ValueError("SO3AttitudeController: kd must be finite and > 0 (got %r)" % (kd,))
        self._kp = kp_f
        self._kd = kd_f
        self._max_torque_norm = validate_so3_max_torque(max_torque_norm)

        self._step_count = 0
        self._clamp_count = 0
        self._singularity_escape_count = 0
        self._max_seen_torque_norm = 0.0

    @classmethod
    def from_jaxa_config(
        cls,
        cfg: dict,
        max_torque_norm: float = DEFAULT_SO3_MAX_TORQUE,
    ) -> "SO3AttitudeController":
        """Build from a ``jaxa_control`` config dict (``config/jaxa_control.yaml``)."""
        p = cfg["att_ctl"]
        return cls(
            inertia=inertia_rows(cfg),
            kp=float(p["kp"]),
            kd=float(p["kd"]),
            max_torque_norm=max_torque_norm,
        )

    @property
    def kp(self) -> float:
        return self._kp

    @property
    def kd(self) -> float:
        return self._kd

    @property
    def inertia(self) -> np.ndarray:
        return self._inertia.copy()

    @property
    def max_torque_norm(self) -> float:
        return self._max_torque_norm

    def set_max_torque_norm(self, max_torque_norm: float) -> None:
        self._max_torque_norm = validate_so3_max_torque(max_torque_norm)

    def reset_diagnostics(self) -> None:
        self._step_count = 0
        self._clamp_count = 0
        self._singularity_escape_count = 0
        self._max_seen_torque_norm = 0.0

    def torque_command(self, q, w, q_ref, w_ref) -> list[float]:
        """Compute body-frame torque ``[tx, ty, tz]`` [N*m].

        ``q`` and ``q_ref`` are ``[x, y, z, w]`` unit quaternions;
        ``w`` is body-frame angular velocity [rad/s];
        ``w_ref`` is reference angular velocity in ``q_ref`` body frame [rad/s].
        """
        R = quat_to_rotmat(q)
        R_d = quat_to_rotmat(q_ref)
        R_e = R_d.T @ R

        e_R = 0.5 * np.array(
            [
                R_e[2, 1] - R_e[1, 2],
                R_e[0, 2] - R_e[2, 0],
                R_e[1, 0] - R_e[0, 1],
            ],
            dtype=float,
        )

        trace_re = float(np.trace(R_e))
        if trace_re < _ANTIPODAL_TRACE_THRESH and float(np.linalg.norm(e_R)) < _ANTIPODAL_ERR_NORM_THRESH:
            e_R = _antipodal_escape_axis(R_e)
            self._singularity_escape_count += 1

        w_vec = np.asarray(w, dtype=float).reshape(3)
        w_ref_vec = np.asarray(w_ref, dtype=float).reshape(3)
        e_w = w_vec - (R_e.T @ w_ref_vec)

        Is = self._inertia
        tau = Is @ (-self._kp * e_R - self._kd * e_w) + np.cross(w_vec, Is @ w_vec)

        tau_norm = float(np.linalg.norm(tau))
        if self._max_torque_norm > 0.0 and tau_norm > self._max_torque_norm:
            tau = tau * (self._max_torque_norm / tau_norm)
            tau_norm = self._max_torque_norm
            self._clamp_count += 1

        self._step_count += 1
        if tau_norm > self._max_seen_torque_norm:
            self._max_seen_torque_norm = tau_norm

        return tau.tolist()

    def diagnostics(self) -> dict:
        return {
            "step_count": int(self._step_count),
            "clamp_count": int(self._clamp_count),
            "singularity_escape_count": int(self._singularity_escape_count),
            "max_torque_norm_limit": float(self._max_torque_norm),
            "max_seen_torque_norm": float(self._max_seen_torque_norm),
        }
