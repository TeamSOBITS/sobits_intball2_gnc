"""URDF 3x3 non-diagonal rigid-body RK4 integrator and ESDF collision check."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

DEFAULT_URDF_MASS_KG = 3.324
DEFAULT_URDF_R_BODY_M = 0.10
DEFAULT_URDF_INERTIA_3X3 = np.array(
    [
        [0.01400, 0.00003978, -0.00003857],
        [0.00003978, 0.01434, 0.00001885],
        [-0.00003857, 0.00001885, 0.01324],
    ],
    dtype=float,
)


def _default_inertia() -> np.ndarray:
    return DEFAULT_URDF_INERTIA_3X3.copy()


@dataclass(frozen=True)
class UrdfBodyParams:
    """Rigid-body parameters matching ``ib2.urdf:13-69`` and ``sim.yaml:14``."""

    mass_kg: float = DEFAULT_URDF_MASS_KG
    inertia_3x3: np.ndarray = field(default_factory=_default_inertia)
    r_body_m: float = DEFAULT_URDF_R_BODY_M


def normalize_quat_xyzw(q: np.ndarray) -> np.ndarray:
    """Normalize a scalar-last quaternion ``[x, y, z, w]``."""
    arr = np.asarray(q, dtype=float).reshape(4)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Quaternion must be finite, got {q}")
    norm = float(np.linalg.norm(arr))
    if norm <= 0.0:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
    return arr / norm


def _quat_derivative_xyzw(q: np.ndarray, omega_body: np.ndarray) -> np.ndarray:
    """Compute ``dq/dt = 0.5 * q * [omega_x, omega_y, omega_z, 0]``."""
    qx, qy, qz, qw = q
    wx, wy, wz = omega_body
    return 0.5 * np.array(
        [
            qw * wx + qy * wz - qz * wy,
            qw * wy + qz * wx - qx * wz,
            qw * wz + qx * wy - qy * wx,
            -qx * wx - qy * wy - qz * wz,
        ],
        dtype=float,
    )


def _omega_derivative(
    omega_body: np.ndarray,
    torque_body: np.ndarray,
    inertia: np.ndarray,
) -> np.ndarray:
    """Solve ``I @ alpha + omega x (I @ omega) = torque_body``."""
    gyroscopic = np.cross(omega_body, inertia @ omega_body)
    return np.linalg.solve(inertia, torque_body - gyroscopic)


def step_rigid_body_rk4(
    pos: np.ndarray,
    vel: np.ndarray,
    quat: np.ndarray,
    omega: np.ndarray,
    force_world: np.ndarray,
    torque_body: np.ndarray,
    dt: float,
    params: UrdfBodyParams | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Advance rigid-body state by ``dt`` using RK4 with full 3x3 inertia.

    ``quat`` uses scalar-last ``[x, y, z, w]`` convention; ``omega`` and
    ``torque_body`` are expressed in the body frame.
    """
    body = params if params is not None else UrdfBodyParams()
    p0 = np.asarray(pos, dtype=float).reshape(3)
    v0 = np.asarray(vel, dtype=float).reshape(3)
    q0 = normalize_quat_xyzw(quat)
    w0 = np.asarray(omega, dtype=float).reshape(3)
    f_world = np.asarray(force_world, dtype=float).reshape(3)
    tau_body = np.asarray(torque_body, dtype=float).reshape(3)
    inertia = np.asarray(body.inertia_3x3, dtype=float).reshape(3, 3)
    h = float(dt)
    if not (
        np.all(np.isfinite(p0))
        and np.all(np.isfinite(v0))
        and np.all(np.isfinite(w0))
        and np.all(np.isfinite(f_world))
        and np.all(np.isfinite(tau_body))
        and np.all(np.isfinite(inertia))
        and np.isfinite(h)
        and np.isfinite(float(body.mass_kg))
    ):
        raise ValueError("All inputs to step_rigid_body_rk4 must be finite")
    acc_world = f_world / float(body.mass_kg)

    def _deriv(
        v: np.ndarray,
        q: np.ndarray,
        w: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        qn = normalize_quat_xyzw(q)
        return v, acc_world, _quat_derivative_xyzw(qn, w), _omega_derivative(w, tau_body, inertia)

    k1_p, k1_v, k1_q, k1_w = _deriv(v0, q0, w0)
    k2_p, k2_v, k2_q, k2_w = _deriv(
        v0 + 0.5 * h * k1_v, q0 + 0.5 * h * k1_q, w0 + 0.5 * h * k1_w
    )
    k3_p, k3_v, k3_q, k3_w = _deriv(
        v0 + 0.5 * h * k2_v, q0 + 0.5 * h * k2_q, w0 + 0.5 * h * k2_w
    )
    k4_p, k4_v, k4_q, k4_w = _deriv(
        v0 + h * k3_v, q0 + h * k3_q, w0 + h * k3_w
    )

    p1 = p0 + (h / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p)
    v1 = v0 + (h / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
    q1 = normalize_quat_xyzw(q0 + (h / 6.0) * (k1_q + 2.0 * k2_q + 2.0 * k3_q + k4_q))
    w1 = w0 + (h / 6.0) * (k1_w + 2.0 * k2_w + 2.0 * k3_w + k4_w)
    return p1, v1, q1, w1


def check_esdf_collision(
    esdf_dist_m: float,
    r_body_m: float = DEFAULT_URDF_R_BODY_M,
) -> bool:
    """Return ``True`` when the body sphere penetrates the ESDF surface."""
    dist = float(esdf_dist_m)
    rad = float(r_body_m)
    if not (np.isfinite(dist) and np.isfinite(rad)):
        raise ValueError(f"ESDF distance and body radius must be finite, got {dist}, {rad}")
    return bool(dist < rad)
