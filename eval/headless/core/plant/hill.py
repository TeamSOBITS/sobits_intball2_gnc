"""Hill (Clohessy-Wiltshire) orbital force matching ``hill.cpp:73-123``."""

from __future__ import annotations

import numpy as np

DEFAULT_MASS_KG = 3.324
DEFAULT_ISS_OMEGA_RAD_S = 0.00116355283466


def _quat_to_rot_xyzw(q: np.ndarray) -> np.ndarray:
    arr = np.asarray(q, dtype=float).reshape(4)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"iss_quat must be finite, got {q}")
    norm = float(np.linalg.norm(arr))
    if norm <= 0.0:
        return np.eye(3, dtype=float)
    x, y, z, w = arr / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def compute_hill_force(
    pos_world: np.ndarray,
    vel_world: np.ndarray,
    mass_kg: float = DEFAULT_MASS_KG,
    omega_rad_s: float = DEFAULT_ISS_OMEGA_RAD_S,
    *,
    iss_pos: np.ndarray | None = None,
    iss_quat: np.ndarray | None = None,
) -> np.ndarray:
    """Compute Hill equation force [N] in World frame.

    Matches official JAXA ``hill.cpp:112-123``::

        pr = ib2_pos - iss_pos
        F_hill = m * (2*w*v.z, -w^2*pr.y, -2*w*v.x + 3*w^2*pr.z)

    In ``hill.cpp``, Gazebo World axes coincide with LVLH (``iss_quat = I``)
    and ``iss_pos`` is the ISS CoG position in World. When ``iss_quat`` is
    provided, ``pr`` and ``v`` are rotated into LVLH and the resulting force
    is rotated back to World.
    """
    p_w = np.asarray(pos_world, dtype=float).reshape(3)
    v_w = np.asarray(vel_world, dtype=float).reshape(3)
    if not np.all(np.isfinite(p_w)) or not np.all(np.isfinite(v_w)):
        raise ValueError("pos_world and vel_world must be finite")
    m = float(mass_kg)
    w = float(omega_rad_s)
    if not (np.isfinite(m) and np.isfinite(w)):
        raise ValueError("mass_kg and omega_rad_s must be finite")

    if iss_pos is not None:
        p_iss = np.asarray(iss_pos, dtype=float).reshape(3)
        if not np.all(np.isfinite(p_iss)):
            raise ValueError("iss_pos must be finite")
        pr_w = p_w - p_iss
    else:
        pr_w = p_w

    if iss_quat is not None:
        r_wl = _quat_to_rot_xyzw(iss_quat)
        pr = r_wl.T @ pr_w
        v = r_wl.T @ v_w
    else:
        r_wl = None
        pr = pr_w
        v = v_w

    w2 = w * w
    f_lvlh = np.array(
        [
            m * (2.0 * w * v[2]),
            m * (-w2 * pr[1]),
            m * (-2.0 * w * v[0] + 3.0 * w2 * pr[2]),
        ],
        dtype=float,
    )
    return (r_wl @ f_lvlh) if r_wl is not None else f_lvlh
