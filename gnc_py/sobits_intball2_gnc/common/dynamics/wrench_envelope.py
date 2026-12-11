#!/usr/bin/env python3
"""Achievable 6-DoF wrench envelope for a fixed multi-fan actuator (ROS-agnostic).

Shared between guidance (e.g. ``ToppraTrajectory``) and control (6-DoF radial
projection of direct-force commands under real-time attitude torque demand).

The true achievable set of body-frame wrenches ``w = [Fx, Fy, Fz, Tx, Ty, Tz]``
for fans with wrench matrix ``A`` (shape ``(6, n)``) and uniform per-fan thrust
bound ``0 <= f_j <= fj_max`` is the zonotope ``{A @ f : 0 <= f <= fj_max}``.
Enumerating its ``2**n`` corner allocations, computing the 6D convex hull, and
deduplicating coplanar simplex facets yields the exact 24-facet half-space
representation ``H @ w <= g`` (12 +/- pairs for Int-Ball2's centrally symmetric
8-fan layout).
"""
from itertools import product

import numpy as np
from scipy.spatial import ConvexHull

# 2**n vertex enumeration -- fine for this vehicle's 8 fans (256 corners,
# <0.1s to hull in 6D), but grows exponentially. Guard against an accidental
# huge fan count silently taking forever.
_MAX_FAN_COUNT_FOR_ENUMERATION = 16

# Decimal places for collapsing Qhull's per-simplex facet equations onto the
# shared hyperplane they actually lie on.
_DEDUP_DECIMALS = 9


def _dedup_halfspaces(F, g):
    """Collapse duplicate ``(F_i, g_i)`` rows that describe the same
    hyperplane (Qhull's triangulation artifact), preserving row order."""
    combined = np.round(np.hstack([F, g[:, None]]), _DEDUP_DECIMALS)
    _, first_seen = np.unique(combined, axis=0, return_index=True)
    keep = np.sort(first_seen)
    return F[keep], g[keep]


def _rotate_iss_to_body(q_unit, v_iss):
    """Rotate 3-vector ``v_iss`` by ``conj(q_unit)`` (Hamilton ``[x, y, z, w]``)."""
    qx, qy, qz, qw = -q_unit[0], -q_unit[1], -q_unit[2], q_unit[3]
    q_vec = np.array([qx, qy, qz], dtype=float)
    t = 2.0 * np.cross(q_vec, v_iss)
    return v_iss + qw * t + np.cross(q_vec, t)


def wrench_envelope_halfspaces(wrench_matrix, fj_max, safety_margin=1.0):
    """Return ``(H, g)`` such that ``{w : H @ w <= g}`` is exactly the set of
    body-frame wrenches ``[Fx, Fy, Fz, Tx, Ty, Tz]`` achievable by the fans
    described by ``wrench_matrix`` (shape ``(6, n)``) under ``0 <= f_j <= fj_max``.

    ``safety_margin`` in ``(0, 1]`` scales ``g`` homothetically about the origin.
    """
    wrench_matrix = np.asarray(wrench_matrix, dtype=float)
    n = wrench_matrix.shape[1]
    if n > _MAX_FAN_COUNT_FOR_ENUMERATION:
        raise ValueError(
            "wrench_envelope_halfspaces enumerates 2**n vertices (n=%d fans) "
            "-- too many for this approach" % n
        )
    corners = np.array(list(product([0.0, float(fj_max)], repeat=n)))
    vertices = corners @ wrench_matrix.T
    hull = ConvexHull(vertices)
    F = hull.equations[:, :-1]
    g = -hull.equations[:, -1]
    F, g = _dedup_halfspaces(F, g)
    return F, g * float(safety_margin)


def wrench_usage(F, g, wrench):
    """Share of the envelope ``{w : F @ w <= g}`` a wrench uses: ``max_i (F_i . w) / g_i``.

    The gauge of the polytope: <= 1 is inside, 0.5 is halfway to the boundary
    along its own direction. ``wrench`` is ``(6,)`` or ``(N, 6)``; returns a
    float or an ``(N,)`` array. Requires ``g > 0``.
    """
    ratios = (
        np.atleast_2d(np.asarray(wrench, dtype=float))
        @ np.asarray(F, dtype=float).T
        / np.asarray(g, dtype=float)
    )
    usage = ratios.max(axis=1)
    return float(usage[0]) if np.ndim(wrench) == 1 else usage


def project_force_to_wrench_envelope(force_body, torque_body, H, g, eps=1e-12):
    """Direction-preserving radial projection of ``force_body`` into the
    6-DoF wrench envelope slice remaining after subtracting ``torque_body``:

        ``H_f @ (alpha * force_body) <= g - H_tau @ torque_body``,  ``alpha in [0, 1]``.

    Attitude torque has priority: if ``torque_body`` alone leaves zero or
    negative margin on any facet (``min(g - H_tau @ torque_body) <= 0``),
    or if any input contains NaN/Inf, returns ``np.zeros(3)``.

    Args:
        force_body: Desired body-frame force ``[Fx, Fy, Fz]``.
        torque_body: Actual body-frame attitude torque ``[Tx, Ty, Tz]``.
        H: Half-space matrix of shape ``(m, 6)`` (``[H_f, H_tau]``).
        g: Half-space RHS vector of shape ``(m,)``.
        eps: Numerical tolerance for zero-vector and positive-denominator checks.

    Returns:
        Projected body-frame force as ``np.ndarray`` of shape ``(3,)``.
    """
    f = np.asarray(force_body, dtype=float)
    tau = np.asarray(torque_body, dtype=float)
    H_arr = np.asarray(H, dtype=float)
    g_arr = np.asarray(g, dtype=float)

    if f.shape != (3,) or tau.shape != (3,):
        return np.zeros(3, dtype=float)
    if (
        H_arr.ndim != 2
        or H_arr.shape[0] == 0
        or H_arr.shape[1] != 6
        or g_arr.shape != (H_arr.shape[0],)
    ):
        return np.zeros(3, dtype=float)
    if not (
        np.all(np.isfinite(f))
        and np.all(np.isfinite(tau))
        and np.all(np.isfinite(H_arr))
        and np.all(np.isfinite(g_arr))
    ):
        return np.zeros(3, dtype=float)

    if float(np.linalg.norm(f)) <= eps:
        return np.zeros(3, dtype=float)

    H_f = H_arr[:, :3]
    H_tau = H_arr[:, 3:]
    residual = g_arr - H_tau @ tau
    if float(np.min(residual)) <= 0.0:
        return np.zeros(3, dtype=float)

    hf_dot_f = H_f @ f
    positive = hf_dot_f > eps
    if not np.any(positive):
        return f.copy()

    alpha = min(1.0, float(np.min(residual[positive] / hf_dot_f[positive])))
    if not np.isfinite(alpha) or alpha <= 0.0:
        return np.zeros(3, dtype=float)
    return alpha * f


def rotate_and_project_force(force_iss, quat, torque_body, H, g, eps=1e-12):
    """Rotate ``force_iss`` from ``iss_body`` into ``body`` using ``quat``
    (``iss_body <- body``, Hamilton ``[x, y, z, w]``) and project onto the
    6-DoF wrench envelope after subtracting ``torque_body``.

    Degrades safely to ``np.zeros(3)`` on NaN/Inf or degenerate quaternion.
    """
    f_iss = np.asarray(force_iss, dtype=float)
    q = np.asarray(quat, dtype=float)
    if f_iss.shape != (3,) or q.shape != (4,):
        return np.zeros(3, dtype=float)
    if not (np.all(np.isfinite(f_iss)) and np.all(np.isfinite(q))):
        return np.zeros(3, dtype=float)

    q_norm = float(np.linalg.norm(q))
    if q_norm <= eps:
        return np.zeros(3, dtype=float)
    q_unit = q / q_norm

    f_body = _rotate_iss_to_body(q_unit, f_iss)
    return project_force_to_wrench_envelope(f_body, torque_body, H, g, eps=eps)
