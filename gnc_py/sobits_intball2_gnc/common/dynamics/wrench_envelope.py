#!/usr/bin/env python3
"""Achievable 6-DoF wrench envelope for a fixed multi-fan actuator (ROS-agnostic).

Shared between guidance (e.g. ``MincoTrajectory``) and control (6-DoF radial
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


def project_force_to_wrench_envelope_with_alpha(force_body, torque_body, H, g, eps=1e-12):
    """Direction-preserving radial projection of ``force_body`` into the
    6-DoF wrench envelope slice remaining after subtracting ``torque_body``,
    returning ``(projected_force, alpha)`` with ``alpha in [0, 1]``.

        ``H_f @ (alpha * force_body) <= g - H_tau @ torque_body``,  ``alpha in [0, 1]``.

    Attitude torque has priority: if ``torque_body`` alone leaves zero or
    negative margin on any facet (``min(g - H_tau @ torque_body) <= 0``),
    or if any input contains NaN/Inf, returns ``(np.zeros(3), 0.0)``.
    If ``||force_body|| <= eps`` and inputs are valid, returns ``(np.zeros(3), 1.0)``.
    """
    f = np.asarray(force_body, dtype=float)
    tau = np.asarray(torque_body, dtype=float)
    H_arr = np.asarray(H, dtype=float)
    g_arr = np.asarray(g, dtype=float)

    if f.shape != (3,) or tau.shape != (3,):
        return np.zeros(3, dtype=float), 0.0
    if (
        H_arr.ndim != 2
        or H_arr.shape[0] == 0
        or H_arr.shape[1] != 6
        or g_arr.shape != (H_arr.shape[0],)
    ):
        return np.zeros(3, dtype=float), 0.0
    if not (
        np.all(np.isfinite(f))
        and np.all(np.isfinite(tau))
        and np.all(np.isfinite(H_arr))
        and np.all(np.isfinite(g_arr))
    ):
        return np.zeros(3, dtype=float), 0.0

    if float(np.linalg.norm(f)) <= eps:
        return np.zeros(3, dtype=float), 1.0

    H_f = H_arr[:, :3]
    H_tau = H_arr[:, 3:]
    residual = g_arr - H_tau @ tau
    if float(np.min(residual)) <= 0.0:
        return np.zeros(3, dtype=float), 0.0

    hf_dot_f = H_f @ f
    positive = hf_dot_f > eps
    if not np.any(positive):
        return f.copy(), 1.0

    alpha = min(1.0, float(np.min(residual[positive] / hf_dot_f[positive])))
    if not np.isfinite(alpha) or alpha <= 0.0:
        return np.zeros(3, dtype=float), 0.0
    return alpha * f, float(alpha)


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
    f_proj, _ = project_force_to_wrench_envelope_with_alpha(
        force_body, torque_body, H, g, eps=eps
    )
    return f_proj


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


def _allocator_allocate(force_body, torque_body, wp, wm):
    """Pure-Python mirror of ``JaxaThrustAllocator::allocate``."""
    y = np.concatenate([np.asarray(force_body, dtype=float), np.asarray(torque_body, dtype=float)])
    pp = np.where(y > 0.0, y, 0.0)
    pm = np.where(y < 0.0, -y, 0.0)
    f = wp @ pp + wm @ pm
    return f - float(np.min(f))


def _allocator_max_duty_ratio(force_body, torque_body, alloc_params):
    """Return ``max_j (kj_j * sqrt(max(0, allocate(f, tau)_j + fj0_j)) / pwm_max)``."""
    a = _allocator_allocate(force_body, torque_body, alloc_params["wp"], alloc_params["wm"])
    fj = np.maximum(0.0, a + alloc_params["fj0"])
    duties = alloc_params["kj"] * np.sqrt(fj) / alloc_params["pwm_max"]
    return float(np.max(duties))


class _ParsedAllocatorParams(dict):
    """Pre-validated allocator parameter mapping (skips per-step re-parsing)."""

    __slots__ = ()


def _parse_allocator_params(allocator_params):
    if allocator_params is None:
        return None
    if isinstance(allocator_params, _ParsedAllocatorParams):
        return allocator_params
    try:
        if isinstance(allocator_params, tuple) and len(allocator_params) == 5:
            raw_wp, raw_wm, raw_kj, raw_fj0, raw_pwm_max = allocator_params
        else:
            raw_wp = allocator_params["wp"]
            raw_wm = allocator_params["wm"]
            raw_kj = allocator_params["kj"]
            raw_fj0 = allocator_params["fj0"]
            raw_pwm_max = allocator_params["pwm_max"]
        wp = np.asarray(raw_wp, dtype=float)
        wm = np.asarray(raw_wm, dtype=float)
        kj = np.asarray(raw_kj, dtype=float)
        fj0 = np.asarray(raw_fj0, dtype=float)
        pwm_max = float(raw_pwm_max)
    except (KeyError, TypeError, ValueError):
        return None
    if (
        wp.ndim != 2
        or wp.shape[0] == 0
        or wp.shape[1] != 6
        or wm.shape != wp.shape
        or kj.shape != (wp.shape[0],)
        or fj0.shape != (wp.shape[0],)
        or not np.isfinite(pwm_max)
        or pwm_max <= 0.0
        or not (
            np.all(np.isfinite(wp))
            and np.all(np.isfinite(wm))
            and np.all(np.isfinite(kj))
            and np.all(np.isfinite(fj0))
        )
        or not (
            np.all(wp >= 0.0)
            and np.all(wm >= 0.0)
            and np.all(kj >= 0.0)
            and np.all(fj0 >= 0.0)
        )
    ):
        return None
    return _ParsedAllocatorParams(
        wp=wp, wm=wm, kj=kj, fj0=fj0, pwm_max=pwm_max
    )


def project_wrench_for_allocator(
    force_body,
    torque_body,
    H,
    g,
    *,
    rho_ctl=0.98,
    torque_rho=0.0,
    allocator_aware=False,
    allocator_params=None,
    eps=1e-12,
):
    """Two-step 6-DoF wrench projection for ``JaxaThrustAllocator``.

    Step 1 (torque ceiling): when ``torque_rho > 0``, radially shrink ``tau`` to
    ``beta * tau`` (``beta in [0, 1]``) so that both:
      (a) ``H_tau @ (beta * tau) <= torque_rho * g`` (24-facet budget), and
      (b) if ``allocator_aware`` is ``True``,
          ``allocate(0, beta * tau) + fj0 <= (eff_torque_rho * pwm_max / kj)**2``
          (exact closed-form solution since ``allocate(0, beta * tau) = beta * allocate(0, tau)``).

    Step 2 (allocator-consistent force projection): with ``tau_proj = beta * tau``
    fixed, compute the 24-facet upper bound ``alpha_24`` satisfying
    ``H_f @ (alpha * f) <= rho_ctl * g - H_tau @ tau_proj``. If
    ``allocator_aware`` is ``True`` and ``allocator_params`` is provided, refine
    ``alpha in [0, alpha_24]`` via 20-step bisection so that
    ``max_j (kj_j * sqrt(max(0, allocate(alpha * f, tau_proj)_j + fj0_j)) / pwm_max) <= rho_ctl``.

    Returns ``(f_proj, tau_proj, alpha, beta)``.
    """
    f = np.asarray(force_body, dtype=float)
    tau = np.asarray(torque_body, dtype=float)
    H_arr = np.asarray(H, dtype=float)
    g_arr = np.asarray(g, dtype=float)
    rho_val = float(rho_ctl)
    t_rho = float(torque_rho)

    if f.shape != (3,) or tau.shape != (3,):
        return np.zeros(3, dtype=float), np.zeros(3, dtype=float), 0.0, 0.0
    if (
        H_arr.ndim != 2
        or H_arr.shape[0] == 0
        or H_arr.shape[1] != 6
        or g_arr.shape != (H_arr.shape[0],)
    ):
        return np.zeros(3, dtype=float), np.zeros(3, dtype=float), 0.0, 0.0
    if not (
        np.all(np.isfinite(f))
        and np.all(np.isfinite(tau))
        and np.all(np.isfinite(H_arr))
        and np.all(np.isfinite(g_arr))
        and np.isfinite(rho_val)
        and rho_val > 0.0
        and np.isfinite(t_rho)
    ):
        return np.zeros(3, dtype=float), np.zeros(3, dtype=float), 0.0, 0.0

    alloc = _parse_allocator_params(allocator_params) if allocator_aware else None
    if allocator_aware and alloc is None:
        raise ValueError(
            "allocator_aware=True requires valid non-negative allocator_params"
        )

    # Step 1: torque radial shrinking (clamped so torque budget never exceeds rho_ctl)
    eff_t_rho = min(t_rho, rho_val) if t_rho > 0.0 else 0.0
    beta = 1.0
    if eff_t_rho > 0.0 and float(np.linalg.norm(tau)) > eps:
        H_tau = H_arr[:, 3:]
        ht_dot_tau = H_tau @ tau
        pos_mask = ht_dot_tau > eps
        if np.any(pos_mask):
            g_tau = g_arr * eff_t_rho
            if float(np.min(g_tau)) <= 0.0:
                beta = 0.0
            else:
                beta = min(beta, float(np.min(g_tau[pos_mask] / ht_dot_tau[pos_mask])))

        if alloc is not None and beta > 0.0:
            a0 = _allocator_allocate(np.zeros(3, dtype=float), tau, alloc["wp"], alloc["wm"])
            kj = alloc["kj"]
            fj0 = alloc["fj0"]
            pwm_max = alloc["pwm_max"]
            # Where kj == 0, duty is always 0 regardless of thrust -> no bound
            with np.errstate(divide="ignore", invalid="ignore"):
                fj_limit = np.where(kj > 0.0, (eff_t_rho * pwm_max / kj) ** 2, np.inf)
            headroom = fj_limit - fj0
            if np.any(headroom < 0.0):
                beta = 0.0
            else:
                active = (a0 > eps) & np.isfinite(headroom)
                if np.any(active):
                    beta = min(beta, float(np.min(headroom[active] / a0[active])))

        if not np.isfinite(beta) or beta <= 0.0:
            beta = 0.0
        else:
            beta = min(1.0, float(beta))

    tau_proj = tau.copy() if beta == 1.0 else beta * tau

    # Step 2: 24-facet + optional allocator-aware force projection
    f_24, alpha_24 = project_force_to_wrench_envelope_with_alpha(
        f, tau_proj, H_arr, g_arr * rho_val, eps=eps
    )
    if not allocator_aware:
        return f_24, tau_proj, float(alpha_24), float(beta)

    if alpha_24 <= 0.0 or float(np.linalg.norm(f)) <= eps:
        return f_24, tau_proj, float(alpha_24), float(beta)

    if _allocator_max_duty_ratio(f_24, tau_proj, alloc) <= rho_val:
        return f_24, tau_proj, float(alpha_24), float(beta)

    if _allocator_max_duty_ratio(np.zeros(3, dtype=float), tau_proj, alloc) > rho_val:
        return np.zeros(3, dtype=float), tau_proj, 0.0, float(beta)

    lo = 0.0
    hi = float(alpha_24)
    for _ in range(20):
        mid = 0.5 * (lo + hi)
        if _allocator_max_duty_ratio(mid * f, tau_proj, alloc) <= rho_val:
            lo = mid
        else:
            hi = mid

    alpha = float(lo)
    f_proj = alpha * f if alpha > 0.0 else np.zeros(3, dtype=float)
    return f_proj, tau_proj, alpha, float(beta)
