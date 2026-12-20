#!/usr/bin/env python3
"""Pillar 2 FOV-alignment & axis-aware braking speed cap utilities (ROS-agnostic).

Implements:
- Axis-aware effective braking acceleration ``a_eff(dir, R, rho_stop)``
  consistent with C++ ``BackupTrajectory`` thrust box envelope.
- Polynomial braking speed cap ``v_cap`` with reaction delay ``tau_gk``,
  polynomial factor ``c_poly = 1.875`` (15/8), and safety margin ``d_m = 0.120`` m.
- ``d_visible_free`` query using ``OccupancyGrid.visible_free_distance`` (or Python
  ``depth_state`` fallback) plus traversed history corridor for out-of-FOV motion.
"""

from __future__ import annotations

import math
from typing import Iterable, Optional, Sequence

import numpy as np

from sobits_intball2_gnc.control.utils.quat_math import quat_rotate

# Int-Ball2 ground-truth mass = 3.216 kg, max_force = [0.181, 0.0996, 0.122] N.
DEFAULT_A_MAX_AXIS = (0.181 / 3.216, 0.0996 / 3.216, 0.122 / 3.216)
DEFAULT_RHO_STOP = 0.88
DEFAULT_TAU_GK_S = 0.50
DEFAULT_C_POLY = 1.875
DEFAULT_MARGIN_M = 0.120
DEFAULT_MAX_ANGLE_DEG = 35.0
DEFAULT_MIN_SPEED_MPS = 0.02
DEFAULT_RETREAT_MAX_SPEED_MPS = 0.05


def camera_axis_world(quat_xyzw: Sequence[float], forward_axis=(1.0, 0.0, 0.0)) -> np.ndarray:
    """Return unit camera optical axis in world frame for body orientation ``quat_xyzw``."""
    fwd = np.asarray(forward_axis, dtype=float).reshape(3)
    nrm = float(np.linalg.norm(fwd))
    if nrm < 1e-12:
        raise ValueError("forward_axis must be non-zero")
    fwd_unit = fwd / nrm
    q = np.asarray(quat_xyzw, dtype=float).reshape(4)
    qn = float(np.linalg.norm(q))
    if qn < 1e-12 or not np.all(np.isfinite(q)):
        return fwd_unit
    return np.asarray(quat_rotate(q / qn, fwd_unit), dtype=float)


def angle_between_vectors_deg(a: Sequence[float], b: Sequence[float]) -> float:
    """Return angle in degrees [0, 180] between two 3D vectors."""
    va = np.asarray(a, dtype=float).reshape(3)
    vb = np.asarray(b, dtype=float).reshape(3)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na < 1e-12 or nb < 1e-12 or not (np.all(np.isfinite(va)) and np.all(np.isfinite(vb))):
        return 0.0
    cos_ang = float(np.clip(np.dot(va, vb) / (na * nb), -1.0, 1.0))
    return float(math.degrees(math.acos(cos_ang)))


def _quat_to_rot_matrix(quat_xyzw: Sequence[float]) -> np.ndarray:
    """Convert [x, y, z, w] quaternion (body-to-world) to 3x3 rotation matrix."""
    q = np.asarray(quat_xyzw, dtype=float).reshape(4)
    n = float(np.linalg.norm(q))
    if n < 1e-12 or not np.all(np.isfinite(q)):
        return np.eye(3, dtype=float)
    x, y, z, w = q / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def compute_effective_braking_accel(
    direction: Sequence[float],
    quat_xyzw: Sequence[float],
    a_max_axis: Sequence[float] = DEFAULT_A_MAX_AXIS,
    rho_stop: float = DEFAULT_RHO_STOP,
) -> float:
    """Return axis-aware effective braking acceleration ``a_eff`` [m/s^2].

    Matches the axis-aligned thrust box model in ``BackupTrajectory``:
        ``a_eff = rho_stop / max_i(|(R^T v_hat)_i| / a_max_i)``
    where ``R`` is body-to-world rotation from ``quat_xyzw``.
    """
    d = np.asarray(direction, dtype=float).reshape(3)
    dn = float(np.linalg.norm(d))
    if dn < 1e-12 or not np.all(np.isfinite(d)):
        return 0.0
    v_hat = d / dn
    a_axis = np.asarray(a_max_axis, dtype=float).reshape(3)
    if np.any(a_axis <= 0.0) or not np.all(np.isfinite(a_axis)):
        raise ValueError("a_max_axis must have positive finite components")
    rho = float(rho_stop)
    if rho <= 0.0 or not np.isfinite(rho):
        return 0.0
    R = _quat_to_rot_matrix(quat_xyzw)
    u_body = R.T @ v_hat
    denom = float(np.max(np.abs(u_body) / a_axis))
    if denom <= 1e-12 or not np.isfinite(denom):
        return 0.0
    return rho / denom


def compute_braking_speed_cap(
    d_visible_free: float,
    direction: Sequence[float],
    quat_xyzw: Sequence[float],
    *,
    a_max_axis: Sequence[float] = DEFAULT_A_MAX_AXIS,
    rho_stop: float = DEFAULT_RHO_STOP,
    tau_gk: float = DEFAULT_TAU_GK_S,
    c_poly: float = DEFAULT_C_POLY,
    d_m: float = DEFAULT_MARGIN_M,
) -> float:
    """Compute axis-aware, polynomial-braking, reaction-delay speed cap [m/s].

    Solves:
        ``v * tau_gk + c_poly * v^2 / (2 * a_eff) <= max(0, d_visible_free - d_m)``
    """
    if not np.isfinite(d_visible_free):
        return 0.0
    d_eff = max(0.0, float(d_visible_free) - float(d_m))
    if d_eff <= 0.0:
        return 0.0
    a_eff = compute_effective_braking_accel(
        direction, quat_xyzw, a_max_axis=a_max_axis, rho_stop=rho_stop
    )
    if a_eff <= 0.0:
        return 0.0
    tau = max(0.0, float(tau_gk))
    c = float(c_poly)
    if c <= 1e-12 or not np.isfinite(c):
        return d_eff / tau if tau > 1e-12 else math.inf
    b = a_eff * tau
    disc = b * b + 2.0 * c * a_eff * d_eff
    return max(0.0, (-b + math.sqrt(max(0.0, disc))) / c)


def _make_obstacle_checker(grid):
    """Return ``is_blocked(p_list) -> bool`` checking static and depth occupancy."""
    if grid is None:
        return None
    depth_state_fn = getattr(grid, "depth_state", None)
    static_occ_fn = getattr(grid, "static_occupied", None)
    inflated_occ_fn = getattr(grid, "inflated_occupied", None)
    depth_enabled_fn = getattr(grid, "depth_layer_enabled", None)
    has_depth = callable(depth_enabled_fn) and bool(depth_enabled_fn())
    # When static_occupied is unavailable (e.g. legacy binding), inflated_occupied
    # reflects purely static occupancy only when the depth layer is disabled.
    use_inflated_for_static = (
        (not callable(static_occ_fn)) and callable(inflated_occ_fn) and (not has_depth)
    )

    if not callable(depth_state_fn) and not callable(static_occ_fn) and not use_inflated_for_static:
        return None

    def _is_blocked(p_list) -> bool:
        if callable(static_occ_fn) and bool(static_occ_fn(p_list)):
            return True
        if use_inflated_for_static and bool(inflated_occ_fn(p_list)):
            return True
        if callable(depth_state_fn) and int(depth_state_fn(p_list)) == 2:
            return True
        return False

    return _is_blocked


def _raycast_grid_python(
    grid,
    origin: np.ndarray,
    u: np.ndarray,
    max_range: float,
    stop_at_unknown: bool = True,
    unknown_gap_tolerance_cells: int = 0,
) -> float:
    """Python fallback raycast using ``grid.depth_state`` and static occupancy."""
    depth_state_fn = getattr(grid, "depth_state", None)
    depth_enabled = getattr(grid, "depth_layer_enabled", None)
    has_depth = callable(depth_state_fn) and (not callable(depth_enabled) or bool(depth_enabled()))
    static_occ_fn = getattr(grid, "static_occupied", None)
    inflated_occ_fn = getattr(grid, "inflated_occupied", None)
    use_inflated_for_static = (
        (not callable(static_occ_fn)) and callable(inflated_occ_fn) and (not has_depth)
    )
    if not has_depth and not callable(static_occ_fn) and not use_inflated_for_static:
        return float(max_range)
    res = max(float(getattr(grid, "resolution", 0.05)), 1e-6)
    step = max(0.5 * res, 0.02)
    n_steps = int(math.ceil(max_range / step))
    gap_tol = max(0, int(unknown_gap_tolerance_cells))
    seen_known_free = False
    consecutive_unknown = 0
    t_gap_start = 0.0
    last_cell: Optional[tuple[int, int, int]] = None
    for i in range(n_steps + 1):
        t = min(i * step, max_range)
        p_vec = origin + t * u
        p_list = p_vec.tolist()
        cell = (
            int(math.floor(float(p_vec[0]) / res)),
            int(math.floor(float(p_vec[1]) / res)),
            int(math.floor(float(p_vec[2]) / res)),
        )
        cell_changed = cell != last_cell
        last_cell = cell
        if callable(static_occ_fn) and bool(static_occ_fn(p_list)):
            return min(t_gap_start, max_range) if consecutive_unknown > 0 else (t if i > 0 else 0.0)
        if use_inflated_for_static and bool(inflated_occ_fn(p_list)):
            return min(t_gap_start, max_range) if consecutive_unknown > 0 else (t if i > 0 else 0.0)
        is_unknown = False
        if has_depth:
            st = int(depth_state_fn(p_list))
            if st == 2:
                return min(t_gap_start, max_range) if consecutive_unknown > 0 else (t if i > 0 else 0.0)
            if stop_at_unknown and st == 1:
                is_unknown = True
        if is_unknown:
            if not seen_known_free:
                return 0.0
            if consecutive_unknown == 0:
                t_gap_start = t
            if cell_changed:
                consecutive_unknown += 1
                if consecutive_unknown > gap_tol:
                    return min(t_gap_start, max_range)
        else:
            seen_known_free = True
            consecutive_unknown = 0
        if t >= max_range:
            break
    return min(t_gap_start, max_range) if consecutive_unknown > 0 else float(max_range)


def _history_corridor_distance(
    origin: np.ndarray,
    u: np.ndarray,
    max_range: float,
    traversed_history: Optional[Iterable[Sequence[float]]],
    grid=None,
    corridor_radius: float = 0.15,
    step: float = 0.04,
) -> float:
    """Distance along ``u`` from ``origin`` within ``corridor_radius`` of ``traversed_history``.

    Requires traversed history points genuinely ahead of ``origin`` along ``u``
    (``||h - origin|| > 0.5 * corridor_radius`` and forward projection ``> 0.5 * corridor_radius``)
    so points near ``origin`` alone never create a false ``corridor_radius`` offset
    into unobserved ``UNKNOWN`` space.

    Stops before any cell with ``depth_state == 2`` (OCCUPIED) or static occupancy.
    Returns 0.0 if ``traversed_history`` is empty or does not cover the forward ray.
    """
    if traversed_history is None or max_range <= 0.0:
        return 0.0
    if isinstance(traversed_history, np.ndarray):
        pts = np.asarray(traversed_history, dtype=float).reshape(-1, 3)
    else:
        pts_list = list(traversed_history)
        if not pts_list:
            return 0.0
        pts = np.asarray(pts_list, dtype=float).reshape(-1, 3)
    if pts.shape[0] == 0:
        return 0.0

    r = float(corridor_radius)
    if r <= 0.0:
        return 0.0
    r2 = r * r
    min_away = 0.5 * r
    min_away2 = min_away * min_away

    rel = pts - origin
    proj = rel @ u
    dist2 = np.einsum("ij,ij->i", rel, rel)
    valid_pt = (proj > min_away) & (dist2 > min_away2)

    if pts.shape[0] >= 2:
        a = pts[:-1]
        b = pts[1:]
        seg_has_far_fwd = valid_pt[:-1] | valid_pt[1:]
        seg_proj_max = np.maximum(proj[:-1], proj[1:])
        seg_proj_min = np.minimum(proj[:-1], proj[1:])
        seg_mask = seg_has_far_fwd & (seg_proj_max >= -r) & (seg_proj_min <= max_range + r)
        if not np.any(seg_mask):
            return 0.0
        a_sel = a[seg_mask]
        b_sel = b[seg_mask]
        ab = b_sel - a_sel
        ab_len2 = np.einsum("ij,ij->i", ab, ab)
        use_segments = True
    else:
        if not bool(valid_pt[0]):
            return 0.0
        pts_sel = pts[valid_pt]
        use_segments = False

    n_steps = int(math.ceil(max_range / step))
    if n_steps <= 0:
        return 0.0
    t_arr = np.minimum(np.arange(1, n_steps + 1, dtype=float) * step, max_range)
    ray_pts = origin[None, :] + t_arr[:, None] * u[None, :]

    if use_segments:
        ap = ray_pts[:, None, :] - a_sel[None, :, :]
        denom = np.maximum(ab_len2[None, :], 1e-12)
        s_proj = np.clip(np.einsum("msd,sd->ms", ap, ab) / denom, 0.0, 1.0)
        diff = ap - s_proj[:, :, None] * ab[None, :, :]
        min_d2 = np.min(np.einsum("msd,msd->ms", diff, diff), axis=1)
    else:
        diff = ray_pts[:, None, :] - pts_sel[None, :, :]
        min_d2 = np.min(np.einsum("msd,msd->ms", diff, diff), axis=1)

    out_of_corridor = np.flatnonzero(min_d2 > r2)
    limit = int(out_of_corridor[0]) if out_of_corridor.size > 0 else t_arr.shape[0]
    if limit == 0:
        return 0.0

    is_blocked = _make_obstacle_checker(grid)
    if is_blocked is None:
        return float(t_arr[limit - 1])

    best = 0.0
    for i in range(limit):
        if is_blocked(ray_pts[i].tolist()):
            break
        best = float(t_arr[i])
    return best


def compute_visible_free_distance(
    pos: Sequence[float],
    direction: Sequence[float],
    max_range: float,
    grid,
    traversed_history: Optional[Iterable[Sequence[float]]] = None,
    history_corridor_radius: float = 0.15,
    unknown_gap_tolerance_cells: int = 0,
) -> float:
    """Return ``d_visible_free`` [m] along ``direction`` from ``pos``.

    - In-FOV / observed direction: raycast ``KNOWN_FREE`` distance in ``grid``
      (stopping at OCCUPIED or UNKNOWN, with optional ``unknown_gap_tolerance_cells``).
    - Out-of-FOV direction: uses ``KNOWN_FREE`` map + ``traversed_history`` corridor;
      unobserved ``UNKNOWN`` direction with no history returns ``0.0``.
    """
    origin = np.asarray(pos, dtype=float).reshape(3)
    d = np.asarray(direction, dtype=float).reshape(3)
    dn = float(np.linalg.norm(d))
    if dn < 1e-12 or max_range <= 0.0 or not (np.all(np.isfinite(origin)) and np.all(np.isfinite(d))):
        return 0.0
    u = d / dn
    if grid is None:
        return float(max_range)

    gap_tol = max(0, int(unknown_gap_tolerance_cells))
    cpp_fn = getattr(grid, "visible_free_distance", None)
    if callable(cpp_fn):
        try:
            d_grid = float(cpp_fn(origin.tolist(), u.tolist(), float(max_range), True, False, gap_tol))
        except TypeError:
            d_grid = float(cpp_fn(origin.tolist(), u.tolist(), float(max_range), True, False))
    else:
        d_grid = _raycast_grid_python(
            grid,
            origin,
            u,
            float(max_range),
            stop_at_unknown=True,
            unknown_gap_tolerance_cells=gap_tol,
        )

    d_hist = _history_corridor_distance(
        origin,
        u,
        float(max_range),
        traversed_history,
        grid=grid,
        corridor_radius=history_corridor_radius,
    )
    return float(max(d_grid, d_hist))
