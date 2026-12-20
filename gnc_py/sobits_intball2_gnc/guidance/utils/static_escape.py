#!/usr/bin/env python3
"""Pure-function utilities for Trial 2 two-phase static wall escape (ROS-agnostic).

Provides:
- :func:`select_escape_direction`: selects a non-degrading static-clearance escape
  direction from finite-difference ESDF gradient + 26-connectivity unit vectors.
- :func:`segment_known_free`: verifies that the swept volume (capsule along a
  segment with ``robot_radius_m``) is observed ``KNOWN_FREE`` in the depth layer
  within TTL (static map clearance alone is never sufficient).
- :func:`select_escape_camera_axis`: selects the body-frame camera optical axis
  (e.g. ``stereo_da3`` ``+Y``/``+X`` or single camera) requiring the minimum
  geodesic rotation from ``current_quat`` to face ``direction_world``.

All quaternions use Hamilton ``[x, y, z, w]`` convention (body-to-world),
matching :mod:`sobits_intball2_gnc.control.utils.quat_math`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Mapping, Optional, Sequence, Union

import numpy as np

from sobits_intball2_gnc.control.utils.quat_math import geodesic_angle, quat_mul, quat_rotate

# Body-frame optical axes verified from gnc_params.yaml / guidance_params.py:
#   main (DA3 / primary): +X [1, 0, 0]
#   stereo:               +Y [0, 1, 0]
CAMERA_AXIS_MAIN = np.array([1.0, 0.0, 0.0], dtype=float)
CAMERA_AXIS_STEREO = np.array([0.0, 1.0, 0.0], dtype=float)

STEREO_DA3_CAMERA_AXES: Mapping[str, tuple[float, float, float]] = {
    "stereo": (0.0, 1.0, 0.0),
    "da3": (1.0, 0.0, 0.0),
}
SINGLE_MAIN_CAMERA_AXES: Mapping[str, tuple[float, float, float]] = {
    "main": (1.0, 0.0, 0.0),
}
SINGLE_STEREO_CAMERA_AXES: Mapping[str, tuple[float, float, float]] = {
    "stereo": (0.0, 1.0, 0.0),
}

# Precomputed 26-connectivity unit directions.
_DIRS_26: tuple[np.ndarray, ...] = tuple(
    np.array([dx, dy, dz], dtype=float) / math.sqrt(dx * dx + dy * dy + dz * dz)
    for dx in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dz in (-1, 0, 1)
    if not (dx == 0 and dy == 0 and dz == 0)
)


@dataclass(frozen=True)
class EscapeDirectionResult:
    """Result of :func:`select_escape_direction`."""

    direction: np.ndarray
    escape_dist_m: float
    end_clearance_m: float
    max_clearance_m: float
    start_clearance_m: float
    goal_alignment: float


@dataclass(frozen=True)
class CameraAxisSelection:
    """Result of :func:`select_escape_camera_axis`."""

    camera_name: str
    axis_body: np.ndarray
    target_quat: np.ndarray
    rotation_angle_rad: float
    rotation_angle_deg: float
    axis_angle_deg: float


def _finite_diff_gradient(
    pos: np.ndarray,
    static_clearance_fn: Callable[[np.ndarray], float],
    eps: float,
) -> Optional[np.ndarray]:
    """Central finite-difference gradient of ``static_clearance_fn`` at ``pos``."""
    grad = np.zeros(3, dtype=float)
    for axis in range(3):
        delta = np.zeros(3, dtype=float)
        delta[axis] = eps
        dp = float(static_clearance_fn(pos + delta))
        dm = float(static_clearance_fn(pos - delta))
        if not (math.isfinite(dp) and math.isfinite(dm)):
            return None
        grad[axis] = (dp - dm) / (2.0 * eps)
    nrm = float(np.linalg.norm(grad))
    if not math.isfinite(nrm) or nrm < 1e-9:
        return None
    return grad / nrm


def _sample_distances(step_m: float, max_dist_m: float) -> np.ndarray:
    """Generate sample distances in ``(0, max_dist_m]`` with spacing ``step_m``."""
    n_steps = max(1, int(math.floor(max_dist_m / step_m)))
    dists = [i * step_m for i in range(1, n_steps + 1)]
    if dists[-1] < max_dist_m - 1e-9:
        dists.append(max_dist_m)
    else:
        dists[-1] = max_dist_m
    return np.asarray(dists, dtype=float)


def select_escape_direction(
    pos: Sequence[float],
    static_clearance_fn: Callable[[np.ndarray], float],
    goal: Optional[Sequence[float]],
    max_dist_m: float,
    target_clearance_m: float,
    tol_m: float = 0.002,
    step_m: float = 0.02,
    clearance_tie_tol_m: float = 1e-3,
) -> Optional[EscapeDirectionResult]:
    """Select a static-wall escape direction and required escape distance.

    Generates candidate unit directions from the finite-difference ESDF clearance
    gradient (ascent direction, plus its negation for completeness) and the 26
    lattice directions. For each candidate ``u``, walks ``s`` from ``step_m``
    to ``max_dist_m`` along the valid prefix where ``d(pos + s * u) >= d_now - tol_m``,
    retaining only candidates that reach ``target_clearance_m`` within ``max_dist_m``.
    Ranks valid candidates by maximum valid-prefix clearance (ties within
    ``clearance_tie_tol_m`` broken by goal dot product, then shortest escape distance).
    Returns ``None`` if no valid escape exists.
    """
    p0 = np.asarray(pos, dtype=float).reshape(3)
    if not np.all(np.isfinite(p0)):
        return None
    max_d = float(max_dist_m)
    step = float(step_m)
    target_c = float(target_clearance_m)
    tol = max(0.0, float(tol_m))
    tie_tol = max(0.0, float(clearance_tie_tol_m))
    if not (math.isfinite(max_d) and math.isfinite(step) and math.isfinite(target_c)):
        return None
    if max_d <= 0.0 or step <= 0.0:
        return None

    d_now = float(static_clearance_fn(p0))
    if not math.isfinite(d_now):
        return None

    goal_dir: Optional[np.ndarray] = None
    if goal is not None:
        g = np.asarray(goal, dtype=float).reshape(3)
        if np.all(np.isfinite(g)):
            diff = g - p0
            gn = float(np.linalg.norm(diff))
            if gn > 1e-9:
                goal_dir = diff / gn

    candidates: list[np.ndarray] = []
    fd_eps = max(0.5 * step, 1e-3)
    grad_u = _finite_diff_gradient(p0, static_clearance_fn, fd_eps)
    if grad_u is not None:
        candidates.append(grad_u)
        candidates.append(-grad_u)
    for d26 in _DIRS_26:
        if any(float(np.dot(d26, existing)) > 1.0 - 1e-6 for existing in candidates):
            continue
        candidates.append(d26)

    s_grid = _sample_distances(step, max_d)
    min_allowed = d_now - tol

    valid_results: list[EscapeDirectionResult] = []
    for u in candidates:
        first_escape_s: Optional[float] = None
        first_escape_c: float = -math.inf
        best_c: float = -math.inf

        for s in s_grid:
            p_s = p0 + s * u
            d_s = float(static_clearance_fn(p_s))
            if not math.isfinite(d_s) or d_s < min_allowed:
                break
            if d_s > best_c:
                best_c = d_s
            if first_escape_s is None and d_s >= target_c:
                first_escape_s = float(s)
                first_escape_c = d_s

        if first_escape_s is None:
            continue

        align = float(np.dot(u, goal_dir)) if goal_dir is not None else 0.0
        valid_results.append(
            EscapeDirectionResult(
                direction=u.copy(),
                escape_dist_m=first_escape_s,
                end_clearance_m=first_escape_c,
                max_clearance_m=best_c,
                start_clearance_m=d_now,
                goal_alignment=align,
            )
        )

    if not valid_results:
        return None

    best_max_c = max(r.max_clearance_m for r in valid_results)
    top_group = [r for r in valid_results if r.max_clearance_m >= best_max_c - tie_tol]
    top_group.sort(key=lambda r: (-r.goal_alignment, r.escape_dist_m, -r.max_clearance_m))
    return top_group[0]


def _orthonormal_basis(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return two unit vectors ``(e1, e2)`` orthogonal to unit vector ``u``."""
    helper = (
        np.array([1.0, 0.0, 0.0], dtype=float)
        if abs(float(u[0])) < 0.9
        else np.array([0.0, 1.0, 0.0], dtype=float)
    )
    e1 = np.cross(u, helper)
    e1 /= float(np.linalg.norm(e1))
    e2 = np.cross(u, e1)
    return e1, e2


def _swept_capsule_sample_points(
    p0: np.ndarray,
    u: np.ndarray,
    length_m: float,
    robot_radius_m: float,
    step_m: float,
) -> list[np.ndarray]:
    """Generate 3D sample points covering the swept capsule (segment + radius)."""
    points: list[np.ndarray] = []
    if length_m <= 1e-9:
        s_vals = np.array([0.0], dtype=float)
    else:
        n_seg = max(1, int(math.ceil(length_m / step_m)))
        s_vals = np.linspace(0.0, length_m, n_seg + 1)

    r = float(robot_radius_m)
    if r <= 1e-9:
        for s in s_vals:
            points.append(p0 + float(s) * u)
        return points

    e1, e2 = _orthonormal_basis(u)

    n_rings = max(1, int(math.ceil(r / step_m)))
    disk_offsets: list[np.ndarray] = [np.zeros(3, dtype=float)]
    for ri in range(1, n_rings + 1):
        rad = r * (ri / n_rings)
        n_ang = max(8, int(math.ceil((2.0 * math.pi * rad) / step_m)))
        for k in range(n_ang):
            ang = (2.0 * math.pi * k) / n_ang
            disk_offsets.append(rad * (math.cos(ang) * e1 + math.sin(ang) * e2))

    for s in s_vals:
        center = p0 + float(s) * u
        for off in disk_offsets:
            points.append(center + off)

    p_end = p0 + length_m * u
    n_cap = max(1, int(math.ceil(r / step_m)))
    for ci in range(1, n_cap + 1):
        axial = r * (ci / n_cap)
        rad_xy = math.sqrt(max(0.0, r * r - axial * axial))
        if rad_xy <= 1e-9:
            points.append(p0 - axial * u)
            points.append(p_end + axial * u)
        else:
            points.append(p_end + axial * u)
            n_ang = max(6, int(math.ceil((2.0 * math.pi * rad_xy) / step_m)))
            for k in range(n_ang):
                ang = (2.0 * math.pi * k) / n_ang
                radial_vec = rad_xy * (math.cos(ang) * e1 + math.sin(ang) * e2)
                points.append(p0 - axial * u + radial_vec)
                points.append(p_end + axial * u + radial_vec)

    return points


def _point_depth_ttl_valid(
    p_list: list[float],
    now_s: Optional[float],
    ttl_s: Optional[float],
    last_seen_fn: Optional[Callable],
    age_fn: Optional[Callable],
) -> bool:
    """Check a single 3D point's depth observation is within TTL (if enforced)."""
    if now_s is not None and ttl_s is not None and ttl_s > 0.0:
        if callable(last_seen_fn):
            seen = last_seen_fn(p_list)
            if seen is None or not math.isfinite(float(seen)):
                return False
            age = float(now_s) - float(seen)
            if age < -1e-6 or age > float(ttl_s):
                return False
        elif callable(age_fn):
            age = age_fn(p_list, float(now_s))
            if age is None or not math.isfinite(float(age)):
                return False
            if float(age) < -1e-6 or float(age) > float(ttl_s):
                return False
    return True


def _point_depth_known_free(
    p_list: list[float],
    depth_state_fn: Callable,
    now_s: Optional[float],
    ttl_s: Optional[float],
    last_seen_fn: Optional[Callable],
    age_fn: Optional[Callable],
) -> bool:
    """Check a single 3D point is depth-layer KNOWN_FREE (0) and within TTL."""
    if int(depth_state_fn(p_list)) != 0:
        return False
    return _point_depth_ttl_valid(p_list, now_s, ttl_s, last_seen_fn, age_fn)


def segment_known_free(
    grid,
    p0: Sequence[float],
    direction: Sequence[float],
    length_m: float,
    robot_radius_m: float = 0.10,
    *,
    step_m: Optional[float] = None,
    now_s: Optional[float] = None,
    max_age_s: Optional[float] = None,
    fov_half_angle_deg: float = 25.0,
    camera_offset_m: float = 0.0,
) -> bool:
    """Verify the swept escape segment is safe and observed KNOWN_FREE ahead.

    Two-stage geometric check (consistent with ``OccupancyGrid.depth_state``:
    ``0=FREE, 1=UNKNOWN, 2=OCCUPIED``):
      (a) Any ``OCCUPIED (2)`` sample in the forward swept capsule (``s >= 0``)
          immediately returns ``False``.
      (b) All newly entered samples outside the current body sphere
          (``||pt - p0|| > robot_radius_m`` when ``robot_radius_m > 0``) inside
          the forward camera FOV cone (``z_cam = s - camera_offset_m > 0`` and
          ``atan2(r_perp, z_cam) <= fov_half_angle_deg``) must be ``KNOWN_FREE``
          within TTL. If no capsule sample lies in that cone, a forward
          centerline probe ahead of the camera is checked so the gate never
          passes vacuously.
    """
    if grid is None:
        return False

    depth_enabled_fn = getattr(grid, "depth_layer_enabled", None)
    if callable(depth_enabled_fn) and not bool(depth_enabled_fn()):
        return False

    depth_state_fn = getattr(grid, "depth_state", None)
    if not callable(depth_state_fn):
        return False

    origin = np.asarray(p0, dtype=float).reshape(3)
    d = np.asarray(direction, dtype=float).reshape(3)
    ln = float(length_m)
    rad = float(robot_radius_m)
    fov_deg = float(fov_half_angle_deg)
    cam_off = float(camera_offset_m)
    if not (
        np.all(np.isfinite(origin))
        and np.all(np.isfinite(d))
        and math.isfinite(ln)
        and math.isfinite(rad)
        and math.isfinite(fov_deg)
        and math.isfinite(cam_off)
    ):
        return False
    if ln < 0.0 or rad < 0.0 or cam_off < 0.0 or fov_deg <= 0.0 or fov_deg > 90.0:
        return False
    dn = float(np.linalg.norm(d))
    if dn < 1e-12:
        return False
    u = d / dn
    fov_rad = math.radians(fov_deg)

    res = float(getattr(grid, "resolution", 0.05))
    if not math.isfinite(res) or res <= 0.0:
        res = 0.05
    if step_m is not None:
        ds = float(step_m)
        if not math.isfinite(ds) or ds <= 0.0:
            return False
    else:
        ds = max(0.5 * res, 0.025)

    ttl_val: Optional[float] = None
    if max_age_s is not None:
        ttl_val = float(max_age_s)
    else:
        grid_ttl = getattr(grid, "depth_ttl_s", None)
        if grid_ttl is not None and math.isfinite(float(grid_ttl)):
            ttl_val = float(grid_ttl)

    last_seen_fn = getattr(grid, "depth_last_seen_s", None)
    age_fn = getattr(grid, "depth_age_s", None)

    samples = _swept_capsule_sample_points(origin, u, ln, rad, ds)
    forward_checked = 0
    for pt in samples:
        rel = pt - origin
        s = float(np.dot(rel, u))
        if s < -1e-9:
            continue

        p_list = pt.tolist()
        st = int(depth_state_fn(p_list))
        if st == 2:
            return False

        r_perp = float(np.linalg.norm(rel - s * u))
        dist_p0 = float(np.linalg.norm(rel))
        z_cam = s - cam_off
        in_newly_entered = (dist_p0 > rad + 1e-9) if rad > 1e-9 else True
        in_forward_fov = (z_cam > 1e-9) and (math.atan2(r_perp, z_cam) <= fov_rad + 1e-9)
        if in_newly_entered and in_forward_fov:
            forward_checked += 1
            if st != 0 or not _point_depth_ttl_valid(
                p_list, now_s, ttl_val, last_seen_fn, age_fn
            ):
                return False

    if forward_checked == 0:
        if ln > 1e-9 or rad > 1e-9 or cam_off > 1e-9:
            s_probe = max(ln + rad, cam_off + ds)
            probe_s_vals = (s_probe, s_probe + ds)
        else:
            probe_s_vals = (0.0,)
        for s_p in probe_s_vals:
            pt_probe = (origin + s_p * u).tolist()
            if not _point_depth_known_free(
                pt_probe, depth_state_fn, now_s, ttl_val, last_seen_fn, age_fn
            ):
                return False

    return True


def _shortest_arc_quat(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    """Return unit quaternion ``[x, y, z, w]`` rotating unit ``v_from`` to ``v_to``."""
    dot = float(np.clip(np.dot(v_from, v_to), -1.0, 1.0))
    if dot > 1.0 - 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
    if dot < -1.0 + 1e-12:
        ortho = (
            np.array([0.0, 0.0, 1.0], dtype=float)
            if abs(float(v_from[2])) < 0.9
            else np.array([1.0, 0.0, 0.0], dtype=float)
        )
        axis = np.cross(v_from, ortho)
        axis /= float(np.linalg.norm(axis))
        return np.array([axis[0], axis[1], axis[2], 0.0], dtype=float)
    cross = np.cross(v_from, v_to)
    q = np.array([cross[0], cross[1], cross[2], 1.0 + dot], dtype=float)
    return q / float(np.linalg.norm(q))


def select_escape_camera_axis(
    direction_world: Sequence[float],
    current_quat: Sequence[float],
    camera_axes_body: Union[Mapping[str, Sequence[float]], Sequence[Sequence[float]]],
) -> CameraAxisSelection:
    """Select the camera optical axis minimizing rotation to face ``direction_world``.

    Args:
        direction_world: Desired viewing direction in world frame (non-zero 3D vector).
        current_quat: Current body orientation quaternion ``[x, y, z, w]`` (body-to-world).
        camera_axes_body: Mapping ``{name: axis_body}`` (e.g.
            ``{"stereo": (0, 1, 0), "da3": (1, 0, 0)}``) or non-empty sequence of
            3D body-frame unit vectors.

    Returns:
        :class:`CameraAxisSelection` containing the chosen camera name, unit body
        axis, roll-preserving minimum-rotation ``target_quat``, and rotation angle
        in radians and degrees (directly usable for <= 15 deg alignment checks).
    """
    d_w = np.asarray(direction_world, dtype=float).reshape(3)
    dn = float(np.linalg.norm(d_w))
    if not np.all(np.isfinite(d_w)) or dn < 1e-12:
        raise ValueError("direction_world must be a finite non-zero 3D vector")
    d_hat = d_w / dn

    q_cur = np.asarray(current_quat, dtype=float).reshape(4)
    qn = float(np.linalg.norm(q_cur))
    if not np.all(np.isfinite(q_cur)) or qn < 1e-12:
        raise ValueError("current_quat must be a finite non-zero quaternion [x, y, z, w]")
    q_cur = q_cur / qn

    if isinstance(camera_axes_body, Mapping):
        items = list(camera_axes_body.items())
    else:
        items = [(f"camera_{i}", ax) for i, ax in enumerate(camera_axes_body)]
    if not items:
        raise ValueError("camera_axes_body must not be empty")

    best: Optional[CameraAxisSelection] = None
    for name, raw_axis in items:
        a = np.asarray(raw_axis, dtype=float).reshape(3)
        an = float(np.linalg.norm(a))
        if not np.all(np.isfinite(a)) or an < 1e-12:
            raise ValueError(f"camera axis for {name!r} must be finite and non-zero")
        a_hat = a / an

        a_world = np.asarray(quat_rotate(q_cur, a_hat), dtype=float)
        a_world_n = float(np.linalg.norm(a_world))
        if a_world_n > 1e-12:
            a_world = a_world / a_world_n

        q_delta = _shortest_arc_quat(a_world, d_hat)
        q_target = np.asarray(quat_mul(q_delta, q_cur), dtype=float)
        q_target /= float(np.linalg.norm(q_target))
        if float(np.dot(q_target, q_cur)) < 0.0:
            q_target = -q_target

        rot_rad = float(geodesic_angle(q_cur, q_target))
        rot_deg = float(math.degrees(rot_rad))
        cos_ax = float(np.clip(np.dot(a_world, d_hat), -1.0, 1.0))
        axis_deg = float(math.degrees(math.acos(cos_ax)))

        cand = CameraAxisSelection(
            camera_name=str(name),
            axis_body=a_hat,
            target_quat=q_target,
            rotation_angle_rad=rot_rad,
            rotation_angle_deg=rot_deg,
            axis_angle_deg=axis_deg,
        )
        if best is None or cand.rotation_angle_rad < best.rotation_angle_rad - 1e-12:
            best = cand

    assert best is not None
    return best


def is_camera_aligned(
    direction_world: Sequence[float],
    current_quat: Sequence[float],
    camera_axes_body: Union[Mapping[str, Sequence[float]], Sequence[Sequence[float]]],
    max_angle_deg: float = 15.0,
) -> bool:
    """Return True if the best camera optical axis is within ``max_angle_deg`` of ``direction_world``."""
    sel = select_escape_camera_axis(direction_world, current_quat, camera_axes_body)
    return sel.rotation_angle_deg <= float(max_angle_deg)
