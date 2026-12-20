"""Tracking error against the setpoint: position and attitude, as RMS / max."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

HEADING_SPEED_THRESHOLD_MPS = 0.02
FOV_MAX_ANGLE_DEG = 35.0
RETREAT_MAX_SPEED_MPS = 0.05


def attitude_error_deg(quat_actual, quat_ref):
    rel = Rotation.from_quat(quat_actual) * Rotation.from_quat(quat_ref).inv()
    return np.degrees(rel.magnitude())


def heading_error_deg(
    quat_actual,
    vel,
    forward_axis=(1.0, 0.0, 0.0),
    speed_threshold_mps=HEADING_SPEED_THRESHOLD_MPS,
):
    """Angle (deg) between camera optical axis and travel velocity where speed >= threshold."""
    quat = np.asarray(quat_actual, dtype=float)
    vel_arr = np.asarray(vel, dtype=float)
    if quat.size == 0 or vel_arr.size == 0:
        return np.empty(0, dtype=float)
    speed = np.linalg.norm(vel_arr, axis=1)
    q_valid = np.linalg.norm(quat, axis=1) > 0.5
    moving = q_valid & np.isfinite(speed) & (speed >= float(speed_threshold_mps))
    if not np.any(moving):
        return np.empty(0, dtype=float)
    fwd = np.asarray(forward_axis, dtype=float).reshape(3)
    fwd_norm = float(np.linalg.norm(fwd))
    if fwd_norm > 1e-12:
        fwd = fwd / fwd_norm
    cam_world = Rotation.from_quat(quat[moving]).apply(fwd)
    v_unit = vel_arr[moving] / speed[moving, None]
    dots = np.clip(np.sum(cam_world * v_unit, axis=1), -1.0, 1.0)
    return np.degrees(np.arccos(dots))


def _estimate_velocity(t, pos):
    """Estimate velocity vectors [m/s] from (sim_time, pos) via finite differences."""
    t_arr = np.asarray(t, dtype=float)
    p_arr = np.asarray(pos, dtype=float)
    n = len(t_arr)
    vel = np.zeros((n, 3), dtype=float)
    if n < 2:
        return vel
    if n >= 3:
        dt_c = t_arr[2:] - t_arr[:-2]
        ok_c = dt_c > 1e-9
        vel[1:-1][ok_c] = (p_arr[2:][ok_c] - p_arr[:-2][ok_c]) / dt_c[ok_c, None]
    dt_0 = float(t_arr[1] - t_arr[0])
    if dt_0 > 1e-9:
        vel[0] = (p_arr[1] - p_arr[0]) / dt_0
    dt_last = float(t_arr[-1] - t_arr[-2])
    if dt_last > 1e-9:
        vel[-1] = (p_arr[-1] - p_arr[-2]) / dt_last
    return vel


def heading_tracking_errors(
    control,
    mask=None,
    forward_axis=(1.0, 0.0, 0.0),
    speed_threshold_mps=HEADING_SPEED_THRESHOLD_MPS,
    max_angle_deg=FOV_MAX_ANGLE_DEG,
):
    """Compute RMS, max, median, p95 heading error (deg) and FOV compliance over moving segments."""
    t = np.asarray(control["sim_time"], dtype=float)
    pos = np.column_stack([control["x"], control["y"], control["z"]])
    q = np.column_stack([control["qx"], control["qy"], control["qz"], control["qw"]])
    vel = _estimate_velocity(t, pos)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        q = q[m]
        vel = vel[m]
    errs = heading_error_deg(
        q,
        vel,
        forward_axis=forward_axis,
        speed_threshold_mps=speed_threshold_mps,
    )
    if errs.size == 0:
        return {
            "heading_err_rms_deg": None,
            "heading_err_max_deg": None,
            "heading_err_median_deg": None,
            "heading_err_p95_deg": None,
            "fov_aligned_fraction": None,
        }
    return {
        "heading_err_rms_deg": float(np.sqrt(np.mean(errs**2))),
        "heading_err_max_deg": float(np.max(errs)),
        "heading_err_median_deg": float(np.median(errs)),
        "heading_err_p95_deg": float(np.percentile(errs, 95)),
        "fov_aligned_fraction": float(np.mean(errs <= float(max_angle_deg))),
    }


def build_retreat_mask(sim_times, retreat_intervals):
    """Build a boolean mask over ``sim_times`` for Gatekeeper ``retreat_intervals``."""
    t = np.asarray(sim_times, dtype=float)
    mask = np.zeros(len(t), dtype=bool)
    if not retreat_intervals or len(t) == 0:
        return mask
    for item in retreat_intervals:
        if isinstance(item, dict):
            t0 = item.get("t_start", item.get("start"))
            t1 = item.get("t_end", item.get("end"))
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            t0, t1 = item[0], item[1]
        else:
            continue
        if t0 is None or t1 is None:
            continue
        try:
            t0_f = float(t0)
            t1_f = float(t1)
        except (TypeError, ValueError):
            continue
        if not (np.isfinite(t0_f) and np.isfinite(t1_f)) or t1_f < t0_f:
            continue
        mask |= (t >= t0_f) & (t <= t1_f)
    return mask


def fov_alignment_metrics(
    control,
    mask=None,
    retreat_mask=None,
    forward_axis=(1.0, 0.0, 0.0),
    speed_threshold_mps=HEADING_SPEED_THRESHOLD_MPS,
    max_angle_deg=FOV_MAX_ANGLE_DEG,
    retreat_max_speed_mps=RETREAT_MAX_SPEED_MPS,
):
    """Compute Pillar 2 FOV-alignment compliance and separate retreat exception metrics."""
    t = np.asarray(control["sim_time"], dtype=float)
    pos = np.column_stack([control["x"], control["y"], control["z"]])
    q = np.column_stack([control["qx"], control["qy"], control["qz"], control["qw"]])
    vel = _estimate_velocity(t, pos)
    n = len(t)
    valid = np.ones(n, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    retreat = np.zeros(n, dtype=bool) if retreat_mask is None else np.asarray(retreat_mask, dtype=bool)

    normal_mask = valid & (~retreat)
    errs = heading_error_deg(
        q[normal_mask],
        vel[normal_mask],
        forward_axis=forward_axis,
        speed_threshold_mps=speed_threshold_mps,
    )
    if errs.size == 0:
        normal_stats = {
            "fov_aligned_fraction": None,
            "fov_aligned_count": 0,
            "fov_moving_count": 0,
            "heading_err_median_deg": None,
            "heading_err_p95_deg": None,
            "heading_err_rms_deg": None,
            "heading_err_max_deg": None,
        }
    else:
        aligned = errs <= float(max_angle_deg)
        normal_stats = {
            "fov_aligned_fraction": float(np.mean(aligned)),
            "fov_aligned_count": int(np.sum(aligned)),
            "fov_moving_count": int(errs.size),
            "heading_err_median_deg": float(np.median(errs)),
            "heading_err_p95_deg": float(np.percentile(errs, 95)),
            "heading_err_rms_deg": float(np.sqrt(np.mean(errs**2))),
            "heading_err_max_deg": float(np.max(errs)),
        }

    retreat_valid = valid & retreat
    if not np.any(retreat_valid):
        retreat_stats = {
            "retreat_sample_count": 0,
            "retreat_speed_max_mps": None,
            "retreat_speed_violations": 0,
        }
    else:
        retreat_speeds = np.linalg.norm(vel[retreat_valid], axis=1)
        retreat_stats = {
            "retreat_sample_count": int(np.sum(retreat_valid)),
            "retreat_speed_max_mps": float(np.max(retreat_speeds)),
            "retreat_speed_violations": int(np.sum(retreat_speeds > float(retreat_max_speed_mps))),
        }

    return {**normal_stats, **retreat_stats}


def reference_attitude_step_max_deg(control, mask):
    quats = np.column_stack(
        [control["ref_qx"], control["ref_qy"], control["ref_qz"], control["ref_qw"]]
    )[mask]
    quats = quats[np.linalg.norm(quats, axis=1) > 0.5]
    if len(quats) < 2:
        return None
    dots = np.abs(np.sum(quats[1:] * quats[:-1], axis=1))
    return float(np.degrees(2.0 * np.arccos(np.clip(dots, 0.0, 1.0))).max())


def rms_max(values):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return {"rms": None, "max": None}
    return {"rms": float(np.sqrt(np.mean(values ** 2))), "max": float(np.max(values))}


def cross_track_distances(points, polyline):
    if len(polyline) == 1:
        return np.linalg.norm(points - polyline[0], axis=1)
    a, b = polyline[:-1], polyline[1:]
    ab = b - a
    length2 = np.maximum(np.sum(ab ** 2, axis=1), 1e-12)
    out = np.empty(len(points))
    for i, p in enumerate(points):
        u = np.clip(np.sum((p - a) * ab, axis=1) / length2, 0.0, 1.0)
        out[i] = np.min(np.linalg.norm(p - (a + u[:, None] * ab), axis=1))
    return out


def global_route_deviation(positions, route):
    if len(positions) == 0 or len(route) == 0:
        return {"mean": None, "max": None}
    d = cross_track_distances(np.asarray(positions, dtype=float), np.asarray(route, dtype=float))
    return {"mean": float(d.mean()), "max": float(d.max())}


def tracking_errors(control, mask=None, path_ends=None):
    pos = np.column_stack([control["x"], control["y"], control["z"]])
    ref = np.column_stack([control["ref_x"], control["ref_y"], control["ref_z"]])
    q = np.column_stack([control["qx"], control["qy"], control["qz"], control["qw"]])
    qref = np.column_stack([control["ref_qx"], control["ref_qy"], control["ref_qz"], control["ref_qw"]])
    has_setpoint = np.linalg.norm(qref, axis=1) > 0.5
    valid = has_setpoint & mask if mask is not None else has_setpoint
    if not valid.any():
        return {
            "position_cross_track_m": rms_max([]),
            "setpoint_distance_m": rms_max([]),
            "attitude_deg": rms_max([]),
        }
    polyline = ref[has_setpoint]
    if path_ends is not None:
        polyline = np.vstack(
            [np.asarray(path_ends[0], dtype=float), polyline, np.asarray(path_ends[1], dtype=float)]
        )
    keep = np.concatenate([[True], np.linalg.norm(np.diff(polyline, axis=0), axis=1) > 1e-6])
    return {
        "position_cross_track_m": rms_max(cross_track_distances(pos[valid], polyline[keep])),
        "setpoint_distance_m": rms_max(np.linalg.norm(pos[valid] - ref[valid], axis=1)),
        "attitude_deg": rms_max(attitude_error_deg(q[valid], qref[valid])),
    }
