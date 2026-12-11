"""Tracking error against the setpoint: position and attitude, as RMS / max."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def attitude_error_deg(quat_actual, quat_ref):
    rel = Rotation.from_quat(quat_actual) * Rotation.from_quat(quat_ref).inv()
    return np.degrees(rel.magnitude())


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
