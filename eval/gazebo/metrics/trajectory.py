"""Departure / arrival, travel time, path length, speed and fan duty from control.csv."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

DEPART_DISTANCE_M = 0.02
SPEED_WINDOW_S = 0.5
DUTY_SATURATION = 0.989
SPEED_LIMIT_TOLERANCE = 1.05


def positions(control):
    return np.column_stack([control["x"], control["y"], control["z"]])


def depart_arrive_indices(control, start_xyz, goal_xyz, goal_tol_m):
    """(depart, arrive) sample indices; arrive is None if the goal is never reached."""
    pos = positions(control)
    left = np.nonzero(np.linalg.norm(pos - np.asarray(start_xyz), axis=1) > DEPART_DISTANCE_M)[0]
    if left.size == 0:
        return None, None
    depart = int(left[0])
    near = np.nonzero(np.linalg.norm(pos[depart:] - np.asarray(goal_xyz), axis=1) <= goal_tol_m)[0]
    return depart, (depart + int(near[0]) if near.size else None)


def speeds(control):
    """Speed [m/s] per sample from position differences over at least SPEED_WINDOW_S."""
    t = control["sim_time"]
    pos = positions(control)
    out = np.full(len(t), np.nan)
    for i in range(len(t)):
        j = int(np.searchsorted(t, t[i] - SPEED_WINDOW_S, side="right")) - 1
        if j >= 0:
            out[i] = np.linalg.norm(pos[i] - pos[j]) / (t[i] - t[j])
    return out


def motion_stats(control, depart, arrive):
    if depart is None:
        return {
            "travel_time_s": None,
            "path_length_m": None,
            "speed_max_mps": None,
            "speed_mean_mps": None,
        }
    end = arrive if arrive is not None else len(control["sim_time"]) - 1
    pos = positions(control)[depart : end + 1]
    v = speeds(control)[depart : end + 1]
    return {
        "travel_time_s": float(control["sim_time"][end] - control["sim_time"][depart])
        if arrive is not None
        else None,
        "path_length_m": float(np.sum(np.linalg.norm(np.diff(pos, axis=0), axis=1))),
        "speed_max_mps": float(np.nanmax(v)) if np.isfinite(v).any() else None,
        "speed_mean_mps": float(np.nanmean(v)) if np.isfinite(v).any() else None,
    }


def speed_overrun(times, speed, commanded_speed, tolerance=SPEED_LIMIT_TOLERANCE):
    over = np.nan_to_num(speed) > tolerance * commanded_speed
    dt = np.append(np.diff(times), 0.0)
    return {
        "limit_mps": float(tolerance * commanded_speed),
        "time_over_s": float(dt[over].sum()),
        "peak_mps": float(np.nanmax(speed)) if np.isfinite(speed).any() else None,
    }


def duty_dropouts(duty):
    zero = duty.max(axis=1) == 0.0
    mask = np.zeros(len(zero), dtype=bool)
    mask[1:-1] = zero[1:-1] & ~zero[:-2] & ~zero[2:]
    return mask


def duty_stats(control, depart, end, n_fans=8):
    if depart is None:
        return {
            "mean": None,
            "max": None,
            "saturated_fraction": None,
            "saturated_fans_mean": None,
            "saturated_fans_max": None,
            "saturated_longest_s": None,
            "zero_dropouts": None,
        }
    duty = np.column_stack([control["duty%d" % i] for i in range(n_fans)])[depart : end + 1]
    t = control["sim_time"][depart : end + 1]
    dropouts = duty_dropouts(duty)
    duty, t = duty[~dropouts], t[~dropouts]
    if len(duty) == 0:
        return {
            "mean": None,
            "max": None,
            "saturated_fraction": None,
            "saturated_fans_mean": None,
            "saturated_fans_max": None,
            "saturated_longest_s": None,
            "zero_dropouts": int(dropouts.sum()),
        }
    saturated = duty >= DUTY_SATURATION
    count = saturated.sum(axis=1)
    any_sat = count > 0
    longest, run_start = 0.0, None
    for i, flag in enumerate(any_sat):
        if flag and run_start is None:
            run_start = i
        if run_start is not None and (not flag or i == len(any_sat) - 1):
            longest = max(longest, float(t[i] - t[run_start]))
            run_start = None
    return {
        "mean": float(duty.mean()),
        "max": float(duty.max()),
        "saturated_fraction": float(np.mean(any_sat)),
        "saturated_fans_mean": float(count[any_sat].mean()) if any_sat.any() else 0.0,
        "saturated_fans_max": int(count.max()),
        "saturated_longest_s": longest,
        "zero_dropouts": int(dropouts.sum()),
    }


def sampling_gaps(control, gap_s=0.1):
    dt = np.diff(control["sim_time"])
    return {"gaps": int(np.sum(dt > gap_s)), "max_gap_s": float(dt.max()) if len(dt) else None}


def truth_control(control, world):
    """Replace x, y, z with vehicle position from model_states in the ISS frame."""
    t = control["sim_time"]
    if len(world["sim_time"]) == 0 or len(t) == 0:
        return dict(control)
    ib2 = np.column_stack([world["ib2_x"], world["ib2_y"], world["ib2_z"]])
    iss = np.column_stack([world["iss_x"], world["iss_y"], world["iss_z"]])
    iss_q = np.column_stack([world["iss_qx"], world["iss_qy"], world["iss_qz"], world["iss_qw"]])
    pos = Rotation.from_quat(iss_q).inv().apply(ib2 - iss)
    x, y, z = (np.interp(t, world["sim_time"], pos[:, i]) for i in range(3))
    return {**control, "x": x, "y": y, "z": z}
