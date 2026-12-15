"""Fan saturation split by flight phase: accel, cruise, avoidance, decel."""

from __future__ import annotations

import numpy as np

from eval.gazebo.metrics import trajectory

CRUISE_SPEED_FRACTION = 0.9
AVOID_RANGE_M = 0.6
PHASES = ("accel", "cruise", "avoidance", "decel")


def phase_labels(speed, human_distance, commanded_speed):
    clean_speed = np.nan_to_num(speed, nan=0.0)
    labels = np.full(len(clean_speed), "cruise", dtype=object)
    if len(clean_speed) > 0:
        cruising = clean_speed >= CRUISE_SPEED_FRACTION * commanded_speed
        if not cruising.any():
            peak = float(np.max(clean_speed))
            if peak > 0.0:
                cruising = clean_speed >= CRUISE_SPEED_FRACTION * peak
        if cruising.any():
            first, last = np.nonzero(cruising)[0][[0, -1]]
            labels[:first] = "accel"
            labels[last + 1 :] = "decel"
        else:
            labels[:] = "accel"
    if human_distance is not None:
        hd = np.nan_to_num(human_distance, nan=np.inf)
        labels[hd < AVOID_RANGE_M] = "avoidance"
    return labels


def saturation_by_phase(control, depart, end, labels, n_fans=8):
    if depart is None:
        return {
            p: {"time_s": None, "saturated_fraction": None, "saturated_longest_s": None}
            for p in PHASES
        }
    duty = np.column_stack([control["duty%d" % i] for i in range(n_fans)])[depart : end + 1]
    t = control["sim_time"][depart : end + 1]
    keep = ~trajectory.duty_dropouts(duty)
    duty, t, labels = duty[keep], t[keep], labels[keep]
    saturated = (duty >= trajectory.DUTY_SATURATION).any(axis=1)
    out = {}
    for phase in PHASES:
        idx = np.nonzero(labels == phase)[0]
        if idx.size == 0:
            out[phase] = {"time_s": 0.0, "saturated_fraction": None, "saturated_longest_s": 0.0}
            continue
        longest, run_start = 0.0, None
        for k, i in enumerate(idx):
            flag = saturated[i]
            if flag and run_start is None:
                run_start = i
            if run_start is not None and (not flag or k == len(idx) - 1):
                longest = max(longest, float(t[i] - t[run_start]))
                run_start = None
        out[phase] = {
            "time_s": float(t[idx[-1]] - t[idx[0]]) if idx.size > 1 else 0.0,
            "saturated_fraction": float(saturated[idx].mean()),
            "saturated_longest_s": longest,
        }
    return out
