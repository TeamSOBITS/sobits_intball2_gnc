"""3D ProgressChecker no-progress duration metrics from flight telemetry."""

from __future__ import annotations

import numpy as np


def no_progress_stats(
    control,
    goal_xyz,
    mask=None,
    window_s: float = 20.0,
    min_net_dist_m: float = 0.08,
    min_angle_deg: float = 15.0,
    pause_mask=None,
) -> dict:
    """Compute continuous no-progress durations using the 3D ProgressChecker criterion.

    Progress occurs when net goal-distance decreases by at least ``min_net_dist_m``
    below the best distance seen so far (excluding backward displacement) OR when
    attitude changes by at least ``min_angle_deg`` from the reference quaternion.
    ``total_no_progress_s`` accumulates only the excess time beyond ``window_s``
    during stalled stretches.

    If ``pause_mask`` is provided (boolean array aligned with ``control["sim_time"]``),
    time steps ending in a paused/hold sample (``pause_mask[i] == True``) are excluded
    from no-progress accumulation and reported in ``paused_s``.
    """
    window_f = float(window_s)
    min_dist_f = float(min_net_dist_m)
    min_ang_f = float(min_angle_deg)
    empty = {
        "max_no_progress_s": None,
        "total_no_progress_s": 0.0,
        "exceeded_window": False,
        "window_s": window_f,
        "min_net_dist_m": min_dist_f,
        "min_angle_deg": min_ang_f,
        "paused_s": 0.0,
    }

    goal = np.asarray(goal_xyz, dtype=float).reshape(3)
    if not np.all(np.isfinite(goal)):
        return empty

    t = np.asarray(control["sim_time"], dtype=float)
    if t.size < 2:
        return empty

    pos = np.column_stack([control["x"], control["y"], control["z"]]).astype(float, copy=False)
    quat = np.column_stack([control["qx"], control["qy"], control["qz"], control["qw"]]).astype(
        float, copy=False
    )

    if pause_mask is None:
        paused = np.zeros(t.shape[0], dtype=bool)
    else:
        paused = np.asarray(pause_mask, dtype=bool)
        if paused.shape != t.shape:
            raise ValueError(
                f"pause_mask length ({paused.shape[0]}) must match sim_time length ({t.shape[0]})"
            )

    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        t = t[m]
        pos = pos[m]
        quat = quat[m]
        paused = paused[m]

    finite = np.isfinite(t) & np.all(np.isfinite(pos), axis=1)
    t = t[finite]
    pos = pos[finite]
    quat = quat[finite]
    paused = paused[finite]

    if len(t) < 2:
        return empty

    d_goal = np.linalg.norm(pos - goal[None, :], axis=1)
    best_goal_dist = float(d_goal[0])
    last_progress_t = float(t[0])

    q_ref = None
    q0 = quat[0]
    if np.all(np.isfinite(q0)):
        n0 = float(np.linalg.norm(q0))
        if n0 > 1e-9:
            q_ref = q0 / n0

    max_no_progress_s = 0.0
    total_no_progress_s = 0.0
    paused_s = 0.0

    for i in range(1, len(t)):
        ti = float(t[i])
        dt = max(0.0, ti - float(t[i - 1]))
        if paused[i]:
            paused_s += dt
            last_progress_t += dt
            continue

        dist_prog = float(d_goal[i]) <= best_goal_dist - min_dist_f

        att_prog = False
        q_i = quat[i]
        q_i_unit = None
        if np.all(np.isfinite(q_i)):
            ni = float(np.linalg.norm(q_i))
            if ni > 1e-9:
                q_i_unit = q_i / ni
                if q_ref is None:
                    q_ref = q_i_unit
                else:
                    dot = float(np.clip(abs(np.dot(q_i_unit, q_ref)), 0.0, 1.0))
                    angle_deg = float(np.degrees(2.0 * np.arccos(dot)))
                    att_prog = angle_deg >= min_ang_f

        if dist_prog or att_prog:
            best_goal_dist = min(best_goal_dist, float(d_goal[i]))
            if q_i_unit is not None:
                q_ref = q_i_unit
            last_progress_t = ti
        else:
            no_prog = max(0.0, ti - last_progress_t)
            if no_prog > max_no_progress_s:
                max_no_progress_s = no_prog
            if no_prog > window_f:
                total_no_progress_s += min(dt, no_prog - window_f)

    return {
        "max_no_progress_s": float(max_no_progress_s),
        "total_no_progress_s": float(total_no_progress_s),
        "exceeded_window": bool(max_no_progress_s > window_f),
        "window_s": window_f,
        "min_net_dist_m": min_dist_f,
        "min_angle_deg": min_ang_f,
        "paused_s": float(paused_s),
    }
