"""Closed-loop flight and look_at evaluation metrics reusing upstream GNC evaluators."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from sobits_intball2_gnc.common.dynamics.wrench_envelope import wrench_usage
from sobits_intball2_gnc.guidance.evaluation.look_at_metrics import evaluate_look_at

from eval.headless.core.esdf import JemEsdf
from eval.headless.core.human_mesh import HumanObstacle
from eval.headless.core.defaults import GncDefaults


INTBALL2_RADIUS_M = 0.10
HEADING_SPEED_THRESHOLD_MPS = 0.02
DEPART_DISTANCE_M = 0.02  # Matches eval/gazebo/metrics/trajectory.py:DEPART_DISTANCE_M
GOAL_TOLERANCE_M = 0.05  # Matches eval/gazebo/metrics/summary.py:GOAL_TOLERANCE_M
DUTY_SATURATION = 0.989  # Matches eval/gazebo/metrics/trajectory.py:DUTY_SATURATION


def _longest_false_run_s(t: np.ndarray, mask: np.ndarray) -> float:
    """Compute the longest continuous duration (s) where ``mask`` is False."""
    if t.size < 2 or mask.size == 0:
        return 0.0
    dt = np.diff(t)
    dt_med = float(np.median(dt)) if dt.size > 0 else 0.0
    longest = 0.0
    current = 0.0
    for i in range(mask.size):
        if not bool(mask[i]):
            step_dt = float(dt[i]) if i < dt.size else dt_med
            current += step_dt
            if current > longest:
                longest = current
        else:
            current = 0.0
    return float(longest)


def _quat_angle_error_deg(q: np.ndarray, q_des: np.ndarray) -> np.ndarray:
    """Geodesic rotation error (deg) between unit quaternions [x, y, z, w]."""
    q_n = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    qd_n = q_des / np.maximum(np.linalg.norm(q_des, axis=1, keepdims=True), 1e-12)
    dots = np.clip(np.abs(np.sum(q_n * qd_n, axis=1)), 0.0, 1.0)
    return np.degrees(2.0 * np.arccos(dots))


def _rotate_vec_by_quat(quat: np.ndarray, vec: Sequence[float]) -> np.ndarray:
    """Rotate a 3D unit vector by unit quaternions ``quat`` shaped ``(N, 4)`` in [x, y, z, w]."""
    q = np.asarray(quat, dtype=np.float64)
    q_n = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    v = np.asarray(vec, dtype=np.float64).reshape(3)
    v_norm = float(np.linalg.norm(v))
    if v_norm > 1e-12:
        v = v / v_norm
    qv = q_n[:, :3]
    qw = q_n[:, 3:4]
    t = 2.0 * np.cross(qv, v[None, :])
    return v[None, :] + qw * t + np.cross(qv, t)


def compute_heading_error_deg(
    quat: np.ndarray,
    vel: np.ndarray,
    *,
    forward_axis: Sequence[float] = (1.0, 0.0, 0.0),
    speed_threshold_mps: float = HEADING_SPEED_THRESHOLD_MPS,
) -> np.ndarray:
    """Angle (deg) between camera optical axis and travel velocity where speed >= threshold."""
    quat_arr = np.asarray(quat, dtype=np.float64)
    vel_arr = np.asarray(vel, dtype=np.float64)
    if quat_arr.size == 0 or vel_arr.size == 0:
        return np.empty(0, dtype=np.float64)
    speed = np.linalg.norm(vel_arr, axis=1)
    moving = np.isfinite(speed) & (speed >= float(speed_threshold_mps))
    if not np.any(moving):
        return np.empty(0, dtype=np.float64)
    cam_world = _rotate_vec_by_quat(quat_arr[moving], forward_axis)
    v_unit = vel_arr[moving] / speed[moving, None]
    dots = np.clip(np.sum(cam_world * v_unit, axis=1), -1.0, 1.0)
    return np.degrees(np.arccos(dots))


def compute_heading_metrics(
    *,
    quat: np.ndarray,
    vel: np.ndarray,
    forward_axis: Sequence[float] = (1.0, 0.0, 0.0),
    speed_threshold_mps: float = HEADING_SPEED_THRESHOLD_MPS,
) -> dict[str, float | None]:
    """Compute RMS and max heading error (deg) over moving segments (speed >= threshold)."""
    errs = compute_heading_error_deg(
        quat,
        vel,
        forward_axis=forward_axis,
        speed_threshold_mps=speed_threshold_mps,
    )
    if errs.size == 0:
        return {
            "heading_err_rms_deg": None,
            "heading_err_max_deg": None,
        }
    return {
        "heading_err_rms_deg": float(np.sqrt(np.mean(errs**2))),
        "heading_err_max_deg": float(np.max(errs)),
    }


def compute_look_at_metrics(
    *,
    t: np.ndarray,
    pos: np.ndarray,
    quat: np.ndarray,
    q_des: np.ndarray,
    omega: np.ndarray,
    torque_body_cmd: np.ndarray,
    target_pos: np.ndarray,
    ssot: GncDefaults,
    esdf: JemEsdf | None = None,
    obstacles: Sequence[HumanObstacle] = (),
) -> dict[str, float]:
    """Compute full look_at pointing, attitude tracking, actuator, and LOS metrics.

    Reuses ``sobits_intball2_gnc.guidance.evaluation.look_at_metrics.evaluate_look_at``
    and augments it with RMS pointing error, longest FOV drop duration, attitude
    error percentiles, angular rate violation fraction, torque saturation fraction,
    LOS occlusion fraction, and visible-in-FOV ratio.
    """
    n = int(t.size)
    if n == 0:
        return {}

    target_arr = np.asarray(target_pos, dtype=np.float64)
    if target_arr.ndim == 1:
        target_seq = np.broadcast_to(target_arr.reshape(1, 3), (n, 3)).copy()
    else:
        target_seq = target_arr.reshape(n, 3)

    base = evaluate_look_at(
        t,
        pos,
        quat,
        target_seq,
        camera=ssot.main_camera.name,
        camera_forward_axis=ssot.main_camera.forward_axis,
        half_fov_deg=ssot.main_camera.half_fov_deg,
    )
    summary = base["summary"]
    theta_err = np.asarray(base["theta_err_deg"], dtype=np.float64)
    in_fov = np.asarray(base["in_fov"], dtype=bool)
    valid = np.isfinite(theta_err)

    theta_rms = (
        float(np.sqrt(np.mean(theta_err[valid] ** 2))) if np.any(valid) else float("nan")
    )
    fov_drop_longest_s = _longest_false_run_s(t, in_fov)

    att_err_deg = _quat_angle_error_deg(quat, q_des)
    att_rms = float(np.sqrt(np.mean(att_err_deg**2)))
    att_p95 = float(np.percentile(att_err_deg, 95))
    att_max = float(np.max(att_err_deg))

    omega_deg = np.degrees(np.linalg.norm(omega, axis=1))
    omega_viol_frac = float(np.mean(omega_deg > ssot.max_angular_rate_deg))

    tau_sat_frac = float(
        np.mean(np.any(np.abs(torque_body_cmd) >= 0.99 * ssot.max_torque_nm, axis=1))
    )

    # Line-of-sight occlusion against static JEM walls and human obstacle meshes
    occluded = np.zeros(n, dtype=bool)
    if esdf is not None or obstacles:
        for i in range(n):
            p0 = pos[i]
            p1 = target_seq[i]
            occ = False
            if esdf is not None and esdf.is_segment_occluded(p0, p1):
                occ = True
            if not occ and obstacles:
                ti = float(t[i])
                for obs in obstacles:
                    if obs.segment_intersects(p0, p1, t=ti, robot_pos=p0):
                        occ = True
                        break
            occluded[i] = occ

    los_occluded_frac = float(np.mean(occluded))
    visible = ~occluded
    if np.any(visible):
        visible_in_fov_ratio = float(np.mean(in_fov[visible]))
    else:
        visible_in_fov_ratio = 0.0

    def _opt_float(v: Any) -> float:
        return float("nan") if v is None else float(v)

    return {
        "theta_err_mean_deg": _opt_float(summary["theta_err_mean_deg"]),
        "theta_err_median_deg": _opt_float(summary["theta_err_median_deg"]),
        "theta_err_p95_deg": _opt_float(summary["theta_err_p95_deg"]),
        "theta_err_max_deg": _opt_float(summary["theta_err_max_deg"]),
        "theta_err_rms_deg": theta_rms,
        "fov_ratio": _opt_float(summary["fov_ratio"]),
        "fov_drop_count": int(summary["fov_drop_count"]),
        "fov_drop_longest_s": fov_drop_longest_s,
        "att_err_rms_deg": att_rms,
        "att_err_p95_deg": att_p95,
        "att_err_max_deg": att_max,
        "omega_limit_violation_frac": omega_viol_frac,
        "torque_saturation_frac": tau_sat_frac,
        "los_occluded_frac": los_occluded_frac,
        "visible_in_fov_ratio": visible_in_fov_ratio,
    }


def compute_trial_metrics(
    *,
    t: np.ndarray,
    pos: np.ndarray,
    vel: np.ndarray,
    quat: np.ndarray,
    omega: np.ndarray,
    pos_des: np.ndarray,
    q_des: np.ndarray,
    force_body_cmd: np.ndarray,
    torque_body_cmd: np.ndarray,
    duties: np.ndarray,
    goal: np.ndarray,
    ssot: GncDefaults,
    esdf: JemEsdf,
    obstacles: Sequence[HumanObstacle],
    arrival_tol_m: float = 0.25,
    arrival_vel_tol_mps: float = 0.05,
    start: np.ndarray | None = None,
    depart_distance_m: float = DEPART_DISTANCE_M,
    solve_times_ms: Sequence[float] = (),
    adopted_solve_times_ms: Sequence[float] = (),
    plan_lags_ms: Sequence[float] = (),
    replan_count: int = 0,
    replan_failures: int = 0,
    attitude_mode: str = "face_travel",
    look_at_target: np.ndarray | None = None,
    motion_start_s: float | None = None,
    force_body_act: np.ndarray | None = None,
    torque_body_act: np.ndarray | None = None,
    proj_alpha_lt1_count: int = 0,
    proj_step_count: int = 0,
    n_relaxed_total: int = 0,
    n_relaxed_by_layer: dict[str, int] | None = None,
    wall_gate_blocked: int = 0,
    wall_gate_total: int = 0,
    emergency_brake_dwell_s: float = 0.0,
    gatekeeper_emergency_brake_dwell_s: float = 0.0,
    backup_stop_dwell_s: float = 0.0,
    yield_dwell_s: float = 0.0,
    safe_hold_dwell_s: float = 0.0,
    gk_final_state: str | None = None,
    gk_transition_count: int = 0,
) -> dict[str, Any]:
    """Compute comprehensive closed-loop metrics for a single evaluation trial.

    Travel, tracking, heading, speed, wrench, fan-duty and ``look_at`` metrics cover the flight
    window of eval/gazebo/metrics/summary.py: from more than ``depart_distance_m`` off the start to
    within ``GOAL_TOLERANCE_M`` of the goal (or the last sample if never reached). A vehicle that
    never departs has no window, so all samples are used. ``motion_start_s`` (same clock as ``t``)
    is when the trajectory starts: drift during the pre-alignment turn is not a departure.
    Collision, clearance and arrival always cover the whole trial.
    """
    n = int(t.size)
    if n == 0:
        return {"arrived": False, "success": False, "error": "empty_trajectory"}

    goal_arr = np.asarray(goal, dtype=np.float64).reshape(3)
    dist_goal = np.linalg.norm(pos - goal_arr[None, :], axis=1)
    speed = np.linalg.norm(vel, axis=1)

    final_dist = float(dist_goal[-1])
    final_speed = float(speed[-1])
    arrived = bool(final_dist <= arrival_tol_m and final_speed <= arrival_vel_tol_mps)
    flight_time_s = float(t[-1] - t[0])

    # Path length (full trial)
    diffs = np.diff(pos, axis=0)
    path_length_m = float(np.sum(np.linalg.norm(diffs, axis=1))) if diffs.shape[0] > 0 else 0.0

    # Gazebo flight window (eval/gazebo/metrics/trajectory.py:depart_arrive_indices):
    # depart = first sample > depart_distance_m from start;
    # arrive = first sample >= depart within GOAL_TOLERANCE_M of goal (excludes align_at_arrival).
    start_arr = np.asarray(pos[0] if start is None else start, dtype=np.float64).reshape(3)
    left = np.linalg.norm(pos - start_arr[None, :], axis=1) > float(depart_distance_m)
    if motion_start_s is not None:
        left &= t >= motion_start_s - 1e-9
    left_idx = np.nonzero(left)[0]
    flight = slice(0, n)
    if left_idx.size == 0:
        travel_time_s: float | None = None
        travel_path_length_m: float | None = None
    else:
        depart_idx = int(left_idx[0])
        near_idx = np.nonzero(dist_goal[depart_idx:] <= GOAL_TOLERANCE_M)[0]
        if near_idx.size > 0:
            arrive_idx = depart_idx + int(near_idx[0])
            travel_time_s = float(t[arrive_idx] - t[depart_idx])
            seg_end = arrive_idx
        else:
            travel_time_s = None
            seg_end = n - 1
        flight = slice(depart_idx, seg_end + 1)
        travel_diffs = np.diff(pos[flight], axis=0)
        travel_path_length_m = (
            float(np.sum(np.linalg.norm(travel_diffs, axis=1)))
            if travel_diffs.shape[0] > 0
            else 0.0
        )

    # Wall clearance (surface clearance = ESDF - robot radius)
    wall_dists = esdf.query_batch(pos) - INTBALL2_RADIUS_M
    min_wall_clearance_m = float(np.min(wall_dists))
    wall_collision = bool(min_wall_clearance_m < 0.0)

    # Human obstacle clearance
    if obstacles:
        min_human = float("inf")
        for i in range(n):
            ti = float(t[i])
            pi = pos[i]
            for obs in obstacles:
                d = obs.min_distance(pi, t=ti, robot_pos=pi) - INTBALL2_RADIUS_M
                if d < min_human:
                    min_human = d
        min_human_clearance_m = float(min_human)
        human_collision = bool(min_human_clearance_m < 0.0)
    else:
        min_human_clearance_m = float("inf")
        human_collision = False

    collision = wall_collision or human_collision
    success = bool(arrived and not collision)

    # Tracking error
    track_err = np.linalg.norm(pos[flight] - pos_des[flight], axis=1)
    track_err_rms_m = float(np.sqrt(np.mean(track_err**2)))
    track_err_max_m = float(np.max(track_err))

    # Attitude tracking error (actual quat vs desired q_des)
    att_err_deg = _quat_angle_error_deg(quat[flight], q_des[flight])
    att_err_rms_deg = float(np.sqrt(np.mean(att_err_deg**2)))
    att_err_max_deg = float(np.max(att_err_deg))

    # Heading error (camera optical axis vs travel velocity on moving segments) in face_travel mode
    if attitude_mode == "face_travel":
        heading_metrics = compute_heading_metrics(
            quat=quat[flight],
            vel=vel[flight],
            forward_axis=ssot.main_camera.forward_axis,
        )
    else:
        heading_metrics = {
            "heading_err_rms_deg": None,
            "heading_err_max_deg": None,
        }

    # Wrench envelope usage via upstream wrench_usage
    wrenches = np.hstack([force_body_cmd, torque_body_cmd])[flight]
    usages = np.array(
        [float(wrench_usage(ssot.wrench_H, ssot.wrench_g, w)) for w in wrenches],
        dtype=np.float64,
    )
    wrench_usage_max = float(np.max(usages))
    wrench_usage_p95 = float(np.percentile(usages, 95))

    # Actual (achieved) wrench envelope usage against unshrunk physical envelope
    if force_body_act is not None and torque_body_act is not None and len(force_body_act) > 0:
        wrenches_act = np.hstack([force_body_act, torque_body_act])[flight]
        usages_act = np.array(
            [float(wrench_usage(ssot.wrench_H, ssot.wrench_g, w)) for w in wrenches_act],
            dtype=np.float64,
        )
        actual_wrench_usage_max: float | None = float(np.max(usages_act))
        actual_wrench_usage_p95: float | None = float(np.percentile(usages_act, 95))
    else:
        actual_wrench_usage_max = None
        actual_wrench_usage_p95 = None

    proj_alpha_lt1_rate = (
        float(proj_alpha_lt1_count) / float(proj_step_count)
        if proj_step_count > 0
        else 0.0
    )
    wall_gate_block_rate = (
        float(wall_gate_blocked) / float(wall_gate_total)
        if wall_gate_total > 0
        else None
    )

    # Fan duty summary, saturation & zero-duty dropouts
    duties_arr = np.asarray(duties, dtype=np.float64)[flight]
    if duties_arr.ndim == 2 and duties_arr.size > 0:
        fan_duty_mean = float(np.mean(duties_arr))
        fan_sat_frac = float(np.mean(np.any(duties_arr >= DUTY_SATURATION, axis=1)))
        # Exclude the initial pre-control zero sample at t=0 (recorded before first ctl.step()).
        if (
            duties_arr.shape[0] >= 1
            and np.isclose(t[flight][0], 0.0)
            and np.all(np.abs(duties_arr[0]) <= 1e-9)
        ):
            dropout_duties = duties_arr[1:]
        else:
            dropout_duties = duties_arr
        zero_dropouts = int(np.sum(np.all(np.abs(dropout_duties) <= 1e-9, axis=1)))
    else:
        fan_duty_mean = 0.0
        fan_sat_frac = 0.0
        zero_dropouts = 0
    max_speed_mps = float(np.max(speed[flight]))
    speed_viol_frac = float(np.mean(speed[flight] > ssot.max_vel_mps + 0.01))

    # Solve timing & effective plan adoption lag
    st = np.asarray(list(solve_times_ms), dtype=np.float64)
    solve_mean_ms = float(np.mean(st)) if st.size > 0 else 0.0
    solve_p95_ms = float(np.percentile(st, 95)) if st.size > 0 else 0.0
    solve_max_ms = float(np.max(st)) if st.size > 0 else 0.0

    ast = np.asarray(list(adopted_solve_times_ms), dtype=np.float64)
    adopted_solve_mean_ms = float(np.mean(ast)) if ast.size > 0 else 0.0
    adopted_solve_p95_ms = float(np.percentile(ast, 95)) if ast.size > 0 else 0.0
    adopted_solve_max_ms = float(np.max(ast)) if ast.size > 0 else 0.0

    pl = np.asarray(list(plan_lags_ms), dtype=np.float64)
    plan_lag_mean_ms = float(np.mean(pl)) if pl.size > 0 else 0.0
    plan_lag_p95_ms = float(np.percentile(pl, 95)) if pl.size > 0 else 0.0
    plan_lag_max_ms = float(np.max(pl)) if pl.size > 0 else 0.0

    gk_state_norm = str(gk_final_state) if gk_final_state else None
    result: dict[str, Any] = {
        "arrived": arrived,
        "collision": collision,
        "wall_collision": wall_collision,
        "human_collision": human_collision,
        "success": success,
        "flight_time_s": flight_time_s,
        "travel_time_s": travel_time_s,
        "path_length_m": path_length_m,
        "travel_path_length_m": travel_path_length_m,
        "final_dist_m": final_dist,
        "final_speed_mps": final_speed,
        "min_wall_clearance_m": min_wall_clearance_m,
        "min_human_clearance_m": (
            None if not np.isfinite(min_human_clearance_m) else min_human_clearance_m
        ),
        "track_err_rms_m": track_err_rms_m,
        "track_err_max_m": track_err_max_m,
        "att_err_rms_deg": att_err_rms_deg,
        "att_err_max_deg": att_err_max_deg,
        "heading_err_rms_deg": heading_metrics["heading_err_rms_deg"],
        "heading_err_max_deg": heading_metrics["heading_err_max_deg"],
        "max_speed_mps": max_speed_mps,
        "speed_violation_frac": speed_viol_frac,
        "wrench_usage_p95": wrench_usage_p95,
        "wrench_usage_max": wrench_usage_max,
        "actual_wrench_usage_p95": actual_wrench_usage_p95,
        "actual_wrench_usage_max": actual_wrench_usage_max,
        "proj_alpha_lt1_count": int(proj_alpha_lt1_count),
        "proj_alpha_lt1_rate": proj_alpha_lt1_rate,
        "n_relaxed_total": int(n_relaxed_total),
        "n_relaxed_by_layer": dict(n_relaxed_by_layer or {}),
        "wall_gate_blocked": int(wall_gate_blocked),
        "wall_gate_total": int(wall_gate_total),
        "wall_gate_block_rate": wall_gate_block_rate,
        "emergency_brake_dwell_s": float(emergency_brake_dwell_s),
        "gatekeeper_emergency_brake_dwell_s": float(gatekeeper_emergency_brake_dwell_s),
        "backup_stop_dwell_s": float(backup_stop_dwell_s),
        "yield_dwell_s": float(yield_dwell_s),
        "safe_hold_dwell_s": float(safe_hold_dwell_s),
        "gk_final_state": gk_state_norm,
        "gk_transition_count": int(gk_transition_count),
        "gatekeeper": {
            "final_state": gk_state_norm,
            "transition_count": int(gk_transition_count),
            "safe_hold_dwell_s": float(safe_hold_dwell_s),
            "backup_stop_dwell_s": float(backup_stop_dwell_s),
            "yield_dwell_s": float(yield_dwell_s),
            "gatekeeper_emergency_brake_dwell_s": float(gatekeeper_emergency_brake_dwell_s),
        },
        "fan_duty_mean": fan_duty_mean,
        "fan_saturation_frac": fan_sat_frac,
        "zero_dropouts": zero_dropouts,
        "solve_mean_ms": solve_mean_ms,
        "solve_p95_ms": solve_p95_ms,
        "solve_max_ms": solve_max_ms,
        "adopted_solve_mean_ms": adopted_solve_mean_ms,
        "adopted_solve_p95_ms": adopted_solve_p95_ms,
        "adopted_solve_max_ms": adopted_solve_max_ms,
        "plan_lag_mean_ms": plan_lag_mean_ms,
        "plan_lag_p95_ms": plan_lag_p95_ms,
        "plan_lag_max_ms": plan_lag_max_ms,
        "replan_count": int(replan_count),
        "replan_failures": int(replan_failures),
        "replan_failed": int(replan_failures),
        "attitude_mode": attitude_mode,
    }

    if attitude_mode == "look_at" and look_at_target is not None:
        result["look_at"] = compute_look_at_metrics(
            t=t[flight],
            pos=pos[flight],
            quat=quat[flight],
            q_des=q_des[flight],
            omega=omega[flight],
            torque_body_cmd=torque_body_cmd[flight],
            target_pos=look_at_target,
            ssot=ssot,
            esdf=esdf,
            obstacles=obstacles,
        )

    return result
