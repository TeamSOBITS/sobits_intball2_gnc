"""Per-trial summary.json (and distance_timeseries.csv) from a trial directory."""

from __future__ import annotations

import csv
import json
import os

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from eval.gazebo.core.capabilities import get_cpp_capabilities
from eval.gazebo.metrics import (
    clearance,
    direct_force,
    look_at,
    mesh_distance as md,
    phases,
    tracking,
    trajectory,
    wrench_usage,
)
from eval.gazebo.recording import schema
from eval.gazebo.recording.csv_writer import (
    load_direct_force_csv,
    load_humans_csv,
    load_numeric_csv,
)
from eval.gazebo.recording.log_scan import (
    parse_latched_options,
    parse_replans,
    parse_runtime_diagnostics,
    scan_log,
)

GOAL_TOLERANCE_M = 0.05
CONTACT_TOLERANCE_M = 0.001
INTERP_CONTACT_CHECK_M = 0.05
INTERP_SUBSTEP_M = 0.001


def is_collision(min_wall, min_human):
    return (min_wall is not None and min_wall <= CONTACT_TOLERANCE_M) or (
        min_human is not None and min_human <= CONTACT_TOLERANCE_M
    )


def _first_sample_contact_time(t, d, mask):
    if len(t) == 0 or len(d) == 0:
        return None
    hits = np.flatnonzero(mask & (d <= CONTACT_TOLERANCE_M))
    if len(hits) == 0:
        return None
    return float(np.min(t[hits]))


def reference_end_error(control, goal_xyz):
    ref = np.column_stack([control["ref_x"], control["ref_y"], control["ref_z"]])
    set_rows = np.flatnonzero(np.any(ref != 0.0, axis=1))
    if len(set_rows) == 0:
        return None
    return float(np.linalg.norm(ref[set_rows[-1]] - np.asarray(goal_xyz, dtype=float)))


def _flight_window(trial, control, truth):
    depart, arrive = trajectory.depart_arrive_indices(
        control, trial["start_xyz"], trial["goal_xyz"], GOAL_TOLERANCE_M
    )
    end = arrive if arrive is not None else len(control["sim_time"]) - 1
    mask = np.zeros(len(control["sim_time"]), dtype=bool)
    if depart is not None:
        mask[depart : end + 1] = True
    return depart, arrive, mask


def _world_flight_mask(t, control, mask):
    if not mask.any() or len(t) == 0:
        return np.zeros(len(t), dtype=bool)
    flight_t = control["sim_time"][mask]
    return (t >= flight_t[0]) & (t <= flight_t[-1])


def _interp_poses(p0, q0, p1, q1, alphas):
    p0_arr = np.asarray(p0, dtype=float)
    p1_arr = np.asarray(p1, dtype=float)
    q0_arr = np.asarray(q0, dtype=float)
    q1_arr = np.asarray(q1, dtype=float)
    if np.allclose(q0_arr, q1_arr) or np.allclose(q0_arr, -q1_arr):
        quats = np.repeat(q0_arr[None, :], len(alphas), axis=0)
    else:
        slerp = Slerp([0.0, 1.0], Rotation.from_quat([q0_arr, q1_arr]))
        quats = slerp(alphas).as_quat()
    positions = (1.0 - alphas[:, None]) * p0_arr[None, :] + alphas[:, None] * p1_arr[None, :]
    return positions, quats


def _refine_closest_with_interpolation(
    t,
    d,
    inflight,
    world,
    obs_model_fn,
    obs_pose_pair_fn,
    mesh_dir=None,
    threshold_m=INTERP_CONTACT_CHECK_M,
    first_contact_out=None,
):
    best = clearance.closest_approach(t[inflight], d[inflight])
    if first_contact_out is not None:
        raw_t = _first_sample_contact_time(t, d, inflight)
        if raw_t is not None:
            first_contact_out.append(raw_t)
    if best["distance_m"] is None or len(t) < 2:
        return best
    pairs = [
        i
        for i in range(len(t) - 1)
        if inflight[i] and inflight[i + 1] and min(d[i], d[i + 1]) <= threshold_m
    ]
    if not pairs:
        return best

    try:
        ib2 = md.load_bvh(os.path.join(mesh_dir or md.mesh_root(), md.IB2_MESH))
        obs_model = obs_model_fn()
    except (FileNotFoundError, ImportError, OSError):
        return best
    except Exception as exc:
        if type(exc).__name__ == "PackageNotFoundError":
            return best
        raise
    best_d = best["distance_m"]
    best_t = best["sim_time"]
    for i in pairs:
        p0, q0 = clearance._pose(world, "ib2_", i)
        p1, q1 = clearance._pose(world, "ib2_", i + 1)
        step = float(np.linalg.norm(np.asarray(p1) - np.asarray(p0)))
        n_sub = max(4, min(50, int(np.ceil(step / INTERP_SUBSTEP_M))))
        alphas = np.linspace(0.0, 1.0, n_sub + 2)[1:-1]
        ib2_pos, ib2_quat = _interp_poses(p0, q0, p1, q1, alphas)
        obs_poses = obs_pose_pair_fn(i, alphas)
        for k, alpha in enumerate(alphas):
            d_sub = md.mesh_distance(ib2, (ib2_pos[k], ib2_quat[k]), obs_model, obs_poses[k])
            sub_t = float((1.0 - alpha) * t[i] + alpha * t[i + 1])
            if first_contact_out is not None and d_sub <= CONTACT_TOLERANCE_M:
                first_contact_out.append(sub_t)
            if d_sub < best_d:
                best_d = float(d_sub)
                best_t = sub_t
    return {"distance_m": best_d, "sim_time": best_t}


def _build_runtime_diagnostics(replan_text, log_summary, df_summary):
    """Merge DF<->TRAJ switch counts and callback-jitter / solve_age warnings."""
    replan_diag = parse_runtime_diagnostics(replan_text) if replan_text else {}
    log_switches = int((log_summary or {}).get("df_traj_switch_count", 0))
    replan_switches = int(replan_diag.get("df_traj_switch_count", 0))
    csv_switches = int((df_summary or {}).get("df_traj_switch_count", 0))

    jitter_vals = [
        v
        for v in (
            (log_summary or {}).get("callback_jitter_max_ms"),
            replan_diag.get("callback_jitter_max_ms"),
        )
        if v is not None
    ]
    solve_age_vals = [
        v
        for v in (
            (log_summary or {}).get("solve_age_max_s"),
            replan_diag.get("solve_age_max_s"),
        )
        if v is not None
    ]
    return {
        "df_traj_switch_count": max(csv_switches, log_switches, replan_switches),
        "df_traj_switch_count_csv": csv_switches,
        "df_traj_switch_count_log": max(log_switches, replan_switches),
        "callback_jitter_warn_count": max(
            int((log_summary or {}).get("callback_jitter_warn_count", 0)),
            int(replan_diag.get("callback_jitter_warn_count", 0)),
        ),
        "callback_jitter_max_ms": float(max(jitter_vals)) if jitter_vals else None,
        "solve_age_warn_count": max(
            int((log_summary or {}).get("solve_age_warn_count", 0)),
            int(replan_diag.get("solve_age_warn_count", 0)),
        ),
        "solve_age_max_s": float(max(solve_age_vals)) if solve_age_vals else None,
    }


def refresh_log_sections(trial_dir):
    path = os.path.join(trial_dir, "summary.json")
    with open(path, encoding="utf-8") as f:
        summary = json.load(f)
    recorded = [os.path.join(trial_dir, n) for n in ("trial.json", schema.CONTROL_CSV, schema.WORLD_CSV)]
    if "tracking" in summary and all(os.path.exists(p) for p in recorded):
        with open(recorded[0], encoding="utf-8") as f:
            trial = json.load(f)
        control = load_numeric_csv(recorded[1])
        world = load_numeric_csv(recorded[2])
        _depart, _arrive, mask = _flight_window(trial, control, trajectory.truth_control(control, world))
        summary["tracking"]["ref_attitude_step_max_deg"] = tracking.reference_attitude_step_max_deg(
            control, mask
        )
        sc_dict = trial.get("scenario", {})
        if sc_dict.get("attitude_mode", "face_travel") == "face_travel":
            cam = sc_dict.get("face_travel_camera", sc_dict.get("look_at_camera", "main"))
            fwd_axis = look_at.BODY_CAMERA_FORWARD_AXES.get(cam, (1.0, 0.0, 0.0))
            summary["tracking"].update(
                tracking.heading_tracking_errors(
                    trajectory.truth_control(control, world),
                    mask,
                    forward_axis=fwd_axis,
                )
            )
        else:
            summary["tracking"]["heading_err_rms_deg"] = None
            summary["tracking"]["heading_err_max_deg"] = None
    replan_text = None
    replan_path = os.path.join(trial_dir, schema.REPLAN_LOG)
    if os.path.exists(replan_path):
        with open(replan_path, encoding="utf-8") as f:
            replan_text = f.read()
        summary["replan"] = parse_replans(replan_text)
        summary["latched_options"] = parse_latched_options(replan_text)
    log_path = os.path.join(trial_dir, "rosout.log")
    if os.path.exists(log_path):
        summary["log"] = scan_log(log_path)
    summary["runtime_diagnostics"] = _build_runtime_diagnostics(
        replan_text, summary.get("log"), summary.get("direct_force")
    )
    if "capabilities" not in summary:
        summary["capabilities"] = get_cpp_capabilities()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def summarize_trial(trial_dir, wall_margin_m=0.0, human_margin_m=0.0, mesh_dir=None):
    with open(os.path.join(trial_dir, "trial.json"), encoding="utf-8") as f:
        trial = json.load(f)
    control = load_numeric_csv(os.path.join(trial_dir, schema.CONTROL_CSV))
    world = load_numeric_csv(os.path.join(trial_dir, schema.WORLD_CSV))
    humans = load_humans_csv(os.path.join(trial_dir, schema.HUMANS_CSV))

    truth = trajectory.truth_control(control, world)
    depart, arrive, mask = _flight_window(trial, control, truth)
    end = arrive if arrive is not None else len(control["sim_time"]) - 1

    t, wall_d = clearance.wall_clearance(world, mesh_dir)
    inflight = _world_flight_mask(t, control, mask)
    series = {"wall": wall_d}


    def _wall_pose_pair(i, alphas):
        op0, oq0 = clearance._pose(world, "iss_", i)
        op1, oq1 = clearance._pose(world, "iss_", i + 1)
        pos, quat = _interp_poses(op0, oq0, op1, oq1, alphas)
        return [md.wall_pose((pos[k], quat[k])) for k in range(len(alphas))]

    all_samples = np.ones(len(t), dtype=bool)
    collision_times = []
    wall_model_fn = lambda: md.load_bvh(os.path.join(mesh_dir or md.mesh_root(), md.WALL_MESH))  # noqa: E731
    closest = {
        "wall": _refine_closest_with_interpolation(
            t,
            wall_d,
            inflight,
            world,
            wall_model_fn,
            _wall_pose_pair,
            mesh_dir=mesh_dir,
        )
    }
    full_wall = _refine_closest_with_interpolation(
        t,
        wall_d,
        all_samples,
        world,
        wall_model_fn,
        _wall_pose_pair,
        mesh_dir=mesh_dir,
        first_contact_out=collision_times,
    )
    full_obs_mins = []
    for record in trial.get("spawned", []):
        name = record["name"]
        if name not in humans:
            continue
        obs = humans[name]
        obs_type = record.get("type", "mesh")
        if obs_type in ("box", "object"):
            _, d = clearance.box_clearance(world, obs, record["size"], mesh_dir)
            obs_model_fn = lambda sz=record["size"]: md.box_geometry(sz)  # noqa: E731
            wrap_obs_pose = lambda pose: pose  # noqa: E731
        else:
            path = os.path.join(mesh_dir or md.mesh_root(), md.HUMAN_MESH_DIR, record["model"] + ".dae")
            _, d = clearance.human_clearance(world, obs, path, mesh_dir)
            obs_model_fn = lambda p=path: md.load_bvh(p)  # noqa: E731
            wrap_obs_pose = md.human_pose
        obs_idx = (
            np.clip(np.searchsorted(obs["sim_time"], t, side="right") - 1, 0, len(obs["sim_time"]) - 1)
            if len(obs["sim_time"]) > 0
            else np.zeros(0, dtype=int)
        )

        def _obs_pose_pair(i, alphas, o=obs, idx_arr=obs_idx, wrap=wrap_obs_pose):
            op0 = [o[c][idx_arr[i]] for c in schema.POSE[:3]]
            oq0 = [o[c][idx_arr[i]] for c in schema.POSE[3:]]
            op1 = [o[c][idx_arr[i + 1]] for c in schema.POSE[:3]]
            oq1 = [o[c][idx_arr[i + 1]] for c in schema.POSE[3:]]
            pos, quat = _interp_poses(op0, oq0, op1, oq1, alphas)
            return [wrap((pos[k], quat[k])) for k in range(len(alphas))]

        series[name] = d
        refined = _refine_closest_with_interpolation(
            t,
            d,
            inflight,
            world,
            obs_model_fn,
            _obs_pose_pair,
            mesh_dir=mesh_dir,
        )
        closest[record["slot"]] = {**refined, "name": name}
        full_obs = _refine_closest_with_interpolation(
            t,
            d,
            all_samples,
            world,
            obs_model_fn,
            _obs_pose_pair,
            mesh_dir=mesh_dir,
            first_contact_out=collision_times,
        )
        full_obs_mins.append(full_obs["distance_m"])
    humans_d = [d for k, d in series.items() if k != "wall"]
    human_min = np.min(humans_d, axis=0) if humans_d else None
    _write_distance_series(os.path.join(trial_dir, "distance_timeseries.csv"), t, series)

    if len(truth["x"]) > 0:
        final_error = float(
            np.linalg.norm(
                np.array([truth["x"][-1], truth["y"][-1], truth["z"][-1]])
                - np.asarray(trial["goal_xyz"], dtype=float)
            )
        )
    else:
        final_error = None
    min_wall = closest["wall"]["distance_m"]
    min_human = min(
        (v["distance_m"] for k, v in closest.items() if k != "wall" and v["distance_m"] is not None),
        default=None,
    )
    full_min_wall = full_wall["distance_m"]
    full_min_human = min(
        (d_val for d_val in full_obs_mins if d_val is not None),
        default=None,
    )
    collided = is_collision(full_min_wall, full_min_human)
    first_collision_sim_time = float(min(collision_times)) if (collided and collision_times) else None
    goal_reached = bool(trial.get("goal_reached"))
    goal_position_reached = bool(final_error is not None and final_error <= GOAL_TOLERANCE_M)
    goal_result_type = trial.get("goal_result_type")
    goal_failure_reason = trial.get("goal_failure_reason")
    if not goal_reached and goal_failure_reason is None and "goal_result_type" in trial and goal_result_type is None:
        goal_failure_reason = "result=None"
    summary = {
        "label": trial["label"],
        "scenario": trial["scenario"],
        "capabilities": trial.get("capabilities") or get_cpp_capabilities(),
        "goal_reached": goal_reached,
        "goal_result_type": goal_result_type,
        "goal_failure_reason": goal_failure_reason,
        "collision": bool(collided),
        "first_collision_sim_time": first_collision_sim_time,
        "final_goal_error_m": final_error,
        "goal_position_reached": goal_position_reached,
        "reference_end_error_m": reference_end_error(control, trial["goal_xyz"]),
        "avoidance_success": bool(
            goal_reached
            and goal_position_reached
            and not collided
            and min_wall is not None
            and min_wall >= wall_margin_m
            and (min_human is None or min_human >= human_margin_m)
        ),
        "margins_m": {"wall": wall_margin_m, "human": human_margin_m},
        "closest_approach": closest,
        "motion": {
            **trajectory.motion_stats(truth, depart, arrive),
            **_timing_from_goal(control, trial.get("goal_sent_sim_time"), depart, arrive),
        },
        "tracking": {
            **tracking.tracking_errors(truth, mask, (trial["start_xyz"], trial["goal_xyz"])),
            "ref_attitude_step_max_deg": tracking.reference_attitude_step_max_deg(control, mask),
            **(
                tracking.heading_tracking_errors(
                    truth,
                    mask,
                    forward_axis=look_at.BODY_CAMERA_FORWARD_AXES.get(
                        trial.get("scenario", {}).get(
                            "face_travel_camera",
                            trial.get("scenario", {}).get("look_at_camera", "main"),
                        ),
                        (1.0, 0.0, 0.0),
                    ),
                )
                if trial.get("scenario", {}).get("attitude_mode", "face_travel") == "face_travel"
                else {"heading_err_rms_deg": None, "heading_err_max_deg": None}
            ),
        },
        "fan_duty": trajectory.duty_stats(control, depart, end),
        "wrench_usage": wrench_usage.usage_stats(control, depart, end),
        "fan_duty_by_phase": _by_phase(control, truth, trial, depart, end, t, human_min),
        "clearance_time_s": _clearance_times(t, wall_d, human_min, truth, control, mask),
        "speed_limit": _speed_limit(truth, trial, depart, end),
        "sampling": trajectory.sampling_gaps(control),
        "world_sampling": trajectory.sampling_gaps(world),
        "reference_route": trial.get("reference_route"),
        "spawn_wait_s": trial.get("spawn_wait_s"),
        "recording_version": trial.get("recording_version", schema.RECORDING_VERSION),
        "applied_params": trial.get("applied_params"),
        "provenance": {
            "code_commit": trial.get("code_commit") or "unknown",
            "timeout_sim_s": trial.get("timeout_sim_s"),
            "gcopter_sfc_backend": (
                (trial.get("applied_params") or {}).get("guidance.gcopter_sfc_backend")
                if isinstance(trial.get("applied_params"), dict)
                else None
            ),
            "ipc_mpc_sfc_backend": (
                (trial.get("applied_params") or {}).get("guidance.ipc_mpc_sfc_backend")
                if isinstance(trial.get("applied_params"), dict)
                else None
            ),
        },
        "iss_at_spawn": [
            {
                k: r[k]
                for k in (
                    "name",
                    "iss_position",
                    "iss_quat_xyzw",
                    "iss_linear_twist",
                    "iss_angular_twist",
                )
                if k in r
            }
            for r in trial.get("spawned", [])
        ],
    }

    # DirectForce metrics (v4)
    df_path = os.path.join(trial_dir, schema.DIRECT_FORCE_CSV)
    df_data = load_direct_force_csv(df_path) if os.path.exists(df_path) else None
    t_start = float(control["sim_time"][depart]) if depart is not None else None
    t_end = float(control["sim_time"][end]) if depart is not None else None
    df_summary = direct_force.direct_force_stats(
        df_data, t_start=t_start, t_end=t_end, control=control, mask=mask
    )
    if df_summary is not None:
        summary["direct_force"] = df_summary

    # Look-at metrics (v4, when attitude_mode == 'look_at')
    sc_dict = trial.get("scenario", {})
    if sc_dict.get("attitude_mode") == "look_at":
        la_path = os.path.join(trial_dir, schema.LOOK_AT_CSV)
        la_csv = load_numeric_csv(la_path) if os.path.exists(la_path) else None
        la_summary = look_at.compute_trial_look_at(
            control=truth,
            mask=mask,
            camera=sc_dict.get("look_at_camera", "main"),
            target_frame=sc_dict.get("look_at_frame", ""),
            target_pos=sc_dict.get("look_at_pos"),
            look_at_csv_data=la_csv,
        )
        if la_summary is not None:
            summary["look_at"] = la_summary

    route_path = os.path.join(trial_dir, schema.GLOBAL_ROUTE_CSV)
    if os.path.exists(route_path):
        route = load_numeric_csv(route_path)
        summary["global_route_deviation_m"] = tracking.global_route_deviation(
            np.column_stack([truth["x"], truth["y"], truth["z"]])[mask],
            np.column_stack([route["x"], route["y"], route["z"]]),
        )
    replan_text = None
    replan_path = os.path.join(trial_dir, schema.REPLAN_LOG)
    if os.path.exists(replan_path):
        with open(replan_path, encoding="utf-8") as f:
            replan_text = f.read()
        summary["replan"] = parse_replans(replan_text)
        summary["latched_options"] = parse_latched_options(replan_text)
    log_path = os.path.join(trial_dir, "rosout.log")
    if os.path.exists(log_path):
        summary["log"] = scan_log(log_path)
    summary["runtime_diagnostics"] = _build_runtime_diagnostics(
        replan_text, summary.get("log"), summary.get("direct_force")
    )
    with open(os.path.join(trial_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def _by_phase(control, truth, trial, depart, end, world_t, human_min):
    if depart is None:
        return phases.saturation_by_phase(control, None, None, None)
    speed = trajectory.speeds(truth)[depart : end + 1]
    human = (
        None
        if human_min is None
        else np.interp(control["sim_time"][depart : end + 1], world_t, human_min)
    )
    labels = phases.phase_labels(
        speed, human, trial["scenario"].get("speed_mps") or float(np.nanmax(speed))
    )
    return phases.saturation_by_phase(control, depart, end, labels)


def _clearance_times(t, wall_d, human_min, truth, control, mask):
    if not mask.any() or len(t) == 0:
        return None
    flight_t = control["sim_time"][mask]
    inflight = (t >= flight_t[0]) & (t <= flight_t[-1])
    y = np.interp(t, control["sim_time"], truth["y"])
    out = {}
    for key, d in (("wall", wall_d), ("astronauts", human_min)):
        if d is not None:
            out[key] = {
                "flight": clearance.time_below(t, d, mask=inflight),
                "corridor": clearance.corridor_summary(t, d, y, inflight),
            }
    return out


def _speed_limit(truth, trial, depart, end):
    target_speed = trial["scenario"].get("speed_mps")
    if depart is None or not target_speed:
        return None
    target_speed = float(target_speed)
    sl = slice(depart, end + 1)
    out = trajectory.speed_overrun(
        truth["sim_time"][sl], trajectory.speeds(truth)[sl], target_speed
    )
    peak_mps = out.get("peak_mps")
    out["target_speed_mps"] = target_speed
    out["exceeded"] = bool(peak_mps is not None and peak_mps > target_speed)
    out["overrun_mps"] = float(max(0.0, peak_mps - target_speed)) if peak_mps is not None else None
    return out


def _timing_from_goal(control, goal_sent, depart, arrive):
    t = control["sim_time"]
    return {
        "pre_departure_s": float(t[depart] - goal_sent)
        if goal_sent is not None and depart is not None
        else None,
        "total_time_s": float(t[arrive] - goal_sent)
        if goal_sent is not None and arrive is not None
        else None,
    }


def _write_distance_series(path, times, series):
    names = list(series)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sim_time"] + names)
        for i, t in enumerate(times):
            writer.writerow([t] + [series[n][i] for n in names])
