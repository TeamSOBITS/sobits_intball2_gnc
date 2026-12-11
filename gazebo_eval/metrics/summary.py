"""Per-trial summary.json (and distance_timeseries.csv) from a trial directory."""

from __future__ import annotations

import csv
import json
import os

import numpy as np

from gazebo_eval.metrics import (
    clearance,
    direct_force,
    look_at,
    mesh_distance as md,
    phases,
    tracking,
    trajectory,
    wrench_usage,
)
from gazebo_eval.recording import schema
from gazebo_eval.recording.csv_writer import (
    load_direct_force_csv,
    load_humans_csv,
    load_numeric_csv,
)
from gazebo_eval.recording.log_scan import parse_latched_options, parse_replans, scan_log

GOAL_TOLERANCE_M = 0.05
CONTACT_TOLERANCE_M = 0.001


def is_collision(min_wall, min_human):
    return (min_wall is not None and min_wall <= CONTACT_TOLERANCE_M) or (
        min_human is not None and min_human <= CONTACT_TOLERANCE_M
    )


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
    replan_path = os.path.join(trial_dir, schema.REPLAN_LOG)
    if os.path.exists(replan_path):
        with open(replan_path, encoding="utf-8") as f:
            text = f.read()
        summary["replan"] = parse_replans(text)
        summary["latched_options"] = parse_latched_options(text)
    log_path = os.path.join(trial_dir, "rosout.log")
    if os.path.exists(log_path):
        summary["log"] = scan_log(log_path)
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
    series = {"wall": wall_d}
    closest = {"wall": clearance.closest_approach(t, wall_d)}
    for record in trial.get("spawned", []):
        name = record["name"]
        if name not in humans:
            continue
        obs_type = record.get("type", "mesh")
        if obs_type in ("box", "object"):
            _, d = clearance.box_clearance(world, humans[name], record["size"], mesh_dir)
        else:
            path = os.path.join(mesh_dir or md.mesh_root(), md.HUMAN_MESH_DIR, record["model"] + ".dae")
            _, d = clearance.human_clearance(world, humans[name], path, mesh_dir)
        series[name] = d
        closest[record["slot"]] = {**clearance.closest_approach(t, d), "name": name}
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
    collided = is_collision(min_wall, min_human)
    goal_reached = bool(trial.get("goal_reached"))
    summary = {
        "label": trial["label"],
        "scenario": trial["scenario"],
        "goal_reached": goal_reached,
        "collision": bool(collided),
        "final_goal_error_m": final_error,
        "goal_position_reached": bool(final_error is not None and final_error <= GOAL_TOLERANCE_M),
        "reference_end_error_m": reference_end_error(control, trial["goal_xyz"]),
        "avoidance_success": bool(
            goal_reached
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
    replan_path = os.path.join(trial_dir, schema.REPLAN_LOG)
    if os.path.exists(replan_path):
        with open(replan_path, encoding="utf-8") as f:
            text = f.read()
        summary["replan"] = parse_replans(text)
        summary["latched_options"] = parse_latched_options(text)
    log_path = os.path.join(trial_dir, "rosout.log")
    if os.path.exists(log_path):
        summary["log"] = scan_log(log_path)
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
    if depart is None or not trial["scenario"].get("speed_mps"):
        return None
    sl = slice(depart, end + 1)
    return trajectory.speed_overrun(
        truth["sim_time"][sl], trajectory.speeds(truth)[sl], trial["scenario"]["speed_mps"]
    )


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
