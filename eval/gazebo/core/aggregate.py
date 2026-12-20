"""Aggregate trials of one or more run directories by condition and emit summary_table.md."""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple
import warnings

import numpy as np

from eval.common.batch_control import atomic_write_json, atomic_write_text


def _get(summary: Dict[str, Any], *keys: str) -> Any:
    for k in keys:
        if not isinstance(summary, dict) or summary.get(k) is None:
            return None
        summary = summary[k]
    return summary


def _minco_only(summary: Dict[str, Any], value: Any) -> Any:
    return value if summary["scenario"].get("method") == "replan_minco" else None


def _gatekeeper_metric(summary: Dict[str, Any], key: str) -> Any:
    val = _get(summary, "gatekeeper", key)
    if val is not None:
        return val
    return summary.get(key)


def _is_avoidance_success(summary: Dict[str, Any]) -> bool:
    """Canonical success check: requires goal_reached and no collision (and avoidance_success if set)."""
    if bool(summary.get("collision", False)):
        return False
    if "goal_reached" in summary and not bool(summary.get("goal_reached")):
        return False
    if "avoidance_success" in summary and summary["avoidance_success"] is not None:
        return bool(summary["avoidance_success"])
    return bool(summary.get("goal_reached", False))


def _failure_reason(summary: Dict[str, Any]) -> Optional[str]:
    if _is_avoidance_success(summary):
        return None
    if summary.get("collision"):
        return "collision"
    if not summary.get("goal_reached"):
        abort = (summary.get("log") or {}).get("abort_reason")
        return f"aborted: {abort}" if abort else "goal not reached"
    return "below the margin"


def _human_closest_m(summary: Dict[str, Any]) -> Optional[float]:
    dists = [
        d
        for k, v in (summary.get("closest_approach") or {}).items()
        if k != "wall"
        and isinstance(v, dict)
        and isinstance((d := v.get("distance_m")), (int, float))
        and not isinstance(d, bool)
        and math.isfinite(d)
    ]
    return min(dists, default=None)


METRICS = {
    "final_goal_error_m": lambda s: s.get("final_goal_error_m"),
    "total_time_s": lambda s: _get(s, "motion", "total_time_s"),
    "pre_departure_s": lambda s: _get(s, "motion", "pre_departure_s"),
    "travel_time_s": lambda s: _get(s, "motion", "travel_time_s"),
    "path_length_m": lambda s: _get(s, "motion", "path_length_m"),
    "speed_max_mps": lambda s: _get(s, "motion", "speed_max_mps"),
    "speed_mean_mps": lambda s: _get(s, "motion", "speed_mean_mps"),
    "wall_closest_m": lambda s: _get(s, "closest_approach", "wall", "distance_m"),
    "human_closest_m": _human_closest_m,
    "cross_track_rms_m": lambda s: _get(s, "tracking", "position_cross_track_m", "rms"),
    "cross_track_max_m": lambda s: _get(s, "tracking", "position_cross_track_m", "max"),
    "tracking_attitude_rms_deg": lambda s: _get(s, "tracking", "attitude_deg", "rms"),
    "ref_attitude_step_max_deg": lambda s: _get(s, "tracking", "ref_attitude_step_max_deg"),
    "replan_att_jump_max_deg": lambda s: _get(s, "replan", "att_jump_deg", "max"),
    "tracking_attitude_max_deg": lambda s: _get(s, "tracking", "attitude_deg", "max"),
    "heading_err_rms_deg": lambda s: _get(s, "tracking", "heading_err_rms_deg"),
    "heading_err_max_deg": lambda s: _get(s, "tracking", "heading_err_max_deg"),
    "global_route_deviation_mean_m": lambda s: _get(s, "global_route_deviation_m", "mean"),
    "global_route_deviation_max_m": lambda s: _get(s, "global_route_deviation_m", "max"),
    "fan_duty_mean": lambda s: _get(s, "fan_duty", "mean"),
    "fan_duty_max": lambda s: _get(s, "fan_duty", "max"),
    "fan_saturated_fraction": lambda s: _get(s, "fan_duty", "saturated_fraction"),
    "fan_saturated_fans_mean": lambda s: _get(s, "fan_duty", "saturated_fans_mean"),
    "fan_saturated_fans_max": lambda s: _get(s, "fan_duty", "saturated_fans_max"),
    "fan_saturated_longest_s": lambda s: _get(s, "fan_duty", "saturated_longest_s"),
    "fan_saturated_accel": lambda s: _get(s, "fan_duty_by_phase", "accel", "saturated_fraction"),
    "fan_saturated_cruise": lambda s: _get(s, "fan_duty_by_phase", "cruise", "saturated_fraction"),
    "fan_saturated_avoidance": lambda s: _get(
        s, "fan_duty_by_phase", "avoidance", "saturated_fraction"
    ),
    "fan_saturated_decel": lambda s: _get(s, "fan_duty_by_phase", "decel", "saturated_fraction"),
    "wall_below_0.2m_s": lambda s: _get(s, "clearance_time_s", "wall", "flight", "0.2"),
    "wall_below_0.3m_s": lambda s: _get(s, "clearance_time_s", "wall", "flight", "0.3"),
    "astronaut_below_0.2m_s": lambda s: _get(s, "clearance_time_s", "astronauts", "flight", "0.2"),
    "astronaut_below_0.3m_s": lambda s: _get(s, "clearance_time_s", "astronauts", "flight", "0.3"),
    "corridor_wall_min_m": lambda s: _get(s, "clearance_time_s", "wall", "corridor", "min_m"),
    "corridor_wall_below_0.3m_s": lambda s: _get(
        s, "clearance_time_s", "wall", "corridor", "time_below_s", "0.3"
    ),
    "speed_over_limit_s": lambda s: _get(s, "speed_limit", "time_over_s"),
    "wrench_cmd_max": lambda s: _get(s, "wrench_usage", "total", "max"),
    "wrench_cmd_p95": lambda s: _get(s, "wrench_usage", "total", "p95"),
    "wrench_cmd_force_p95": lambda s: _get(s, "wrench_usage", "force", "p95"),
    "wrench_cmd_torque_p95": lambda s: _get(s, "wrench_usage", "torque", "p95"),
    "wrench_cmd_over_planning": lambda s: _get(s, "wrench_usage", "total", "over_planning_fraction"),
    "wrench_planned_use_max": lambda s: _get(s, "replan", "planned_wrench_use", "max"),
    "replan_solve_max_s": lambda s: _get(s, "replan", "solve_s", "max"),
    "replan_lag_max_s": lambda s: _get(s, "replan", "lag_s", "max"),
    "replan_jump_max_m": lambda s: _get(s, "replan", "jump_m", "max"),
    "replan_collides": lambda s: _get(s, "replan", "collides"),
    "rest_replan_failures": lambda s: _get(s, "replan", "rest_replan_failures", "count"),
    "replan_gap_max_s": lambda s: _minco_only(s, _get(s, "replan", "adoption_gap_max_s")),
    "replan_gaps_over_3s": lambda s: _minco_only(s, _get(s, "replan", "adoption_gaps_over_3s")),
    "replan_first_adoption_s": lambda s: _minco_only(s, _get(s, "replan", "first_adoption_t_s")),
    "replan_fallbacks": lambda s: len(s["replan"]["fallbacks"]) if "replan" in s else None,
    "route_vertices": lambda s: (s.get("reference_route") or {}).get("vertices"),
    # DirectForce (v4)
    "direct_force_mode_frac": lambda s: _get(s, "direct_force", "direct_force_mode_frac"),
    "df_fallback_count": lambda s: _get(s, "direct_force", "fallback_to_trajectory_count"),
    "df_force_norm_mean_n": lambda s: _get(s, "direct_force", "force_norm_mean_n"),
    "df_force_norm_max_n": lambda s: _get(s, "direct_force", "force_norm_max_n"),
    # look_at (v4)
    "look_at_theta_mean_deg": lambda s: _get(s, "look_at", "theta_err_mean_deg"),
    "look_at_theta_p95_deg": lambda s: _get(s, "look_at", "theta_err_p95_deg"),
    "look_at_fov_ratio": lambda s: _get(s, "look_at", "fov_ratio"),
    "look_at_fov_drop_count": lambda s: _get(s, "look_at", "fov_drop_count"),
    # Gatekeeper (Phase 3B / replan_space_gcopter)
    "yield_dwell_s": lambda s: _gatekeeper_metric(s, "yield_dwell_s"),
    "backup_stop_dwell_s": lambda s: _gatekeeper_metric(s, "backup_stop_dwell_s"),
    "gatekeeper_emergency_brake_dwell_s": lambda s: _gatekeeper_metric(
        s, "gatekeeper_emergency_brake_dwell_s"
    ),
    "gatekeeper_transitions": lambda s: _gatekeeper_metric(s, "transition_count"),
    "log_warn": lambda s: (s.get("log") or {}).get("warn"),
    "log_warn_other": lambda s: (s.get("log") or {}).get("warn_other"),
    "log_error": lambda s: (s.get("log") or {}).get("error"),
}

KEY_METRICS = [
    "travel_time_s",
    "tracking_attitude_max_deg",
    "cross_track_rms_m",
    "fan_saturated_fraction",
    "human_closest_m",
    "wall_closest_m",
    "wrench_cmd_p95",
    "replan_fallbacks",
    "log_warn",
    "log_error",
]

# Metrics aggregated strictly over avoidance_success trials (excludes goal=True, collision=True).
SUCCESS_ONLY_METRICS = frozenset(
    {
        "total_time_s",
        "pre_departure_s",
        "travel_time_s",
        "path_length_m",
        "speed_max_mps",
        "speed_mean_mps",
    }
)


CONTROL_LAYER_PARAMS: Tuple[str, ...] = (
    "optimal_thrust_allocation_enabled",
    "so3_attitude_enabled",
    "delay_compensation_s",
)


def _extract_control_layer_value(
    record: Dict[str, Any],
    param: str,
) -> Any:
    """Return control-layer param from scenario/provenance/applied_params/top-level if present."""
    if param in record:
        return record.get(param)
    prov = record.get("provenance") if isinstance(record.get("provenance"), dict) else {}
    if param in prov:
        return prov.get(param)
    applied = record.get("applied_params") if isinstance(record.get("applied_params"), dict) else {}
    if param in applied:
        return applied.get(param)
    for k, v in applied.items():
        if k.endswith("." + param):
            return v
    return None


def _key(scenario: Dict[str, Any]):
    base = (
        str(scenario["pattern"]).lower(),
        scenario["method"],
        scenario.get("envelope"),
        float(scenario["speed_mps"]),
        float(scenario["max_depth_m"]),
        scenario.get("depth_source", "virtual"),
        scenario.get("look_at_camera", scenario.get("face_travel_camera", "main")),
        scenario.get("attitude_mode", "face_travel"),
    )
    ctrl = tuple(scenario.get(p) for p in CONTROL_LAYER_PARAMS)
    if any(v is not None for v in ctrl):
        return base + ctrl
    return base


def _base_condition_key(scenario: Dict[str, Any]) -> Tuple[str, Any, float, str, str]:
    return (
        str(scenario["pattern"]).lower(),
        scenario["method"],
        float(scenario["speed_mps"]),
        str(scenario.get("depth_source", "virtual")),
        str(scenario.get("attitude_mode", "face_travel")),
    )


def _provenance_tuple(record: Dict[str, Any]) -> Tuple[Any, ...]:
    prov = record.get("provenance") if isinstance(record.get("provenance"), dict) else {}
    applied = record.get("applied_params") if isinstance(record.get("applied_params"), dict) else {}
    gcopter_sfc = prov.get("gcopter_sfc_backend")
    if gcopter_sfc is None:
        gcopter_sfc = applied.get("guidance.gcopter_sfc_backend")
    ipc_sfc = prov.get("ipc_mpc_sfc_backend")
    if ipc_sfc is None:
        ipc_sfc = applied.get("guidance.ipc_mpc_sfc_backend")
    code_commit = prov.get("code_commit")
    timeout_sim_s = prov.get("timeout_sim_s")
    ctrl = tuple(_extract_control_layer_value(record, p) for p in CONTROL_LAYER_PARAMS)
    base = (gcopter_sfc, ipc_sfc, code_commit, timeout_sim_s)
    if any(v is not None for v in ctrl):
        return base + ctrl
    return base


def _stats(values: Sequence[Any]) -> Dict[str, Any]:
    cleaned: List[Any] = []
    finite_vals: List[float] = []
    for v in values:
        if v is None:
            cleaned.append(None)
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            cleaned.append(None)
            continue
        if np.isfinite(fv):
            cleaned.append(v)
            finite_vals.append(fv)
        else:
            cleaned.append(None)
    if not finite_vals:
        return {"n": 0, "mean": None, "median": None, "std": None, "min": None, "max": None, "values": cleaned}
    a = np.asarray(finite_vals, dtype=float)
    return {
        "n": int(len(a)),
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
        "min": float(a.min()),
        "max": float(a.max()),
        "values": cleaned,
    }


def _as_dirs(run_dirs) -> List[str]:
    return [run_dirs] if isinstance(run_dirs, str) else list(run_dirs)


def _rate_where_present(summaries: Sequence[Dict[str, Any]], field: str) -> Optional[float]:
    present = [bool(s[field]) for s in summaries if field in s]
    return sum(present) / len(present) if present else None


def detect_duplicate_conditions(run_dirs) -> Dict[Tuple[str, Any, float, str, str], List[str]]:
    """Return ``{base_condition_key: [run_dirs...]}`` for keys appearing in >1 distinct run_dir."""
    seen: Dict[Tuple[str, Any, float, str, str], List[str]] = {}
    unique_dirs: List[str] = []
    seen_dirs = set()
    for run_dir in _as_dirs(run_dirs):
        norm_dir = os.path.normpath(run_dir)
        if norm_dir not in seen_dirs:
            seen_dirs.add(norm_dir)
            unique_dirs.append(norm_dir)
    for norm_dir in unique_dirs:
        dir_keys = set()
        for path in sorted(glob.glob(os.path.join(norm_dir, "*", "summary.json"))):
            with open(path, encoding="utf-8") as f:
                summary = json.load(f)
            dir_keys.add(_base_condition_key(summary["scenario"]))
        for k in dir_keys:
            seen.setdefault(k, []).append(norm_dir)
    return {k: dirs for k, dirs in seen.items() if len(dirs) > 1}


def aggregate(
    run_dirs,
    first_n: Optional[int] = None,
    *,
    separate_by_run_dir: bool = False,
    separate_by_provenance: bool = True,
    warn_duplicates: bool = True,
) -> List[Dict[str, Any]]:
    """Group trials across one or more run directories by condition.

    - Success rate and success-only metrics (``SUCCESS_ONLY_METRICS``) are computed
      strictly on ``avoidance_success`` (``goal_reached and not collision``).
    - Trials with differing provenance (SFC backends, code_commit, timeout_sim_s) are
      kept in separate groups when ``separate_by_provenance=True`` (default).
    - Legacy ``error.json`` records lacking provenance merge into the unique matching
      ``(run_dir, condition)`` summary group rather than creating phantom rows.
    - When multiple distinct run directories contain the same base condition key,
      a ``UserWarning`` is emitted (unless ``warn_duplicates=False``).
    """
    dirs: List[str] = []
    seen_dirs = set()
    for run_dir in _as_dirs(run_dirs):
        norm_dir = os.path.normpath(run_dir)
        if norm_dir not in seen_dirs:
            seen_dirs.add(norm_dir)
            dirs.append(norm_dir)

    empty_prov = (None, None, None, None)
    groups: Dict[Any, Dict[str, Any]] = {}
    base_key_dirs: Dict[Tuple[str, Any, float, str, str], List[str]] = {}
    dir_cond_gkeys: Dict[Tuple[str, Any], List[Any]] = {}

    # Pass 1: load summary.json records first so error.json without provenance can attach
    for norm_dir in dirs:
        for path in sorted(glob.glob(os.path.join(norm_dir, "*", "summary.json"))):
            with open(path, encoding="utf-8") as f:
                summary = json.load(f)
            base_k = _base_condition_key(summary["scenario"])
            if norm_dir not in base_key_dirs.setdefault(base_k, []):
                base_key_dirs[base_k].append(norm_dir)
            cond_k = _key(summary["scenario"])
            prov_t = _provenance_tuple(summary) if separate_by_provenance else empty_prov
            dir_k = norm_dir if separate_by_run_dir else None
            gkey = (cond_k, prov_t, dir_k)
            entry = groups.setdefault(gkey, {"summaries": [], "failed": 0, "run_dirs": []})
            entry["summaries"].append(summary)
            if norm_dir not in entry["run_dirs"]:
                entry["run_dirs"].append(norm_dir)
            gkey_list = dir_cond_gkeys.setdefault((norm_dir, cond_k), [])
            if gkey not in gkey_list:
                gkey_list.append(gkey)

    # Pass 2: load error.json records
    for norm_dir in dirs:
        for path in sorted(glob.glob(os.path.join(norm_dir, "*", "error.json"))):
            with open(path, encoding="utf-8") as f:
                error = json.load(f)
            cond_k = _key(error["scenario"])
            prov_t = _provenance_tuple(error) if separate_by_provenance else empty_prov
            dir_k = norm_dir if separate_by_run_dir else None
            if separate_by_provenance and prov_t == empty_prov:
                candidates = dir_cond_gkeys.get((norm_dir, cond_k), [])
                if len(candidates) == 1:
                    gkey = candidates[0]
                else:
                    gkey = (cond_k, prov_t, dir_k)
            else:
                gkey = (cond_k, prov_t, dir_k)
            entry = groups.setdefault(gkey, {"summaries": [], "failed": 0, "run_dirs": []})
            entry["failed"] += 1
            if norm_dir not in entry["run_dirs"]:
                entry["run_dirs"].append(norm_dir)

    duplicates = {k: dlist for k, dlist in base_key_dirs.items() if len(dlist) > 1}
    if warn_duplicates and duplicates:
        dup_desc = ", ".join(
            f"({pat}, {meth}, v={spd:g}, {dsrc}, {att}) across {len(dlist)} dirs"
            for (pat, meth, spd, dsrc, att), dlist in sorted(duplicates.items())
        )
        warnings.warn(
            f"Duplicate (pattern, method, speed) detected across run directories: {dup_desc}. "
            "Use separate_by_run_dir=True / --separate-by-run-dir to isolate per-directory groups.",
            UserWarning,
            stacklevel=2,
        )

    def _sort_key(gkey):
        cond_k, prov_t, dir_k = gkey
        return (
            tuple("" if x is None else str(x) for x in cond_k),
            tuple("" if x is None else str(x) for x in prov_t),
            "" if dir_k is None else str(dir_k),
        )

    result: List[Dict[str, Any]] = []
    for gkey in sorted(groups, key=_sort_key):
        key, prov_t, dir_k = gkey
        summaries, failed = groups[gkey]["summaries"], groups[gkey]["failed"]
        src_dirs = list(groups[gkey]["run_dirs"])
        if first_n is not None:
            summaries = summaries[:first_n]
        n = len(summaries)
        success_summaries = [s for s in summaries if _is_avoidance_success(s)]

        def rate(field: str) -> Optional[float]:
            return sum(bool(s.get(field)) for s in summaries) / n if n else None

        avoidance_rate = len(success_summaries) / n if n else None
        base_k = (key[0], key[1], key[3], str(key[5]), str(key[7]))
        metrics_out: Dict[str, Any] = {}
        for name, fn in METRICS.items():
            target = success_summaries if name in SUCCESS_ONLY_METRICS else summaries
            metrics_out[name] = _stats([fn(s) for s in target])

        row: Dict[str, Any] = {
            "pattern": key[0],
            "method": key[1],
            "envelope": key[2],
            "speed_mps": key[3],
            "max_depth_m": key[4],
            "depth_source": key[5],
            "look_at_camera": key[6],
            "attitude_mode": key[7],
            "trials": n,
            "success_trials": len(success_summaries),
            "failed_trials": failed,
            "avoidance_success_rate": avoidance_rate,
            "goal_reached_rate": rate("goal_reached"),
            "goal_position_reached_rate": _rate_where_present(summaries, "goal_position_reached"),
            "collision_rate": rate("collision"),
            "source_run_dirs": src_dirs,
            "duplicate_across_run_dirs": base_k in duplicates,
            "fallback_reasons": [(s.get("replan") or {}).get("fallbacks") for s in summaries],
            "failure_reasons": [r for r in (_failure_reason(s) for s in summaries) if r],
            "metrics": metrics_out,
        }
        if dir_k is not None:
            row["run_dir"] = dir_k
        if any(x is not None for x in prov_t):
            prov_dict: Dict[str, Any] = {
                "gcopter_sfc_backend": prov_t[0],
                "ipc_mpc_sfc_backend": prov_t[1],
                "code_commit": prov_t[2],
                "timeout_sim_s": prov_t[3],
            }
            if len(prov_t) > 4:
                for p_name, p_val in zip(CONTROL_LAYER_PARAMS, prov_t[4:]):
                    if p_val is not None:
                        prov_dict[p_name] = p_val
            row["provenance"] = prov_dict
        result.append(row)
    return result


def _variant_tag(g: Dict[str, Any]) -> str:
    """Concise distinguishing tag for provenance / run_dir separated rows."""
    parts: List[str] = []
    prov = g.get("provenance") if isinstance(g.get("provenance"), dict) else {}
    if prov.get("gcopter_sfc_backend"):
        parts.append(f"gcopter={prov['gcopter_sfc_backend']}")
    if prov.get("ipc_mpc_sfc_backend"):
        parts.append(f"ipc={prov['ipc_mpc_sfc_backend']}")
    if prov.get("code_commit") and prov["code_commit"] != "unknown":
        parts.append(f"commit={str(prov['code_commit'])[:7]}")
    if prov.get("timeout_sim_s") is not None:
        parts.append(f"to={float(prov['timeout_sim_s']):g}s")
    if g.get("run_dir"):
        parts.append(f"dir={os.path.basename(os.path.normpath(g['run_dir']))}")
    elif len(g.get("source_run_dirs") or []) == 1 and not parts:
        parts.append(f"dir={os.path.basename(os.path.normpath(g['source_run_dirs'][0]))}")
    return ", ".join(parts) if parts else "-"


def condition_label(g: Dict[str, Any]) -> str:
    envelope = "" if g["envelope"] is None else (" env-on" if g["envelope"] else " env-off")
    source = f" depth={g['depth_source']}" if g["depth_source"] != "virtual" else ""
    camera = " cam=stereo" if g.get("look_at_camera", "main") != "main" else ""
    att = " look_at" if g.get("attitude_mode", "face_travel") == "look_at" else ""
    variant = ""
    if g.get("run_dir") or g.get("provenance"):
        tag = _variant_tag(g)
        if tag and tag != "-":
            variant = f" [{tag}]"
    return (
        f"{g['pattern']} {g['method']}{envelope} "
        f"v={g['speed_mps']:g} d={g['max_depth_m']:g}{source}{camera}{att}{variant}"
    )


def _fmt_mean(stat: Dict[str, Any], fmt: str = ".3f") -> str:
    if not stat or not stat.get("n"):
        return "-"
    mean = stat["mean"]
    std = stat["std"]
    if stat["n"] > 1 and std is not None:
        return f"{mean:{fmt}} +/- {std:{fmt}}"
    return f"{mean:{fmt}}"


def _fmt_rate(val: Optional[float]) -> str:
    return "-" if val is None else f"{100.0 * val:.1f}%"


def summary_markdown_table(result: Sequence[Dict[str, Any]]) -> str:
    """Compact row-per-(method, pattern) Markdown comparison table for ``summary_table.md``."""
    has_df = any(
        g["metrics"].get("direct_force_mode_frac", {}).get("n", 0) > 0 for g in result
    )
    has_la = any(
        g["metrics"].get("look_at_theta_mean_deg", {}).get("n", 0) > 0 for g in result
    )
    has_gk = any(
        g["metrics"].get("yield_dwell_s", {}).get("n", 0) > 0
        or g["metrics"].get("backup_stop_dwell_s", {}).get("n", 0) > 0
        or g["metrics"].get("gatekeeper_emergency_brake_dwell_s", {}).get("n", 0) > 0
        for g in result
    )
    row_base_keys = [
        (g["pattern"], g["method"], g["speed_mps"], g.get("attitude_mode", "face_travel"))
        for g in result
    ]
    has_separated_variants = len(set(row_base_keys)) < len(row_base_keys) or any(
        g.get("run_dir") is not None for g in result
    )

    cols = [
        "Pattern",
        "Method",
        "Speed (m/s)",
        "Attitude",
    ]
    if has_separated_variants:
        cols.append("Variant")
    cols += [
        "Trials",
        "Success",
        "Collision",
        "Travel (s)",
        "Wall Min (m)",
        "Obs Min (m)",
        "Track RMS (m)",
        "Fan Sat",
    ]
    if has_df:
        cols += ["DF Mode", "DF Fallback", "DF Force Max (N)"]
    if has_la:
        cols += ["LookAt Err (deg)", "LookAt FOV (%)"]
    if has_gk:
        cols += ["Yield (s)", "BackupStop (s)", "GK E-Brake (s)"]

    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for g in result:
        m = g["metrics"]
        row = [
            str(g["pattern"]),
            str(g["method"]),
            f"{g['speed_mps']:g}",
            str(g.get("attitude_mode", "face_travel")),
        ]
        if has_separated_variants:
            row.append(_variant_tag(g))
        row += [
            str(g["trials"]),
            _fmt_rate(g.get("avoidance_success_rate")),
            _fmt_rate(g.get("collision_rate")),
            _fmt_mean(m["travel_time_s"], ".2f"),
            _fmt_mean(m["wall_closest_m"], ".3f"),
            _fmt_mean(m["human_closest_m"], ".3f"),
            _fmt_mean(m["cross_track_rms_m"], ".3f"),
            _fmt_mean(m["fan_saturated_fraction"], ".2f"),
        ]
        if has_df:
            row += [
                _fmt_mean(m["direct_force_mode_frac"], ".2f"),
                _fmt_mean(m["df_fallback_count"], ".1f"),
                _fmt_mean(m["df_force_norm_max_n"], ".3f"),
            ]
        if has_la:
            row += [
                _fmt_mean(m["look_at_theta_mean_deg"], ".2f"),
                _fmt_mean(m["look_at_fov_ratio"], ".1f"),
            ]
        if has_gk:
            row += [
                _fmt_mean(m.get("yield_dwell_s"), ".2f"),
                _fmt_mean(m.get("backup_stop_dwell_s"), ".2f"),
                _fmt_mean(m.get("gatekeeper_emergency_brake_dwell_s"), ".2f"),
            ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def write_aggregate_outputs(
    run_dirs,
    out_json: Optional[str] = None,
    out_md: Optional[str] = None,
    first_n: Optional[int] = None,
    *,
    separate_by_run_dir: bool = False,
    separate_by_provenance: bool = True,
) -> tuple[List[Dict[str, Any]], str, str]:
    """Compute aggregate, write ``aggregate.json`` and ``summary_table.md``, and return paths."""
    dirs = _as_dirs(run_dirs)
    result = aggregate(
        dirs,
        first_n=first_n,
        separate_by_run_dir=separate_by_run_dir,
        separate_by_provenance=separate_by_provenance,
    )
    json_path = os.path.expanduser(out_json) if out_json else os.path.join(dirs[0], "aggregate.json")
    md_path = (
        os.path.expanduser(out_md)
        if out_md
        else os.path.join(os.path.dirname(json_path) or dirs[0], "summary_table.md")
    )
    atomic_write_json(json_path, result, indent=2)
    atomic_write_text(md_path, summary_markdown_table(result), encoding="utf-8")
    return result, json_path, md_path


def _cell(stat: Dict[str, Any]) -> str:
    if not stat["n"]:
        return "-"
    values = ", ".join("-" if v is None else f"{v:.4g}" for v in stat["values"])
    return f"{stat['mean']:.4g} +/- {stat['std']:.3g} [{values}]"


def markdown_table(result: Sequence[Dict[str, Any]], metrics: Sequence[str]) -> str:
    header = ["metric"] + [f"{condition_label(g)} (n={g['trials']})" for g in result]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for name in metrics:
        lines.append("| " + " | ".join([name] + [_cell(g["metrics"][name]) for g in result]) + " |")
    lines.append(
        "| "
        + " | ".join(
            ["failures (not a success)"]
            + ["; ".join(g["failure_reasons"]) or "none" for g in result]
        )
        + " |"
    )
    lines.append(
        "| "
        + " | ".join(
            ["fallback reasons"]
            + [
                "; ".join(",".join(r) if r else "none" for r in g["fallback_reasons"])
                for g in result
            ]
        )
        + " |"
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("run_dirs", nargs="+")
    parser.add_argument("--out", help="output JSON (required with more than one run directory)")
    parser.add_argument("--table-out", help="output Markdown table path (default: summary_table.md)")
    parser.add_argument("--table", action="store_true", help="print detailed Markdown table of --metrics")
    parser.add_argument("--first-n", type=int, help="use only the first N trials of each condition")
    parser.add_argument("--metrics", nargs="+", default=KEY_METRICS, choices=sorted(METRICS))
    parser.add_argument("--refresh-logs", action="store_true")
    parser.add_argument("--resummarize", action="store_true")
    parser.add_argument(
        "--separate-by-run-dir",
        action="store_true",
        help="keep groups from distinct run directories separate instead of merging",
    )
    parser.add_argument(
        "--merge-provenance",
        action="store_true",
        help="allow merging trials with different provenance (not recommended)",
    )
    args = parser.parse_args()
    run_dirs = [os.path.expanduser(d) for d in args.run_dirs]
    if len(run_dirs) > 1 and not args.out:
        parser.error("--out is required with more than one run directory")
    if args.resummarize:
        from eval.gazebo.metrics.summary import summarize_trial

        for run_dir in run_dirs:
            for trial_json in sorted(glob.glob(os.path.join(run_dir, "*", "trial.json"))):
                summarize_trial(os.path.dirname(trial_json))
    if args.refresh_logs:
        from eval.gazebo.metrics.summary import refresh_log_sections

        for run_dir in run_dirs:
            for summary_json in sorted(glob.glob(os.path.join(run_dir, "*", "summary.json"))):
                refresh_log_sections(os.path.dirname(summary_json))
    result, json_path, md_path = write_aggregate_outputs(
        run_dirs,
        out_json=args.out,
        out_md=args.table_out,
        first_n=args.first_n,
        separate_by_run_dir=args.separate_by_run_dir,
        separate_by_provenance=not args.merge_provenance,
    )
    for g in result:
        print(
            f"{condition_label(g)}: n={g['trials']} failed={g['failed_trials']} "
            f"success={g['avoidance_success_rate']}"
        )
    print(f"wrote: {json_path}")
    print(f"wrote: {md_path}")
    if args.table:
        print()
        print(markdown_table(result, args.metrics))


if __name__ == "__main__":
    main()
