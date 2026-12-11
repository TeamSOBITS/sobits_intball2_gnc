"""Aggregate trials of one or more run directories by condition and emit summary_table.md."""

from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


def _get(summary: Dict[str, Any], *keys: str) -> Any:
    for k in keys:
        if not isinstance(summary, dict) or summary.get(k) is None:
            return None
        summary = summary[k]
    return summary


def _minco_only(summary: Dict[str, Any], value: Any) -> Any:
    return value if summary["scenario"].get("method") == "replan_minco" else None


def _failure_reason(summary: Dict[str, Any]) -> Optional[str]:
    if summary.get("avoidance_success"):
        return None
    if summary.get("collision"):
        return "collision"
    if not summary.get("goal_reached"):
        abort = (summary.get("log") or {}).get("abort_reason")
        return f"aborted: {abort}" if abort else "goal not reached"
    return "below the margin"


METRICS = {
    "final_goal_error_m": lambda s: s.get("final_goal_error_m"),
    "total_time_s": lambda s: _get(s, "motion", "total_time_s"),
    "pre_departure_s": lambda s: _get(s, "motion", "pre_departure_s"),
    "travel_time_s": lambda s: _get(s, "motion", "travel_time_s"),
    "path_length_m": lambda s: _get(s, "motion", "path_length_m"),
    "speed_max_mps": lambda s: _get(s, "motion", "speed_max_mps"),
    "speed_mean_mps": lambda s: _get(s, "motion", "speed_mean_mps"),
    "wall_closest_m": lambda s: _get(s, "closest_approach", "wall", "distance_m"),
    "human_closest_m": lambda s: min(
        (v["distance_m"] for k, v in (s.get("closest_approach") or {}).items() if k != "wall"),
        default=None,
    ),
    "cross_track_rms_m": lambda s: _get(s, "tracking", "position_cross_track_m", "rms"),
    "cross_track_max_m": lambda s: _get(s, "tracking", "position_cross_track_m", "max"),
    "tracking_attitude_rms_deg": lambda s: _get(s, "tracking", "attitude_deg", "rms"),
    "ref_attitude_step_max_deg": lambda s: _get(s, "tracking", "ref_attitude_step_max_deg"),
    "replan_att_jump_max_deg": lambda s: _get(s, "replan", "att_jump_deg", "max"),
    "tracking_attitude_max_deg": lambda s: _get(s, "tracking", "attitude_deg", "max"),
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


def _key(scenario: Dict[str, Any]):
    return (
        str(scenario["pattern"]).lower(),
        scenario["method"],
        scenario.get("envelope"),
        float(scenario["speed_mps"]),
        float(scenario["max_depth_m"]),
        scenario.get("depth_source", "virtual"),
        scenario.get("look_at_camera", scenario.get("face_travel_camera", "main")),
        scenario.get("attitude_mode", "face_travel"),
    )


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
        return {"n": 0, "mean": None, "std": None, "min": None, "max": None, "values": cleaned}
    a = np.asarray(finite_vals, dtype=float)
    return {
        "n": int(len(a)),
        "mean": float(a.mean()),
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


def aggregate(run_dirs, first_n: Optional[int] = None) -> List[Dict[str, Any]]:
    """Group trials across one or more run directories by condition."""
    groups: Dict[Any, Dict[str, Any]] = {}
    for run_dir in _as_dirs(run_dirs):
        for path in sorted(glob.glob(os.path.join(run_dir, "*", "summary.json"))):
            with open(path, encoding="utf-8") as f:
                summary = json.load(f)
            groups.setdefault(_key(summary["scenario"]), {"summaries": [], "failed": 0})[
                "summaries"
            ].append(summary)
        for path in sorted(glob.glob(os.path.join(run_dir, "*", "error.json"))):
            with open(path, encoding="utf-8") as f:
                error = json.load(f)
            groups.setdefault(_key(error["scenario"]), {"summaries": [], "failed": 0})[
                "failed"
            ] += 1

    result: List[Dict[str, Any]] = []
    for key in sorted(groups, key=lambda k: tuple(str(x) if x is None else x for x in k)):
        summaries, failed = groups[key]["summaries"], groups[key]["failed"]
        if first_n is not None:
            summaries = summaries[:first_n]
        n = len(summaries)

        def rate(field: str) -> Optional[float]:
            return sum(bool(s.get(field)) for s in summaries) / n if n else None

        result.append(
            {
                "pattern": key[0],
                "method": key[1],
                "envelope": key[2],
                "speed_mps": key[3],
                "max_depth_m": key[4],
                "depth_source": key[5],
                "look_at_camera": key[6],
                "attitude_mode": key[7],
                "trials": n,
                "failed_trials": failed,
                "avoidance_success_rate": rate("avoidance_success"),
                "goal_reached_rate": rate("goal_reached"),
                "goal_position_reached_rate": _rate_where_present(summaries, "goal_position_reached"),
                "collision_rate": rate("collision"),
                "fallback_reasons": [(s.get("replan") or {}).get("fallbacks") for s in summaries],
                "failure_reasons": [r for r in (_failure_reason(s) for s in summaries) if r],
                "metrics": {name: _stats([fn(s) for s in summaries]) for name, fn in METRICS.items()},
            }
        )
    return result


def condition_label(g: Dict[str, Any]) -> str:
    envelope = "" if g["envelope"] is None else (" env-on" if g["envelope"] else " env-off")
    source = " depth=stereo" if g["depth_source"] != "virtual" else ""
    camera = " cam=stereo" if g.get("look_at_camera", "main") != "main" else ""
    att = " look_at" if g.get("attitude_mode", "face_travel") == "look_at" else ""
    return (
        f"{g['pattern']} {g['method']}{envelope} "
        f"v={g['speed_mps']:g} d={g['max_depth_m']:g}{source}{camera}{att}"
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

    cols = [
        "Pattern",
        "Method",
        "Speed (m/s)",
        "Attitude",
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

    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for g in result:
        m = g["metrics"]
        row = [
            str(g["pattern"]),
            str(g["method"]),
            f"{g['speed_mps']:g}",
            str(g.get("attitude_mode", "face_travel")),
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
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def write_aggregate_outputs(
    run_dirs,
    out_json: Optional[str] = None,
    out_md: Optional[str] = None,
    first_n: Optional[int] = None,
) -> tuple[List[Dict[str, Any]], str, str]:
    """Compute aggregate, write ``aggregate.json`` and ``summary_table.md``, and return paths."""
    dirs = _as_dirs(run_dirs)
    result = aggregate(dirs, first_n=first_n)
    json_path = os.path.expanduser(out_json) if out_json else os.path.join(dirs[0], "aggregate.json")
    md_path = (
        os.path.expanduser(out_md)
        if out_md
        else os.path.join(os.path.dirname(json_path) or dirs[0], "summary_table.md")
    )
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(summary_markdown_table(result))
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
    args = parser.parse_args()
    run_dirs = [os.path.expanduser(d) for d in args.run_dirs]
    if len(run_dirs) > 1 and not args.out:
        parser.error("--out is required with more than one run directory")
    if args.resummarize:
        from gazebo_eval.metrics.summary import summarize_trial

        for run_dir in run_dirs:
            for trial_json in sorted(glob.glob(os.path.join(run_dir, "*", "trial.json"))):
                summarize_trial(os.path.dirname(trial_json))
    if args.refresh_logs:
        from gazebo_eval.metrics.summary import refresh_log_sections

        for run_dir in run_dirs:
            for summary_json in sorted(glob.glob(os.path.join(run_dir, "*", "summary.json"))):
                refresh_log_sections(os.path.dirname(summary_json))
    result, json_path, md_path = write_aggregate_outputs(
        run_dirs, out_json=args.out, out_md=args.table_out, first_n=args.first_n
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
