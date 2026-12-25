#!/usr/bin/env python3
"""Compare Headless evaluation results against archived Gazebo baselines (Gate 1).

Reads archived Gazebo ``summary.json`` (and optional ``trial.json`` / ``control.csv``)
strictly read-only via ``git ls-tree`` / ``git show`` (default ref:
``data/gazebo-results-20261211``) or from a local directory, normalizes them alongside
Headless ``metrics.json`` / ``results.json`` outputs, and emits per-pattern comparison
tables in Markdown and JSON.

Design reference: ``docs/headless_runtime_design.md`` section 10.3.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

DEFAULT_GAZEBO_REF = "data/gazebo-results-20261211"
DEFAULT_GAZEBO_DIRS: tuple[str, ...] = (
    "experiment_data/gazebo_s106_53d34970_20261220",
    "experiment_data/gazebo_6d28f45a_20261219",
)
DEFAULT_PATTERNS: tuple[str, ...] = (
    "gz_narrow_2h",
    "gz_patrol_1",
    "gz_cross_1",
    "gz_headon_corridor_pass",
    "gz_predepart_retry",
)
DEFAULT_PATTERN_ARCHIVE_DIRS: dict[str, str] = {
    "gz_narrow_2h": "experiment_data/gazebo_s106_53d34970_20261220",
    "gz_patrol_1": "experiment_data/gazebo_s106_53d34970_20261220",
    "gz_cross_1": "experiment_data/gazebo_s106_53d34970_20261220",
    "gz_headon_corridor_pass": "experiment_data/gazebo_s106_53d34970_20261220",
    "gz_predepart_retry": "experiment_data/gazebo_6d28f45a_20261219",
}
HEADLESS_ONLY_PATTERNS: tuple[str, ...] = ("dead_end_blocked",)

DEFAULT_SPEED_MPS = 0.15
DEFAULT_MAX_DEPTH_M = 2.5
DEFAULT_DEPTH_SOURCE = "virtual"
DEFAULT_ATTITUDE_MODE = "face_travel"
DUTY_SATURATION = 0.989  # Matches eval/gazebo/metrics/trajectory.py:DUTY_SATURATION


def _repo_root_default() -> Path:
    return Path(__file__).resolve().parents[2]


def _finite_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def _as_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _get_nested(data: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    cur: Any = data
    for key in keys:
        if not isinstance(cur, Mapping) or key not in cur:
            return default
        cur = cur[key]
    return cur


def _median(values: Sequence[float]) -> float | None:
    clean = [v for v in values if math.isfinite(v)]
    if not clean:
        return None
    return float(statistics.median(clean))


def _min(values: Sequence[float]) -> float | None:
    clean = [v for v in values if math.isfinite(v)]
    if not clean:
        return None
    return float(min(clean))


def _max(values: Sequence[float]) -> float | None:
    clean = [v for v in values if math.isfinite(v)]
    if not clean:
        return None
    return float(max(clean))


def _collect_floats(records: Sequence[Mapping[str, Any]], key: str) -> list[float]:
    out: list[float] = []
    for rec in records:
        val = _finite_float(rec.get(key))
        if val is not None:
            out.append(val)
    return out


def _parse_control_csv_fallback(csv_text: str) -> dict[str, float | int | None]:
    """Extract fallback fan-duty statistics from Gazebo ``control.csv`` text."""
    reader = csv.DictReader(io.StringIO(csv_text))
    duty_cols = [f"duty{i}" for i in range(8)]
    if not reader.fieldnames or not any(c in reader.fieldnames for c in duty_cols):
        return {}
    present_cols = [c for c in duty_cols if c in reader.fieldnames]
    row_count = 0
    sat_rows = 0
    zero_dropouts = 0
    duty_sum = 0.0
    duty_n = 0
    for row in reader:
        vals: list[float] = []
        for col in present_cols:
            v = _finite_float(row.get(col))
            if v is not None:
                vals.append(v)
        if not vals:
            continue
        row_count += 1
        duty_sum += sum(vals)
        duty_n += len(vals)
        if any(v >= DUTY_SATURATION for v in vals):
            sat_rows += 1
        if all(abs(v) <= 1e-9 for v in vals):
            zero_dropouts += 1
    if row_count == 0 or duty_n == 0:
        return {}
    return {
        "fan_duty_mean": duty_sum / float(duty_n),
        "fan_duty_sat_frac": float(sat_rows) / float(row_count),
        "zero_dropouts": zero_dropouts,
    }


def normalize_gazebo_record(
    summary: Mapping[str, Any],
    *,
    source: str,
    trial_meta: Mapping[str, Any] | None = None,
    control_csv_text: str | None = None,
) -> dict[str, Any]:
    """Normalize a single Gazebo ``summary.json`` into the shared comparison schema."""
    scenario = summary.get("scenario") if isinstance(summary.get("scenario"), Mapping) else {}
    pattern = str(scenario.get("pattern") or summary.get("pattern") or "")
    method = str(scenario.get("method") or summary.get("method") or "")
    speed_mps = _finite_float(scenario.get("speed_mps"))
    max_depth_m = _finite_float(scenario.get("max_depth_m"))
    depth_source = str(scenario.get("depth_source") or "")
    attitude_mode = str(scenario.get("attitude_mode") or "")

    goal_reached = bool(summary.get("goal_reached", False))
    collision = bool(summary.get("collision", False))
    if "avoidance_success" in summary and summary.get("avoidance_success") is not None:
        success = bool(summary.get("avoidance_success"))
    else:
        success = bool(goal_reached and not collision)

    travel_time_s = _finite_float(_get_nested(summary, "motion", "travel_time_s"))
    total_time_s = _finite_float(_get_nested(summary, "motion", "total_time_s"))
    path_length_m = _finite_float(_get_nested(summary, "motion", "path_length_m"))
    max_speed_mps = _finite_float(_get_nested(summary, "motion", "speed_max_mps"))

    fan_duty_mean = _finite_float(_get_nested(summary, "fan_duty", "mean"))
    fan_duty_sat_frac = _finite_float(_get_nested(summary, "fan_duty", "saturated_fraction"))
    zero_dropouts = _as_int(_get_nested(summary, "fan_duty", "zero_dropouts"))

    if control_csv_text and (
        fan_duty_mean is None or fan_duty_sat_frac is None or zero_dropouts is None
    ):
        fallback = _parse_control_csv_fallback(control_csv_text)
        if fan_duty_mean is None:
            fan_duty_mean = _finite_float(fallback.get("fan_duty_mean"))
        if fan_duty_sat_frac is None:
            fan_duty_sat_frac = _finite_float(fallback.get("fan_duty_sat_frac"))
        if zero_dropouts is None:
            zero_dropouts = _as_int(fallback.get("zero_dropouts"))

    solve_p95_s = _finite_float(_get_nested(summary, "replan", "solve_s", "p95"))
    solve_max_s = _finite_float(_get_nested(summary, "replan", "solve_s", "max"))
    lag_p95_s = _finite_float(_get_nested(summary, "replan", "lag_s", "p95"))
    lag_max_s = _finite_float(_get_nested(summary, "replan", "lag_s", "max"))

    code_commit = _get_nested(summary, "provenance", "code_commit")
    if not code_commit and isinstance(trial_meta, Mapping):
        code_commit = trial_meta.get("code_commit")

    gk = summary.get("gatekeeper") if isinstance(summary.get("gatekeeper"), Mapping) else {}
    gk_final_state = gk.get("final_state")

    return {
        "origin": "gazebo",
        "source": source,
        "pattern": pattern,
        "method": method,
        "code_commit": str(code_commit) if code_commit else None,
        "speed_mps": speed_mps,
        "max_depth_m": max_depth_m,
        "depth_source": depth_source,
        "attitude_mode": attitude_mode,
        "success": success,
        "arrived": goal_reached,
        "collision": collision,
        "time_s": travel_time_s if travel_time_s is not None else total_time_s,
        "total_time_s": total_time_s,
        "path_length_m": path_length_m,
        "min_wall_clearance_m": _finite_float(summary.get("full_min_wall_m")),
        "min_human_clearance_m": _finite_float(summary.get("full_min_human_m")),
        "pos_track_err_rms_m": _finite_float(
            _get_nested(summary, "tracking", "setpoint_distance_m", "rms")
        ),
        "att_err_rms_deg": _finite_float(
            _get_nested(summary, "tracking", "attitude_deg", "rms")
        ),
        "heading_err_rms_deg": _finite_float(
            _get_nested(summary, "tracking", "heading_err_rms_deg")
        ),
        "max_speed_mps": max_speed_mps,
        "fan_duty_mean": fan_duty_mean,
        "fan_duty_sat_frac": fan_duty_sat_frac,
        "zero_dropouts": zero_dropouts,
        "wrench_usage_p95": _finite_float(
            _get_nested(summary, "wrench_usage", "total", "p95")
        ),
        "wrench_usage_max": _finite_float(
            _get_nested(summary, "wrench_usage", "total", "max")
        ),
        "replan_count": _finite_float(_get_nested(summary, "replan", "replans")),
        "replan_failures": _finite_float(
            _get_nested(summary, "replan", "rest_replan_failures", "count")
        ),
        "replan_solve_p95_ms": solve_p95_s * 1000.0 if solve_p95_s is not None else None,
        "replan_solve_max_ms": solve_max_s * 1000.0 if solve_max_s is not None else None,
        "replan_lag_p95_ms": lag_p95_s * 1000.0 if lag_p95_s is not None else None,
        "replan_lag_max_ms": lag_max_s * 1000.0 if lag_max_s is not None else None,
        "gk_final_state": str(gk_final_state) if gk_final_state else None,
        "gk_transition_count": _finite_float(gk.get("transition_count")),
        "gk_yield_dwell_s": _finite_float(gk.get("yield_dwell_s")),
        "gk_backup_stop_dwell_s": _finite_float(gk.get("backup_stop_dwell_s")),
        "gk_emergency_brake_dwell_s": _finite_float(
            gk.get("gatekeeper_emergency_brake_dwell_s")
        ),
        "gk_safe_hold_dwell_s": _finite_float(gk.get("safe_hold_dwell_s")),
    }


def normalize_headless_record(
    item: Mapping[str, Any],
    *,
    source: str,
) -> dict[str, Any]:
    """Normalize a single Headless ``metrics.json`` / ``TrialResult`` record."""
    scenario = item.get("scenario") if isinstance(item.get("scenario"), Mapping) else {}
    metrics = item.get("metrics") if isinstance(item.get("metrics"), Mapping) else item

    pattern = str(
        item.get("pattern")
        or scenario.get("pattern")
        or metrics.get("pattern")
        or ""
    )
    method = str(
        item.get("method")
        or scenario.get("method")
        or metrics.get("method")
        or ""
    )
    attitude_mode = str(
        metrics.get("attitude_mode")
        or item.get("attitude_mode")
        or scenario.get("attitude_mode")
        or ""
    )
    arrived = bool(metrics.get("arrived", False))
    collision = bool(metrics.get("collision", False))
    if "success" in metrics and metrics.get("success") is not None:
        success = bool(metrics.get("success"))
    elif "success" in item and item.get("success") is not None:
        success = bool(item.get("success"))
    else:
        success = bool(arrived and not collision)

    gk = metrics.get("gatekeeper") if isinstance(metrics.get("gatekeeper"), Mapping) else {}
    gk_final_state = (
        gk.get("final_state")
        or metrics.get("gatekeeper_final_state")
        or item.get("gatekeeper_final_state")
    )
    gk_transitions = _finite_float(
        gk.get("transition_count")
        if gk.get("transition_count") is not None
        else metrics.get("gatekeeper_transition_count", metrics.get("gk_transition_count"))
    )
    gk_yield = _finite_float(
        gk.get("yield_dwell_s")
        if gk.get("yield_dwell_s") is not None
        else metrics.get("yield_dwell_s")
    )
    gk_backup = _finite_float(
        gk.get("backup_stop_dwell_s")
        if gk.get("backup_stop_dwell_s") is not None
        else metrics.get("backup_stop_dwell_s")
    )
    gk_ebrake = _finite_float(
        gk.get("gatekeeper_emergency_brake_dwell_s")
        if gk.get("gatekeeper_emergency_brake_dwell_s") is not None
        else metrics.get(
            "gatekeeper_emergency_brake_dwell_s",
            metrics.get("emergency_brake_dwell_s"),
        )
    )
    gk_safe_hold = _finite_float(
        gk.get("safe_hold_dwell_s")
        if gk.get("safe_hold_dwell_s") is not None
        else metrics.get("safe_hold_dwell_s")
    )

    replan_failures = metrics.get("replan_failures")
    if replan_failures is None:
        replan_failures = metrics.get("replan_failed")

    wrench_p95 = metrics.get("wrench_usage_p95")
    if wrench_p95 is None:
        wrench_p95 = metrics.get("actual_wrench_usage_p95")
    wrench_max = metrics.get("wrench_usage_max")
    if wrench_max is None:
        wrench_max = metrics.get("actual_wrench_usage_max")

    flight_time_s = _finite_float(metrics.get("flight_time_s"))
    pre_align_s = _finite_float(metrics.get("pre_align_s"))
    explicit_travel_time_s = _finite_float(metrics.get("travel_time_s"))
    if explicit_travel_time_s is not None:
        travel_time_s = explicit_travel_time_s
    elif flight_time_s is not None and pre_align_s is not None and pre_align_s > 0.0:
        travel_time_s = max(0.0, flight_time_s - pre_align_s)
    else:
        travel_time_s = flight_time_s

    return {
        "origin": "headless",
        "source": source,
        "pattern": pattern,
        "method": method,
        "code_commit": None,
        "speed_mps": _finite_float(metrics.get("max_vel_mps", scenario.get("speed_mps"))),
        "max_depth_m": _finite_float(metrics.get("max_depth_m", scenario.get("max_depth_m"))),
        "depth_source": str(metrics.get("depth_source") or scenario.get("depth_source") or ""),
        "attitude_mode": attitude_mode,
        "success": success,
        "arrived": arrived,
        "collision": collision,
        "time_s": travel_time_s,
        "total_time_s": flight_time_s,
        "pre_align_s": pre_align_s,
        "path_length_m": _finite_float(
            metrics.get("travel_path_length_m", metrics.get("path_length_m"))
        ),
        "min_wall_clearance_m": _finite_float(metrics.get("min_wall_clearance_m")),
        "min_human_clearance_m": _finite_float(metrics.get("min_human_clearance_m")),
        "pos_track_err_rms_m": _finite_float(metrics.get("track_err_rms_m")),
        "att_err_rms_deg": _finite_float(metrics.get("att_err_rms_deg")),
        "heading_err_rms_deg": _finite_float(metrics.get("heading_err_rms_deg")),
        "max_speed_mps": _finite_float(metrics.get("max_speed_mps")),
        "fan_duty_mean": _finite_float(metrics.get("fan_duty_mean")),
        "fan_duty_sat_frac": _finite_float(metrics.get("fan_saturation_frac")),
        "zero_dropouts": _as_int(metrics.get("zero_dropouts")),
        "wrench_usage_p95": _finite_float(wrench_p95),
        "wrench_usage_max": _finite_float(wrench_max),
        "replan_count": _finite_float(metrics.get("replan_count")),
        "replan_failures": _finite_float(replan_failures),
        "replan_solve_p95_ms": _finite_float(metrics.get("solve_p95_ms")),
        "replan_solve_max_ms": _finite_float(metrics.get("solve_max_ms")),
        "replan_lag_p95_ms": _finite_float(metrics.get("plan_lag_p95_ms")),
        "replan_lag_max_ms": _finite_float(metrics.get("plan_lag_max_ms")),
        "gk_final_state": str(gk_final_state) if gk_final_state else None,
        "gk_transition_count": gk_transitions,
        "gk_yield_dwell_s": gk_yield,
        "gk_backup_stop_dwell_s": gk_backup,
        "gk_emergency_brake_dwell_s": gk_ebrake,
        "gk_safe_hold_dwell_s": gk_safe_hold,
    }


def _matches_gazebo_filter(
    rec: Mapping[str, Any],
    *,
    patterns: set[str] | None,
    speed_mps: float | None,
    max_depth_m: float | None,
    depth_source: str | None,
    attitude_mode: str | None,
) -> bool:
    if patterns is not None and rec.get("pattern") not in patterns:
        return False
    if speed_mps is not None:
        rs = _finite_float(rec.get("speed_mps"))
        if rs is None or abs(rs - speed_mps) > 1e-6:
            return False
    if max_depth_m is not None:
        rd = _finite_float(rec.get("max_depth_m"))
        if rd is None or abs(rd - max_depth_m) > 1e-6:
            return False
    if depth_source is not None and rec.get("depth_source") != depth_source:
        return False
    if attitude_mode is not None and rec.get("attitude_mode") != attitude_mode:
        return False
    return True


def _run_git(repo_root: Path, args: Sequence[str]) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo_root),
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return proc.stdout


def load_gazebo_from_git(
    *,
    repo_root: Path,
    ref: str = DEFAULT_GAZEBO_REF,
    dirs: Sequence[str] = DEFAULT_GAZEBO_DIRS,
    patterns: Sequence[str] | None = DEFAULT_PATTERNS,
    speed_mps: float | None = DEFAULT_SPEED_MPS,
    max_depth_m: float | None = DEFAULT_MAX_DEPTH_M,
    depth_source: str | None = DEFAULT_DEPTH_SOURCE,
    attitude_mode: str | None = DEFAULT_ATTITUDE_MODE,
    read_control_csv: bool = False,
    pattern_archive_dirs: Mapping[str, str] | None = DEFAULT_PATTERN_ARCHIVE_DIRS,
) -> list[dict[str, Any]]:
    """Load Gazebo trial summaries read-only from a git ref using ``git ls-tree``/``show``."""
    pattern_set = set(patterns) if patterns is not None else None
    ls_out = _run_git(repo_root, ["ls-tree", "-r", "--name-only", ref, "--", *dirs])
    all_paths = [line.strip() for line in ls_out.splitlines() if line.strip()]
    path_set = set(all_paths)
    summary_paths = sorted(p for p in all_paths if p.endswith("/summary.json") or p == "summary.json")

    records: list[dict[str, Any]] = []
    for sp in summary_paths:
        # Fast pre-filter by path segment when possible (avoid fetching unrelated trials).
        if pattern_set is not None and not any(pat in sp for pat in pattern_set):
            continue
        raw_summary = _run_git(repo_root, ["show", f"{ref}:{sp}"])
        summary = json.loads(raw_summary)
        if not isinstance(summary, Mapping):
            continue

        base_dir = sp.rsplit("/", 1)[0] if "/" in sp else ""
        trial_meta: Mapping[str, Any] | None = None
        trial_path = f"{base_dir}/trial.json" if base_dir else "trial.json"
        if trial_path in path_set and not _get_nested(summary, "provenance", "code_commit"):
            raw_trial = _run_git(repo_root, ["show", f"{ref}:{trial_path}"])
            parsed_trial = json.loads(raw_trial)
            if isinstance(parsed_trial, Mapping):
                trial_meta = parsed_trial

        csv_text: str | None = None
        if read_control_csv and _get_nested(summary, "fan_duty", "mean") is None:
            csv_path = f"{base_dir}/control.csv" if base_dir else "control.csv"
            if csv_path in path_set:
                csv_text = _run_git(repo_root, ["show", f"{ref}:{csv_path}"])

        rec = normalize_gazebo_record(
            summary,
            source=f"{ref}:{sp}",
            trial_meta=trial_meta,
            control_csv_text=csv_text,
        )
        if pattern_archive_dirs:
            required_prefix = pattern_archive_dirs.get(str(rec.get("pattern") or ""))
            if required_prefix and not sp.startswith(required_prefix.rstrip("/") + "/"):
                continue
        if _matches_gazebo_filter(
            rec,
            patterns=pattern_set,
            speed_mps=speed_mps,
            max_depth_m=max_depth_m,
            depth_source=depth_source,
            attitude_mode=attitude_mode,
        ):
            records.append(rec)

    return records


def load_gazebo_from_dir(
    root: Path,
    *,
    patterns: Sequence[str] | None = DEFAULT_PATTERNS,
    speed_mps: float | None = DEFAULT_SPEED_MPS,
    max_depth_m: float | None = DEFAULT_MAX_DEPTH_M,
    depth_source: str | None = DEFAULT_DEPTH_SOURCE,
    attitude_mode: str | None = DEFAULT_ATTITUDE_MODE,
    read_control_csv: bool = False,
) -> list[dict[str, Any]]:
    """Load Gazebo trial summaries read-only from a local directory tree."""
    pattern_set = set(patterns) if patterns is not None else None
    summary_paths = sorted(root.rglob("summary.json"))
    records: list[dict[str, Any]] = []
    for sp in summary_paths:
        summary = json.loads(sp.read_text(encoding="utf-8"))
        if not isinstance(summary, Mapping):
            continue
        trial_meta: Mapping[str, Any] | None = None
        tp = sp.parent / "trial.json"
        if tp.is_file() and not _get_nested(summary, "provenance", "code_commit"):
            parsed_trial = json.loads(tp.read_text(encoding="utf-8"))
            if isinstance(parsed_trial, Mapping):
                trial_meta = parsed_trial
        csv_text: str | None = None
        if read_control_csv and _get_nested(summary, "fan_duty", "mean") is None:
            cp = sp.parent / "control.csv"
            if cp.is_file():
                csv_text = cp.read_text(encoding="utf-8")
        rec = normalize_gazebo_record(
            summary,
            source=str(sp),
            trial_meta=trial_meta,
            control_csv_text=csv_text,
        )
        if _matches_gazebo_filter(
            rec,
            patterns=pattern_set,
            speed_mps=speed_mps,
            max_depth_m=max_depth_m,
            depth_source=depth_source,
            attitude_mode=attitude_mode,
        ):
            records.append(rec)
    return records


def load_headless_results(path: Path) -> list[dict[str, Any]]:
    """Load Headless results from a JSON file or directory of ``metrics.json`` files."""
    if path.is_dir():
        results_file = path / "results.json"
        if results_file.is_file():
            return load_headless_results(results_file)
        records: list[dict[str, Any]] = []
        for mp in sorted(path.rglob("metrics.json")):
            data = json.loads(mp.read_text(encoding="utf-8"))
            if isinstance(data, Mapping):
                records.append(normalize_headless_record(data, source=str(mp)))
        return records

    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        items = payload
    elif isinstance(payload, Mapping):
        if isinstance(payload.get("trials"), list):
            items = payload["trials"]
        elif isinstance(payload.get("results"), list):
            items = payload["results"]
        else:
            items = [payload]
    else:
        raise ValueError(f"Unsupported headless JSON root type: {type(payload).__name__}")

    records = []
    for idx, item in enumerate(items):
        if not isinstance(item, Mapping):
            continue
        records.append(normalize_headless_record(item, source=f"{path}#{idx}"))
    return records


def aggregate_records(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate normalized trial records for a single pattern."""
    n = len(records)
    if n == 0:
        return {"n": 0}

    success_count = sum(1 for r in records if r.get("success"))
    collision_count = sum(1 for r in records if r.get("collision"))
    times = _collect_floats(records, "time_s")
    total_times = _collect_floats(records, "total_time_s")
    path_lengths = _collect_floats(records, "path_length_m")
    wall_clrs = _collect_floats(records, "min_wall_clearance_m")
    human_clrs = _collect_floats(records, "min_human_clearance_m")
    pos_errs = _collect_floats(records, "pos_track_err_rms_m")
    att_errs = _collect_floats(records, "att_err_rms_deg")
    heading_errs = _collect_floats(records, "heading_err_rms_deg")
    max_speeds = _collect_floats(records, "max_speed_mps")
    fan_means = _collect_floats(records, "fan_duty_mean")
    fan_sats = _collect_floats(records, "fan_duty_sat_frac")
    dropouts = [int(r["zero_dropouts"]) for r in records if r.get("zero_dropouts") is not None]
    wrench_p95s = _collect_floats(records, "wrench_usage_p95")
    wrench_maxs = _collect_floats(records, "wrench_usage_max")
    replans = _collect_floats(records, "replan_count")
    replan_fails = _collect_floats(records, "replan_failures")
    solve_p95s = _collect_floats(records, "replan_solve_p95_ms")
    solve_maxs = _collect_floats(records, "replan_solve_max_ms")
    lag_p95s = _collect_floats(records, "replan_lag_p95_ms")
    lag_maxs = _collect_floats(records, "replan_lag_max_ms")
    gk_trans = _collect_floats(records, "gk_transition_count")
    gk_yield = _collect_floats(records, "gk_yield_dwell_s")
    gk_backup = _collect_floats(records, "gk_backup_stop_dwell_s")
    gk_ebrake = _collect_floats(records, "gk_emergency_brake_dwell_s")
    gk_safe_hold = _collect_floats(records, "gk_safe_hold_dwell_s")

    gk_final_states: dict[str, int] = {}
    for r in records:
        st = r.get("gk_final_state")
        if st:
            gk_final_states[str(st)] = gk_final_states.get(str(st), 0) + 1

    commits = sorted({str(r["code_commit"]) for r in records if r.get("code_commit")})
    methods = sorted({str(r["method"]) for r in records if r.get("method")})

    return {
        "n": n,
        "methods": methods,
        "code_commits": commits,
        "success_count": success_count,
        "success_rate": float(success_count) / float(n),
        "collision_count": collision_count,
        "time_s": {
            "min": _min(times),
            "median": _median(times),
            "max": _max(times),
        },
        "total_time_s_median": _median(total_times),
        "path_length_m_median": _median(path_lengths),
        "min_wall_clearance_m_min": _min(wall_clrs),
        "min_wall_clearance_m_median": _median(wall_clrs),
        "min_human_clearance_m_min": _min(human_clrs),
        "min_human_clearance_m_median": _median(human_clrs),
        "pos_track_err_rms_m_median": _median(pos_errs),
        "att_err_rms_deg_median": _median(att_errs),
        "heading_err_rms_deg_median": _median(heading_errs),
        "max_speed_mps_median": _median(max_speeds),
        "fan_duty_mean_median": _median(fan_means),
        "fan_duty_sat_frac_median": _median(fan_sats),
        "zero_dropouts_total": sum(dropouts) if dropouts else None,
        "wrench_usage_p95_median": _median(wrench_p95s),
        "wrench_usage_max_median": _median(wrench_maxs),
        "replan_count_median": _median(replans),
        "replan_failures_total": int(sum(replan_fails)) if replan_fails else 0,
        "replan_solve_p95_ms_median": _median(solve_p95s),
        "replan_solve_max_ms_median": _median(solve_maxs),
        "replan_lag_p95_ms_median": _median(lag_p95s),
        "replan_lag_max_ms_median": _median(lag_maxs),
        "gk_transition_count_median": _median(gk_trans),
        "gk_yield_dwell_s_median": _median(gk_yield),
        "gk_backup_stop_dwell_s_median": _median(gk_backup),
        "gk_emergency_brake_dwell_s_median": _median(gk_ebrake),
        "gk_safe_hold_dwell_s_median": _median(gk_safe_hold),
        "gk_final_states": gk_final_states,
        "sources": [str(r["source"]) for r in records],
    }


def _diff(headless_val: Any, gazebo_val: Any) -> float | None:
    hf = _finite_float(headless_val)
    gf = _finite_float(gazebo_val)
    if hf is None or gf is None:
        return None
    return hf - gf


def _pct_diff(headless_val: Any, gazebo_val: Any) -> float | None:
    hf = _finite_float(headless_val)
    gf = _finite_float(gazebo_val)
    if hf is None or gf is None or abs(gf) < 1e-12:
        return None
    return (hf - gf) / gf * 100.0


def build_comparison_report(
    gazebo_records: Sequence[Mapping[str, Any]],
    headless_records: Sequence[Mapping[str, Any]] = (),
    *,
    gazebo_ref: str = DEFAULT_GAZEBO_REF,
    target_patterns: Sequence[str] = DEFAULT_PATTERNS,
    filters: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Group records by pattern and compute Gazebo vs Headless parity deltas."""
    gz_by_pat: dict[str, list[Mapping[str, Any]]] = {}
    for rec in gazebo_records:
        pat = str(rec.get("pattern") or "")
        if pat:
            gz_by_pat.setdefault(pat, []).append(rec)

    hl_by_pat: dict[str, list[Mapping[str, Any]]] = {}
    for rec in headless_records:
        pat = str(rec.get("pattern") or "")
        if pat:
            hl_by_pat.setdefault(pat, []).append(rec)

    ordered_patterns: list[str] = []
    seen: set[str] = set()
    for pat in list(target_patterns) + list(HEADLESS_ONLY_PATTERNS):
        if pat in seen:
            continue
        if pat in target_patterns or pat in gz_by_pat or pat in hl_by_pat:
            ordered_patterns.append(pat)
            seen.add(pat)
    for pat in sorted(set(gz_by_pat) | set(hl_by_pat)):
        if pat not in seen:
            ordered_patterns.append(pat)
            seen.add(pat)

    rows: list[dict[str, Any]] = []
    for pat in ordered_patterns:
        gz_agg = aggregate_records(gz_by_pat.get(pat, ()))
        hl_agg = aggregate_records(hl_by_pat.get(pat, ()))
        has_gz = gz_agg["n"] > 0
        has_hl = hl_agg["n"] > 0
        if has_gz and has_hl:
            status = "compared"
        elif has_gz:
            status = "gazebo_only"
        elif has_hl:
            status = "headless_only"
        else:
            status = "missing"

        delta: dict[str, Any] = {}
        if has_gz and has_hl:
            delta = {
                "success_rate_pt": _diff(
                    hl_agg["success_rate"] * 100.0, gz_agg["success_rate"] * 100.0
                ),
                "time_s_median": _diff(
                    hl_agg["time_s"]["median"], gz_agg["time_s"]["median"]
                ),
                "time_s_median_pct": _pct_diff(
                    hl_agg["time_s"]["median"], gz_agg["time_s"]["median"]
                ),
                "path_length_m_median": _diff(
                    hl_agg["path_length_m_median"], gz_agg["path_length_m_median"]
                ),
                "min_wall_clearance_m_median": _diff(
                    hl_agg["min_wall_clearance_m_median"],
                    gz_agg["min_wall_clearance_m_median"],
                ),
                "min_human_clearance_m_median": _diff(
                    hl_agg["min_human_clearance_m_median"],
                    gz_agg["min_human_clearance_m_median"],
                ),
                "pos_track_err_rms_m_median": _diff(
                    hl_agg["pos_track_err_rms_m_median"],
                    gz_agg["pos_track_err_rms_m_median"],
                ),
                "att_err_rms_deg_median": _diff(
                    hl_agg["att_err_rms_deg_median"], gz_agg["att_err_rms_deg_median"]
                ),
                "fan_duty_sat_frac_median": _diff(
                    hl_agg["fan_duty_sat_frac_median"],
                    gz_agg["fan_duty_sat_frac_median"],
                ),
                "wrench_usage_p95_median": _diff(
                    hl_agg["wrench_usage_p95_median"],
                    gz_agg["wrench_usage_p95_median"],
                ),
                "replan_solve_p95_ms_median": _diff(
                    hl_agg["replan_solve_p95_ms_median"],
                    gz_agg["replan_solve_p95_ms_median"],
                ),
                "replan_lag_p95_ms_median": _diff(
                    hl_agg["replan_lag_p95_ms_median"],
                    gz_agg["replan_lag_p95_ms_median"],
                ),
            }

        rows.append(
            {
                "pattern": pat,
                "status": status,
                "gazebo": gz_agg,
                "headless": hl_agg,
                "delta": delta,
            }
        )

    return {
        "gazebo_ref": gazebo_ref,
        "filters": dict(filters or {}),
        "gazebo_trial_count": len(gazebo_records),
        "headless_trial_count": len(headless_records),
        "patterns": rows,
    }


def _fmt(val: Any, digits: int = 3, suffix: str = "") -> str:
    fv = _finite_float(val)
    if fv is None:
        return "—"
    return f"{fv:.{digits}f}{suffix}"


def _fmt_time_range(time_dict: Mapping[str, Any] | None) -> str:
    if not time_dict:
        return "—"
    tmin = _finite_float(time_dict.get("min"))
    tmed = _finite_float(time_dict.get("median"))
    tmax = _finite_float(time_dict.get("max"))
    if tmed is None:
        return "—"
    if tmin is not None and tmax is not None and abs(tmax - tmin) > 1e-6:
        return f"{tmed:.1f} ({tmin:.1f}–{tmax:.1f})"
    return f"{tmed:.1f}"


def _fmt_success(agg: Mapping[str, Any]) -> str:
    n = int(agg.get("n", 0))
    if n == 0:
        return "—"
    sc = int(agg.get("success_count", 0))
    rate = float(agg.get("success_rate", 0.0)) * 100.0
    return f"{sc}/{n} ({rate:.0f}%)"


def _fmt_gk(agg: Mapping[str, Any]) -> str:
    if int(agg.get("n", 0)) == 0:
        return "—"
    parts: list[str] = []
    tr = _finite_float(agg.get("gk_transition_count_median"))
    if tr is not None:
        parts.append(f"tr={tr:.1f}")
    for label, key in (
        ("y", "gk_yield_dwell_s_median"),
        ("b", "gk_backup_stop_dwell_s_median"),
        ("e", "gk_emergency_brake_dwell_s_median"),
        ("sh", "gk_safe_hold_dwell_s_median"),
    ):
        v = _finite_float(agg.get(key))
        if v is not None and v > 0.0:
            parts.append(f"{label}={v:.1f}s")
    if not parts:
        states = agg.get("gk_final_states") or {}
        if states:
            return ",".join(f"{k}:{v}" for k, v in sorted(states.items()))
        return "—"
    return " ".join(parts)


def format_markdown(report: Mapping[str, Any], *, gazebo_only: bool = False) -> str:
    """Format a comparison report as Markdown tables."""
    lines: list[str] = []
    ref = report.get("gazebo_ref", DEFAULT_GAZEBO_REF)
    filt = report.get("filters") or {}
    filt_desc = ", ".join(f"{k}={v}" for k, v in filt.items() if v is not None)
    title = "Gazebo Baseline Summary (Gate 1)" if gazebo_only else "Gazebo vs Headless Parity (Gate 1)"
    lines.append(f"## {title}")
    lines.append(f"- Reference: `{ref}` (trials: {report.get('gazebo_trial_count', 0)})")
    if not gazebo_only:
        lines.append(f"- Headless trials: {report.get('headless_trial_count', 0)}")
    if filt_desc:
        lines.append(f"- Filters: {filt_desc}")
    lines.append("")

    if gazebo_only:
        lines.append(
            "| Pattern | N | Success | Travel time s med (min–max) | Path m | Wall clr m | Human clr m | "
            "Pos RMS m | Att RMS deg | Fan sat% | Dropouts | Wrench p95 | Replan n | Solve p95 ms | Lag p95 ms | GK |"
        )
        lines.append(
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"
        )
        for row in report.get("patterns", ()):
            gz = row["gazebo"]
            fan_sat = _finite_float(gz.get("fan_duty_sat_frac_median"))
            fan_sat_str = f"{fan_sat * 100.0:.1f}%" if fan_sat is not None else "—"
            drop = gz.get("zero_dropouts_total")
            drop_str = str(drop) if drop is not None else "—"
            lines.append(
                f"| `{row['pattern']}` | {gz.get('n', 0)} | {_fmt_success(gz)} | "
                f"{_fmt_time_range(gz.get('time_s'))} | {_fmt(gz.get('path_length_m_median'), 2)} | "
                f"{_fmt(gz.get('min_wall_clearance_m_median'), 3)} | "
                f"{_fmt(gz.get('min_human_clearance_m_median'), 3)} | "
                f"{_fmt(gz.get('pos_track_err_rms_m_median'), 4)} | "
                f"{_fmt(gz.get('att_err_rms_deg_median'), 2)} | "
                f"{fan_sat_str} | {drop_str} | "
                f"{_fmt(gz.get('wrench_usage_p95_median'), 3)} | "
                f"{_fmt(gz.get('replan_count_median'), 1)} | "
                f"{_fmt(gz.get('replan_solve_p95_ms_median'), 1)} | "
                f"{_fmt(gz.get('replan_lag_p95_ms_median'), 1)} | "
                f"{_fmt_gk(gz)} |"
            )
        return "\n".join(lines) + "\n"

    lines.append(
        "| Pattern | Status | GZ Succ | HL Succ | ΔSucc pt | GZ Time s | HL Time s | ΔTime % | "
        "GZ Path m | HL Path m | GZ Wall m | HL Wall m | GZ Human m | HL Human m |"
    )
    lines.append(
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    for row in report.get("patterns", ()):
        gz = row["gazebo"]
        hl = row["headless"]
        d = row.get("delta") or {}
        lines.append(
            f"| `{row['pattern']}` | {row['status']} | {_fmt_success(gz)} | {_fmt_success(hl)} | "
            f"{_fmt(d.get('success_rate_pt'), 1)} | "
            f"{_fmt_time_range(gz.get('time_s'))} | {_fmt_time_range(hl.get('time_s'))} | "
            f"{_fmt(d.get('time_s_median_pct'), 1, '%')} | "
            f"{_fmt(gz.get('path_length_m_median'), 2)} | {_fmt(hl.get('path_length_m_median'), 2)} | "
            f"{_fmt(gz.get('min_wall_clearance_m_median'), 3)} | {_fmt(hl.get('min_wall_clearance_m_median'), 3)} | "
            f"{_fmt(gz.get('min_human_clearance_m_median'), 3)} | {_fmt(hl.get('min_human_clearance_m_median'), 3)} |"
        )

    lines.append("")
    lines.append("### Tracking, Actuator, Replan & Gatekeeper Details")
    lines.append(
        "| Pattern | GZ/HL Pos RMS m | GZ/HL Att RMS deg | GZ/HL Fan sat% | GZ/HL Wrench p95 | "
        "GZ/HL Solve p95 ms | GZ/HL Lag p95 ms | GZ GK | HL GK |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for row in report.get("patterns", ()):
        gz = row["gazebo"]
        hl = row["headless"]
        gz_fs = _finite_float(gz.get("fan_duty_sat_frac_median"))
        hl_fs = _finite_float(hl.get("fan_duty_sat_frac_median"))
        gz_fs_s = f"{gz_fs * 100.0:.1f}%" if gz_fs is not None else "—"
        hl_fs_s = f"{hl_fs * 100.0:.1f}%" if hl_fs is not None else "—"
        lines.append(
            f"| `{row['pattern']}` | "
            f"{_fmt(gz.get('pos_track_err_rms_m_median'), 4)} / {_fmt(hl.get('pos_track_err_rms_m_median'), 4)} | "
            f"{_fmt(gz.get('att_err_rms_deg_median'), 2)} / {_fmt(hl.get('att_err_rms_deg_median'), 2)} | "
            f"{gz_fs_s} / {hl_fs_s} | "
            f"{_fmt(gz.get('wrench_usage_p95_median'), 3)} / {_fmt(hl.get('wrench_usage_p95_median'), 3)} | "
            f"{_fmt(gz.get('replan_solve_p95_ms_median'), 1)} / {_fmt(hl.get('replan_solve_p95_ms_median'), 1)} | "
            f"{_fmt(gz.get('replan_lag_p95_ms_median'), 1)} / {_fmt(hl.get('replan_lag_p95_ms_median'), 1)} | "
            f"{_fmt_gk(gz)} | {_fmt_gk(hl)} |"
        )

    return "\n".join(lines) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare Headless evaluation JSON against archived Gazebo baselines (Gate 1)."
    )
    parser.add_argument(
        "--gazebo-ref",
        default=DEFAULT_GAZEBO_REF,
        help=f"Git ref containing archived Gazebo results (default: {DEFAULT_GAZEBO_REF})",
    )
    parser.add_argument(
        "--gazebo-dir",
        type=Path,
        default=None,
        help="Optional local directory with Gazebo summary.json files (overrides --gazebo-ref).",
    )
    parser.add_argument(
        "--gazebo-dirs",
        nargs="+",
        default=list(DEFAULT_GAZEBO_DIRS),
        help="Subdirectories inside --gazebo-ref to scan for summary.json files.",
    )
    parser.add_argument(
        "--patterns",
        default=",".join(DEFAULT_PATTERNS),
        help="Comma-separated target Gazebo pattern names.",
    )
    parser.add_argument("--speed", type=float, default=DEFAULT_SPEED_MPS)
    parser.add_argument("--max-depth", type=float, default=DEFAULT_MAX_DEPTH_M)
    parser.add_argument("--depth-source", default=DEFAULT_DEPTH_SOURCE)
    parser.add_argument("--attitude-mode", default=DEFAULT_ATTITUDE_MODE)
    parser.add_argument(
        "--read-control-csv",
        action="store_true",
        help="Parse control.csv as fallback when summary.json lacks fan_duty metrics.",
    )
    parser.add_argument(
        "--headless-json",
        type=Path,
        default=None,
        help="Headless results JSON file or directory containing metrics.json files.",
    )
    parser.add_argument(
        "--list-gazebo-only",
        action="store_true",
        help="Emit only the Gazebo archive baseline summary table without headless results.",
    )
    parser.add_argument("--out-md", type=Path, default=None, help="Write Markdown table to file.")
    parser.add_argument("--out-json", type=Path, default=None, help="Write JSON report to file.")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=_repo_root_default(),
        help="Path to the git repository root.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    target_patterns = [p.strip() for p in args.patterns.split(",") if p.strip()]
    if args.gazebo_dir is not None:
        gazebo_records = load_gazebo_from_dir(
            args.gazebo_dir,
            patterns=target_patterns,
            speed_mps=args.speed,
            max_depth_m=args.max_depth,
            depth_source=args.depth_source,
            attitude_mode=args.attitude_mode,
            read_control_csv=args.read_control_csv,
        )
        gazebo_ref_label = str(args.gazebo_dir)
    else:
        gazebo_records = load_gazebo_from_git(
            repo_root=args.repo_root,
            ref=args.gazebo_ref,
            dirs=args.gazebo_dirs,
            patterns=target_patterns,
            speed_mps=args.speed,
            max_depth_m=args.max_depth,
            depth_source=args.depth_source,
            attitude_mode=args.attitude_mode,
            read_control_csv=args.read_control_csv,
        )
        gazebo_ref_label = args.gazebo_ref

    headless_records: list[dict[str, Any]] = []
    if not args.list_gazebo_only and args.headless_json is not None:
        headless_records = load_headless_results(args.headless_json)
    elif not args.list_gazebo_only and args.headless_json is None:
        parser.error("Provide --headless-json or pass --list-gazebo-only.")

    report = build_comparison_report(
        gazebo_records,
        headless_records,
        gazebo_ref=gazebo_ref_label,
        target_patterns=target_patterns,
        filters={
            "speed_mps": args.speed,
            "max_depth_m": args.max_depth,
            "depth_source": args.depth_source,
            "attitude_mode": args.attitude_mode,
        },
    )

    md = format_markdown(report, gazebo_only=bool(args.list_gazebo_only))
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    if args.out_md is None:
        sys.stdout.write(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
