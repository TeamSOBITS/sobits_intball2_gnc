#!/usr/bin/env python3
"""Read-only batch audit CLI for Gazebo evaluation result directories and guidance logs."""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    from eval.gazebo.metrics.trajectory import DUTY_SATURATION
except Exception:
    DUTY_SATURATION = 0.989

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
SIM_TIME_PREFIX_RE = re.compile(r"^\[sim=([0-9]+(?:\.[0-9]+)?)\]\s*")
GRID_LOCK_MAX_RE = re.compile(r"grid[ _]lock[ _]wait(?:\s+max)?\s+([0-9]+(?:\.[0-9]+)?)\s*s", re.I)
GRID_LOCK_SRC_RE = re.compile(r"\(wait=([0-9]+(?:\.[0-9]+)?)\s*s\b", re.I)
WARN_RE = re.compile(r"\[WARN\]")
ERROR_RE = re.compile(r"\[ERROR\]")
FATAL_RE = re.compile(r"\[FATAL\]")
STALE_RE = re.compile(r"\bstale\b", re.I)
SOLVE_OVERRUN_RE = re.compile(r"solve_overrun", re.I)
OVEREXT_RE = re.compile(r"gcopter\s+overextension", re.I)
CALLBACK_WARN_RE = re.compile(r"exceeded\s+\d+ms\s+threshold", re.I)
WRENCH_COLS = ("fx", "fy", "fz", "tx", "ty", "tz")


@dataclass
class ControlAudit:
    present: bool = False
    rows: int = 0
    duration_s: float = 0.0
    nan_inf_count: int = 0
    dt_gap_count: int = 0
    max_dt_s: float = 0.0
    duty_sat_ratio: float = 0.0  # fraction of rows where any duty >= DUTY_SATURATION (0.989)
    duty_elem_sat_ratio: float = 0.0
    duty_max: float = 0.0
    duty_zero_rows: int = 0
    duty_zero_ratio: float = 0.0
    zero_dropout_count: int = 0
    zero_dropout_hz: float | None = None
    zero_duty_nonzero_wrench_rows: int = 0


@dataclass
class LogAudit:
    path: str
    present: bool = False
    lines: int = 0
    skipped_untimestamped: int = 0
    warn_count: int = 0
    error_count: int = 0
    fatal_count: int = 0
    stale_count: int = 0
    solve_overrun_count: int = 0
    overextension_count: int = 0
    callback_overrun_count: int = 0
    grid_lock_wait_max_s: float | None = None
    error_samples: list[str] = field(default_factory=list)
    stale_samples: list[str] = field(default_factory=list)
    overrun_samples: list[str] = field(default_factory=list)
    overext_samples: list[str] = field(default_factory=list)


@dataclass
class TrialAudit:
    run_dir: str
    trial_name: str
    status: str
    expected_outcome: str
    result_type: Any
    goal_reached: bool | None
    goal_error_m: float | None
    travel_time_s: float | None
    termination_time_s: float | None
    collision_count: int | None
    min_wall_dist_m: float | None
    min_obstacle_dist_m: float | None
    gk_transitions: int | None
    gk_safe_hold_s: float | None
    gk_ebrake_s: float | None
    gk_abort_s: float | None
    gk_abort_count: int | None
    gk_final_state: str
    ctrl: ControlAudit
    trial_log_warns: int = 0
    trial_log_errors: int = 0
    trial_log_overext: int = 0
    trial_log_solve_overrun: int = 0
    trial_log_stale: int = 0
    cb_jitter_warns: int = 0
    anomalies: list[str] = field(default_factory=list)


def _fmt(val: float | None, digits: int = 3, suffix: str = "") -> str:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return "-"
    return f"{val:.{digits}f}{suffix}"


def _safe_float(v: Any) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _safe_int(v: Any) -> int | None:
    if v is None:
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _extract_sim_time_prefix(line: str) -> float | None:
    m = SIM_TIME_PREFIX_RE.match(line)
    if not m:
        return None
    try:
        val = float(m.group(1))
        return val if math.isfinite(val) else None
    except ValueError:
        return None


def audit_control_csv(
    path: Path,
    *,
    since_ts: float | None = None,
    until_ts: float | None = None,
) -> ControlAudit:
    res = ControlAudit()
    if not path.is_file():
        return res
    res.present = True
    first_t: float | None = None
    prev_t: float | None = None
    sat_rows = 0
    sat_elems = 0
    total_duty_elems = 0
    zero_flags: list[bool] = []
    with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            return res
        duty_cols = [c for c in reader.fieldnames if re.fullmatch(r"duty\d+", c)]
        wrench_cols = [c for c in WRENCH_COLS if c in reader.fieldnames]
        for row in reader:
            t_val = _safe_float(row.get("sim_time"))
            if since_ts is not None and (t_val is None or t_val < since_ts):
                continue
            if until_ts is not None and (t_val is None or t_val > until_ts):
                continue
            res.rows += 1
            for val in row.values():
                if val is None or val == "":
                    continue
                try:
                    fv = float(val)
                except ValueError:
                    continue
                if not math.isfinite(fv):
                    res.nan_inf_count += 1
            if t_val is not None:
                if first_t is None:
                    first_t = t_val
                if prev_t is not None:
                    dt = t_val - prev_t
                    if dt > res.max_dt_s:
                        res.max_dt_s = dt
                    if dt > 0.2:
                        res.dt_gap_count += 1
                prev_t = t_val
            if duty_cols:
                row_sat = False
                row_max_duty: float | None = None
                for c in duty_cols:
                    dv = _safe_float(row.get(c))
                    if dv is None:
                        continue
                    total_duty_elems += 1
                    if dv > res.duty_max:
                        res.duty_max = dv
                    if row_max_duty is None or dv > row_max_duty:
                        row_max_duty = dv
                    if dv >= DUTY_SATURATION:
                        sat_elems += 1
                        row_sat = True
                if row_sat:
                    sat_rows += 1
                is_zero = row_max_duty == 0.0
                zero_flags.append(is_zero)
                if is_zero:
                    res.duty_zero_rows += 1
                    if wrench_cols:
                        if any(
                            (wv := _safe_float(row.get(wc))) is not None and abs(wv) > 1e-9
                            for wc in wrench_cols
                        ):
                            res.zero_duty_nonzero_wrench_rows += 1
    if first_t is not None and prev_t is not None and prev_t > first_t:
        res.duration_s = prev_t - first_t
    if res.rows > 0:
        res.duty_sat_ratio = sat_rows / res.rows
        res.duty_zero_ratio = res.duty_zero_rows / res.rows
    if total_duty_elems > 0:
        res.duty_elem_sat_ratio = sat_elems / total_duty_elems
    if len(zero_flags) >= 3:
        res.zero_dropout_count = sum(
            1
            for i in range(1, len(zero_flags) - 1)
            if zero_flags[i] and not zero_flags[i - 1] and not zero_flags[i + 1]
        )
    if res.duration_s > 0.0:
        res.zero_dropout_hz = res.zero_dropout_count / res.duration_s
    return res


def audit_log_file(
    path: Path,
    *,
    since_line: int | None = None,
    since_ts: float | None = None,
    until_ts: float | None = None,
) -> LogAudit:
    la = LogAudit(path=str(path))
    if not path.is_file():
        return la
    la.present = True
    max_wait: float | None = None
    filter_by_ts = since_ts is not None or until_ts is not None
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line_no, raw in enumerate(fh, start=1):
            if since_line is not None and line_no < since_line:
                continue
            line = ANSI_RE.sub("", raw).strip()
            if filter_by_ts:
                ts = _extract_sim_time_prefix(line)
                if ts is None:
                    la.skipped_untimestamped += 1
                    continue
                if since_ts is not None and ts < since_ts:
                    continue
                if until_ts is not None and ts > until_ts:
                    continue
            la.lines += 1
            if WARN_RE.search(line):
                la.warn_count += 1
            if ERROR_RE.search(line):
                la.error_count += 1
                if len(la.error_samples) < 5:
                    la.error_samples.append(line[:200])
            if FATAL_RE.search(line):
                la.fatal_count += 1
            if STALE_RE.search(line):
                la.stale_count += 1
                if len(la.stale_samples) < 5:
                    la.stale_samples.append(line[:200])
            if SOLVE_OVERRUN_RE.search(line):
                la.solve_overrun_count += 1
                if len(la.overrun_samples) < 5:
                    la.overrun_samples.append(line[:200])
            if OVEREXT_RE.search(line):
                la.overextension_count += 1
                if len(la.overext_samples) < 5:
                    la.overext_samples.append(line[:200])
            if CALLBACK_WARN_RE.search(line):
                la.callback_overrun_count += 1
            for m in GRID_LOCK_MAX_RE.finditer(line):
                v = float(m.group(1))
                if max_wait is None or v > max_wait:
                    max_wait = v
            for m in GRID_LOCK_SRC_RE.finditer(line):
                v = float(m.group(1))
                if max_wait is None or v > max_wait:
                    max_wait = v
    la.grid_lock_wait_max_s = max_wait
    return la


def _min_obstacle_from_distance_csv(path: Path) -> float | None:
    if not path.is_file():
        return None
    min_val: float | None = None
    with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            return None
        obs_cols = [c for c in reader.fieldnames if c not in ("sim_time", "wall")]
        if not obs_cols:
            return None
        for row in reader:
            for c in obs_cols:
                v = _safe_float(row.get(c))
                if v is not None and (min_val is None or v < min_val):
                    min_val = v
    return min_val


def discover_trial_dirs(result_dirs: list[Path]) -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []
    for raw_dir in result_dirs:
        p = raw_dir.resolve()
        if not p.exists():
            found.append((raw_dir.name, p))
            continue
        if (p / "summary.json").is_file() or (p / "control.csv").is_file():
            found.append((p.parent.name, p))
            continue
        subs = [
            s for s in sorted(p.iterdir())
            if s.is_dir() and ((s / "summary.json").is_file() or (s / "control.csv").is_file())
        ]
        for s in (subs or [p]):
            found.append((p.name, s))
    return found


def _empty_fail(run_dir: str, trial_dir: Path, ctrl: ControlAudit, msg: str) -> TrialAudit:
    return TrialAudit(
        run_dir=run_dir, trial_name=trial_dir.name, status="FAIL",
        expected_outcome="unknown", result_type=None, goal_reached=None,
        goal_error_m=None, travel_time_s=None, termination_time_s=None,
        collision_count=None, min_wall_dist_m=None, min_obstacle_dist_m=None,
        gk_transitions=None, gk_safe_hold_s=None, gk_ebrake_s=None,
        gk_abort_s=None, gk_abort_count=None, gk_final_state="-",
        ctrl=ctrl, anomalies=[f"[FAIL] {msg}"],
    )


def audit_trial(
    run_dir_name: str,
    trial_dir: Path,
    *,
    since_line: int | None = None,
    since_ts: float | None = None,
    until_ts: float | None = None,
) -> TrialAudit:
    ctrl = audit_control_csv(trial_dir / "control.csv", since_ts=since_ts, until_ts=until_ts)
    summary_path = trial_dir / "summary.json"
    if not trial_dir.is_dir() or not summary_path.is_file():
        return _empty_fail(run_dir_name, trial_dir, ctrl, f"summary.json missing in {trial_dir}")
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return _empty_fail(run_dir_name, trial_dir, ctrl, f"summary.json parse error: {exc}")

    expected = str(data.get("expected_outcome") or "reach")
    result_type = data.get("goal_result_type", data.get("result_type"))
    goal_reached = data.get("goal_reached")
    unreach_ok = data.get("unreachable_termination_success")
    goal_err = _safe_float(data.get("final_goal_error_m", data.get("goal_error_m")))
    motion = data.get("motion") or {}
    travel_s = _safe_float(motion.get("travel_time_s", data.get("travel_time_s")))
    term_s = _safe_float(motion.get("termination_time_s"))
    coll_cnt = _safe_int(data["collision_count"]) if data.get("collision_count") is not None else (1 if bool(data.get("collision")) else 0)

    clearance = data.get("clearance_time_s") or {}
    min_wall = _safe_float(data.get("full_min_wall_m")) or _safe_float(((clearance.get("wall") or {}).get("corridor") or {}).get("min_m"))
    min_obs = (
        _safe_float(data.get("full_min_human_m"))
        or _safe_float(((clearance.get("astronauts") or {}).get("corridor") or {}).get("min_m"))
        or _min_obstacle_from_distance_csv(trial_dir / "distance_timeseries.csv")
    )
    gk = data.get("gatekeeper") or {}
    gk_trans = _safe_int(gk.get("transition_count"))
    gk_sh = _safe_float(gk.get("safe_hold_dwell_s"))
    gk_eb = _safe_float(gk.get("gatekeeper_emergency_brake_dwell_s", gk.get("emergency_brake_dwell_s")))
    gk_ab_s = _safe_float(gk.get("abort_dwell_s"))
    gk_ab_cnt = _safe_int(gk.get("abort_count"))
    gk_state = str(gk.get("final_state") or "-")

    log_info = data.get("log") or {}
    cb_warns = _safe_int(log_info.get("callback_jitter_warn_count")) or 0
    abort_reason = log_info.get("abort_reason")
    r1 = audit_log_file(
        trial_dir / "rosout.log", since_line=since_line, since_ts=since_ts, until_ts=until_ts
    )
    r2 = audit_log_file(
        trial_dir / "replan.log", since_line=since_line, since_ts=since_ts, until_ts=until_ts
    )
    t_warn = r1.warn_count + r2.warn_count
    t_err = r1.error_count + r1.fatal_count + r2.error_count + r2.fatal_count
    t_overext = r1.overextension_count + r2.overextension_count
    t_overrun, t_stale = r1.solve_overrun_count + r2.solve_overrun_count, r1.stale_count + r2.stale_count

    fails: list[str] = []
    warns: list[str] = []
    if coll_cnt and coll_cnt > 0:
        fails.append(f"collision_count={coll_cnt}")
    if not ctrl.present:
        warns.append("control.csv missing")
    else:
        if ctrl.nan_inf_count > 0:
            fails.append(f"control.csv NaN/Inf={ctrl.nan_inf_count}")
        if ctrl.dt_gap_count > 0:
            warns.append(f"control.csv dt>0.2s gaps={ctrl.dt_gap_count} (max={ctrl.max_dt_s:.3f}s)")
        if ctrl.duty_sat_ratio > 0.01:
            warns.append(
                f"duty>={DUTY_SATURATION:.3f} sat={ctrl.duty_sat_ratio*100:.2f}% (max={ctrl.duty_max:.4f})"
            )

    if expected == "abort":
        if unreach_ok is False:
            fails.append(f"expected abort failed (result_type={result_type}, gk={gk_state}, abort_reason={abort_reason})")
        elif goal_reached is True:
            fails.append("expected abort but goal_reached=True")
    elif goal_reached is not True or (result_type is not None and result_type != 0):
        fails.append(f"goal not reached (result_type={result_type}, err={_fmt(goal_err, 4, 'm')}, abort_reason={abort_reason})")

    if min_wall is not None and min_wall < 0.20:
        warns.append(f"min_wall={min_wall:.3f}m < 0.20m")
    if min_obs is not None and min_obs < 0.20:
        warns.append(f"min_obs={min_obs:.3f}m < 0.20m")
    if expected != "abort":
        if gk_eb is not None and gk_eb > 0.0:
            warns.append(f"GK E-BRAKE dwell={gk_eb:.3f}s")
        if gk_sh is not None and gk_sh > 0.0:
            warns.append(f"GK SAFE_HOLD dwell={gk_sh:.3f}s")
        if gk_ab_cnt is not None and gk_ab_cnt > 0:
            warns.append(f"GK abort_count={gk_ab_cnt}")
    for lbl, cnt in [("gcopter_overextension", t_overext), ("solve_overrun", t_overrun), ("stale", t_stale), ("[ERROR]", t_err)]:
        if cnt > 0:
            warns.append(f"trial_log {lbl}={cnt}")
    if cb_warns >= 10:
        warns.append(f"callback_jitter_warn={cb_warns}")

    status = "FAIL" if fails else ("WARN" if warns else "OK")
    return TrialAudit(
        run_dir=run_dir_name, trial_name=trial_dir.name, status=status,
        expected_outcome=expected, result_type=result_type, goal_reached=goal_reached,
        goal_error_m=goal_err, travel_time_s=travel_s, termination_time_s=term_s,
        collision_count=coll_cnt, min_wall_dist_m=min_wall, min_obstacle_dist_m=min_obs,
        gk_transitions=gk_trans, gk_safe_hold_s=gk_sh, gk_ebrake_s=gk_eb,
        gk_abort_s=gk_ab_s, gk_abort_count=gk_ab_cnt, gk_final_state=gk_state,
        ctrl=ctrl, trial_log_warns=t_warn, trial_log_errors=t_err, trial_log_overext=t_overext,
        trial_log_solve_overrun=t_overrun, trial_log_stale=t_stale, cb_jitter_warns=cb_warns,
        anomalies=[f"[FAIL] {r}" for r in fails] + [f"[WARN] {r}" for r in warns],
    )


def format_report(trials: list[TrialAudit], logs: list[LogAudit]) -> str:
    lines: list[str] = []
    counts = {"OK": 0, "WARN": 0, "FAIL": 0}
    for t in trials:
        counts[t.status] = counts.get(t.status, 0) + 1

    sat_hdr = f"sat>={DUTY_SATURATION:.3f}"
    lines.append("# Gazebo Batch Audit Report")
    lines.append("")
    lines.append(
        f"- **Trials audited**: {len(trials)} "
        f"(**OK**: {counts['OK']}, **WARN**: {counts['WARN']}, **FAIL**: {counts['FAIL']})"
    )
    lines.append("")
    lines.append("## 1. Trial Summary Table")
    lines.append("")
    lines.append(
        "| Status | Trial | Exp | Res | GoalErr (m) | Travel/Term (s) | Coll | MinWall (m) | MinObs (m) "
        f"| GK (tr/SH/EB/AB) | Ctrl (NaN/dt>0.2/{sat_hdr}) | Rosout (W/E) |"
    )
    lines.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for t in trials:
        t_time = _fmt(t.travel_time_s, 1) if t.travel_time_s is not None else f"({_fmt(t.termination_time_s, 1)})"
        ab_str = _fmt(t.gk_abort_s, 2, "s") if t.gk_abort_s is not None else f"n={t.gk_abort_count if t.gk_abort_count is not None else '-'}"
        gk_str = (
            f"{t.gk_transitions if t.gk_transitions is not None else '-'}"
            f"/{_fmt(t.gk_safe_hold_s, 2)}s/{_fmt(t.gk_ebrake_s, 2)}s/{ab_str}"
        )
        ctrl_str = (
            f"{t.ctrl.nan_inf_count}/{t.ctrl.dt_gap_count}/{t.ctrl.duty_sat_ratio*100:.1f}%"
            if t.ctrl.present else "missing"
        )
        rosout_str = f"{t.trial_log_warns}/{t.trial_log_errors}"
        lines.append(
            f"| **{t.status}** | `{t.trial_name}` | {t.expected_outcome} | {t.result_type} "
            f"| {_fmt(t.goal_error_m, 4)} | {t_time} | {t.collision_count} "
            f"| {_fmt(t.min_wall_dist_m, 3)} | {_fmt(t.min_obstacle_dist_m, 3)} "
            f"| {gk_str} | {ctrl_str} | {rosout_str} |"
        )

    if trials:
        lines.append("")
        lines.append("## 1b. Control 0-Duty Diagnostics")
        lines.append("")
        lines.append(
            "| Trial | Rows | Dur (s) | ZeroDuty (rows/%) | Dropouts (cnt/Hz) | ZeroDuty+NonZeroWrench |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for t in trials:
            if not t.ctrl.present:
                lines.append(f"| `{t.trial_name}` | - | - | missing | - | - |")
                continue
            hz_str = _fmt(t.ctrl.zero_dropout_hz, 2, "Hz") if t.ctrl.zero_dropout_hz is not None else "-"
            lines.append(
                f"| `{t.trial_name}` | {t.ctrl.rows} | {_fmt(t.ctrl.duration_s, 1)} "
                f"| {t.ctrl.duty_zero_rows} ({t.ctrl.duty_zero_ratio*100:.2f}%) "
                f"| {t.ctrl.zero_dropout_count} ({hz_str}) "
                f"| {t.ctrl.zero_duty_nonzero_wrench_rows} |"
            )

    if logs:
        lines.append("")
        lines.append("## 2. Guidance Log Audit")
        lines.append("")
        lines.append(
            "| Status | Log File | Lines | [WARN] | [ERROR] | STALE | solve_overrun | gcopter overext "
            "| cb>75ms | grid_lock_wait max |"
        )
        lines.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for la in logs:
            if not la.present:
                lines.append(f"| **FAIL** | `{la.path}` | - | - | - | - | - | - | - | missing |")
                continue
            l_status = "OK"
            if la.error_count > 0 or la.fatal_count > 0 or la.overextension_count > 0:
                l_status = "FAIL"
            elif (
                la.stale_count > 0
                or la.solve_overrun_count > 0
                or (la.grid_lock_wait_max_s is not None and la.grid_lock_wait_max_s >= 0.05)
            ):
                l_status = "WARN"
            glw = f"{la.grid_lock_wait_max_s*1000:.1f} ms" if la.grid_lock_wait_max_s is not None else "-"
            err_total = la.error_count + la.fatal_count
            lines.append(
                f"| **{l_status}** | `{la.path}` | {la.lines} | {la.warn_count} | {err_total} | {la.stale_count} "
                f"| {la.solve_overrun_count} | {la.overextension_count} | {la.callback_overrun_count} | {glw} |"
            )

    lines.append("")
    lines.append("## 3. Anomaly Details")
    lines.append("")
    any_anom = False
    for t in trials:
        if t.anomalies:
            any_anom = True
            lines.append(f"- **`{t.trial_name}` ({t.status})**:")
            for a in t.anomalies:
                lines.append(f"  - {a}")
    for la in logs:
        if not la.present:
            any_anom = True
            lines.append(f"- **`{la.path}` (FAIL)**: file not found")
            continue
        samples = [
            ("[ERROR]", la.error_samples),
            ("STALE", la.stale_samples),
            ("solve_overrun", la.overrun_samples),
            ("gcopter overextension", la.overext_samples),
        ]
        if any(s for _, s in samples):
            any_anom = True
            lines.append(f"- **Guidance log `{la.path}`**:")
            for tag, items in samples:
                for item in items:
                    lines.append(f"  - `{tag}`: `{item}`")
        if la.skipped_untimestamped > 0:
            any_anom = True
            lines.append(
                f"- **Guidance log `{la.path}`**: skipped {la.skipped_untimestamped} line(s) without `[sim=...]` prefix during timestamp filter"
            )
    if not any_anom:
        lines.append("- None (all audited trials and logs are clean).")

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only batch audit for Gazebo evaluation results and guidance logs."
    )
    parser.add_argument(
        "result_dirs",
        nargs="+",
        type=Path,
        help="One or more eval/gazebo/results/<run_dir> (or single trial) directories.",
    )
    parser.add_argument(
        "--guidance-log",
        action="append",
        default=[],
        type=Path,
        help="Optional guidance log path (e.g. /tmp/guidance.log). Can be repeated.",
    )
    parser.add_argument(
        "--since-line",
        type=int,
        default=None,
        help="1-based start line number for log auditing (inclusive).",
    )
    parser.add_argument(
        "--since-ts",
        type=float,
        default=None,
        help="Start sim_time [s] filter (inclusive) for control.csv and [sim=...] prefixed logs.",
    )
    parser.add_argument(
        "--until-ts",
        type=float,
        default=None,
        help="End sim_time [s] filter (inclusive) for control.csv and [sim=...] prefixed logs.",
    )
    args = parser.parse_args(argv)
    if args.since_line is not None and args.since_line < 1:
        parser.error("--since-line must be >= 1")
    if args.since_ts is not None and args.until_ts is not None and args.since_ts > args.until_ts:
        parser.error("--since-ts must be <= --until-ts")
    trial_pairs = discover_trial_dirs(args.result_dirs)
    trials = [
        audit_trial(
            run_name,
            tdir,
            since_line=args.since_line,
            since_ts=args.since_ts,
            until_ts=args.until_ts,
        )
        for run_name, tdir in trial_pairs
    ]
    logs = [
        audit_log_file(
            p,
            since_line=args.since_line,
            since_ts=args.since_ts,
            until_ts=args.until_ts,
        )
        for p in args.guidance_log
    ]
    sys.stdout.write(format_report(trials, logs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
