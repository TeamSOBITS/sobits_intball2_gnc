"""Count WARN / ERROR lines and parse guidance replan and runtime diagnostic logs."""

from __future__ import annotations

import collections
import json
import math
import os
import re

import numpy as np

EVENTS_JSONL = "events.jsonl"

_SIM_TIME_PREFIX = re.compile(r"^\[sim=[0-9]+(?:\.[0-9]+)?\]\s*")
_LEVEL = re.compile(r"\[(WARN|ERROR|FATAL)\]")
_REPLAN = re.compile(
    r"replanning: re-planned trajectory at t=([0-9.]+)s \(solve=([0-9.na]+)s, lag=([0-9.]+)s, "
    r"source=(\w+), collides=(\w+), jump=([0-9.]+)m(?:, att_jump=([0-9.]+)deg)?"
    r"(?:, wrench_use=([0-9.na]+))?\)"
)
_FALLBACK = re.compile(
    r"replanning: (?:fallback|stopped re-planning for the rest of this goal) "
    r"\(reason=(\w+)\)(?:[^\[]*\[([^\]]+)\])?"
)
_LATCHED = re.compile(
    r"latched options: envelope=(\w+), local_max_vel=([0-9.]+|None), accel_limit=([0-9.]+), "
    r"ang_accel_limit=([0-9.]+)"
)
_REST_FAILURE = re.compile(
    r"replanning: rest replan failed \(reason=(\w+), failure (\d+)\) at t=([0-9.]+)s(?: \[(.*)\])?"
)
_ABORT = re.compile(r"planning failed mid-goal \((.*?)\), aborting(?: \[(.*)\])?")
_ROUTE = re.compile(r"reference route: (\d+) vertices, ([0-9.]+) m")
_GATEKEEPER_SUMMARY = re.compile(
    r"gatekeeper:\s*summary\s*\("
    r"state=(\w+),\s*"
    r"(?:yield_dwell_s=([0-9]+(?:\.[0-9]+)?),\s*)?"
    r"backup_stop_dwell_s=([0-9]+(?:\.[0-9]+)?),\s*"
    r"emergency_brake_dwell_s=([0-9]+(?:\.[0-9]+)?),\s*"
    r"transition_count=(\d+)"
    r"(?:,\s*([^)]*))?\)"
    r"(?:\s*\[reason=([^\]]+)\])?"
)

# Control-mode transitions (explicit arrow transitions and periodic mode= status lines)
_DF_TO_TRAJ = re.compile(r"\bDIRECT_FORCE\s*(?:->|→|to)\s*TRAJECTORY\b", re.IGNORECASE)
_TRAJ_TO_DF = re.compile(r"\bTRAJECTORY\s*(?:->|→|to)\s*DIRECT_FORCE\b", re.IGNORECASE)
_MODE_STATUS = re.compile(
    r"\bmode\s*=\s*(DIRECT_FORCE|TRAJECTORY|HOLD|FREE_DRIFT|FAULT_STOP)\b",
    re.IGNORECASE,
)

# Callback jitter / overrun and solve_age diagnostic patterns
_CALLBACK_JITTER = re.compile(
    r"(?:callback[ _-]?jitter|timer[ _-]?jitter|callback[ _-]?overrun|"
    r"callback[ _-]?delay|dt[ _-]?jitter|"
    r"callback\s+'[^']+'\s+exceeded\s+[0-9.]+(?:ms|s)\s+threshold)",
    re.IGNORECASE,
)
_JITTER_VALUE = re.compile(
    r"\b(?:callback_jitter|timer_jitter|dt_jitter|jitter|overrun|callback_dt|wall_time|wall|elapsed|dt)"
    r"\s*=\s*([+-]?[0-9]+(?:\.[0-9]+)?)\s*(ms|s)\b",
    re.IGNORECASE,
)
_SOLVE_AGE = re.compile(r"\bsolve_age\b", re.IGNORECASE)
_SOLVE_AGE_VALUE = re.compile(
    r"\bsolve_age\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*(ms|s)?\b",
    re.IGNORECASE,
)
_SOLVE_AGE_WARN_HINT = re.compile(
    r"(?:\[(?:WARN|ERROR|FATAL)\]|stale|exceed|timeout|overrun|fallback|>)",
    re.IGNORECASE,
)
_CTRL_MS = re.compile(r"\bctrl_ms=([0-9]+(?:\.[0-9]+)?)/([0-9]+(?:\.[0-9]+)?)\b")
_MPC_MS = re.compile(r"\bmpc_ms=([0-9]+(?:\.[0-9]+)?)/([0-9]+(?:\.[0-9]+)?)\b")

ROUTINE_WARNINGS = ("frame dropped: superseded by a newer frame",)


def parse_runtime_diagnostics(text: str, max_samples: int = 5, *, events_path=None) -> dict:
    """Extract DF<->TRAJ mode-switch counts and callback-jitter / solve_age warnings."""
    events = load_events_jsonl(events_path) if events_path is not None else None
    if events is not None:
        return parse_runtime_diagnostics_events(events, max_samples=max_samples)
    df_to_traj = 0
    traj_to_df = 0
    prev_mode: str | None = None

    jitter_warns = 0
    jitter_ms_vals: list[float] = []
    jitter_samples: list[str] = []

    solve_age_warns = 0
    solve_age_s_vals: list[float] = []
    solve_age_samples: list[str] = []

    for line in text.splitlines():
        if _DF_TO_TRAJ.search(line):
            df_to_traj += 1
            prev_mode = "TRAJECTORY"
        elif _TRAJ_TO_DF.search(line):
            traj_to_df += 1
            prev_mode = "DIRECT_FORCE"
        else:
            m_mode = _MODE_STATUS.search(line)
            if m_mode:
                curr_mode = m_mode.group(1).upper()
                if prev_mode == "DIRECT_FORCE" and curr_mode == "TRAJECTORY":
                    df_to_traj += 1
                elif prev_mode == "TRAJECTORY" and curr_mode == "DIRECT_FORCE":
                    traj_to_df += 1
                prev_mode = curr_mode

        if _CALLBACK_JITTER.search(line):
            jitter_warns += 1
            if len(jitter_samples) < max_samples:
                jitter_samples.append(line.strip())
            for m_jv in _JITTER_VALUE.finditer(line):
                val = abs(float(m_jv.group(1)))
                unit = (m_jv.group(2) or "ms").lower()
                jitter_ms_vals.append(val * 1000.0 if unit == "s" else val)

        if _SOLVE_AGE.search(line):
            m_sa = _SOLVE_AGE_VALUE.search(line)
            if m_sa:
                val = float(m_sa.group(1))
                unit = (m_sa.group(2) or "s").lower()
                solve_age_s_vals.append(val / 1000.0 if unit == "ms" else val)
            if _SOLVE_AGE_WARN_HINT.search(line):
                solve_age_warns += 1
                if len(solve_age_samples) < max_samples:
                    solve_age_samples.append(line.strip())

    return {
        "df_to_traj_count": df_to_traj,
        "traj_to_df_count": traj_to_df,
        "df_traj_switch_count": df_to_traj + traj_to_df,
        "callback_jitter_warn_count": jitter_warns,
        "callback_jitter_max_ms": float(max(jitter_ms_vals)) if jitter_ms_vals else None,
        "callback_jitter_samples": jitter_samples,
        "solve_age_warn_count": solve_age_warns,
        "solve_age_max_s": float(max(solve_age_s_vals)) if solve_age_s_vals else None,
        "solve_age_samples": solve_age_samples,
    }


def scan_log(path, max_samples=5, max_kinds=8, *, events_path=None):
    resolved_events = find_events_jsonl(events_path if events_path is not None else path)
    if resolved_events is not None:
        events = load_events_jsonl(resolved_events)
        if events is not None:
            return scan_log_events(events, max_samples=max_samples, max_kinds=max_kinds)
    counts = {"WARN": 0, "ERROR": 0, "FATAL": 0}
    samples, kinds, warn_other, abort_reason, abort_detail = [], collections.Counter(), 0, None, None
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    for line in text.splitlines():
        m = _LEVEL.search(line)
        if not m:
            continue
        counts[m.group(1)] += 1
        abort = _ABORT.search(line)
        if abort and abort_reason is None:
            abort_reason, abort_detail = abort.group(1), abort.group(2)
        routine = m.group(1) == "WARN" and any(r in line for r in ROUTINE_WARNINGS)
        if not routine:
            if m.group(1) == "WARN":
                warn_other += 1
            stripped = _SIM_TIME_PREFIX.sub("", line, count=1)
            kinds[stripped.split("]", 2)[-1].strip()[:90]] += 1
            if len(samples) < max_samples:
                samples.append(line.strip())
    diag = parse_runtime_diagnostics(text, max_samples=max_samples)
    return {
        "warn": counts["WARN"],
        "error": counts["ERROR"] + counts["FATAL"],
        "warn_other": warn_other,
        "abort_reason": abort_reason,
        "abort_detail": abort_detail,
        "kinds": dict(kinds.most_common(max_kinds)),
        "samples": samples,
        "df_to_traj_count": diag["df_to_traj_count"],
        "traj_to_df_count": diag["traj_to_df_count"],
        "df_traj_switch_count": diag["df_traj_switch_count"],
        "callback_jitter_warn_count": diag["callback_jitter_warn_count"],
        "callback_jitter_max_ms": diag["callback_jitter_max_ms"],
        "solve_age_warn_count": diag["solve_age_warn_count"],
        "solve_age_max_s": diag["solve_age_max_s"],
        "control_timing": parse_control_timing(text),
    }




def parse_control_timing(text: str, *, events_path=None) -> dict | None:
    """Parse ``ctrl_ms=avg/max`` and ``mpc_ms=avg/max`` tokens from control status logs.

    Returns ``None`` when neither token is present (backward compatible with legacy logs).
    """
    events = load_events_jsonl(events_path) if events_path is not None else None
    if events is not None:
        return parse_control_timing_events(events)
    if not text:
        return None
    ctrl_avgs: list[float] = []
    ctrl_maxs: list[float] = []
    mpc_avgs: list[float] = []
    mpc_maxs: list[float] = []
    for line in text.splitlines():
        mc = _CTRL_MS.search(line)
        if mc:
            ctrl_avgs.append(float(mc.group(1)))
            ctrl_maxs.append(float(mc.group(2)))
        mm = _MPC_MS.search(line)
        if mm:
            mpc_avgs.append(float(mm.group(1)))
            mpc_maxs.append(float(mm.group(2)))
    if not ctrl_avgs and not mpc_avgs:
        return None
    return {
        "ctrl_ms_avg": float(sum(ctrl_avgs) / len(ctrl_avgs)) if ctrl_avgs else None,
        "ctrl_ms_max": float(max(ctrl_maxs)) if ctrl_maxs else None,
        "ctrl_samples": len(ctrl_avgs),
        "mpc_ms_avg": float(sum(mpc_avgs) / len(mpc_avgs)) if mpc_avgs else None,
        "mpc_ms_max": float(max(mpc_maxs)) if mpc_maxs else None,
        "mpc_samples": len(mpc_avgs),
    }


def parse_reference_route(text, *, events_path=None):
    events = load_events_jsonl(events_path) if events_path is not None else None
    if events is not None:
        return parse_reference_route_events(events)
    m = _ROUTE.search(text)
    return {"vertices": int(m.group(1)), "length_m": float(m.group(2))} if m else None


def parse_gatekeeper(text: str, *, events_path=None) -> dict | None:
    """Parse Gatekeeper dwell/transition summary lines from ``replan.log`` / ``rosout.log``.

    Returns ``None`` when no Gatekeeper summary line is present (e.g. v1.0 / default-OFF
    planners or legacy logs). When multiple periodic/transition summaries exist within a
    goal, takes the monotonic maximum; when a counter decreases (multi-goal or restart
    segment boundary), flushes the previous segment maximum and accumulates across segments.
    """
    events = load_events_jsonl(events_path) if events_path is not None else None
    if events is not None:
        return parse_gatekeeper_events(events)
    if not text:
        return None
    final_state: str | None = None
    acc_yield = 0.0
    acc_backup = 0.0
    acc_ebrake = 0.0
    acc_safe_hold = 0.0
    acc_transitions = 0
    seg_yield = 0.0
    seg_backup = 0.0
    seg_ebrake = 0.0
    seg_safe_hold = 0.0
    seg_transitions = 0
    max_escalation_level = 0
    max_cluster_yield = 0
    escape_latch_ever_active = False
    collides_count = 0
    safe_hold_entered = 0
    abort_count = 0
    emergency_brake_count = 0
    last_suppress_reason = "none"
    last_reason = ""
    prev_state: str | None = None
    prev_collides = False
    matched = False
    for line in text.splitlines():
        m = _GATEKEEPER_SUMMARY.search(line)
        if not m:
            continue
        try:
            y_val = float(m.group(2)) if m.group(2) is not None else 0.0
            b_val = float(m.group(3))
            e_val = float(m.group(4))
            t_val = int(m.group(5))
        except ValueError:
            continue
        if not (math.isfinite(y_val) and math.isfinite(b_val) and math.isfinite(e_val)):
            continue
        extras_str = m.group(6) or ""
        extras: dict[str, str] = {}
        for part in extras_str.split(","):
            if "=" in part:
                k, v = part.split("=", 1)
                extras[k.strip()] = v.strip()
        sh_val = 0.0
        if "safe_hold_dwell_s" in extras:
            try:
                sh_parsed = float(extras["safe_hold_dwell_s"])
                if math.isfinite(sh_parsed):
                    sh_val = sh_parsed
            except ValueError:
                pass
        if matched and (
            t_val < seg_transitions
            or y_val < seg_yield - 1e-9
            or b_val < seg_backup - 1e-9
            or e_val < seg_ebrake - 1e-9
            or sh_val < seg_safe_hold - 1e-9
        ):
            acc_yield += seg_yield
            acc_backup += seg_backup
            acc_ebrake += seg_ebrake
            acc_safe_hold += seg_safe_hold
            acc_transitions += seg_transitions
            seg_yield = 0.0
            seg_backup = 0.0
            seg_ebrake = 0.0
            seg_safe_hold = 0.0
            seg_transitions = 0
            prev_state = None
            prev_collides = False
        matched = True
        final_state = m.group(1)
        if final_state != prev_state:
            if final_state == "SAFE_HOLD":
                safe_hold_entered += 1
            elif final_state == "ABORT":
                abort_count += 1
            elif final_state == "EMERGENCY_BRAKE":
                emergency_brake_count += 1
            prev_state = final_state
        seg_yield = max(seg_yield, y_val)
        seg_backup = max(seg_backup, b_val)
        seg_ebrake = max(seg_ebrake, e_val)
        seg_safe_hold = max(seg_safe_hold, sh_val)
        seg_transitions = max(seg_transitions, t_val)
        if "escalation_level" in extras:
            try:
                max_escalation_level = max(max_escalation_level, int(extras["escalation_level"]))
            except ValueError:
                pass
        if "max_cluster_yield" in extras:
            try:
                max_cluster_yield = max(max_cluster_yield, int(extras["max_cluster_yield"]))
            except ValueError:
                pass
        if extras.get("escape_latch") == "True":
            escape_latch_ever_active = True
        cur_collides = extras.get("collides") == "True"
        if cur_collides and not prev_collides:
            collides_count += 1
        prev_collides = cur_collides
        if "suppress_reason" in extras and extras["suppress_reason"]:
            last_suppress_reason = extras["suppress_reason"]
        if m.group(7):
            last_reason = m.group(7).strip()
    if not matched:
        return None
    return {
        "enabled": True,
        "final_state": final_state,
        "yield_dwell_s": float(acc_yield + seg_yield),
        "backup_stop_dwell_s": float(acc_backup + seg_backup),
        "gatekeeper_emergency_brake_dwell_s": float(acc_ebrake + seg_ebrake),
        "safe_hold_dwell_s": float(acc_safe_hold + seg_safe_hold),
        "transition_count": int(acc_transitions + seg_transitions),
        "max_escalation_level": int(max_escalation_level),
        "max_cluster_yield_count": int(max_cluster_yield),
        "escape_latch_ever_active": bool(escape_latch_ever_active),
        "collides_count": int(collides_count),
        "safe_hold_count": int(safe_hold_entered),
        "abort_count": int(abort_count),
        "emergency_brake_count": int(emergency_brake_count),
        "last_suppress_reason": last_suppress_reason,
        "last_reason": last_reason,
    }


def parse_latched_options(text, *, events_path=None):
    events = load_events_jsonl(events_path) if events_path is not None else None
    if events is not None:
        return parse_latched_options_events(events)
    m = _LATCHED.search(text)
    if not m:
        return None
    return {
        "envelope": m.group(1) == "True",
        "local_max_vel": None if m.group(2) == "None" else float(m.group(2)),
        "accel_limit": float(m.group(3)),
        "ang_accel_limit": float(m.group(4)),
    }


def _max_p95(values):
    if not values:
        return {"n": 0, "max": None, "p95": None}
    return {"n": len(values), "max": float(max(values)), "p95": float(np.percentile(values, 95))}


def parse_replans(text, max_unparsed_samples=10, *, events_path=None):
    events = load_events_jsonl(events_path) if events_path is not None else None
    if events is not None:
        return parse_replans_events(events, max_unparsed_samples=max_unparsed_samples)
    solves, lags, jumps, uses, collides, fallbacks, rest_failures, adopted_at = (
        [], [], [], [], 0, [], [], [],
    )
    fallback_events = []
    fallback_details = []
    unparsed_replanning_lines = 0
    unparsed_replanning_samples = []
    att_jumps = []
    for line in text.splitlines():
        m = _REPLAN.search(line)
        if m:
            if m.group(2) != "nan":
                solves.append(float(m.group(2)))
            lags.append(float(m.group(3)))
            adopted_at.append(float(m.group(1)))
            jumps.append(float(m.group(6)))
            if m.group(7) is not None:
                att_jumps.append(float(m.group(7)))
            if m.group(8) not in (None, "nan"):
                uses.append(float(m.group(8)))
            collides += m.group(5) == "True"
            continue
        m = _FALLBACK.search(line)
        if m:
            reason = m.group(1)
            detail = m.group(2)
            fallbacks.append(reason)
            fallback_events.append({"reason": reason, "detail": detail})
            if detail:
                fallback_details.append(detail)
            continue
        m = _REST_FAILURE.search(line)
        if m:
            rest_failures.append({"reason": m.group(1), "t": float(m.group(3)), "detail": m.group(4)})
            continue
        if "replanning:" in line:
            unparsed_replanning_lines += 1
            if len(unparsed_replanning_samples) < max_unparsed_samples:
                unparsed_replanning_samples.append(line.strip())
    gaps = [b - a for a, b in zip(adopted_at, adopted_at[1:])]
    return {
        "replans": len(lags),
        "first_adoption_t_s": adopted_at[0] if adopted_at else None,
        "adoption_gap_max_s": max(gaps) if gaps else None,
        "adoption_gaps_over_3s": sum(g > 3.0 for g in gaps),
        "solve_s": _max_p95(solves),
        "lag_s": _max_p95(lags),
        "jump_m": _max_p95(jumps),
        "att_jump_deg": _max_p95(att_jumps),
        "planned_wrench_use": _max_p95(uses),
        "collides": collides,
        "fallbacks": fallbacks,
        "fallback_events": fallback_events,
        "fallback_details": fallback_details,
        "unparsed_replanning_lines": unparsed_replanning_lines,
        "unparsed_replanning_samples": unparsed_replanning_samples,
        "rest_replan_failures": {
            "count": len(rest_failures),
            "first_t": rest_failures[0]["t"] if rest_failures else None,
            "last_t": rest_failures[-1]["t"] if rest_failures else None,
            "reasons": sorted({f["reason"] for f in rest_failures}),
            "times_s": [f["t"] for f in rest_failures],
            "details": [f["detail"] for f in rest_failures if f["detail"]],
        },
    }


def find_events_jsonl(path_or_dir) -> str | None:
    """Resolve an ``events.jsonl`` path from a file path, sibling log, or trial directory."""
    if not path_or_dir:
        return None
    p = os.fspath(path_or_dir)
    if os.path.isdir(p):
        cand = os.path.join(p, EVENTS_JSONL)
        return cand if os.path.isfile(cand) else None
    if os.path.isfile(p) and p.endswith(".jsonl"):
        return p
    parent = os.path.dirname(p)
    if parent:
        cand = os.path.join(parent, EVENTS_JSONL)
        if os.path.isfile(cand):
            return cand
    return None


def load_events_jsonl(path_or_dir) -> list[dict] | None:
    """Load valid JSON object lines from ``events.jsonl``, or return ``None`` if absent."""
    resolved = find_events_jsonl(path_or_dir)
    if resolved is None:
        return None
    events: list[dict] = []
    try:
        with open(resolved, encoding="utf-8", errors="replace") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except ValueError:
                    continue
                if isinstance(obj, dict) and obj.get("event") and obj.get("goal_id"):
                    events.append(obj)
    except OSError:
        return None
    return events


def _finite_float(value) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        fv = float(value)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def parse_reference_route_events(events: list[dict]) -> dict | None:
    for ev in events:
        if ev.get("event") == "reference_route":
            try:
                vertices = int(ev["vertices"])
            except (KeyError, TypeError, ValueError):
                continue
            length_m = _finite_float(ev.get("length_m"))
            if length_m is None:
                continue
            return {
                "vertices": vertices,
                "length_m": length_m,
            }
    return None


def parse_latched_options_events(events: list[dict]) -> dict | None:
    for ev in events:
        if ev.get("event") == "latched_options":
            if "envelope" not in ev:
                continue
            lmv_raw = ev.get("local_max_vel")
            if lmv_raw is None:
                lmv = None
            else:
                lmv = _finite_float(lmv_raw)
                if lmv is None:
                    continue
            accel_limit = _finite_float(ev.get("accel_limit"))
            ang_accel_limit = _finite_float(ev.get("ang_accel_limit"))
            if accel_limit is None or ang_accel_limit is None:
                continue
            return {
                "envelope": bool(ev["envelope"]),
                "local_max_vel": lmv,
                "accel_limit": accel_limit,
                "ang_accel_limit": ang_accel_limit,
            }
    return None


def parse_control_timing_events(events: list[dict]) -> dict | None:
    ctrl_avgs: list[float] = []
    ctrl_maxs: list[float] = []
    mpc_avgs: list[float] = []
    mpc_maxs: list[float] = []
    for ev in events:
        if ev.get("event") != "control_timing":
            continue
        c_avg = _finite_float(ev.get("ctrl_ms_avg"))
        c_max = _finite_float(ev.get("ctrl_ms_max"))
        if c_avg is not None and c_max is not None:
            ctrl_avgs.append(c_avg)
            ctrl_maxs.append(c_max)
        m_avg = _finite_float(ev.get("mpc_ms_avg"))
        m_max = _finite_float(ev.get("mpc_ms_max"))
        if m_avg is not None and m_max is not None:
            mpc_avgs.append(m_avg)
            mpc_maxs.append(m_max)
    if not ctrl_avgs and not mpc_avgs:
        return None
    return {
        "ctrl_ms_avg": float(sum(ctrl_avgs) / len(ctrl_avgs)) if ctrl_avgs else None,
        "ctrl_ms_max": float(max(ctrl_maxs)) if ctrl_maxs else None,
        "ctrl_samples": len(ctrl_avgs),
        "mpc_ms_avg": float(sum(mpc_avgs) / len(mpc_avgs)) if mpc_avgs else None,
        "mpc_ms_max": float(max(mpc_maxs)) if mpc_maxs else None,
        "mpc_samples": len(mpc_avgs),
    }


def parse_runtime_diagnostics_events(events: list[dict], max_samples: int = 5) -> dict:
    df_to_traj = 0
    traj_to_df = 0
    prev_mode: str | None = None

    jitter_warns = 0
    jitter_ms_vals: list[float] = []
    jitter_samples: list[str] = []

    solve_age_warns = 0
    solve_age_s_vals: list[float] = []
    solve_age_samples: list[str] = []

    for ev in events:
        kind = ev.get("event")
        if kind == "mode_switch":
            from_mode = str(ev.get("from_mode") or "").upper()
            to_mode = str(ev.get("to_mode") or ev.get("mode") or "").upper()
            if from_mode == "DIRECT_FORCE" and to_mode == "TRAJECTORY":
                df_to_traj += 1
                prev_mode = "TRAJECTORY"
            elif from_mode == "TRAJECTORY" and to_mode == "DIRECT_FORCE":
                traj_to_df += 1
                prev_mode = "DIRECT_FORCE"
            elif to_mode:
                if prev_mode == "DIRECT_FORCE" and to_mode == "TRAJECTORY":
                    df_to_traj += 1
                elif prev_mode == "TRAJECTORY" and to_mode == "DIRECT_FORCE":
                    traj_to_df += 1
                prev_mode = to_mode
        elif kind == "callback_jitter":
            jitter_warns += 1
            msg = ev.get("msg")
            if msg and len(jitter_samples) < max_samples:
                jitter_samples.append(str(msg))
            val = ev.get("jitter_ms")
            if val is None:
                val = ev.get("wall_ms")
            fv = _finite_float(val)
            if fv is not None:
                jitter_ms_vals.append(abs(fv))
        elif kind == "solve_age":
            fv = _finite_float(ev.get("solve_age_s"))
            if fv is not None:
                solve_age_s_vals.append(fv)
            if ev.get("warn", True):
                solve_age_warns += 1
                msg = ev.get("msg")
                if msg and len(solve_age_samples) < max_samples:
                    solve_age_samples.append(str(msg))

    return {
        "df_to_traj_count": df_to_traj,
        "traj_to_df_count": traj_to_df,
        "df_traj_switch_count": df_to_traj + traj_to_df,
        "callback_jitter_warn_count": jitter_warns,
        "callback_jitter_max_ms": float(max(jitter_ms_vals)) if jitter_ms_vals else None,
        "callback_jitter_samples": jitter_samples,
        "solve_age_warn_count": solve_age_warns,
        "solve_age_max_s": float(max(solve_age_s_vals)) if solve_age_s_vals else None,
        "solve_age_samples": solve_age_samples,
    }


def scan_log_events(events: list[dict], max_samples: int = 5, max_kinds: int = 8) -> dict:
    counts = {"WARN": 0, "ERROR": 0, "FATAL": 0}
    samples: list[str] = []
    kinds: collections.Counter = collections.Counter()
    warn_other = 0
    abort_reason = None
    abort_detail = None

    for ev in events:
        kind = ev.get("event")
        if kind == "abort" and abort_reason is None:
            abort_reason = ev.get("reason")
            abort_detail = ev.get("detail")
        level = str(ev.get("level") or "").upper()
        if level in counts:
            counts[level] += 1
            msg = str(ev.get("msg") or "")
            routine = level == "WARN" and any(r in msg for r in ROUTINE_WARNINGS)
            if not routine:
                if level == "WARN":
                    warn_other += 1
                kinds[msg.strip()[:90]] += 1
                if len(samples) < max_samples and msg:
                    samples.append(msg.strip())

    diag = parse_runtime_diagnostics_events(events, max_samples=max_samples)
    return {
        "warn": counts["WARN"],
        "error": counts["ERROR"] + counts["FATAL"],
        "warn_other": warn_other,
        "abort_reason": abort_reason,
        "abort_detail": abort_detail,
        "kinds": dict(kinds.most_common(max_kinds)),
        "samples": samples,
        "df_to_traj_count": diag["df_to_traj_count"],
        "traj_to_df_count": diag["traj_to_df_count"],
        "df_traj_switch_count": diag["df_traj_switch_count"],
        "callback_jitter_warn_count": diag["callback_jitter_warn_count"],
        "callback_jitter_max_ms": diag["callback_jitter_max_ms"],
        "solve_age_warn_count": diag["solve_age_warn_count"],
        "solve_age_max_s": diag["solve_age_max_s"],
        "control_timing": parse_control_timing_events(events),
    }


def parse_gatekeeper_events(events: list[dict]) -> dict | None:
    final_state: str | None = None
    acc_yield = 0.0
    acc_backup = 0.0
    acc_ebrake = 0.0
    acc_safe_hold = 0.0
    acc_transitions = 0
    seg_yield = 0.0
    seg_backup = 0.0
    seg_ebrake = 0.0
    seg_safe_hold = 0.0
    seg_transitions = 0
    max_escalation_level = 0
    max_cluster_yield = 0
    escape_latch_ever_active = False
    collides_count = 0
    safe_hold_entered = 0
    abort_count = 0
    emergency_brake_count = 0
    last_suppress_reason = "none"
    last_reason = ""
    prev_state: str | None = None
    prev_collides = False
    matched = False

    for ev in events:
        if ev.get("event") != "gatekeeper_summary":
            continue
        try:
            y_val = float(ev.get("yield_dwell_s", 0.0))
            b_val = float(ev.get("backup_stop_dwell_s", 0.0))
            e_val = float(ev.get("emergency_brake_dwell_s", 0.0))
            sh_val = float(ev.get("safe_hold_dwell_s", 0.0))
            t_val = int(ev.get("transition_count", 0))
        except (TypeError, ValueError):
            continue
        if not (
            math.isfinite(y_val)
            and math.isfinite(b_val)
            and math.isfinite(e_val)
            and math.isfinite(sh_val)
        ):
            continue
        if matched and (
            t_val < seg_transitions
            or y_val < seg_yield - 1e-9
            or b_val < seg_backup - 1e-9
            or e_val < seg_ebrake - 1e-9
            or sh_val < seg_safe_hold - 1e-9
        ):
            acc_yield += seg_yield
            acc_backup += seg_backup
            acc_ebrake += seg_ebrake
            acc_safe_hold += seg_safe_hold
            acc_transitions += seg_transitions
            seg_yield = 0.0
            seg_backup = 0.0
            seg_ebrake = 0.0
            seg_safe_hold = 0.0
            seg_transitions = 0
            prev_state = None
            prev_collides = False
        matched = True
        final_state = str(ev.get("state", "NOMINAL"))
        if final_state != prev_state:
            if final_state == "SAFE_HOLD":
                safe_hold_entered += 1
            elif final_state == "ABORT":
                abort_count += 1
            elif final_state == "EMERGENCY_BRAKE":
                emergency_brake_count += 1
            prev_state = final_state
        seg_yield = max(seg_yield, y_val)
        seg_backup = max(seg_backup, b_val)
        seg_ebrake = max(seg_ebrake, e_val)
        seg_safe_hold = max(seg_safe_hold, sh_val)
        seg_transitions = max(seg_transitions, t_val)
        if ev.get("escalation_level") is not None:
            try:
                max_escalation_level = max(max_escalation_level, int(ev["escalation_level"]))
            except (TypeError, ValueError):
                pass
        if ev.get("max_cluster_yield") is not None:
            try:
                max_cluster_yield = max(max_cluster_yield, int(ev["max_cluster_yield"]))
            except (TypeError, ValueError):
                pass
        if bool(ev.get("escape_latch", False)):
            escape_latch_ever_active = True
        cur_collides = bool(ev.get("collides", False))
        if cur_collides and not prev_collides:
            collides_count += 1
        prev_collides = cur_collides
        sr = ev.get("suppress_reason")
        if sr:
            last_suppress_reason = str(sr)
        rsn = ev.get("reason")
        if rsn:
            last_reason = str(rsn).strip()

    if not matched:
        return None
    return {
        "enabled": True,
        "final_state": final_state,
        "yield_dwell_s": float(acc_yield + seg_yield),
        "backup_stop_dwell_s": float(acc_backup + seg_backup),
        "gatekeeper_emergency_brake_dwell_s": float(acc_ebrake + seg_ebrake),
        "safe_hold_dwell_s": float(acc_safe_hold + seg_safe_hold),
        "transition_count": int(acc_transitions + seg_transitions),
        "max_escalation_level": int(max_escalation_level),
        "max_cluster_yield_count": int(max_cluster_yield),
        "escape_latch_ever_active": bool(escape_latch_ever_active),
        "collides_count": int(collides_count),
        "safe_hold_count": int(safe_hold_entered),
        "abort_count": int(abort_count),
        "emergency_brake_count": int(emergency_brake_count),
        "last_suppress_reason": last_suppress_reason,
        "last_reason": last_reason,
    }


def parse_replans_events(events: list[dict], max_unparsed_samples: int = 10) -> dict:
    replan_count = 0
    solves: list[float] = []
    lags: list[float] = []
    jumps: list[float] = []
    att_jumps: list[float] = []
    uses: list[float] = []
    adopted_at: list[float] = []
    collides = 0
    fallbacks: list[str] = []
    fallback_events: list[dict] = []
    fallback_details: list[str] = []
    rest_failures: list[dict] = []
    unparsed_samples: list[str] = []

    for ev in events:
        kind = ev.get("event")
        if kind == "replan":
            replan_count += 1
            solve_v = _finite_float(ev.get("solve_s"))
            if solve_v is not None:
                solves.append(solve_v)
            lag_v = _finite_float(ev.get("lag_s"))
            if lag_v is not None:
                lags.append(lag_v)
            t_raw = ev.get("t") if ev.get("t") is not None else ev.get("sim_t")
            t_v = _finite_float(t_raw)
            if t_v is not None:
                adopted_at.append(t_v)
            jump_v = _finite_float(ev.get("jump_m"))
            if jump_v is not None:
                jumps.append(jump_v)
            att_v = _finite_float(ev.get("att_jump_deg"))
            if att_v is not None:
                att_jumps.append(att_v)
            wu_v = _finite_float(ev.get("wrench_use"))
            if wu_v is not None:
                uses.append(wu_v)
            if bool(ev.get("collides", False)):
                collides += 1
        elif kind == "fallback":
            reason = str(ev.get("reason", ""))
            detail = ev.get("detail")
            detail_s = str(detail) if detail else None
            fallbacks.append(reason)
            fallback_events.append({"reason": reason, "detail": detail_s})
            if detail_s:
                fallback_details.append(detail_s)
        elif kind == "rest_replan_failure":
            t_raw = ev.get("t") if ev.get("t") is not None else ev.get("sim_t")
            t_v = _finite_float(t_raw)
            rest_failures.append(
                {
                    "reason": str(ev.get("reason", "")),
                    "t": t_v if t_v is not None else 0.0,
                    "detail": ev.get("detail"),
                }
            )
        elif kind == "replan_unparsed":
            if len(unparsed_samples) < max_unparsed_samples and ev.get("msg"):
                unparsed_samples.append(str(ev["msg"]))

    gaps = [b - a for a, b in zip(adopted_at, adopted_at[1:])]
    return {
        "replans": replan_count,
        "first_adoption_t_s": adopted_at[0] if adopted_at else None,
        "adoption_gap_max_s": max(gaps) if gaps else None,
        "adoption_gaps_over_3s": sum(g > 3.0 for g in gaps),
        "solve_s": _max_p95(solves),
        "lag_s": _max_p95(lags),
        "jump_m": _max_p95(jumps),
        "att_jump_deg": _max_p95(att_jumps),
        "planned_wrench_use": _max_p95(uses),
        "collides": collides,
        "fallbacks": fallbacks,
        "fallback_events": fallback_events,
        "fallback_details": fallback_details,
        "unparsed_replanning_lines": len(unparsed_samples),
        "unparsed_replanning_samples": unparsed_samples,
        "rest_replan_failures": {
            "count": len(rest_failures),
            "first_t": rest_failures[0]["t"] if rest_failures else None,
            "last_t": rest_failures[-1]["t"] if rest_failures else None,
            "reasons": sorted({f["reason"] for f in rest_failures}),
            "times_s": [f["t"] for f in rest_failures],
            "details": [f["detail"] for f in rest_failures if f["detail"]],
        },
    }

