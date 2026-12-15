"""Count WARN / ERROR lines and parse guidance replan and runtime diagnostic logs."""

from __future__ import annotations

import collections
import re

import numpy as np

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

ROUTINE_WARNINGS = ("frame dropped: superseded by a newer frame",)


def parse_runtime_diagnostics(text: str, max_samples: int = 5) -> dict:
    """Extract DF<->TRAJ mode-switch counts and callback-jitter / solve_age warnings."""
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


def scan_log(path, max_samples=5, max_kinds=8):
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
            kinds[line.split("]", 2)[-1].strip()[:90]] += 1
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
    }


def parse_reference_route(text):
    m = _ROUTE.search(text)
    return {"vertices": int(m.group(1)), "length_m": float(m.group(2))} if m else None


def parse_latched_options(text):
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


def parse_replans(text, max_unparsed_samples=10):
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
