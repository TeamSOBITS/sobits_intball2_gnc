"""Count WARN / ERROR lines and parse guidance replan logs."""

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
    r"replanning: (?:fallback|stopped re-planning for the rest of this goal) \(reason=(\w+)\)"
)
_LATCHED = re.compile(
    r"latched options: envelope=(\w+), local_max_vel=([0-9.]+|None), accel_limit=([0-9.]+), "
    r"ang_accel_limit=([0-9.]+)"
)
_REST_FAILURE = re.compile(
    r"replanning: rest replan failed \(reason=(\w+), failure (\d+)\) at t=([0-9.]+)s(?: \[(.*)\])?"
)
_ABORT = re.compile(r"planning failed mid-goal \(([^)]*)\), aborting(?: \[(.*)\])?")
_ROUTE = re.compile(r"reference route: (\d+) vertices, ([0-9.]+) m")

ROUTINE_WARNINGS = ("frame dropped: superseded by a newer frame",)


def scan_log(path, max_samples=5, max_kinds=8):
    counts = {"WARN": 0, "ERROR": 0, "FATAL": 0}
    samples, kinds, warn_other, abort_reason, abort_detail = [], collections.Counter(), 0, None, None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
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
    return {
        "warn": counts["WARN"],
        "error": counts["ERROR"] + counts["FATAL"],
        "warn_other": warn_other,
        "abort_reason": abort_reason,
        "abort_detail": abort_detail,
        "kinds": dict(kinds.most_common(max_kinds)),
        "samples": samples,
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


def parse_replans(text):
    solves, lags, jumps, uses, collides, fallbacks, rest_failures, adopted_at = (
        [], [], [], [], 0, [], [], [],
    )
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
            fallbacks.append(m.group(1))
            continue
        m = _REST_FAILURE.search(line)
        if m:
            rest_failures.append({"reason": m.group(1), "t": float(m.group(3)), "detail": m.group(4)})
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
        "rest_replan_failures": {
            "count": len(rest_failures),
            "first_t": rest_failures[0]["t"] if rest_failures else None,
            "last_t": rest_failures[-1]["t"] if rest_failures else None,
            "reasons": sorted({f["reason"] for f in rest_failures}),
            "times_s": [f["t"] for f in rest_failures],
            "details": [f["detail"] for f in rest_failures if f["detail"]],
        },
    }
