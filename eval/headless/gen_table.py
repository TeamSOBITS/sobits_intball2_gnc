#!/usr/bin/env python3
"""Generate Markdown summary tables from eval.headless trial metrics.

Automatically appends look_at summary columns (theta_err_rms_deg, fov_drop_longest_s,
att_err_rms_deg, visible_in_fov_ratio, los_occluded_frac, omega_limit_violation_frac,
torque_saturation_frac) whenever look_at metrics are present in the loaded trials.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any

import numpy as np


def load_trial_metrics(run_dir: Path) -> list[dict[str, Any]]:
    """Load all metrics.json files recursively under ``run_dir``."""
    records: list[dict[str, Any]] = []
    for p in sorted(run_dir.rglob("metrics.json")):
        with p.open("r", encoding="utf-8") as f:
            rec = json.load(f)
        if isinstance(rec, dict):
            records.append(rec)
    if not records and (run_dir / "summary.json").is_file():
        with (run_dir / "summary.json").open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            records.extend(r for r in data if isinstance(r, dict))
        elif isinstance(data, dict) and isinstance(data.get("trials"), list):
            records.extend(r for r in data["trials"] if isinstance(r, dict))
    return records


def _fmt_mean(vals: list[float], fmt: str = "{:.2f}") -> str:
    finite = [float(v) for v in vals if v is not None and np.isfinite(float(v))]
    if not finite:
        return "-"
    return fmt.format(float(np.mean(finite)))


def _fmt_min(vals: list[float], fmt: str = "{:.3f}") -> str:
    finite = [float(v) for v in vals if v is not None and np.isfinite(float(v))]
    if not finite:
        return "-"
    return fmt.format(float(np.min(finite)))


def format_markdown_table(records: list[dict[str, Any]]) -> str:
    """Format a Markdown summary table grouped by planner method."""
    if not records:
        return "No trial metrics found.\n"

    has_look_at = any(isinstance(r.get("look_at"), dict) and r["look_at"] for r in records)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        grouped[str(r.get("method", "unknown"))].append(r)

    headers = [
        "Method",
        "N",
        "Success",
        "Flight (s)",
        "Path (m)",
        "Min Wall (m)",
        "Min Human (m)",
        "Track RMS (m)",
        "Wrench p95",
        "Solve p95 (ms)",
    ]
    if has_look_at:
        headers.extend(
            [
                "Theta RMS (deg)",
                "FOV Drop Max (s)",
                "Att RMS (deg)",
                "Vis-FOV",
                "LOS Occ",
                "Omega Viol",
                "Torque Sat",
            ]
        )

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for method in sorted(grouped.keys()):
        rows = grouped[method]
        n = len(rows)
        n_ok = sum(1 for r in rows if bool(r.get("success", False)))
        cells = [
            method,
            str(n),
            f"{n_ok}/{n} ({100.0 * n_ok / max(n, 1):.0f}%)",
            _fmt_mean([r.get("flight_time_s") for r in rows], "{:.1f}"),
            _fmt_mean([r.get("path_length_m") for r in rows], "{:.2f}"),
            _fmt_min([r.get("min_wall_clearance_m") for r in rows], "{:.3f}"),
            _fmt_min([r.get("min_human_clearance_m") for r in rows], "{:.3f}"),
            _fmt_mean([r.get("track_err_rms_m") for r in rows], "{:.3f}"),
            _fmt_mean([r.get("wrench_usage_p95") for r in rows], "{:.2f}"),
            _fmt_mean([r.get("solve_p95_ms") for r in rows], "{:.1f}"),
        ]
        if has_look_at:
            la_rows = [r["look_at"] for r in rows if isinstance(r.get("look_at"), dict)]
            cells.extend(
                [
                    _fmt_mean([x.get("theta_err_rms_deg") for x in la_rows], "{:.2f}"),
                    _fmt_mean([x.get("fov_drop_longest_s") for x in la_rows], "{:.2f}"),
                    _fmt_mean([x.get("att_err_rms_deg") for x in la_rows], "{:.2f}"),
                    _fmt_mean([x.get("visible_in_fov_ratio") for x in la_rows], "{:.3f}"),
                    _fmt_mean([x.get("los_occluded_frac") for x in la_rows], "{:.3f}"),
                    _fmt_mean(
                        [x.get("omega_limit_violation_frac") for x in la_rows], "{:.3f}"
                    ),
                    _fmt_mean([x.get("torque_saturation_frac") for x in la_rows], "{:.3f}"),
                ]
            )
        lines.append("| " + " | ".join(cells) + " |")

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Generate Markdown table from eval.headless results.")
    p.add_argument("run_dir", type=Path, help="Directory containing trial metrics.json files.")
    p.add_argument("--out", type=Path, default=None, help="Optional path to write Markdown table.")
    args = p.parse_args(argv)

    records = load_trial_metrics(args.run_dir)
    md = format_markdown_table(records)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
        print(f"Wrote Markdown table to {args.out}")
    else:
        print(md, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
