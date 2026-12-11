#!/usr/bin/env python3
"""CLI entrypoint for running offline_eval benchmarks or single isolated trials."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

import yaml

# Allow running directly via `python3 offline_eval/run_benchmark.py`
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from offline_eval.adapters import list_methods
from offline_eval.core.esdf import JemEsdf
from offline_eval.core.runner import run_trial
from offline_eval.core.scenarios import build_scenario
from offline_eval.core.ssot import load_ssot
from offline_eval.executors.common import TrialSpec, expand_trials
from offline_eval.executors.local import run_trials_local


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Lightweight offline evaluation harness for sobits_intball2_gnc."
    )
    p.add_argument("--config", type=Path, default=None, help="YAML benchmark config path.")
    p.add_argument("--out-dir", type=Path, default=None, help="Output directory for results.")
    p.add_argument("--workers", type=int, default=1, help="Parallel worker processes.")
    p.add_argument("--timeout", type=float, default=300.0, help="Per-trial timeout (s).")
    p.add_argument("--mesh-dir", type=str, default=None, help="Override human .dae mesh directory.")
    p.add_argument("--pattern-file", type=Path, default=None, help="Override obstacle pattern YAML path.")
    p.add_argument("--list-methods", action="store_true", help="Print registered planner methods.")

    # Single-trial flags (also used internally by subprocess isolation)
    p.add_argument("--single-trial", action="store_true", help="Run one trial in-process.")
    p.add_argument("--method", type=str, default=None)
    p.add_argument("--pattern", type=str, default="a")
    p.add_argument("--level", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--attitude-mode", type=str, default="face_travel")
    p.add_argument("--start", type=float, nargs=3, default=None)
    p.add_argument("--goal", type=float, nargs=3, default=None)
    p.add_argument("--look-at-target", type=float, nargs=3, default=None)
    p.add_argument("--look-at-frame", type=str, default=None)
    p.add_argument("--max-time", type=float, default=120.0)
    p.add_argument("--no-save-trajectory", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.list_methods:
        for m in list_methods():
            print(m)
        return 0

    if args.single_trial:
        if not args.method:
            raise SystemExit("--single-trial requires --method")
        ssot = load_ssot()
        esdf = JemEsdf(ssot.maps_dir)
        scenario = build_scenario(
            ssot,
            pattern=args.pattern,
            level=args.level,
            start=args.start,
            goal=args.goal,
            attitude_mode=args.attitude_mode,
            look_at_target=args.look_at_target,
            look_at_frame=args.look_at_frame,
            max_time_s=args.max_time,
            seed=args.seed,
            mesh_dir=Path(args.mesh_dir) if args.mesh_dir else None,
            pattern_file=args.pattern_file,
        )
        run_trial(
            args.method,
            scenario,
            ssot,
            esdf,
            out_dir=args.out_dir,
            save_trajectory=not args.no_save_trajectory,
        )
        return 0

    if args.config is not None:
        with args.config.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        trials = expand_trials(cfg)
    elif args.method is not None:
        trials = [
            TrialSpec(
                method=args.method,
                pattern=args.pattern,
                level=args.level,
                seed=args.seed,
                attitude_mode=args.attitude_mode,
                start=tuple(args.start) if args.start else None,  # type: ignore[arg-type]
                goal=tuple(args.goal) if args.goal else None,  # type: ignore[arg-type]
                look_at_target=(
                    tuple(args.look_at_target) if args.look_at_target else None  # type: ignore[arg-type]
                ),
                look_at_frame=args.look_at_frame,
                max_time_s=args.max_time,
                save_trajectory=not args.no_save_trajectory,
                pattern_file=str(args.pattern_file) if args.pattern_file else None,
            )
        ]
    else:
        raise SystemExit("Provide --config <yaml> or --method <name>.")

    if args.out_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = Path("/tmp") / f"offline_eval_{stamp}"
    else:
        run_dir = args.out_dir

    results = run_trials_local(
        trials,
        run_dir,
        workers=args.workers,
        timeout_s=args.timeout,
        mesh_dir=args.mesh_dir,
        pattern_file=str(args.pattern_file) if args.pattern_file else None,
    )
    summary_path = run_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote {len(results)} trial summaries to {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
