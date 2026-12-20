#!/usr/bin/env python3
"""CLI entrypoint for running eval.headless benchmarks or single isolated trials."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime
import os
from pathlib import Path
import sys
from typing import Any

import yaml

# Allow running directly via `python3 eval/headless/run_benchmark.py`
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from eval.common.batch_control import atomic_write_json, load_json_dict
from eval.headless.adapters import list_methods
from eval.headless.adapters.base import EVAL_PROFILES, SFC_BACKENDS
from eval.headless.core.capabilities import format_capabilities_banner, get_cpp_capabilities
from eval.headless.core.esdf import JemEsdf
from eval.headless.core.runner import run_trial
from eval.headless.core.scenarios import build_scenario
from eval.headless.core.defaults import load_defaults
from eval.headless.executors.common import TrialSpec, expand_trials
from eval.headless.executors.local import run_trials_local


def build_summary_payload(
    results: list[dict[str, Any]],
    *,
    requested_methods: list[str],
    requested_trial_count: int,
    capabilities: dict[str, bool] | None = None,
    profile: str = "default",
    eval_workers: int | None = None,
    stopped_early: bool = False,
    stop_reason: str | None = None,
) -> dict[str, Any]:
    """Build structured ``summary.json`` payload with capabilities and method-count checks."""
    caps = get_cpp_capabilities() if capabilities is None else dict(capabilities)
    req_set = sorted({str(m) for m in requested_methods if m})
    exec_set = sorted({str(r.get("method")) for r in results if r.get("method")})
    missing_methods = sorted(set(req_set) - set(exec_set))
    extra_methods = sorted(set(exec_set) - set(req_set))

    req_n = int(requested_trial_count)
    exec_n = len(results)
    method_count_match = (
        len(missing_methods) == 0
        and len(extra_methods) == 0
        and len(exec_set) == len(req_set)
        and exec_n == req_n
    )

    replan_failed_total = 0
    replan_failed_by_method: dict[str, int] = {}
    for r in results:
        rf = int(r.get("replan_failed", r.get("replan_failures", 0)) or 0)
        replan_failed_total += rf
        m = str(r.get("method", "unknown"))
        replan_failed_by_method[m] = replan_failed_by_method.get(m, 0) + rf

    success_count = sum(1 for r in results if bool(r.get("success", False)))
    denom = max(req_n, exec_n)
    success_rate = float(success_count / denom) if denom > 0 else 0.0
    all_passed = bool(
        method_count_match and req_n > 0 and success_count == req_n and replan_failed_total == 0
    )

    metadata: dict[str, Any] = {
        "profile": profile,
        "capabilities": caps,
        "eval_workers": int(eval_workers) if eval_workers is not None else None,
        "host_cpu_count": os.cpu_count(),
        "requested_methods": req_set,
        "executed_methods": exec_set,
        "missing_methods": missing_methods,
        "extra_methods": extra_methods,
        "requested_method_count": len(req_set),
        "executed_method_count": len(exec_set),
        "requested_trial_count": req_n,
        "executed_trial_count": exec_n,
        "method_count_match": method_count_match,
        "replan_failed_total": replan_failed_total,
        "replan_failed_by_method": replan_failed_by_method,
        "success_count": success_count,
        "success_rate": success_rate,
        "all_passed": all_passed,
    }
    if stopped_early:
        metadata["stopped_early"] = True
        if stop_reason is not None:
            metadata["stop_reason"] = str(stop_reason)

    return {
        "metadata": metadata,
        "trials": results,
    }


def _backup_file(path: Path, stamp: str) -> Path | None:
    """Rename ``path`` to ``<name>.bak.<stamp>`` (with counter if needed)."""
    if not path.exists():
        return None
    dest = path.with_name(f"{path.name}.bak.{stamp}")
    counter = 1
    while dest.exists():
        dest = path.with_name(f"{path.name}.bak.{stamp}_{counter}")
        counter += 1
    path.rename(dest)
    return dest


def _has_existing_results(run_dir: Path) -> bool:
    """Return True if ``run_dir`` already contains any ``metrics.json`` or ``summary.json``."""
    if not run_dir.is_dir():
        return False
    if (run_dir / "summary.json").is_file():
        return True
    for _ in run_dir.rglob("metrics.json"):
        return True
    return False


def _prepare_resume_trials(
    trials: list[TrialSpec],
    run_dir: Path,
    *,
    retry_errors: bool = False,
) -> tuple[list[dict[str, Any]], list[TrialSpec]]:
    """Inspect existing trial outputs and return ``(existing_results, to_run)``."""
    existing_results: list[dict[str, Any]] = []
    to_run: list[TrialSpec] = []
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    n_completed = 0
    n_errored_skipped = 0
    n_errored_retried = 0
    n_incomplete = 0

    for spec in trials:
        trial_dir = spec.output_dir(run_dir)
        metrics_path = trial_dir / "metrics.json"
        if not metrics_path.is_file():
            n_incomplete += 1
            to_run.append(spec)
            continue

        data, err = load_json_dict(metrics_path)
        if data is None:
            print(
                f"[resume] corrupt metrics.json for {spec.trial_id} ({err}); backing up and re-running",
                flush=True,
            )
            _backup_file(metrics_path, stamp)
            n_incomplete += 1
            to_run.append(spec)
            continue

        if "error" not in data:
            n_completed += 1
            existing_results.append(data)
            continue

        # Valid JSON containing "error"
        if retry_errors:
            _backup_file(metrics_path, stamp)
            stale_traj = trial_dir / "tracked_trajectory.npz"
            if not spec.save_trajectory and stale_traj.is_file():
                _backup_file(stale_traj, stamp)
            n_errored_retried += 1
            to_run.append(spec)
        else:
            n_errored_skipped += 1
            existing_results.append(data)

    print(
        f"[resume] completed={n_completed}, errored_skipped={n_errored_skipped}, "
        f"errored_retried={n_errored_retried}, to_run={len(to_run)}",
        flush=True,
    )
    return existing_results, to_run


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
    p.add_argument(
        "--stop-file",
        type=Path,
        default=None,
        help="Sentinel file path; stop submitting new trials gracefully when it exists.",
    )
    mode_group = p.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--resume",
        action="store_true",
        help="Resume an existing --out-dir, skipping already-completed trials.",
    )
    mode_group.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow writing into an existing --out-dir that already contains results.",
    )
    p.add_argument(
        "--retry-errors",
        action="store_true",
        help="With --resume, back up and re-run trials whose metrics.json contains 'error'.",
    )
    p.add_argument(
        "--profile",
        type=str,
        choices=EVAL_PROFILES,
        default=None,
        help="Evaluation profile ('default' or 'runtime_faithful').",
    )
    p.add_argument(
        "--sfc-backend",
        type=str,
        choices=SFC_BACKENDS,
        default=None,
        help="Override SFC backend ('box', 'emvp', or 'firi') for SFC-enabled planners.",
    )
    p.add_argument(
        "--compute-latency",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override LevelSpec.enable_compute_latency (--compute-latency / --no-compute-latency).",
    )
    p.add_argument(
        "--latency-override-ms",
        type=float,
        default=None,
        help="Override simulated planning latency in ms when compute latency is enabled.",
    )
    p.add_argument(
        "--max-vel",
        type=float,
        default=None,
        help="Override ssot.max_vel_mps [m/s].",
    )

    # Single-trial flags (also used internally by subprocess isolation)
    p.add_argument("--single-trial", action="store_true", help="Run one trial in-process.")
    p.add_argument("--method", "--planner", dest="method", type=str, default=None)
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
    args = p.parse_args(argv)
    if args.max_vel is not None and args.max_vel <= 0.0:
        p.error("--max-vel must be > 0")
    if args.latency_override_ms is not None and args.latency_override_ms < 0.0:
        p.error("--latency-override-ms must be >= 0")
    if args.retry_errors and not args.resume:
        p.error("--retry-errors requires --resume")
    if args.resume and args.out_dir is None:
        p.error("--resume requires --out-dir")
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.list_methods:
        for m in list_methods():
            print(m)
        return 0

    capabilities = get_cpp_capabilities()
    print(format_capabilities_banner(capabilities), flush=True)

    cli_pattern_file: Path | None = None
    if args.pattern_file is not None:
        raw_pf = Path(args.pattern_file)
        cli_pattern_file = raw_pf.resolve() if raw_pf.is_file() else raw_pf

    if args.single_trial:
        if not args.method:
            raise SystemExit("--single-trial requires --method")
        eff_profile = args.profile or "default"
        ssot = load_defaults()
        if args.max_vel is not None:
            ssot = replace(ssot, max_vel_mps=float(args.max_vel))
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
            pattern_file=cli_pattern_file,
            enable_compute_latency=args.compute_latency,
        )
        run_trial(
            args.method,
            scenario,
            ssot,
            esdf,
            out_dir=args.out_dir,
            save_trajectory=not args.no_save_trajectory,
            profile=eff_profile,
            sfc_backend=args.sfc_backend,
            latency_override_ms=args.latency_override_ms,
            eval_workers=args.workers,
        )
        return 0

    if args.config is not None:
        with args.config.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        if (
            args.profile is not None
            or args.sfc_backend is not None
            or args.compute_latency is not None
            or args.latency_override_ms is not None
            or args.max_vel is not None
            or args.pattern_file is not None
        ):
            cfg = dict(cfg)
            if args.profile is not None:
                cfg["profile"] = args.profile
            if args.sfc_backend is not None:
                cfg["sfc_backend"] = args.sfc_backend
            if args.compute_latency is not None:
                cfg["enable_compute_latency"] = bool(args.compute_latency)
            if args.latency_override_ms is not None:
                cfg["latency_override_ms"] = float(args.latency_override_ms)
            if args.max_vel is not None:
                cfg["max_vel_mps"] = float(args.max_vel)
            if cli_pattern_file is not None:
                cfg["pattern_file"] = str(cli_pattern_file)
                cfg.pop("patterns_file", None)
        eff_profile = str(cfg.get("profile", "default"))
        trials = expand_trials(cfg, config_dir=args.config.resolve().parent)
    elif args.method is not None:
        eff_profile = args.profile or "default"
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
                pattern_file=str(cli_pattern_file) if cli_pattern_file is not None else None,
                profile=eff_profile,
                sfc_backend=args.sfc_backend,
                enable_compute_latency=args.compute_latency,
                latency_override_ms=args.latency_override_ms,
                max_vel_mps=args.max_vel,
            )
        ]
    else:
        raise SystemExit("Provide --config <yaml> or --method <name>.")

    if args.out_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = Path("/tmp") / f"headless_eval_{stamp}"
    else:
        run_dir = args.out_dir

    if args.resume:
        if not run_dir.is_dir():
            print(
                f"ERROR: --resume directory does not exist: {run_dir}",
                file=sys.stderr,
                flush=True,
            )
            return 2
    elif args.out_dir is not None and not args.overwrite and _has_existing_results(run_dir):
        print(
            f"ERROR: output directory already contains results: {run_dir}. "
            "Pass --resume, --overwrite, or a new --out-dir.",
            file=sys.stderr,
            flush=True,
        )
        return 2

    existing_results: list[dict[str, Any]] = []
    trials_to_run = trials
    if args.resume:
        existing_results, trials_to_run = _prepare_resume_trials(
            trials,
            run_dir,
            retry_errors=args.retry_errors,
        )

    batch = run_trials_local(
        trials_to_run,
        run_dir,
        workers=args.workers,
        timeout_s=args.timeout,
        mesh_dir=args.mesh_dir,
        pattern_file=str(cli_pattern_file) if cli_pattern_file is not None else None,
        stop_file=args.stop_file,
    )
    all_results = existing_results + batch.results

    summary_path = run_dir / "summary.json"
    if batch.interrupted:
        if all_results:
            summary_payload = build_summary_payload(
                all_results,
                requested_methods=[t.method for t in trials],
                requested_trial_count=len(trials),
                capabilities=capabilities,
                profile=eff_profile,
                eval_workers=args.workers,
                stopped_early=True,
                stop_reason=batch.stop_reason,
            )
            atomic_write_json(summary_path, summary_payload, indent=2)
            print(f"Wrote {len(all_results)} trial summaries to {summary_path}")
        return 130

    summary_payload = build_summary_payload(
        all_results,
        requested_methods=[t.method for t in trials],
        requested_trial_count=len(trials),
        capabilities=capabilities,
        profile=eff_profile,
        eval_workers=args.workers,
        stopped_early=batch.stopped_early,
        stop_reason=batch.stop_reason,
    )
    atomic_write_json(summary_path, summary_payload, indent=2)
    print(f"Wrote {len(all_results)} trial summaries to {summary_path}")

    if batch.stopped_early:
        return 0

    meta = summary_payload["metadata"]
    if not meta["method_count_match"]:
        print(
            "ERROR: requested vs executed method/trial mismatch "
            f"(requested_methods={meta['requested_methods']}, "
            f"executed_methods={meta['executed_methods']}, "
            f"missing_methods={meta['missing_methods']}, "
            f"requested_trials={meta['requested_trial_count']}, "
            f"executed_trials={meta['executed_trial_count']})",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
