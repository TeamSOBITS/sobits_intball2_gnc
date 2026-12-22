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
from eval.headless.core.capabilities import format_capabilities_banner, get_cpp_capabilities
from eval.headless.core.defaults import load_defaults
from eval.headless.core.esdf import JemEsdf
from eval.headless.core.executor_harness import InMemoryGncHarness
from eval.headless.core.method_presets import (
    EVAL_PROFILES,
    SFC_BACKENDS,
    get_method_preset,
    list_methods,
    validate_attitude_compatibility,
)
from eval.headless.core.scenarios import LEVEL_SPECS, build_scenario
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
    p.add_argument("--level", type=str, choices=sorted(LEVEL_SPECS), default="nominal")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--attitude-mode", type=str, default="face_travel")
    p.add_argument("--start", type=float, nargs=3, default=None)
    p.add_argument("--goal", type=float, nargs=3, default=None)
    p.add_argument("--look-at-target", type=float, nargs=3, default=None)
    p.add_argument("--look-at-frame", type=str, default=None)
    p.add_argument("--max-time", type=float, default=120.0)
    p.add_argument("--no-save-trajectory", action="store_true")
    p.add_argument(
        "--rerun-live",
        action="store_true",
        help="Stream live 3D/2D view to a local Rerun viewer (requires optional rerun-sdk; forces workers=1).",
    )
    p.add_argument(
        "--rerun-save",
        type=Path,
        default=None,
        help="Record trial(s) to Rerun .rrd file(s) without pacing sleep (requires optional rerun-sdk).",
    )
    p.add_argument(
        "--rerun-speed",
        type=float,
        default=1.0,
        help="Playback speed multiplier for --rerun-live (<= 0 for unlimited).",
    )
    p.add_argument(
        "--rerun-hz",
        type=float,
        default=15.0,
        help="Logging frame rate cap [Hz] for Rerun visualization (default: 15.0).",
    )
    args = p.parse_args(argv)
    if args.max_vel is not None and args.max_vel <= 0.0:
        p.error("--max-vel must be > 0")
    if args.latency_override_ms is not None and args.latency_override_ms < 0.0:
        p.error("--latency-override-ms must be >= 0")
    if args.rerun_hz is not None and args.rerun_hz < 0.0:
        p.error("--rerun-hz must be >= 0")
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
        validate_attitude_compatibility(args.method, args.attitude_mode)
        preset = get_method_preset(args.method)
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
        eff_enable_latency = bool(scenario.level_spec.enable_compute_latency)
        eff_override_ms = (
            None if args.latency_override_ms is None else float(args.latency_override_ms)
        )
        if not eff_enable_latency:
            latency_source = "disabled"
            compute_latency_ms: float | None = None
        elif eff_override_ms is not None:
            latency_source = "override"
            compute_latency_ms = eff_override_ms
        else:
            latency_source = "fixed"
            compute_latency_ms = float(scenario.level_spec.default_compute_latency_ms)

        step_observer = None
        rerun_sink = None
        if args.rerun_live or args.rerun_save is not None:
            from eval.headless.tools.rerun_viewer import RerunViewerSink, resolve_save_path

            mode = "live" if args.rerun_live else "save"
            save_path = (
                resolve_save_path(args.rerun_save, single_trial=True)
                if args.rerun_save is not None
                else None
            )
            rerun_sink = RerunViewerSink(
                mode=mode,
                save_path=save_path,
                speed=args.rerun_speed,
                hz=args.rerun_hz,
            )
            rerun_sink.begin_trial(
                trial_label=f"{args.method}__pat_{scenario.pattern}__{scenario.level}__s{scenario.seed}",
                scenario=scenario,
                ssot=ssot,
                esdf=esdf,
                enabled_cameras=ssot.enabled_cameras,
                save_path=save_path,
            )
            step_observer = rerun_sink.on_step

        harness = InMemoryGncHarness(
            scenario,
            ssot,
            esdf,
            preset=preset,
            compute_latency_ms=compute_latency_ms,
            step_observer=step_observer,
        )
        result = harness.run(async_replan=False)
        if rerun_sink is not None:
            rerun_sink.close()
        metrics: dict[str, Any] = dict(result.metrics)
        metrics.update(
            {
                "method": args.method,
                "pattern": scenario.pattern,
                "level": str(scenario.level),
                "seed": int(scenario.seed),
                "profile": eff_profile,
                "latency_source": latency_source,
                "latency_override_ms": eff_override_ms,
                "compute_latency_ms": compute_latency_ms,
                "eval_workers": int(args.workers) if args.workers is not None else None,
                "host_cpu_count": os.cpu_count(),
                "enable_compute_latency": eff_enable_latency,
                "max_vel_mps": float(ssot.max_vel_mps),
            }
        )
        if args.sfc_backend is not None:
            metrics["sfc_backend"] = str(args.sfc_backend)
        if args.out_dir is not None:
            out_dir = Path(args.out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            atomic_write_json(out_dir / "metrics.json", metrics, indent=2)
            if not args.no_save_trajectory and result.trajectory:
                import numpy as np

                np.savez_compressed(
                    out_dir / "tracked_trajectory.npz",
                    **result.trajectory,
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

    eff_workers = int(args.workers)
    if args.rerun_live:
        if eff_workers > 1:
            print(
                f"[rerun] --rerun-live forces serial execution (workers {eff_workers} -> 1)",
                flush=True,
            )
            eff_workers = 1
        raw_argv = list(sys.argv[1:] if argv is None else argv)
        if any(a == "--timeout" or a.startswith("--timeout=") for a in raw_argv):
            print(
                f"[rerun] WARNING: --timeout ({args.timeout}s) is not enforced during inline --rerun-live execution.",
                flush=True,
            )
        from eval.common.batch_control import GracefulStopController
        from eval.headless.executors.local import LocalBatchResult
        from eval.headless.tools.rerun_viewer import RerunViewerSink, resolve_save_path

        run_dir.mkdir(parents=True, exist_ok=True)
        rerun_sink = RerunViewerSink(
            mode="live",
            speed=args.rerun_speed,
            hz=args.rerun_hz,
        )
        live_results: list[dict[str, Any]] = []
        stopped_early = False
        stop_reason: str | None = None
        interrupted = False
        base_ssot = load_defaults()
        esdf = JemEsdf(base_ssot.maps_dir)
        try:
            with GracefulStopController(stop_file=args.stop_file) as stop_ctrl:
                try:
                    for idx, spec in enumerate(trials_to_run, start=1):
                        reason = stop_ctrl.check()
                        if reason is not None:
                            stopped_early = True
                            stop_reason = reason
                            print(
                                f"[graceful-stop] {reason}; stopping before trial #{idx - 1} "
                                f"({len(live_results)} completed)",
                                flush=True,
                            )
                            break
                        validate_attitude_compatibility(spec.method, spec.attitude_mode)
                        preset = get_method_preset(spec.method)
                        ssot = (
                            replace(base_ssot, max_vel_mps=float(spec.max_vel_mps))
                            if spec.max_vel_mps is not None
                            else base_ssot
                        )
                        eff_pf = Path(spec.pattern_file) if spec.pattern_file else cli_pattern_file
                        scenario = build_scenario(
                            ssot,
                            pattern=spec.pattern,
                            level=spec.level,
                            start=list(spec.start) if spec.start is not None else None,
                            goal=list(spec.goal) if spec.goal is not None else None,
                            attitude_mode=spec.attitude_mode,
                            look_at_target=list(spec.look_at_target) if spec.look_at_target is not None else None,
                            look_at_frame=spec.look_at_frame,
                            max_time_s=spec.max_time_s,
                            seed=spec.seed,
                            mesh_dir=Path(args.mesh_dir) if args.mesh_dir else None,
                            pattern_file=eff_pf,
                            enable_compute_latency=spec.enable_compute_latency,
                        )
                        eff_enable_lat = bool(scenario.level_spec.enable_compute_latency)
                        eff_ov_ms = None if spec.latency_override_ms is None else float(spec.latency_override_ms)
                        if not eff_enable_lat:
                            lat_src, lat_ms = "disabled", None
                        elif eff_ov_ms is not None:
                            lat_src, lat_ms = "override", eff_ov_ms
                        else:
                            lat_src, lat_ms = "fixed", float(scenario.level_spec.default_compute_latency_ms)

                        out_dir = spec.output_dir(run_dir)
                        out_dir.mkdir(parents=True, exist_ok=True)
                        save_p = (
                            resolve_save_path(
                                args.rerun_save,
                                single_trial=False,
                                trial_out_dir=out_dir,
                                trial_id=spec.trial_id,
                            )
                            if args.rerun_save is not None
                            else None
                        )
                        rerun_sink.begin_trial(
                            trial_label=spec.trial_id,
                            scenario=scenario,
                            ssot=ssot,
                            esdf=esdf,
                            enabled_cameras=ssot.enabled_cameras,
                            save_path=save_p,
                        )
                        harness = InMemoryGncHarness(
                            scenario,
                            ssot,
                            esdf,
                            preset=preset,
                            compute_latency_ms=lat_ms,
                            step_observer=rerun_sink.on_step,
                        )
                        result = harness.run(async_replan=False)
                        metrics = dict(result.metrics)
                        metrics.update(
                            {
                                "method": spec.method,
                                "pattern": scenario.pattern,
                                "level": str(scenario.level),
                                "seed": int(scenario.seed),
                                "profile": spec.profile,
                                "latency_source": lat_src,
                                "latency_override_ms": eff_ov_ms,
                                "compute_latency_ms": lat_ms,
                                "eval_workers": 1,
                                "host_cpu_count": os.cpu_count(),
                                "enable_compute_latency": eff_enable_lat,
                                "max_vel_mps": float(ssot.max_vel_mps),
                            }
                        )
                        if spec.sfc_backend is not None:
                            metrics["sfc_backend"] = str(spec.sfc_backend)
                        atomic_write_json(out_dir / "metrics.json", metrics, indent=2)
                        if spec.save_trajectory and result.trajectory:
                            import numpy as np

                            np.savez_compressed(out_dir / "tracked_trajectory.npz", **result.trajectory)
                        status = "OK" if metrics.get("success") else ("ARRIVED" if metrics.get("arrived") else "FAIL")
                        print(
                            f"[{idx}/{len(trials_to_run)}] {spec.trial_id}: {status} "
                            f"(t={metrics.get('flight_time_s', 0.0):.1f}s, "
                            f"dist={metrics.get('final_dist_m', float('nan')):.3f}m)",
                            flush=True,
                        )
                        live_results.append(metrics)
                except KeyboardInterrupt:
                    interrupted = True
                    stop_ctrl.interrupted = True
                    stopped_early = True
                    stop_reason = "KeyboardInterrupt"
        finally:
            rerun_sink.close()
        batch = LocalBatchResult(
            results=live_results,
            stopped_early=stopped_early,
            stop_reason=stop_reason,
            interrupted=interrupted,
        )
    else:
        batch = run_trials_local(
            trials_to_run,
            run_dir,
            workers=eff_workers,
            timeout_s=args.timeout,
            mesh_dir=args.mesh_dir,
            pattern_file=str(cli_pattern_file) if cli_pattern_file is not None else None,
            stop_file=args.stop_file,
            rerun_live=False,
            rerun_save=args.rerun_save,
            rerun_speed=args.rerun_speed,
            rerun_hz=args.rerun_hz if args.rerun_save is not None else None,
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
                eval_workers=eff_workers,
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
        eval_workers=eff_workers,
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
