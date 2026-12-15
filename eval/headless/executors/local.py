"""Local executor supporting in-process or subprocess-isolated trial execution."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

from eval.headless.executors.common import TrialSpec


def _make_error_metrics(
    spec: TrialSpec,
    error: str,
    *,
    eval_workers: int | None = None,
) -> dict[str, Any]:
    eff_enable = (
        (spec.level >= 4)
        if spec.enable_compute_latency is None
        else bool(spec.enable_compute_latency)
    )
    eff_override = (
        None if spec.latency_override_ms is None else float(spec.latency_override_ms)
    )
    if not eff_enable:
        latency_source = "disabled"
    elif eff_override is not None:
        latency_source = "override"
    else:
        latency_source = "wall_clock"
    err: dict[str, Any] = {
        "method": spec.method,
        "pattern": spec.pattern,
        "level": spec.level,
        "seed": spec.seed,
        "profile": spec.profile,
        "latency_source": latency_source,
        "latency_override_ms": eff_override,
        "eval_workers": int(eval_workers) if eval_workers is not None else None,
        "host_cpu_count": os.cpu_count(),
        "arrived": False,
        "collision": True,
        "success": False,
        "replan_failures": 0,
        "replan_failed": 0,
        "error": error,
    }
    if spec.sfc_backend is not None:
        err["sfc_backend"] = spec.sfc_backend
    if spec.enable_compute_latency is not None:
        err["enable_compute_latency"] = bool(spec.enable_compute_latency)
    if spec.max_vel_mps is not None:
        err["max_vel_mps"] = float(spec.max_vel_mps)
    return err


def _run_one_subprocess(
    spec: TrialSpec,
    run_dir: Path,
    timeout_s: float,
    mesh_dir: str | None = None,
    pattern_file: str | None = None,
    eval_workers: int | None = None,
) -> dict[str, Any]:
    out_dir = spec.output_dir(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "eval.headless.run_benchmark",
        "--single-trial",
        "--method",
        spec.method,
        "--pattern",
        spec.pattern,
        "--level",
        str(spec.level),
        "--seed",
        str(spec.seed),
        "--attitude-mode",
        spec.attitude_mode,
        "--max-time",
        str(spec.max_time_s),
        "--profile",
        spec.profile,
        "--out-dir",
        str(out_dir),
    ]
    if spec.start is not None:
        cmd += ["--start", *[str(v) for v in spec.start]]
    if spec.goal is not None:
        cmd += ["--goal", *[str(v) for v in spec.goal]]
    if spec.look_at_target is not None:
        cmd += ["--look-at-target", *[str(v) for v in spec.look_at_target]]
    if spec.look_at_frame:
        cmd += ["--look-at-frame", str(spec.look_at_frame)]
    if not spec.save_trajectory:
        cmd.append("--no-save-trajectory")
    if mesh_dir:
        cmd += ["--mesh-dir", mesh_dir]
    eff_pattern_file = pattern_file or spec.pattern_file
    if eff_pattern_file:
        cmd += ["--pattern-file", str(eff_pattern_file)]
    if spec.sfc_backend:
        cmd += ["--sfc-backend", str(spec.sfc_backend)]
    if spec.enable_compute_latency is True:
        cmd.append("--compute-latency")
    elif spec.enable_compute_latency is False:
        cmd.append("--no-compute-latency")
    if spec.latency_override_ms is not None:
        cmd += ["--latency-override-ms", str(spec.latency_override_ms)]
    if spec.max_vel_mps is not None:
        cmd += ["--max-vel", str(spec.max_vel_mps)]
    if eval_workers is not None:
        cmd += ["--workers", str(int(eval_workers))]

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        metrics_path = out_dir / "metrics.json"
        if proc.returncode == 0 and metrics_path.is_file():
            with metrics_path.open("r", encoding="utf-8") as f:
                return json.load(f)
        err = _make_error_metrics(
            spec,
            (proc.stderr or proc.stdout or f"exit_code={proc.returncode}").strip()[-500:],
            eval_workers=eval_workers,
        )
        with metrics_path.open("w", encoding="utf-8") as f:
            json.dump(err, f, indent=2)
        return err
    except subprocess.TimeoutExpired:
        err = _make_error_metrics(
            spec, f"timeout_after_{timeout_s:.1f}s", eval_workers=eval_workers
        )
        with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
            json.dump(err, f, indent=2)
        return err


def run_trials_local(
    trials: list[TrialSpec],
    run_dir: Path,
    *,
    workers: int = 1,
    timeout_s: float = 300.0,
    mesh_dir: str | None = None,
    pattern_file: str | None = None,
) -> list[dict[str, Any]]:
    """Run trials locally with optional parallel subprocess isolation."""
    run_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    if workers <= 1:
        for idx, spec in enumerate(trials, start=1):
            m = _run_one_subprocess(
                spec,
                run_dir,
                timeout_s=timeout_s,
                mesh_dir=mesh_dir,
                pattern_file=pattern_file,
                eval_workers=max(1, int(workers)),
            )
            status = "OK" if m.get("success") else ("ARRIVED" if m.get("arrived") else "FAIL")
            print(
                f"[{idx}/{len(trials)}] {spec.trial_id}: {status} "
                f"(t={m.get('flight_time_s', 0.0):.1f}s, "
                f"dist={m.get('final_dist_m', float('nan')):.3f}m)",
                flush=True,
            )
            results.append(m)
        return results

    with ProcessPoolExecutor(max_workers=int(workers)) as pool:
        futs = {
            pool.submit(
                _run_one_subprocess,
                spec,
                run_dir,
                timeout_s,
                mesh_dir,
                pattern_file,
                int(workers),
            ): spec
            for spec in trials
        }
        done = 0
        for fut in as_completed(futs):
            done += 1
            spec = futs[fut]
            m = fut.result()
            status = "OK" if m.get("success") else ("ARRIVED" if m.get("arrived") else "FAIL")
            print(f"[{done}/{len(trials)}] {spec.trial_id}: {status}", flush=True)
            results.append(m)
    return results
