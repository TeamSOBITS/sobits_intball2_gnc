"""Local executor supporting in-process or subprocess-isolated trial execution."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

from offline_eval.executors.common import TrialSpec


def _run_one_subprocess(
    spec: TrialSpec,
    run_dir: Path,
    timeout_s: float,
    mesh_dir: str | None = None,
    pattern_file: str | None = None,
) -> dict[str, Any]:
    out_dir = spec.output_dir(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "offline_eval.run_benchmark",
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
        err = {
            "method": spec.method,
            "pattern": spec.pattern,
            "level": spec.level,
            "seed": spec.seed,
            "arrived": False,
            "collision": True,
            "success": False,
            "error": (proc.stderr or proc.stdout or f"exit_code={proc.returncode}").strip()[-500:],
        }
        with metrics_path.open("w", encoding="utf-8") as f:
            json.dump(err, f, indent=2)
        return err
    except subprocess.TimeoutExpired:
        err = {
            "method": spec.method,
            "pattern": spec.pattern,
            "level": spec.level,
            "seed": spec.seed,
            "arrived": False,
            "collision": True,
            "success": False,
            "error": f"timeout_after_{timeout_s:.1f}s",
        }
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
            m = _run_one_subprocess(spec, run_dir, timeout_s=timeout_s, mesh_dir=mesh_dir, pattern_file=pattern_file)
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
            pool.submit(_run_one_subprocess, spec, run_dir, timeout_s, mesh_dir, pattern_file): spec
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
