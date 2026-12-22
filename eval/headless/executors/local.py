"""Local executor supporting subprocess-isolated trial execution with graceful stop."""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import nullcontext
from dataclasses import dataclass, field
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
from typing import Any

from eval.common.batch_control import (
    GracefulStopController,
    atomic_write_json,
    load_json_dict,
)
from eval.headless.executors.common import TrialSpec


@dataclass
class LocalBatchResult:
    """Outcome of a local batch execution."""

    results: list[dict[str, Any]] = field(default_factory=list)
    stopped_early: bool = False
    stop_reason: str | None = None
    interrupted: bool = False


def _make_error_metrics(
    spec: TrialSpec,
    error: str,
    *,
    eval_workers: int | None = None,
) -> dict[str, Any]:
    eff_enable = (
        (spec.level == "realistic")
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
        latency_source = "fixed"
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


def _terminate_process_group(proc: subprocess.Popen[str], grace_s: float = 2.0) -> None:
    """Terminate a child process group with SIGTERM, escalating to SIGKILL after grace_s."""
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        return
    try:
        proc.wait(timeout=grace_s)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        return
    try:
        proc.wait(timeout=2.0)
    except (subprocess.TimeoutExpired, OSError):
        pass


def _build_trial_cmd(
    spec: TrialSpec,
    out_dir: Path,
    *,
    mesh_dir: str | None = None,
    pattern_file: str | None = None,
    eval_workers: int | None = None,
    rerun_save: Path | str | None = None,
    rerun_hz: float | None = None,
) -> list[str]:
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
    if rerun_save is not None:
        cmd += ["--rerun-save", str(rerun_save)]
    if rerun_hz is not None:
        cmd += ["--rerun-hz", str(float(rerun_hz))]
    return cmd


def _run_one_subprocess(
    spec: TrialSpec,
    run_dir: Path,
    timeout_s: float,
    mesh_dir: str | None = None,
    pattern_file: str | None = None,
    eval_workers: int | None = None,
    *,
    cancel_event: threading.Event | None = None,
    active_procs: set[subprocess.Popen[str]] | None = None,
    procs_lock: threading.Lock | None = None,
    rerun_save_arg: Path | str | None = None,
    rerun_hz: float | None = None,
) -> dict[str, Any] | None:
    if cancel_event is not None and cancel_event.is_set():
        return None
    out_dir = spec.output_dir(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.json"
    trial_rrd: Path | None = None
    if rerun_save_arg is not None:
        from eval.headless.tools.rerun_viewer import resolve_save_path

        trial_rrd = resolve_save_path(
            rerun_save_arg,
            single_trial=False,
            trial_out_dir=out_dir,
            trial_id=spec.trial_id,
        )
    cmd = _build_trial_cmd(
        spec,
        out_dir,
        mesh_dir=mesh_dir,
        pattern_file=pattern_file,
        eval_workers=eval_workers,
        rerun_save=trial_rrd,
        rerun_hz=rerun_hz,
    )

    proc: subprocess.Popen[str] | None = None
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        if active_procs is not None and procs_lock is not None:
            with procs_lock:
                if cancel_event is not None and cancel_event.is_set():
                    _terminate_process_group(proc)
                    return None
                active_procs.add(proc)
        try:
            stdout, stderr = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            _terminate_process_group(proc)
            try:
                proc.communicate(timeout=1.0)
            except (subprocess.TimeoutExpired, OSError):
                pass
            if cancel_event is not None and cancel_event.is_set():
                return None
            err = _make_error_metrics(
                spec,
                f"timeout_after_{timeout_s:.1f}s",
                eval_workers=eval_workers,
            )
            atomic_write_json(metrics_path, err, indent=2)
            return err

        if cancel_event is not None and cancel_event.is_set():
            return None

        if proc.returncode == 0 and metrics_path.is_file():
            data, load_err = load_json_dict(metrics_path)
            if data is not None:
                return data
            reason = f"corrupt_metrics: {load_err}"
        else:
            reason = (stderr or stdout or f"exit_code={proc.returncode}").strip()[-500:]

        if cancel_event is not None and cancel_event.is_set():
            return None
        err = _make_error_metrics(spec, reason, eval_workers=eval_workers)
        atomic_write_json(metrics_path, err, indent=2)
        return err
    except KeyboardInterrupt:
        if cancel_event is not None:
            cancel_event.set()
        if proc is not None:
            _terminate_process_group(proc)
        raise
    finally:
        if proc is not None and active_procs is not None and procs_lock is not None:
            with procs_lock:
                active_procs.discard(proc)


def _format_status(m: dict[str, Any]) -> str:
    return "OK" if m.get("success") else ("ARRIVED" if m.get("arrived") else "FAIL")


def run_trials_local(
    trials: list[TrialSpec],
    run_dir: Path,
    *,
    workers: int = 1,
    timeout_s: float = 300.0,
    mesh_dir: str | None = None,
    pattern_file: str | None = None,
    stop_file: str | Path | None = None,
    controller: GracefulStopController | None = None,
    rerun_live: bool = False,
    rerun_save: Path | str | None = None,
    rerun_speed: float = 1.0,
    rerun_hz: float | None = None,
) -> LocalBatchResult:
    """Run trials locally with bounded sliding-window subprocess isolation."""
    _ = rerun_speed
    run_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    workers_n = max(1, int(workers))
    if rerun_live and workers_n > 1:
        print(
            f"[rerun] --rerun-live forces serial execution (workers {workers_n} -> 1)",
            flush=True,
        )
        workers_n = 1
    cancel_event = threading.Event()
    active_procs: set[subprocess.Popen[str]] = set()
    procs_lock = threading.Lock()

    own_ctrl = controller is None
    active_ctrl = controller if controller is not None else GracefulStopController(stop_file=stop_file)
    ctx = active_ctrl if own_ctrl else nullcontext(active_ctrl)

    def _terminate_all_active() -> None:
        cancel_event.set()
        with procs_lock:
            snapshot = list(active_procs)
        for p in snapshot:
            _terminate_process_group(p)

    with ctx:
        stopped_early = False
        stop_reason: str | None = None
        interrupted = False

        if workers_n <= 1:
            try:
                for idx, spec in enumerate(trials, start=1):
                    reason = active_ctrl.check()
                    if reason is not None:
                        stopped_early = True
                        stop_reason = reason
                        print(
                            f"[graceful-stop] {reason}; stopping before trial #{idx - 1} "
                            f"({len(results)} completed)",
                            flush=True,
                        )
                        break
                    m = _run_one_subprocess(
                        spec,
                        run_dir,
                        timeout_s=timeout_s,
                        mesh_dir=mesh_dir,
                        pattern_file=pattern_file,
                        eval_workers=workers_n,
                        cancel_event=cancel_event,
                        active_procs=active_procs,
                        procs_lock=procs_lock,
                        rerun_save_arg=rerun_save,
                        rerun_hz=rerun_hz,
                    )
                    if m is None:
                        continue
                    print(
                        f"[{idx}/{len(trials)}] {spec.trial_id}: {_format_status(m)} "
                        f"(t={m.get('flight_time_s', 0.0):.1f}s, "
                        f"dist={m.get('final_dist_m', float('nan')):.3f}m)",
                        flush=True,
                    )
                    results.append(m)
            except KeyboardInterrupt:
                interrupted = True
                active_ctrl.interrupted = True
                stopped_early = True
                stop_reason = "KeyboardInterrupt"
                _terminate_all_active()
                print(
                    f"[graceful-stop] KeyboardInterrupt received; "
                    f"preserving {len(results)} completed trial(s)",
                    flush=True,
                )
            return LocalBatchResult(
                results=results,
                stopped_early=stopped_early,
                stop_reason=stop_reason,
                interrupted=interrupted,
            )

        # Parallel execution with ThreadPoolExecutor + bounded sliding-window submission.
        trial_iter = iter(trials)
        pending: dict[Future[dict[str, Any] | None], TrialSpec] = {}
        done_count = 0
        exhausted = False
        pool = ThreadPoolExecutor(max_workers=workers_n)
        try:
            def _fill_window() -> None:
                nonlocal exhausted, stopped_early, stop_reason
                while not exhausted and len(pending) < workers_n:
                    reason = active_ctrl.check()
                    if reason is not None:
                        if not stopped_early:
                            stopped_early = True
                            stop_reason = reason
                            print(
                                f"[graceful-stop] {reason}; stopping new submissions "
                                f"({len(pending)} in-flight, {len(results)} completed)",
                                flush=True,
                            )
                        return
                    if cancel_event.is_set():
                        return
                    try:
                        next_spec = next(trial_iter)
                    except StopIteration:
                        exhausted = True
                        return
                    fut = pool.submit(
                        _run_one_subprocess,
                        next_spec,
                        run_dir,
                        timeout_s,
                        mesh_dir,
                        pattern_file,
                        workers_n,
                        cancel_event=cancel_event,
                        active_procs=active_procs,
                        procs_lock=procs_lock,
                        rerun_save_arg=rerun_save,
                        rerun_hz=rerun_hz,
                    )
                    pending[fut] = next_spec

            _fill_window()
            while pending:
                completed, _ = wait(
                    list(pending.keys()),
                    timeout=0.2,
                    return_when=FIRST_COMPLETED,
                )
                for fut in completed:
                    spec = pending.pop(fut)
                    m = fut.result()
                    if m is None:
                        continue
                    done_count += 1
                    print(
                        f"[{done_count}/{len(trials)}] {spec.trial_id}: {_format_status(m)}",
                        flush=True,
                    )
                    results.append(m)
                if not stopped_early:
                    _fill_window()
        except KeyboardInterrupt:
            interrupted = True
            active_ctrl.interrupted = True
            stopped_early = True
            stop_reason = "KeyboardInterrupt"
            _terminate_all_active()
            for fut in list(pending.keys()):
                fut.cancel()
            pool.shutdown(wait=True, cancel_futures=True)
            print(
                f"[graceful-stop] KeyboardInterrupt received; "
                f"preserving {len(results)} completed trial(s)",
                flush=True,
            )
            return LocalBatchResult(
                results=results,
                stopped_early=stopped_early,
                stop_reason=stop_reason,
                interrupted=interrupted,
            )
        else:
            pool.shutdown(wait=True)

        return LocalBatchResult(
            results=results,
            stopped_early=stopped_early,
            stop_reason=stop_reason,
            interrupted=interrupted,
        )
