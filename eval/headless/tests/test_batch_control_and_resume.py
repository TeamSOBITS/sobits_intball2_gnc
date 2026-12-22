"""Unit tests for eval.common batch control, atomic writes, and headless resume/stop."""

from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from unittest import mock

import pytest

from eval.common.batch_control import (
    GracefulStopController,
    archive_path,
    atomic_write_json,
    atomic_write_text,
    check_graceful_stop,
    load_json_dict,
)
from eval.common.capabilities import (
    CAPABILITY_KEYS,
    format_capabilities_banner,
    get_cpp_capabilities,
)
from eval.headless.core import capabilities as headless_caps
from eval.headless.executors.common import TrialSpec
from eval.headless.executors.local import run_trials_local
from eval.headless import run_benchmark


def test_capabilities_reexport_shim():
    assert headless_caps.CAPABILITY_KEYS == CAPABILITY_KEYS
    assert headless_caps.get_cpp_capabilities is get_cpp_capabilities
    assert headless_caps.format_capabilities_banner is format_capabilities_banner
    assert set(headless_caps.__all__) == {
        "CAPABILITY_KEYS",
        "format_capabilities_banner",
        "get_cpp_capabilities",
    }


def test_atomic_write_text_and_json_and_cleanup_on_failure(tmp_path: Path):
    txt = tmp_path / "sub" / "hello.txt"
    atomic_write_text(txt, "hello world")
    assert txt.read_text(encoding="utf-8") == "hello world"

    js = tmp_path / "data.json"
    atomic_write_json(js, {"a": 1, "b": [2, 3]}, indent=2)
    data, err = load_json_dict(js)
    assert err is None
    assert data == {"a": 1, "b": [2, 3]}

    # Non-dict JSON rejected by load_json_dict
    arr = tmp_path / "arr.json"
    arr.write_text("[1, 2, 3]", encoding="utf-8")
    data2, err2 = load_json_dict(arr)
    assert data2 is None
    assert err2 is not None and "dict" in err2

    # Corrupt JSON rejected by load_json_dict
    bad = tmp_path / "bad.json"
    bad.write_text("{corrupt", encoding="utf-8")
    data3, err3 = load_json_dict(bad)
    assert data3 is None
    assert err3 is not None

    # Failure during os.replace cleans up sibling temp file
    target = tmp_path / "fail.json"
    with mock.patch("eval.common.batch_control.os.replace", side_effect=OSError("disk full")):
        with pytest.raises(OSError, match="disk full"):
            atomic_write_json(target, {"x": 1})
    assert not target.exists()
    assert list(tmp_path.glob("*.tmp")) == []


def test_archive_path_handles_collisions(tmp_path: Path):
    arch = tmp_path / "_archived"
    f1 = tmp_path / "item"
    f1.mkdir()
    (f1 / "a.txt").write_text("1", encoding="utf-8")
    d1 = archive_path(f1, arch, suffix="20260101_000000")
    assert d1.is_dir()
    assert not f1.exists()

    f2 = tmp_path / "item"
    f2.mkdir()
    (f2 / "a.txt").write_text("2", encoding="utf-8")
    d2 = archive_path(f2, arch, suffix="20260101_000000")
    assert d2.is_dir()
    assert d2 != d1
    assert (d2 / "a.txt").read_text(encoding="utf-8") == "2"


def test_graceful_stop_controller_stop_file_and_sigusr1_restore(tmp_path: Path):
    stop_file = tmp_path / "STOP"
    assert check_graceful_stop(stop_file) is None
    stop_file.write_text("1\n", encoding="utf-8")
    assert "STOP" in (check_graceful_stop(stop_file) or "")

    prev = signal.getsignal(signal.SIGUSR1) if hasattr(signal, "SIGUSR1") else None
    with GracefulStopController(stop_file=stop_file) as ctrl:
        assert ctrl.check() is not None
        assert ctrl.stop_reason is not None
        if hasattr(signal, "SIGUSR1"):
            os.kill(os.getpid(), signal.SIGUSR1)
    if hasattr(signal, "SIGUSR1"):
        assert signal.getsignal(signal.SIGUSR1) == prev

    # Restores SIGUSR1 and records interrupted=True on KeyboardInterrupt
    if hasattr(signal, "SIGUSR1"):
        prev2 = signal.getsignal(signal.SIGUSR1)
        ctrl_ki = GracefulStopController()
        with pytest.raises(KeyboardInterrupt):
            with ctrl_ki:
                raise KeyboardInterrupt()
        assert ctrl_ki.interrupted is True
        assert signal.getsignal(signal.SIGUSR1) == prev2


def test_cli_validation_and_overwrite_guard(tmp_path: Path, monkeypatch, capsys):
    # --retry-errors requires --resume
    with pytest.raises(SystemExit):
        run_benchmark._parse_args(["--method", "replan_minco", "--retry-errors"])
    # --resume requires --out-dir
    with pytest.raises(SystemExit):
        run_benchmark._parse_args(["--method", "replan_minco", "--resume"])
    # --resume and --overwrite are mutually exclusive
    with pytest.raises(SystemExit):
        run_benchmark._parse_args(
            ["--method", "replan_minco", "--out-dir", str(tmp_path), "--resume", "--overwrite"]
        )

    # --resume on missing dir exits with 2
    missing = tmp_path / "does_not_exist"
    rc = run_benchmark.main(
        ["--method", "replan_minco", "--out-dir", str(missing), "--resume"]
    )
    assert rc == 2

    # Overwrite guard exits with 2 when metrics.json or summary.json already exists
    run_dir = tmp_path / "existing"
    run_dir.mkdir()
    (run_dir / "summary.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(run_benchmark, "get_cpp_capabilities", lambda: {k: False for k in CAPABILITY_KEYS})
    rc2 = run_benchmark.main(
        ["--method", "replan_minco", "--out-dir", str(run_dir)]
    )
    err = capsys.readouterr().err
    assert rc2 == 2
    assert "--resume" in err and "--overwrite" in err


def test_resume_classifies_completed_errored_corrupt_and_retry(tmp_path: Path):
    run_dir = tmp_path / "run"
    trials = [
        TrialSpec(method="m1", pattern="a", level="nominal", seed=0),
        TrialSpec(method="m1", pattern="a", level="nominal", seed=1),
        TrialSpec(method="m1", pattern="a", level="nominal", seed=2),
        TrialSpec(method="m1", pattern="a", level="nominal", seed=3, save_trajectory=False),
    ]
    # seed 0: completed
    d0 = trials[0].output_dir(run_dir)
    d0.mkdir(parents=True)
    atomic_write_json(d0 / "metrics.json", {"method": "m1", "seed": 0, "success": True})
    # seed 1: errored
    d1 = trials[1].output_dir(run_dir)
    d1.mkdir(parents=True)
    atomic_write_json(d1 / "metrics.json", {"method": "m1", "seed": 1, "success": False, "error": "boom"})
    # seed 2: corrupt JSON
    d2 = trials[2].output_dir(run_dir)
    d2.mkdir(parents=True)
    (d2 / "metrics.json").write_text("{bad json", encoding="utf-8")
    # seed 3: errored with stale trajectory (no_save_trajectory=True)
    d3 = trials[3].output_dir(run_dir)
    d3.mkdir(parents=True)
    atomic_write_json(d3 / "metrics.json", {"method": "m1", "seed": 3, "success": False, "error": "fail"})
    (d3 / "tracked_trajectory.npz").write_bytes(b"stale")

    existing, to_run = run_benchmark._prepare_resume_trials(trials, run_dir, retry_errors=False)
    # Without retry_errors: seed 0 + seed 1 + seed 3 kept; seed 2 re-run (corrupt backed up)
    assert sorted(r["seed"] for r in existing) == [0, 1, 3]
    assert [t.seed for t in to_run] == [2]
    assert list(d2.glob("metrics.json.bak.*"))

    # Recreate corrupt metrics for seed 2 to test retry_errors=True
    (d2 / "metrics.json").write_text("{bad", encoding="utf-8")
    existing2, to_run2 = run_benchmark._prepare_resume_trials(trials, run_dir, retry_errors=True)
    assert [r["seed"] for r in existing2] == [0]
    assert sorted(t.seed for t in to_run2) == [1, 2, 3]
    assert list(d1.glob("metrics.json.bak.*"))
    assert list(d3.glob("metrics.json.bak.*"))
    assert list(d3.glob("tracked_trajectory.npz.bak.*"))


def test_parallel_sliding_window_graceful_stop_lets_inflight_finish(tmp_path: Path, monkeypatch):
    run_dir = tmp_path / "run"
    stop_file = tmp_path / "STOP"
    trials = [TrialSpec(method="m1", pattern="a", level="nominal", seed=i) for i in range(6)]
    started: list[int] = []
    lock = threading.Lock()

    def _fake_sub(spec, rdir, *_a, **_kw):
        with lock:
            started.append(spec.seed)
            if len(started) == 1:
                stop_file.write_text("stop\n", encoding="utf-8")
        time.sleep(0.1)
        m = {"method": spec.method, "seed": spec.seed, "success": True}
        atomic_write_json(spec.output_dir(rdir) / "metrics.json", m)
        return m

    monkeypatch.setattr("eval.headless.executors.local._run_one_subprocess", _fake_sub)
    batch = run_trials_local(trials, run_dir, workers=2, stop_file=stop_file)
    assert batch.stopped_early is True
    assert batch.interrupted is False
    assert batch.stop_reason is not None and "STOP" in batch.stop_reason
    # Bounded window of 2: at most 2 trials should have started before stop_file stopped submissions
    assert 1 <= len(batch.results) <= 2
    assert len(started) == len(batch.results)


def test_keyboard_interrupt_suppresses_fake_error_metrics(tmp_path: Path, monkeypatch):
    run_dir = tmp_path / "run"
    spec = TrialSpec(method="m1", pattern="a", level="nominal", seed=0)

    def _fake_build_cmd(s, out_dir, **_kw):
        return [sys.executable, "-c", "import time; time.sleep(30)"]

    monkeypatch.setattr("eval.headless.executors.local._build_trial_cmd", _fake_build_cmd)

    from eval.headless.executors import local as local_mod

    def _interrupt_communicate(self, timeout=None):
        raise KeyboardInterrupt()

    monkeypatch.setattr(subprocess.Popen, "communicate", _interrupt_communicate)
    batch = local_mod.run_trials_local([spec], run_dir, workers=1, timeout_s=10.0)
    assert batch.interrupted is True
    assert batch.results == []
    assert not (spec.output_dir(run_dir) / "metrics.json").exists()


def test_main_exit_codes_for_graceful_stop_and_interrupt(tmp_path: Path, monkeypatch):
    from eval.headless.executors.local import LocalBatchResult

    monkeypatch.setattr(run_benchmark, "get_cpp_capabilities", lambda: {k: False for k in CAPABILITY_KEYS})

    # Graceful stop -> exit 0, writes summary.json with stopped_early=True
    run_dir = tmp_path / "gs"
    monkeypatch.setattr(
        run_benchmark,
        "run_trials_local",
        lambda *_a, **_kw: LocalBatchResult(
            results=[{"method": "replan_minco", "success": True}],
            stopped_early=True,
            stop_reason="stop file exists",
            interrupted=False,
        ),
    )
    rc_gs = run_benchmark.main(["--method", "replan_minco", "--out-dir", str(run_dir)])
    assert rc_gs == 0
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["metadata"]["stopped_early"] is True
    assert summary["metadata"]["stop_reason"] == "stop file exists"

    # KeyboardInterrupt with 0 results -> exit 130, no summary.json
    run_dir2 = tmp_path / "ki0"
    monkeypatch.setattr(
        run_benchmark,
        "run_trials_local",
        lambda *_a, **_kw: LocalBatchResult(
            results=[],
            stopped_early=True,
            stop_reason="KeyboardInterrupt",
            interrupted=True,
        ),
    )
    rc_ki0 = run_benchmark.main(["--method", "replan_minco", "--out-dir", str(run_dir2)])
    assert rc_ki0 == 130
    assert not (run_dir2 / "summary.json").exists()
