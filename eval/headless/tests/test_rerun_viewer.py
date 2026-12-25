"""Unit tests for optional Rerun live 3D viewer and read-only step_observer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from eval.headless.core.defaults import load_defaults
from eval.headless.core.esdf import JemEsdf
from eval.headless.core.executor_harness import InMemoryGncHarness
from eval.headless.core.scenarios import build_scenario
from eval.headless.executors.common import TrialSpec
from eval.headless.executors.local import _build_trial_cmd, run_trials_local
from eval.headless.tools.rerun_viewer import (
    GK_COLORS,
    RerunViewerSink,
    classify_gk_state,
    compute_pace_sleep_s,
    resolve_save_path,
    should_emit_frame,
)


class _FakeRerunModule:
    """Minimal mock implementing the subset of Rerun 0.20-0.22+ API used by RerunViewerSink."""

    def __init__(self) -> None:
        self.init_calls: list[tuple[str, str | None, bool]] = []
        self.save_calls: list[str] = []
        self.time_calls: list[tuple[str, float]] = []
        self.log_calls: list[tuple[str, Any, dict[str, Any]]] = []

    def init(self, app_id: str, *, recording_id: str | None = None, spawn: bool = False) -> None:
        self.init_calls.append((app_id, recording_id, bool(spawn)))

    def save(self, path: str) -> None:
        self.save_calls.append(str(path))

    def set_time_seconds(self, timeline: str, seconds: float) -> None:
        self.time_calls.append((timeline, float(seconds)))

    def log(self, path: str, entity: Any, **kwargs: Any) -> None:
        self.log_calls.append((path, entity, dict(kwargs)))

    def Clear(self, recursive: bool = True) -> dict[str, Any]:
        return {"kind": "Clear", "recursive": bool(recursive)}

    def LineStrips3D(self, strips: Any, **kwargs: Any) -> dict[str, Any]:
        return {"kind": "LineStrips3D", "strips": strips, **kwargs}

    def Points3D(self, positions: Any, **kwargs: Any) -> dict[str, Any]:
        return {"kind": "Points3D", "positions": positions, **kwargs}

    def Ellipsoids3D(self, **kwargs: Any) -> dict[str, Any]:
        return {"kind": "Ellipsoids3D", **kwargs}

    def Arrows3D(self, **kwargs: Any) -> dict[str, Any]:
        return {"kind": "Arrows3D", **kwargs}

    def Scalar(self, value: float) -> dict[str, Any]:
        return {"kind": "Scalar", "value": float(value)}

    def TextLog(self, text: str) -> dict[str, Any]:
        return {"kind": "TextLog", "text": str(text)}


class _FakeLegacyRerunModule(_FakeRerunModule):
    """Mock simulating an older/compat Rerun API where init() does not accept recording_id."""

    def init(self, app_id: str, spawn: bool = False) -> None:  # type: ignore[override]
        self.init_calls.append((app_id, None, bool(spawn)))


@dataclass
class _DummyObstacle:
    slot: str
    base_vertices: np.ndarray

    def center_at(self, t: float, robot_pos: np.ndarray | None = None) -> np.ndarray:
        _ = robot_pos
        return np.array([11.5, -5.5 + 0.1 * float(t), 5.0], dtype=np.float64)


@dataclass
class _DummyScenario:
    start: np.ndarray
    goal: np.ndarray
    obstacles: list[_DummyObstacle]


class _DummyEsdf:
    def query(self, pos: np.ndarray) -> float:
        _ = pos
        return 0.75


def test_default_imports_do_not_import_rerun() -> None:
    """Normal imports of viewer, harness, and CLI must never import rerun."""
    assert "rerun" not in sys.modules


def test_missing_rerun_raises_clear_install_hint() -> None:
    """Starting RerunViewerSink without rerun-sdk raises RuntimeError with pip command."""
    with patch.dict(sys.modules, {"rerun": None}):
        with pytest.raises(RuntimeError, match=r'pip install "rerun-sdk>=0\.20,<0\.23"'):
            RerunViewerSink(mode="live")


def test_throttling_and_pacing_helpers() -> None:
    """Frame rate throttling (--rerun-hz) and trial-anchored playback pacing (--rerun-speed)."""
    # 10 Hz => 0.1 s period
    assert should_emit_frame(0.0, None, 10.0) is True
    assert should_emit_frame(0.05, 0.0, 10.0) is False
    assert should_emit_frame(0.10, 0.0, 10.0) is True
    assert should_emit_frame(0.02, 0.0, 0.0) is True

    # Pacing anchored to trial_sim_t0 prevents cumulative drift
    assert compute_pace_sleep_s(0.2, 0.0, 0.05, mode="live", speed=1.0) == pytest.approx(0.15)
    assert compute_pace_sleep_s(0.2, 0.0, 0.05, mode="live", speed=2.0) == pytest.approx(0.05)
    assert compute_pace_sleep_s(0.2, 0.0, 0.50, mode="live", speed=1.0) == 0.0
    # If frame 1 overslept by 0.03s (elapsed=0.23s at sim_t=0.2s), frame 2 at sim_t=0.4s sleeps 0.17s (not 0.20s)
    assert compute_pace_sleep_s(0.4, 0.0, 0.23, mode="live", speed=1.0) == pytest.approx(0.17)
    # Unlimited speed or save mode never sleeps
    assert compute_pace_sleep_s(0.2, 0.0, 0.0, mode="live", speed=0.0) == 0.0
    assert compute_pace_sleep_s(0.2, 0.0, 0.0, mode="live", speed=-1.0) == 0.0
    assert compute_pace_sleep_s(0.2, 0.0, 0.0, mode="save", speed=1.0) == 0.0


def test_resolve_save_path_modes(tmp_path: Path) -> None:
    """Save path resolution for single-trial (file and existing dir) and multi-trial batches."""
    single = tmp_path / "custom.rrd"
    assert resolve_save_path(single, single_trial=True) == single

    single_dir = tmp_path / "single_rrd_dir"
    single_dir.mkdir()
    assert resolve_save_path(single_dir, single_trial=True, trial_id="demo") == single_dir / "demo.rrd"
    assert resolve_save_path(single_dir, single_trial=True) == single_dir / "trial.rrd"

    out_dir = tmp_path / "batch_trial_dir"
    assert (
        resolve_save_path(tmp_path / "ignored.rrd", single_trial=False, trial_out_dir=out_dir, trial_id="t1")
        == out_dir / "trial.rrd"
    )
    rrd_dir = tmp_path / "rrds"
    rrd_dir.mkdir()
    assert (
        resolve_save_path(rrd_dir, single_trial=False, trial_out_dir=out_dir, trial_id="t1")
        == rrd_dir / "t1.rrd"
    )


def test_classify_gk_state_colors() -> None:
    """Safety Gatekeeper highlight categories map to blue / yellow-orange / red."""
    assert classify_gk_state("NOMINAL") == "nominal"
    assert classify_gk_state("YIELD") == "shape"
    assert classify_gk_state("SAFE_HOLD") == "shape"
    assert classify_gk_state("BACKUP_STOP") == "shape"
    assert classify_gk_state("EMERGENCY_BRAKE") == "brake"
    assert classify_gk_state("ABORT") == "brake"
    assert GK_COLORS["nominal"][2] > GK_COLORS["nominal"][0]  # blue-dominant
    assert GK_COLORS["brake"][0] > GK_COLORS["brake"][2]      # red-dominant


def test_mock_rerun_logs_all_3d_and_2d_entities_and_clears_between_trials() -> None:
    """Mock Rerun module receives all expected 3D/2D entities, multi-camera FOV, and Clear on trial 2."""
    fake_rr = _FakeRerunModule()
    ssot = load_defaults()
    scenario = _DummyScenario(
        start=np.array([10.9, -6.5, 5.0]),
        goal=np.array([10.9, -4.5, 5.0]),
        obstacles=[
            _DummyObstacle(
                slot="human_1",
                base_vertices=np.array(
                    [
                        [0.0, 0.0, 0.0],   # near camera front
                        [-0.1, 0.1, 0.0],
                        [0.1, -0.1, 0.0],
                    ],
                    dtype=np.float64,
                ),
            )
        ],
    )
    sleeps: list[float] = []
    sink = RerunViewerSink(
        mode="live",
        speed=1.0,
        hz=10.0,
        rerun_module=fake_rr,
        sleep_fn=sleeps.append,
        monotonic_fn=lambda: 0.0,
    )
    sink.begin_trial(
        trial_label="trial_1",
        scenario=scenario,
        ssot=ssot,
        esdf=_DummyEsdf(),
        enabled_cameras=ssot.enabled_cameras,
    )
    assert fake_rr.init_calls == [("sobits_intball2_gnc_headless", "trial_1", True)]

    snap = {
        "sim_t": 0.0,
        "pos": np.array([10.9, -6.0, 5.0]),
        "vel": np.array([0.0, 0.12, 0.0]),
        "quat": np.array([0.0, 0.0, 0.0, 1.0]),
        "force_body_cmd": np.array([0.0, 0.1, 0.0]),
        "torque_body_cmd": np.array([0.0, 0.0, 0.01]),
        "force_world_act": np.array([0.0, 0.09, 0.0]),
        "duties": np.array([0.2, 0.2, 0.995, 0.1, 0.1, 0.1, 0.1, 0.1]),
        "phase": "track",
        "gk_state": "NOMINAL",
        "global_route": np.array([[10.9, -6.5, 5.0], [10.9, -4.5, 5.0]]),
        "local_plan": np.array([[10.9, -6.0, 5.0], [10.9, -5.2, 5.0]]),
        "new_events": [{"event": "replan", "sim_t": 0.0, "solve_s": 0.02}],
        "obstacles_eval_t": [0.0],
    }
    sink.on_step(snap)
    # Throttled step should be skipped
    snap_skip = dict(snap, sim_t=0.04)
    sink.on_step(snap_skip)
    assert sink.emitted_frames == 1

    # Second emitted step with GK transition to EMERGENCY_BRAKE triggers pacing sleep
    snap2 = dict(snap, sim_t=0.2, gk_state="EMERGENCY_BRAKE", new_events=[])
    sink.on_step(snap2)
    assert sink.emitted_frames == 2
    assert sleeps and sleeps[-1] == pytest.approx(0.2)

    paths = {p for p, _, _ in fake_rr.log_calls}
    for required in (
        "world/start",
        "world/goal",
        "world/robot/body",
        "world/robot/axes",
        "world/robot/thrust",
        "world/trail",
        "world/global_route",
        "world/local_plan",
        "world/obstacles/human_1",
        "world/closest_obstacle",
        "metrics/speed_mps",
        "metrics/wall_clearance_m",
        "metrics/human_clearance_m",
        "metrics/wrench_usage",
        "metrics/fan_saturated",
        "logs/events",
    ):
        assert required in paths, f"Missing Rerun entity path: {required}"
    assert any(p.startswith("world/robot/cameras/") and p.endswith("/fov") for p in paths)

    # Confirm second trial isolates itself via a new recording_id without re-spawning the viewer
    sink.begin_trial(
        trial_label="trial_2",
        scenario=scenario,
        ssot=ssot,
        esdf=_DummyEsdf(),
        enabled_cameras=ssot.enabled_cameras,
    )
    assert fake_rr.init_calls == [
        ("sobits_intball2_gnc_headless", "trial_1", True),
        ("sobits_intball2_gnc_headless", "trial_2", False),
    ]
    # No Clear needed when recording_id isolates each trial
    assert not any(isinstance(ent, dict) and ent.get("kind") == "Clear" for _, ent, _ in fake_rr.log_calls)


def test_legacy_rerun_fallback_uses_static_clear_at_sim_time_zero() -> None:
    """When rr.init lacks recording_id, trial 2 resets sim_time=0.0 and logs static Clear."""
    fake_rr = _FakeLegacyRerunModule()
    ssot = load_defaults()
    scenario = _DummyScenario(
        start=np.array([10.9, -6.5, 5.0]),
        goal=np.array([10.9, -4.5, 5.0]),
        obstacles=[],
    )
    sink = RerunViewerSink(
        mode="live",
        speed=0.0,
        hz=10.0,
        rerun_module=fake_rr,
        monotonic_fn=lambda: 0.0,
    )
    sink.begin_trial(trial_label="t1", scenario=scenario, ssot=ssot, esdf=_DummyEsdf())
    sink.on_step(
        {
            "sim_t": 5.0,
            "pos": np.array([10.9, -6.0, 5.0]),
            "vel": np.zeros(3),
            "quat": np.array([0.0, 0.0, 0.0, 1.0]),
            "gk_state": "NOMINAL",
        }
    )
    sink.begin_trial(trial_label="t2", scenario=scenario, ssot=ssot, esdf=_DummyEsdf())
    assert fake_rr.init_calls == [("sobits_intball2_gnc_headless", None, True)]
    assert fake_rr.time_calls[-1] == ("sim_time", 0.0)
    clears = [
        (p, kw)
        for p, ent, kw in fake_rr.log_calls
        if isinstance(ent, dict) and ent.get("kind") == "Clear"
    ]
    assert {p for p, _ in clears} == {"world", "metrics", "logs"}
    assert all(kw.get("static") is True for _, kw in clears)


def test_look_at_target_marker_and_sight_line() -> None:
    """look_at trials show the target and a line from the main camera to it; others do not."""
    from sobits_intball2_gnc.control.utils.quat_math import quat_rotate

    ssot = load_defaults()
    target = np.array([11.3, -3.636, 5.5])
    pos, quat = np.array([10.9, -6.0, 5.0]), np.array([0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)])
    for look_at in (True, False):
        kwargs = {"attitude_mode": "look_at", "look_at_target": target} if look_at else {}
        fake_rr = _FakeRerunModule()
        sink = RerunViewerSink(rerun_module=fake_rr, monotonic_fn=lambda: 0.0)
        sink.begin_trial(
            trial_label="t", scenario=build_scenario(ssot, pattern="none", level="nominal", **kwargs),
            ssot=ssot, esdf=_DummyEsdf(),
        )
        sink.on_step({"sim_t": 0.0, "pos": pos, "vel": np.zeros(3), "quat": quat})
        logged = {p: ent for p, ent, _ in fake_rr.log_calls if p.startswith("world/look_at/")}
        if not look_at:
            assert logged == {}
            continue
        assert np.allclose(logged["world/look_at/target"]["positions"], target)
        line = logged["world/look_at/line"]["strips"][0]
        cam = pos + quat_rotate(quat, np.asarray(ssot.main_camera.mount_translation_body_m))
        assert np.allclose(line, [cam, target], atol=1e-5)
        # the actual optical axis: same origin and length, along the camera's forward axis
        axis = logged["world/look_at/camera_axis"]["strips"][0]
        fwd = quat_rotate(quat, np.asarray(ssot.main_camera.forward_axis, dtype=float))
        assert np.allclose(axis, [cam, cam + np.linalg.norm(target - cam) * fwd], atol=1e-5)


def test_cli_batch_rerun_live_switches_recording_and_respects_stop_file(tmp_path: Path, capsys: Any) -> None:
    """run_benchmark.main() batch --rerun-live runs 2 trials with recording isolation and honors --stop-file."""
    from eval.headless import run_benchmark

    cfg = tmp_path / "batch.yaml"
    cfg.write_text(
        "\n".join(
            [
                "methods:",
                "  - replan_space_gcopter_wls",
                "patterns:",
                "  - none",
                "levels:",
                "  - nominal",
                "seeds:",
                "  - 0",
                "  - 1",
                "max_time_s: 0.1",
            ]
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_batch"
    fake_rr = _FakeRerunModule()
    with patch.dict(sys.modules, {"rerun": fake_rr}):
        rc = run_benchmark.main(
            [
                "--config",
                str(cfg),
                "--out-dir",
                str(out_dir),
                "--rerun-live",
                "--rerun-speed",
                "0",
                "--rerun-hz",
                "5",
                "--timeout",
                "123",
            ]
        )
    assert rc == 0
    captured = capsys.readouterr()
    assert "not enforced during inline --rerun-live" in captured.out
    assert len(fake_rr.init_calls) == 2
    assert fake_rr.init_calls[0][2] is True
    assert fake_rr.init_calls[1][2] is False
    assert fake_rr.init_calls[0][1] != fake_rr.init_calls[1][1]
    assert fake_rr.init_calls[0][1] is not None and fake_rr.init_calls[1][1] is not None

    # Now verify --stop-file halts the inline --rerun-live loop cleanly before trial 1.
    stop_file = tmp_path / "STOP"
    stop_file.write_text("stop", encoding="utf-8")
    out_stopped = tmp_path / "out_stopped"
    fake_rr2 = _FakeRerunModule()
    with patch.dict(sys.modules, {"rerun": fake_rr2}):
        rc2 = run_benchmark.main(
            [
                "--config",
                str(cfg),
                "--out-dir",
                str(out_stopped),
                "--rerun-live",
                "--rerun-speed",
                "0",
                "--stop-file",
                str(stop_file),
            ]
        )
    assert rc2 == 0
    assert fake_rr2.init_calls == []


def test_observer_publishers_ignore_malformed_shapes() -> None:
    """Observer publisher stubs must swallow malformed point shapes without raising."""
    from eval.headless.core.executor_harness import (
        _ObserverLocalPlanPublisher,
        _ObserverLocalSpeedPublisher,
    )

    received: list[np.ndarray] = []
    plan_pub = _ObserverLocalPlanPublisher(received.append)
    speed_pub = _ObserverLocalSpeedPublisher(received.append)

    plan_pub.publish([])
    plan_pub.publish([([1.0, 2.0],)])  # wrong dim
    plan_pub.publish([None])  # type: ignore[list-item]
    plan_pub.publish([([float("nan"), 0.0, 0.0],)])
    speed_pub.publish([([1.0, 2.0, 3.0, 4.0], 0.1)])  # wrong dim
    assert received == []

    plan_pub.publish([([1.0, 2.0, 3.0],), ([4.0, 5.0, 6.0],)])
    speed_pub.publish([([7.0, 8.0, 9.0], 0.2)])
    assert len(received) == 2
    assert received[0].shape == (2, 3)
    assert received[1].shape == (1, 3)


def test_rerun_live_forces_serial_workers_in_local_executor(tmp_path: Path) -> None:
    """run_trials_local forces workers=1 when rerun_live=True."""
    specs = [
        TrialSpec(method="replan_space_gcopter_wls", pattern="none", level="nominal", seed=0),
        TrialSpec(method="replan_space_gcopter_wls", pattern="none", level="nominal", seed=1),
    ]
    seen_workers: list[int | None] = []

    def _fake_subproc(spec, run_dir, timeout_s=300.0, mesh_dir=None, pattern_file=None, eval_workers=None, **kw):
        _ = (run_dir, timeout_s, mesh_dir, pattern_file, kw)
        seen_workers.append(eval_workers)
        return {"method": spec.method, "success": True, "arrived": True, "flight_time_s": 1.0, "final_dist_m": 0.1}

    with patch("eval.headless.executors.local._run_one_subprocess", side_effect=_fake_subproc):
        res = run_trials_local(specs, tmp_path, workers=4, rerun_live=True)
    assert len(res.results) == 2
    assert seen_workers == [1, 1]

    cmd = _build_trial_cmd(
        specs[0],
        tmp_path / "t0",
        rerun_save=tmp_path / "t0" / "trial.rrd",
        rerun_hz=12.5,
    )
    assert "--rerun-save" in cmd and str(tmp_path / "t0" / "trial.rrd") in cmd
    assert "--rerun-hz" in cmd and "12.5" in cmd


def test_step_observer_preserves_harness_determinism() -> None:
    """Attaching a read-only step_observer must not alter trajectory, wrenches, duties, or metrics."""
    ssot = load_defaults()
    esdf = JemEsdf(ssot.maps_dir)
    scenario_a = build_scenario(ssot, pattern="none", level="nominal", max_time_s=0.5, seed=0)
    scenario_b = build_scenario(ssot, pattern="none", level="nominal", max_time_s=0.5, seed=0)

    h_plain = InMemoryGncHarness(scenario_a, ssot, esdf, method="replan_space_gcopter_wls")
    res_plain = h_plain.run(async_replan=False)

    observed: list[dict[str, Any]] = []
    h_obs = InMemoryGncHarness(
        scenario_b,
        ssot,
        esdf,
        method="replan_space_gcopter_wls",
        step_observer=observed.append,
    )
    res_obs = h_obs.run(async_replan=False)

    assert len(observed) >= 2
    np.testing.assert_array_equal(res_plain.trajectory["t"], res_obs.trajectory["t"])
    np.testing.assert_array_equal(res_plain.trajectory["pos"], res_obs.trajectory["pos"])
    np.testing.assert_array_equal(res_plain.trajectory["vel"], res_obs.trajectory["vel"])
    np.testing.assert_array_equal(res_plain.trajectory["quat"], res_obs.trajectory["quat"])
    np.testing.assert_array_equal(res_plain.trajectory["force_body_cmd"], res_obs.trajectory["force_body_cmd"])
    np.testing.assert_array_equal(res_plain.trajectory["torque_body_cmd"], res_obs.trajectory["torque_body_cmd"])
    np.testing.assert_array_equal(res_plain.trajectory["duties"], res_obs.trajectory["duties"])
    assert res_plain.final_pos_error_m == res_obs.final_pos_error_m
    assert res_plain.flight_time_s == res_obs.flight_time_s
    assert res_plain.replan_count == res_obs.replan_count
