"""Unit tests for Gazebo batch control, label-based resume, and aggregate key separation."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
import sys
import types

import pytest

from eval.common.batch_control import atomic_write_json, check_graceful_stop
from eval.common.capabilities import (
    CAPABILITY_KEYS,
    format_capabilities_banner,
    get_cpp_capabilities,
)
from eval.gazebo.core import aggregate as aggregate_mod
from eval.gazebo.core import capabilities as gazebo_caps
from eval.gazebo import run_trial


def test_gazebo_capabilities_reexport_shim():
    assert gazebo_caps.CAPABILITY_KEYS == CAPABILITY_KEYS
    assert gazebo_caps.get_cpp_capabilities is get_cpp_capabilities
    assert gazebo_caps.format_capabilities_banner is format_capabilities_banner
    assert set(gazebo_caps.__all__) == {
        "CAPABILITY_KEYS",
        "format_capabilities_banner",
        "get_cpp_capabilities",
    }


def test_run_trial_aliases_and_inline_trial_json_contract():
    assert run_trial._check_graceful_stop is check_graceful_stop
    assert '"timeout_sim_s": timeout_sim_s' in inspect.getsource(run_trial.run_one)


def _install_fake_ros(monkeypatch):
    class _FakeParameterType:
        BOOL = 1

    class _FakeParameter:
        Type = _FakeParameterType

        def __init__(self, name, param_type, value):
            self.name = name
            self.param_type = param_type
            self.value = value

    state = {"destroyed": False, "shutdown": False}

    class _FakeNode:
        def __init__(self, _name, parameter_overrides=None):
            self.parameter_overrides = parameter_overrides

        def destroy_node(self):
            state["destroyed"] = True

    fake_rclpy = types.ModuleType("rclpy")
    fake_rclpy.init = lambda: None
    fake_rclpy.ok = lambda: not state["shutdown"]
    fake_rclpy.shutdown = lambda: state.__setitem__("shutdown", True)
    fake_rclpy_node = types.ModuleType("rclpy.node")
    fake_rclpy_node.Node = _FakeNode
    fake_rclpy_param = types.ModuleType("rclpy.parameter")
    fake_rclpy_param.Parameter = _FakeParameter

    fake_preflight = types.ModuleType("eval.gazebo.ros.preflight")
    fake_preflight.run_preflight = lambda *_a, **_kw: None

    class _FakeSpawner:
        def __init__(self, _node):
            pass

    fake_spawner = types.ModuleType("eval.gazebo.ros.spawner")
    fake_spawner.HumanSpawner = _FakeSpawner

    fake_ros_pkg = types.ModuleType("eval.gazebo.ros")
    fake_ros_pkg.preflight = fake_preflight
    fake_ros_pkg.spawner = fake_spawner

    monkeypatch.setitem(sys.modules, "rclpy", fake_rclpy)
    monkeypatch.setitem(sys.modules, "rclpy.node", fake_rclpy_node)
    monkeypatch.setitem(sys.modules, "rclpy.parameter", fake_rclpy_param)
    monkeypatch.setitem(sys.modules, "eval.gazebo.ros", fake_ros_pkg)
    monkeypatch.setitem(sys.modules, "eval.gazebo.ros.preflight", fake_preflight)
    monkeypatch.setitem(sys.modules, "eval.gazebo.ros.spawner", fake_spawner)
    monkeypatch.setattr(run_trial, "check_patterns_preflight", lambda *_a, **_kw: [])
    return state


def _write_fake_summary(trial_dir: Path, scenario_dict: dict, label: str) -> dict:
    summary = {
        "label": label,
        "scenario": scenario_dict,
        "goal_reached": True,
        "goal_position_reached": True,
        "collision": False,
        "avoidance_success": True,
        "final_goal_error_m": 0.01,
        "motion": {"travel_time_s": 10.0, "total_time_s": 11.0, "path_length_m": 2.0},
        "closest_approach": {"wall": {"distance_m": 0.4}},
    }
    trial_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(trial_dir / "summary.json", summary, indent=2)
    return summary


def test_gazebo_resume_label_matching_archival_and_slot_allocation(tmp_path: Path, monkeypatch):
    _install_fake_ros(monkeypatch)
    run_dir = tmp_path / "run_001"
    run_dir.mkdir()

    sc_list = run_trial.build_scenarios(["a"], ["replan_minco", "replan_gcopter"], [0.15], 3.0)
    sc_minco = sc_list[0]
    sc_gcopter = sc_list[1]

    # Existing completed trial for replan_minco at slot 005
    _write_fake_summary(run_dir / f"{sc_minco.label}_005", sc_minco.to_dict(), sc_minco.label)
    # Existing incomplete dir (no summary.json, no error.json) for replan_minco at slot 006
    inc_dir = run_dir / f"{sc_minco.label}_006"
    inc_dir.mkdir()
    # Existing errored dir for replan_minco at slot 007
    err_dir = run_dir / f"{sc_minco.label}_007"
    err_dir.mkdir()
    atomic_write_json(err_dir / "error.json", {"label": sc_minco.label, "scenario": sc_minco.to_dict(), "error": "boom"})
    # Existing completed trial for unrelated method replan_gcopter at slot 002
    _write_fake_summary(run_dir / f"{sc_gcopter.label}_002", sc_gcopter.to_dict(), sc_gcopter.label)

    # Resume requesting ONLY replan_minco with --repeat 2 and --retry-errors
    created_dirs: list[str] = []

    def _fake_run_one(_node, _spawner, scenario, trial_dir, *_args):
        created_dirs.append(Path(trial_dir).name)
        return _write_fake_summary(Path(trial_dir), scenario.to_dict(), scenario.label)

    monkeypatch.setattr(run_trial, "run_one", _fake_run_one)

    rc = run_trial.main(
        [
            "--pattern", "a",
            "--method", "replan_minco",
            "--speed", "0.15",
            "--repeat", "2",
            "--resume", str(run_dir),
            "--retry-errors",
        ]
    )
    assert rc == 0
    # 1 completed + 1 newly run = repeat 2; fresh slot must start after max existing suffix (007 -> 008)
    assert created_dirs == [f"{sc_minco.label}_008"]
    # Incomplete & errored dirs archived under _archived/
    assert not inc_dir.exists()
    assert not err_dir.exists()
    archived_names = [p.name for p in (run_dir / "_archived").iterdir()]
    assert any(name.startswith(f"{sc_minco.label}_006.") for name in archived_names)
    assert any(name.startswith(f"{sc_minco.label}_007.") for name in archived_names)
    # all_summaries.json must include ALL valid summaries in run_dir (including replan_gcopter_002)
    all_s = json.loads((run_dir / "all_summaries.json").read_text(encoding="utf-8"))
    labels = sorted(s["label"] for s in all_s)
    assert labels == sorted([sc_minco.label, sc_minco.label, sc_gcopter.label])


def test_gazebo_resume_cli_validation(tmp_path: Path):
    parser = run_trial.build_parser()
    # --retry-errors requires --resume
    with pytest.raises(SystemExit):
        run_trial.main(["--pattern", "a", "--method", "replan_minco", "--retry-errors"])
    # --resume directory must exist
    with pytest.raises(SystemExit):
        run_trial.main(
            ["--pattern", "a", "--method", "replan_minco", "--resume", str(tmp_path / "missing")]
        )
    args = parser.parse_args(["--resume", str(tmp_path), "--retry-errors"])
    assert args.retry_errors is True


def test_gazebo_zero_trial_stop_file_and_interrupt(tmp_path: Path, monkeypatch):
    _install_fake_ros(monkeypatch)
    stop_file = tmp_path / "STOP"
    stop_file.write_text("stop\n", encoding="utf-8")
    out_root = tmp_path / "out_stop"
    rc = run_trial.main(
        ["--pattern", "a", "--method", "replan_minco", "--out", str(out_root), "--stop-file", str(stop_file)]
    )
    assert rc == 0
    rdir = next(out_root.iterdir())
    assert json.loads((rdir / "all_summaries.json").read_text(encoding="utf-8")) == []
    assert not (rdir / "aggregate.json").exists()

    # 0-trial KeyboardInterrupt -> no all_summaries.json, exit 130
    out_ki = tmp_path / "out_ki"
    monkeypatch.setattr(run_trial, "run_one", lambda *_a, **_kw: (_ for _ in ()).throw(KeyboardInterrupt()))
    rc_ki = run_trial.main(["--pattern", "a", "--method", "replan_minco", "--out", str(out_ki)])
    assert rc_ki == 130
    rdir_ki = next(out_ki.iterdir()) if out_ki.exists() else None
    assert rdir_ki is None or not (rdir_ki / "all_summaries.json").exists()


def test_aggregate_separates_control_layer_variants(tmp_path: Path):
    run_dir = tmp_path / "run_ctrl"
    run_dir.mkdir()
    base_scenario = {
        "pattern": "a",
        "method": "replan_minco",
        "envelope": True,
        "speed_mps": 0.15,
        "max_depth_m": 3.0,
        "depth_source": "virtual",
        "look_at_camera": "main",
        "attitude_mode": "face_travel",
    }
    s1 = _write_fake_summary(run_dir / "t_000", base_scenario, "a_replan_minco")
    s1["provenance"] = {"code_commit": "abc1234", "delay_compensation_s": 0.0}
    atomic_write_json(run_dir / "t_000" / "summary.json", s1, indent=2)

    s2 = _write_fake_summary(run_dir / "t_001", base_scenario, "a_replan_minco")
    s2["provenance"] = {"code_commit": "abc1234", "delay_compensation_s": 0.05}
    atomic_write_json(run_dir / "t_001" / "summary.json", s2, indent=2)

    s3 = _write_fake_summary(run_dir / "t_002", {**base_scenario, "so3_attitude_enabled": True}, "a_replan_minco")
    atomic_write_json(run_dir / "t_002" / "summary.json", s3, indent=2)

    rows, json_path, md_path = aggregate_mod.write_aggregate_outputs(str(run_dir))
    assert len(rows) == 3
    assert Path(json_path).is_file()
    assert Path(md_path).is_file()
