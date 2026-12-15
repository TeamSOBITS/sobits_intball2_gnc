"""Regression tests for Gazebo evaluation safety, recovery, provenance, and aggregation."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from eval.gazebo.metrics import phases, summary as summary_mod
from eval.gazebo.recording import schema


def _write_csv(path: Path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(columns)
        w.writerows(rows)


def _base_trial(trial_dir: Path, *, goal_reached=True, goal_result_type=1, speed_mps=0.15):
    trial_dir.mkdir(parents=True, exist_ok=True)
    (trial_dir / "trial.json").write_text(
        json.dumps(
            {
                "label": "test_trial",
                "scenario": {
                    "pattern": "a",
                    "method": "replan_minco",
                    "speed_mps": speed_mps,
                    "max_depth_m": 3.0,
                    "attitude_mode": "face_travel",
                },
                "start_xyz": [0.0, 0.0, 0.0],
                "goal_xyz": [2.0, 0.0, 0.0],
                "goal_sent_sim_time": 0.5,
                "goal_reached": goal_reached,
                "goal_result_type": goal_result_type,
                "spawned": [],
            }
        ),
        encoding="utf-8",
    )


def _control_row(t, x, y=0.0, z=0.0):
    row = {c: 0.0 for c in schema.CONTROL_COLUMNS}
    row["sim_time"] = t
    row["x"] = x
    row["y"] = y
    row["z"] = z
    row["qw"] = 1.0
    row["ref_x"] = 2.0
    return [row[c] for c in schema.CONTROL_COLUMNS]


def _world_row(t, ib2_x, ib2_y=0.0, ib2_z=0.0):
    row = {c: 0.0 for c in schema.WORLD_COLUMNS}
    row["sim_time"] = t
    row["ib2_x"] = ib2_x
    row["ib2_y"] = ib2_y
    row["ib2_z"] = ib2_z
    row["ib2_qw"] = 1.0
    row["iss_qw"] = 1.0
    return [row[c] for c in schema.WORLD_COLUMNS]


# --- M-1: phase_labels ---


def test_m1_phase_labels_uses_realized_profile_when_below_90_pct_commanded():
    # Conservative run: commanded=0.24 m/s, realized peak=0.16 m/s (< 0.9 * 0.24 = 0.216)
    speed = np.array([0.02, 0.06, 0.12, 0.15, 0.16, 0.15, 0.10, 0.03])
    labels = phases.phase_labels(speed, human_distance=None, commanded_speed=0.24)
    assert list(labels) == [
        "accel",
        "accel",
        "accel",
        "cruise",
        "cruise",
        "cruise",
        "decel",
        "decel",
    ]


def test_m1_phase_labels_marks_avoidance_regardless_of_phase():
    speed = np.array([0.02, 0.10, 0.15, 0.15, 0.05])
    human_dist = np.array([0.4, 1.0, 0.5, 1.2, 0.3])
    labels = phases.phase_labels(speed, human_distance=human_dist, commanded_speed=0.15)
    # Sample 0 (accel) and sample 4 (decel) are < 0.6m from human -> must be "avoidance"
    assert labels[0] == "avoidance"
    assert labels[1] == "accel"
    assert labels[2] == "avoidance"
    assert labels[3] == "cruise"
    assert labels[4] == "avoidance"


# --- M-2, L-2, L-3, L-4: summary_mod ---


def test_m2_l2_l3_l4_summary_metrics(tmp_path: Path, monkeypatch):
    trial_dir = tmp_path / "trial_m2"
    # Timed out / goal_reached=True but position error > 0.05m
    _base_trial(trial_dir, goal_reached=True, goal_result_type=1, speed_mps=0.15)

    # Control: pre-departure [0..1s] at x=0, flight [2..7s] moving 0 -> 1.8m (final err = 0.2m > 0.05m)
    ts = np.linspace(0.0, 8.0, 41)
    xs = np.where(ts < 2.0, 0.0, np.minimum(1.8, (ts - 2.0) * 0.36))
    _write_csv(
        trial_dir / schema.CONTROL_CSV,
        schema.CONTROL_COLUMNS,
        [_control_row(float(t), float(x)) for t, x in zip(ts, xs)],
    )
    _write_csv(
        trial_dir / schema.WORLD_CSV,
        schema.WORLD_COLUMNS,
        [_world_row(float(t), float(x)) for t, x in zip(ts, xs)],
    )
    _write_csv(trial_dir / schema.HUMANS_CSV, schema.HUMANS_COLUMNS, [])

    # Mock wall_clearance: 0.01m BEFORE departure (t=0.5), 0.35m DURING flight (t>=2.0)
    monkeypatch.setattr(
        summary_mod.clearance,
        "wall_clearance",
        lambda world, _mesh_dir=None: (
            world["sim_time"],
            np.where(world["sim_time"] < 1.5, 0.01, 0.35),
        ),
    )
    # Synthetic wall_clearance tests have no real .dae meshes in tmp_path;
    # simulate missing mesh so FCL-enabled hosts fall back cleanly.
    monkeypatch.setattr(
        summary_mod.md,
        "load_bvh",
        lambda *_a, **_kw: (_ for _ in ()).throw(FileNotFoundError("no test mesh")),
    )

    out = summary_mod.summarize_trial(str(trial_dir), mesh_dir=str(tmp_path))

    # M-2: goal_position_reached is False (final_error=0.2 > 0.05) -> avoidance_success MUST be False
    assert out["goal_reached"] is True
    assert out["goal_position_reached"] is False
    assert out["avoidance_success"] is False

    # L-2: closest_approach ignores pre-departure sample (0.01m at t=0.5) and reports flight-window min (0.35m)
    assert out["closest_approach"]["wall"]["distance_m"] == pytest.approx(0.35)
    assert out["closest_approach"]["wall"]["sim_time"] >= 2.0

    # L-3: speed_limit reports exceeded=True and overrun_mps > 0 since speed ~0.36 > target 0.15
    assert out["speed_limit"]["target_speed_mps"] == pytest.approx(0.15)
    assert out["speed_limit"]["exceeded"] is True
    assert out["speed_limit"]["overrun_mps"] > 0.15


def test_l4_timeout_cause_recorded_in_summary(tmp_path: Path, monkeypatch):
    trial_dir = tmp_path / "trial_timeout"
    _base_trial(trial_dir, goal_reached=False, goal_result_type=None, speed_mps=0.15)
    _write_csv(trial_dir / schema.CONTROL_CSV, schema.CONTROL_COLUMNS, [_control_row(0.0, 0.0)])
    _write_csv(trial_dir / schema.WORLD_CSV, schema.WORLD_COLUMNS, [_world_row(0.0, 0.0)])
    _write_csv(trial_dir / schema.HUMANS_CSV, schema.HUMANS_COLUMNS, [])

    monkeypatch.setattr(
        summary_mod.clearance,
        "wall_clearance",
        lambda world, _mesh_dir=None: (world["sim_time"], np.array([0.4])),
    )
    out = summary_mod.summarize_trial(str(trial_dir), mesh_dir=str(tmp_path))
    assert out["goal_reached"] is False
    assert out["goal_result_type"] is None
    assert out["goal_failure_reason"] == "result=None"


# --- L-1: 20 Hz pose-interpolated FCL ---


def test_l1_interpolated_fcl_catches_mid_step_graze(tmp_path: Path, monkeypatch):
    fcl = pytest.importorskip("fcl")
    del fcl

    trial_dir = tmp_path / "trial_l1"
    trial_dir.mkdir(parents=True, exist_ok=True)
    (trial_dir / "trial.json").write_text(
        json.dumps(
            {
                "label": "test_l1",
                "scenario": {
                    "pattern": "a",
                    "method": "replan_scvx",
                    "speed_mps": 0.24,
                    "max_depth_m": 3.0,
                    "attitude_mode": "face_travel",
                },
                "start_xyz": [-0.5, 0.0, 0.0],
                "goal_xyz": [0.5, 0.0, 0.0],
                "goal_sent_sim_time": 0.0,
                "goal_reached": True,
                "goal_result_type": 1,
                "spawned": [
                    {
                        "slot": "box_1",
                        "name": "obs_box",
                        "type": "box",
                        "size": [0.10, 0.10, 0.10],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    # 20 Hz samples: vehicle moves from (-0.12, 0.14, 0) to (+0.12, 0.14, 0) in 0.05s,
    # passing right past a 0.10x0.10x0.10 box at (0, 0, 0) (box y-extent is [-0.05, +0.05]).
    # Use a 0.10m-radius sphere for ib2 in the mock so endpoints are ~0.036m clear,
    # while midpoint (0, 0.14, 0) has surface distance 0.14 - 0.05 - 0.10 = 0.0 (collision!).
    ts = [0.0, 0.05, 0.10, 0.15]
    xs = [-0.5, -0.12, 0.12, 0.5]
    _write_csv(
        trial_dir / schema.CONTROL_CSV,
        schema.CONTROL_COLUMNS,
        [_control_row(t, x, 0.14, 0.0) for t, x in zip(ts, xs)],
    )
    _write_csv(
        trial_dir / schema.WORLD_CSV,
        schema.WORLD_COLUMNS,
        [_world_row(t, x, 0.14, 0.0) for t, x in zip(ts, xs)],
    )
    obs_rows = [[t, "obs_box", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0] for t in ts]
    _write_csv(
        trial_dir / schema.HUMANS_CSV,
        schema.HUMANS_COLUMNS,
        obs_rows,
    )

    import fcl as real_fcl

    sphere = real_fcl.Sphere(0.10)
    monkeypatch.setattr(summary_mod.md, "load_bvh", lambda _path: sphere)
    monkeypatch.setattr(
        summary_mod.clearance,
        "wall_clearance",
        lambda world, _mesh_dir=None: (world["sim_time"], np.full(len(world["sim_time"]), 0.5)),
    )

    out = summary_mod.summarize_trial(str(trial_dir), mesh_dir=str(tmp_path))
    assert out["closest_approach"]["box_1"]["distance_m"] == pytest.approx(0.0, abs=1e-6)
    assert out["collision"] is True
    assert out["avoidance_success"] is False


def test_l1_interpolated_fcl_logic_without_fcl_dependency(tmp_path: Path, monkeypatch):
    trial_dir = tmp_path / "trial_l1_mock"
    trial_dir.mkdir(parents=True, exist_ok=True)
    (trial_dir / "trial.json").write_text(
        json.dumps(
            {
                "label": "test_l1_mock",
                "scenario": {
                    "pattern": "a",
                    "method": "replan_scvx",
                    "speed_mps": 0.24,
                    "max_depth_m": 3.0,
                    "attitude_mode": "face_travel",
                },
                "start_xyz": [-0.5, 0.0, 0.0],
                "goal_xyz": [0.5, 0.0, 0.0],
                "goal_sent_sim_time": 0.0,
                "goal_reached": True,
                "goal_result_type": 1,
                "spawned": [
                    {
                        "slot": "box_1",
                        "name": "obs_box",
                        "type": "box",
                        "size": [0.10, 0.10, 0.10],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    ts = [0.0, 0.05, 0.10, 0.15]
    xs = [-0.5, -0.12, 0.12, 0.5]
    _write_csv(
        trial_dir / schema.CONTROL_CSV,
        schema.CONTROL_COLUMNS,
        [_control_row(t, x, 0.14, 0.0) for t, x in zip(ts, xs)],
    )
    _write_csv(
        trial_dir / schema.WORLD_CSV,
        schema.WORLD_COLUMNS,
        [_world_row(t, x, 0.14, 0.0) for t, x in zip(ts, xs)],
    )
    obs_rows = [[t, "obs_box", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0] for t in ts]
    _write_csv(
        trial_dir / schema.HUMANS_CSV,
        schema.HUMANS_COLUMNS,
        obs_rows,
    )

    def _sphere_to_aabb_distance(_model_a, pose_a, _model_b, pose_b):
        pa = np.asarray(pose_a[0], dtype=float)
        pb = np.asarray(pose_b[0], dtype=float)
        half = np.array([0.05, 0.05, 0.05])
        d_vec = np.maximum(np.abs(pa - pb) - half, 0.0)
        return max(0.0, float(np.linalg.norm(d_vec)) - 0.10)

    monkeypatch.setattr(summary_mod.md, "load_bvh", lambda _path: object())
    monkeypatch.setattr(summary_mod.md, "box_geometry", lambda _sz: object())
    monkeypatch.setattr(summary_mod.md, "mesh_distance", _sphere_to_aabb_distance)
    monkeypatch.setattr(
        summary_mod.clearance,
        "wall_clearance",
        lambda world, _mesh_dir=None: (world["sim_time"], np.full(len(world["sim_time"]), 0.5)),
    )

    out = summary_mod.summarize_trial(str(trial_dir), mesh_dir=str(tmp_path))
    # At endpoints (-0.12, 0.14, 0) and (+0.12, 0.14, 0), distance > 0.001,
    # but interpolated midpoint (0.0, 0.14, 0) has surface distance 0.0 -> collision!
    assert out["closest_approach"]["box_1"]["distance_m"] == pytest.approx(0.0, abs=1e-6)
    assert 0.05 < out["closest_approach"]["box_1"]["sim_time"] < 0.10
    assert out["collision"] is True
    assert out["avoidance_success"] is False


# --- Full-recording collision detection ---


def test_medium2_detects_collision_when_depart_is_none(tmp_path: Path, monkeypatch):
    trial_dir = tmp_path / "trial_depart_none"
    _base_trial(trial_dir, goal_reached=False, goal_result_type=None, speed_mps=0.15)

    # Robot stays at start (x=0.0 < DEPART_DISTANCE_M) -> depart=None
    ts = [0.0, 0.05, 0.10]
    _write_csv(
        trial_dir / schema.CONTROL_CSV,
        schema.CONTROL_COLUMNS,
        [_control_row(t, 0.0) for t in ts],
    )
    _write_csv(
        trial_dir / schema.WORLD_CSV,
        schema.WORLD_COLUMNS,
        [_world_row(t, 0.0) for t in ts],
    )
    _write_csv(trial_dir / schema.HUMANS_CSV, schema.HUMANS_COLUMNS, [])

    monkeypatch.setattr(
        summary_mod.clearance,
        "wall_clearance",
        lambda world, _mesh_dir=None: (world["sim_time"], np.array([0.4, 0.0, 0.4])),
    )
    # Synthetic wall_clearance tests have no real .dae meshes in tmp_path;
    # simulate missing mesh so FCL-enabled hosts fall back cleanly.
    monkeypatch.setattr(
        summary_mod.md,
        "load_bvh",
        lambda *_a, **_kw: (_ for _ in ()).throw(FileNotFoundError("no test mesh")),
    )

    out = summary_mod.summarize_trial(str(trial_dir), mesh_dir=str(tmp_path))
    assert out["closest_approach"]["wall"]["distance_m"] is None
    assert out["collision"] is True
    assert out["avoidance_success"] is False


def test_medium2_detects_pre_departure_collision_while_reporting_inflight_closest(
    tmp_path: Path, monkeypatch
):
    trial_dir = tmp_path / "trial_pre_depart_collision"
    _base_trial(trial_dir, goal_reached=True, goal_result_type=1, speed_mps=0.15)

    # Pre-departure [0..1s] at x=0, flight [2..6s] moving 0 -> 2.0m
    ts = np.linspace(0.0, 6.0, 31)
    xs = np.where(ts < 2.0, 0.0, np.minimum(2.0, (ts - 2.0) * 0.5))
    _write_csv(
        trial_dir / schema.CONTROL_CSV,
        schema.CONTROL_COLUMNS,
        [_control_row(float(t), float(x)) for t, x in zip(ts, xs)],
    )
    _write_csv(
        trial_dir / schema.WORLD_CSV,
        schema.WORLD_COLUMNS,
        [_world_row(float(t), float(x)) for t, x in zip(ts, xs)],
    )
    _write_csv(trial_dir / schema.HUMANS_CSV, schema.HUMANS_COLUMNS, [])

    # Pre-departure collision (0.0m at t=0.4s), safe in-flight (0.35m for t>=2.0s)
    monkeypatch.setattr(
        summary_mod.clearance,
        "wall_clearance",
        lambda world, _mesh_dir=None: (
            world["sim_time"],
            np.where(world["sim_time"] < 1.5, 0.0, 0.35),
        ),
    )
    # Synthetic wall_clearance tests have no real .dae meshes in tmp_path;
    # simulate missing mesh so FCL-enabled hosts fall back cleanly.
    monkeypatch.setattr(
        summary_mod.md,
        "load_bvh",
        lambda *_a, **_kw: (_ for _ in ()).throw(FileNotFoundError("no test mesh")),
    )

    out = summary_mod.summarize_trial(str(trial_dir), mesh_dir=str(tmp_path))
    assert out["closest_approach"]["wall"]["distance_m"] == pytest.approx(0.35)
    assert out["closest_approach"]["wall"]["sim_time"] >= 2.0
    assert out["collision"] is True
    assert out["avoidance_success"] is False


# --- Low-6: last_failure_reason preservation in run_trial.py ---


@pytest.mark.parametrize(
    "client_reason",
    [
        "action_server_unavailable",
        "goal_rejected",
        "result=None",
        "timeout (result=None after 300.0s sim time)",
    ],
)
def test_low6_send_goal_with_reason_preserves_failure_reason(monkeypatch, client_reason):
    import sys
    import types

    from eval.gazebo import run_trial

    class _FakeResultConst:
        TERMINATE_SUCCESS = 1

    class _FakeCtlCommand:
        Result = _FakeResultConst

    fake_ib2_action = types.ModuleType("ib2_msgs.action")
    fake_ib2_action.CtlCommand = _FakeCtlCommand
    fake_ib2 = types.ModuleType("ib2_msgs")
    fake_ib2.action = fake_ib2_action
    monkeypatch.setitem(sys.modules, "ib2_msgs", fake_ib2)
    monkeypatch.setitem(sys.modules, "ib2_msgs.action", fake_ib2_action)

    class _FakeClient:
        def __init__(self, _node):
            self.last_failure_reason = None

        def send_goal(self, _pos, _quat, result_timeout_sec=None):
            self.last_failure_reason = client_reason
            return None

    fake_goal_client = types.ModuleType("eval.gazebo.ros.goal_client")
    fake_goal_client.location_xyz = lambda _n, _g: ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
    fake_goal_client.CtlCommandActionClient = _FakeClient
    fake_ros_pkg = types.ModuleType("eval.gazebo.ros")
    fake_ros_pkg.goal_client = fake_goal_client
    monkeypatch.setitem(sys.modules, "eval.gazebo.ros", fake_ros_pkg)
    monkeypatch.setitem(sys.modules, "eval.gazebo.ros.goal_client", fake_goal_client)

    reached, result_type, reason = run_trial._send_goal_with_reason(object(), "goal", 300.0)
    assert reached is False
    assert result_type is None
    assert reason == client_reason


# --- Preflight pattern interference check ---


def test_preflight_pattern_check_blocks_penetration_and_warns_tight_clearance(capsys):
    from eval.gazebo import run_trial
    from eval.gazebo.check_patterns import ObstacleCheckResult, PatternCheckReport
    from eval.gazebo.core.scenario import Scenario

    scenarios = [Scenario("b", "replan_minco", 0.15)]

    # 1. Tight clearance (0.005m like legacy b/c human_pos_2): WARNING and pass
    warn_report = PatternCheckReport(
        pattern="b",
        backend="fcl",
        obstacles=[
            ObstacleCheckResult(
                slot="human_pos_2",
                obs_type="mesh",
                wall_clearance_m=0.005,
                min_obstacle_clearance_m=0.80,
                start_clearance_m=2.0,
                goal_clearance_m=1.0,
                wall_ok=False,
                obstacle_ok=True,
                robot_ok=True,
            )
        ],
    )
    warnings = run_trial.check_patterns_preflight(scenarios, check_fn=lambda *_a, **_kw: warn_report)
    assert len(warnings) == 1
    assert "0.005" in warnings[0]
    assert "WARN" in capsys.readouterr().out

    # 2. Wall penetration (<= 0.001m): exits with SystemExit(2) and stderr message (no traceback)
    bad_wall = PatternCheckReport(
        pattern="b",
        backend="fcl",
        obstacles=[
            ObstacleCheckResult(
                slot="human_pos_2",
                obs_type="mesh",
                wall_clearance_m=0.001,
                min_obstacle_clearance_m=0.80,
                start_clearance_m=2.0,
                goal_clearance_m=1.0,
                wall_ok=False,
                obstacle_ok=True,
                robot_ok=True,
            )
        ],
    )
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc_wall:
        run_trial.check_patterns_preflight(scenarios, check_fn=lambda *_a, **_kw: bad_wall)
    assert exc_wall.value.code == 2
    assert "wall penetration" in capsys.readouterr().err

    # 3. Obstacle overlap (<= 0.001m): exits with SystemExit(2) and stderr message
    bad_obs = PatternCheckReport(
        pattern="b",
        backend="fcl",
        obstacles=[
            ObstacleCheckResult(
                slot="human_pos_1",
                obs_type="mesh",
                wall_clearance_m=0.20,
                min_obstacle_clearance_m=0.0,
                start_clearance_m=2.0,
                goal_clearance_m=1.0,
                wall_ok=True,
                obstacle_ok=False,
                robot_ok=True,
            )
        ],
    )
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc_obs:
        run_trial.check_patterns_preflight(scenarios, check_fn=lambda *_a, **_kw: bad_obs)
    assert exc_obs.value.code == 2
    assert "obstacle overlap" in capsys.readouterr().err

    # 4a. Fallback backend negative wall clearance (< 0.0m): blocks with SystemExit(2)
    bad_fallback_wall = PatternCheckReport(
        pattern="b",
        backend="fallback",
        obstacles=[
            ObstacleCheckResult(
                slot="human_pos_2",
                obs_type="mesh",
                wall_clearance_m=-0.01,
                min_obstacle_clearance_m=0.80,
                start_clearance_m=2.0,
                goal_clearance_m=1.0,
                wall_ok=False,
                obstacle_ok=True,
                robot_ok=True,
            )
        ],
    )
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc_fb:
        run_trial.check_patterns_preflight(scenarios, check_fn=lambda *_a, **_kw: bad_fallback_wall)
    assert exc_fb.value.code == 2
    err_fb = capsys.readouterr().err
    assert "wall penetration" in err_fb
    assert "fallback" in err_fb

    # 4b. Fallback backend zero wall clearance (0.0m, e.g. ESDF quantization): WARNING and pass
    zero_fallback_wall = PatternCheckReport(
        pattern="b",
        backend="fallback",
        obstacles=[
            ObstacleCheckResult(
                slot="human_pos_2",
                obs_type="mesh",
                wall_clearance_m=0.0,
                min_obstacle_clearance_m=0.80,
                start_clearance_m=2.0,
                goal_clearance_m=1.0,
                wall_ok=False,
                obstacle_ok=True,
                robot_ok=True,
            )
        ],
    )
    capsys.readouterr()
    fb_warnings = run_trial.check_patterns_preflight(
        scenarios, check_fn=lambda *_a, **_kw: zero_fallback_wall
    )
    assert len(fb_warnings) == 1
    assert "fallback" in fb_warnings[0]
    assert "0.000" in fb_warnings[0]
    assert "WARN" in capsys.readouterr().out

    # 5. Fallback when fcl/meshes missing: safely skips without raising
    def _missing(*_a, **_kw):
        raise ImportError("No module named 'fcl'")

    skip_warnings = run_trial.check_patterns_preflight(scenarios, check_fn=_missing)
    assert len(skip_warnings) == 1
    assert "skipped" in skip_warnings[0]


def test_plan_b_patterns_have_corridor_orientation_and_pass_check():
    from eval.gazebo.check_patterns import check_pattern
    from eval.gazebo.core.scenario import resolve_pattern

    for pat in ("slalom_1", "slalom_2", "slalom_3", "h1", "h2", "h3"):
        _, specs = resolve_pattern(pat)
        for spec in specs:
            assert list(spec.rotation_rpy) == pytest.approx([0.0, 0.0, 1.57])
        report = check_pattern(
            pat,
            min_wall_clearance_m=0.10,
            min_obstacle_clearance_m=0.05,
            min_robot_clearance_m=0.10,
        )
        assert report.passed, f"{pat} failed check_pattern"


# --- A-3: speed-aware default timeout in run_trial.py ---


def test_a3_resolve_trial_timeout_auto_extends_low_speed_and_respects_explicit():
    from eval.gazebo import run_trial

    # Parser defaults to None so omitted --timeout can auto-scale per scenario speed.
    args_default = run_trial.build_parser().parse_args([])
    assert args_default.timeout is None
    args_explicit = run_trial.build_parser().parse_args(["--timeout", "180"])
    assert args_explicit.timeout == pytest.approx(180.0)

    # Normal / high speeds keep the 300.0 s default.
    assert run_trial.resolve_trial_timeout(0.24, None) == pytest.approx(300.0)
    assert run_trial.resolve_trial_timeout(0.15, None) == pytest.approx(300.0)
    assert run_trial.resolve_trial_timeout(0.12, None) == pytest.approx(300.0)

    # Low speeds (< 0.12 m/s) auto-extend proportionally up to 600.0 s cap.
    assert run_trial.resolve_trial_timeout(0.08, None) == pytest.approx(450.0)
    assert run_trial.resolve_trial_timeout(0.06, None) == pytest.approx(600.0)
    assert run_trial.resolve_trial_timeout(0.03, None) == pytest.approx(600.0)

    # Explicit user --timeout is always respected verbatim (shorter or longer than auto cap).
    assert run_trial.resolve_trial_timeout(0.06, 180.0) == pytest.approx(180.0)
    assert run_trial.resolve_trial_timeout(0.06, 900.0) == pytest.approx(900.0)
    assert run_trial.resolve_trial_timeout(0.15, 120.0) == pytest.approx(120.0)


def test_l5_timeout_validation_edge_cases_and_trial_json_recording():
    import inspect
    from eval.gazebo import run_trial

    # Non-positive speed falls back defensively to MAX_AUTO_TIMEOUT_SIM_S (600 s).
    assert run_trial.resolve_trial_timeout(0.0, None) == pytest.approx(600.0)
    assert run_trial.resolve_trial_timeout(-0.1, None) == pytest.approx(600.0)

    # NaN speed raises ValueError instead of silently falling back to 300 s.
    with pytest.raises(ValueError, match="NaN"):
        run_trial.resolve_trial_timeout(float("nan"), None)

    # Non-positive / non-finite explicit_timeout raises ValueError.
    for bad_timeout in (float("nan"), float("inf"), float("-inf"), 0.0, -5.0):
        with pytest.raises(ValueError):
            run_trial.resolve_trial_timeout(0.15, bad_timeout)

    # CLI --timeout rejects NaN, Inf, zero, and negative values at parse time.
    parser = run_trial.build_parser()
    for bad_arg in ("nan", "inf", "-inf", "0", "-10"):
        with pytest.raises(SystemExit):
            parser.parse_args(["--timeout", bad_arg])

    # run_one records timeout_sim_s in trial.json.
    assert '"timeout_sim_s": timeout_sim_s' in inspect.getsource(run_trial.run_one)


# --- Batch graceful stop (--stop-file / SIGUSR1) & KeyboardInterrupt preservation ---


def _install_fake_ros_for_main(monkeypatch):
    import sys
    import types

    from eval.gazebo import run_trial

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
    return run_trial, state


def _make_fake_summary(scenario, trial_dir: str):
    summary = {
        "label": scenario.label,
        "scenario": scenario.to_dict(),
        "goal_reached": True,
        "goal_position_reached": True,
        "collision": False,
        "avoidance_success": True,
        "final_goal_error_m": 0.01,
        "motion": {"travel_time_s": 12.5, "total_time_s": 13.0, "path_length_m": 2.0},
        "closest_approach": {"wall": {"distance_m": 0.4}},
    }
    Path(trial_dir).mkdir(parents=True, exist_ok=True)
    (Path(trial_dir) / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return summary


def test_graceful_stop_file_skips_remaining_trials_and_writes_outputs(
    tmp_path: Path, monkeypatch, capsys
):
    run_trial, state = _install_fake_ros_for_main(monkeypatch)
    stop_file = tmp_path / "STOP"
    out_root = tmp_path / "results"
    executed = []

    def _fake_run_one(_node, _spawner, scenario, trial_dir, *_args):
        executed.append(trial_dir)
        summary = _make_fake_summary(scenario, trial_dir)
        # Create stop file after first trial so remaining trials are skipped.
        stop_file.write_text("stop\n", encoding="utf-8")
        return summary

    monkeypatch.setattr(run_trial, "run_one", _fake_run_one)

    rc = run_trial.main(
        [
            "--pattern",
            "a",
            "--method",
            "replan_minco",
            "--speed",
            "0.15",
            "--repeat",
            "3",
            "--out",
            str(out_root),
            "--stop-file",
            str(stop_file),
        ]
    )

    out = capsys.readouterr().out
    assert rc == 0
    assert len(executed) == 1
    assert "[graceful-stop]" in out
    assert state["destroyed"] is True
    assert state["shutdown"] is True

    run_dirs = [p for p in out_root.iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]

    all_summaries_path = run_dir / "all_summaries.json"
    aggregate_path = run_dir / "aggregate.json"
    table_path = run_dir / "summary_table.md"
    assert all_summaries_path.is_file()
    assert aggregate_path.is_file()
    assert table_path.is_file()

    all_summaries = json.loads(all_summaries_path.read_text(encoding="utf-8"))
    assert len(all_summaries) == 1
    agg = json.loads(aggregate_path.read_text(encoding="utf-8"))
    assert len(agg) == 1
    assert agg[0]["trials"] == 1
    assert "replan_minco" in table_path.read_text(encoding="utf-8")


def test_keyboard_interrupt_preserves_completed_trial_outputs(
    tmp_path: Path, monkeypatch, capsys
):
    run_trial, state = _install_fake_ros_for_main(monkeypatch)
    out_root = tmp_path / "results"
    executed = []

    def _fake_run_one(_node, _spawner, scenario, trial_dir, *_args):
        executed.append(trial_dir)
        if len(executed) == 1:
            return _make_fake_summary(scenario, trial_dir)
        raise KeyboardInterrupt()

    monkeypatch.setattr(run_trial, "run_one", _fake_run_one)

    rc = run_trial.main(
        [
            "--pattern",
            "a",
            "--method",
            "replan_minco",
            "--speed",
            "0.15",
            "--repeat",
            "3",
            "--out",
            str(out_root),
        ]
    )

    out = capsys.readouterr().out
    assert rc == 130
    assert len(executed) == 2
    assert "[graceful-stop]" in out
    assert state["destroyed"] is True
    assert state["shutdown"] is True

    run_dirs = [p for p in out_root.iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]

    all_summaries_path = run_dir / "all_summaries.json"
    aggregate_path = run_dir / "aggregate.json"
    table_path = run_dir / "summary_table.md"
    assert all_summaries_path.is_file()
    assert aggregate_path.is_file()
    assert table_path.is_file()

    all_summaries = json.loads(all_summaries_path.read_text(encoding="utf-8"))
    assert len(all_summaries) == 1
    agg = json.loads(aggregate_path.read_text(encoding="utf-8"))
    assert len(agg) == 1
    assert agg[0]["trials"] == 1
    assert "replan_minco" in table_path.read_text(encoding="utf-8")


def test_sigusr1_graceful_stop_and_handler_restore(tmp_path: Path, monkeypatch, capsys):
    import os
    import signal

    if not hasattr(signal, "SIGUSR1"):
        pytest.skip("SIGUSR1 not supported")

    run_trial, state = _install_fake_ros_for_main(monkeypatch)
    out_root = tmp_path / "results"
    executed = []
    prev_handler = signal.getsignal(signal.SIGUSR1)

    def _fake_run_one(_node, _spawner, scenario, trial_dir, *_args):
        executed.append(trial_dir)
        summary = _make_fake_summary(scenario, trial_dir)
        os.kill(os.getpid(), signal.SIGUSR1)
        return summary

    monkeypatch.setattr(run_trial, "run_one", _fake_run_one)

    rc = run_trial.main(
        [
            "--pattern",
            "a",
            "--method",
            "replan_minco",
            "--speed",
            "0.15",
            "--repeat",
            "3",
            "--out",
            str(out_root),
        ]
    )

    out = capsys.readouterr().out
    assert rc == 0
    assert len(executed) == 1
    assert "[graceful-stop]" in out
    assert "SIGUSR1" in out
    assert signal.getsignal(signal.SIGUSR1) == prev_handler
    assert state["destroyed"] is True
    assert state["shutdown"] is True

    run_dirs = [p for p in out_root.iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]
    assert (run_dir / "all_summaries.json").is_file()
    assert (run_dir / "aggregate.json").is_file()
    assert (run_dir / "summary_table.md").is_file()


def test_ctl_command_action_client_cancels_and_flushes_on_keyboard_interrupt(monkeypatch):
    import importlib
    import sys
    import types

    repo_root = Path(__file__).resolve().parents[3]
    gnc_py_dir = str(repo_root / "gnc_py")
    if gnc_py_dir not in sys.path:
        monkeypatch.syspath_prepend(gnc_py_dir)

    # Ensure ib2_msgs exists even in minimal environments without built msgs.
    try:
        import ib2_msgs.action  # noqa: F401
        import ib2_msgs.msg  # noqa: F401
    except ImportError:
        class _FakePoseField:
            def __init__(self):
                self.x = 0.0
                self.y = 0.0
                self.z = 0.0
                self.w = 1.0

        class _FakeGoal:
            def __init__(self):
                self.target = types.SimpleNamespace(
                    header=types.SimpleNamespace(frame_id="", stamp=None),
                    pose=types.SimpleNamespace(
                        position=_FakePoseField(),
                        orientation=_FakePoseField(),
                    ),
                )
                self.type = types.SimpleNamespace(type=0)

        class _FakeCtlCommand:
            Goal = _FakeGoal

            class Result:
                TERMINATE_SUCCESS = 1

        class _FakeCtlStatusType:
            MOVE_TO_ABSOLUTE_TARGET = 1

        fake_ib2 = types.ModuleType("ib2_msgs")
        fake_ib2_action = types.ModuleType("ib2_msgs.action")
        fake_ib2_action.CtlCommand = _FakeCtlCommand
        fake_ib2_msg = types.ModuleType("ib2_msgs.msg")
        fake_ib2_msg.CtlStatusType = _FakeCtlStatusType
        fake_ib2.action = fake_ib2_action
        fake_ib2.msg = fake_ib2_msg
        monkeypatch.setitem(sys.modules, "ib2_msgs", fake_ib2)
        monkeypatch.setitem(sys.modules, "ib2_msgs.action", fake_ib2_action)
        monkeypatch.setitem(sys.modules, "ib2_msgs.msg", fake_ib2_msg)

    ccac_mod = importlib.import_module(
        "sobits_intball2_gnc.guidance.ros.ctl_command_action_client"
    )

    events = {"cancel_calls": 0, "flush_timeouts": []}

    class _FakeCancelFuture:
        def __init__(self):
            self.checks = 0

        def done(self):
            self.checks += 1
            # Complete after 2 spin_once flush iterations.
            return self.checks >= 3

    class _FakeResultFuture:
        def done(self):
            return False

        def result(self):
            return None

    class _FakeGoalHandle:
        accepted = True

        def get_result_async(self):
            return _FakeResultFuture()

        def cancel_goal_async(self):
            events["cancel_calls"] += 1
            return _FakeCancelFuture()

    class _FakeSendFuture:
        def __init__(self, handle):
            self._handle = handle

        def result(self):
            return self._handle

    class _FakeActionClient:
        def __init__(self, _node, _action_type, _action_name):
            self._handle = _FakeGoalHandle()

        def wait_for_server(self, timeout_sec=10.0):
            return True

        def send_goal_async(self, _goal, feedback_callback=None):
            return _FakeSendFuture(self._handle)

    try:
        from builtin_interfaces.msg import Time as _RosTime
        def _make_stamp():
            return _RosTime(sec=1, nanosec=0)
    except ImportError:
        def _make_stamp():
            return types.SimpleNamespace(sec=1, nanosec=0)

    class _FakeClock:
        def now(self):
            return types.SimpleNamespace(
                nanoseconds=1_000_000_000,
                to_msg=_make_stamp,
            )

    class _FakeLogger:
        def error(self, *_a, **_kw):
            pass

        def warn(self, *_a, **_kw):
            pass

    class _FakeNode:
        def get_clock(self):
            return _FakeClock()

        def get_logger(self):
            return _FakeLogger()

    def _fake_spin_once(_node, timeout_sec=0.1):
        if events["cancel_calls"] == 0:
            raise KeyboardInterrupt()
        events["flush_timeouts"].append(timeout_sec)

    monkeypatch.setattr(ccac_mod, "ActionClient", _FakeActionClient)
    monkeypatch.setattr(ccac_mod.rclpy, "spin_until_future_complete", lambda _n, _f: None)
    monkeypatch.setattr(ccac_mod.rclpy, "spin_once", _fake_spin_once)

    client = ccac_mod.CtlCommandActionClient(_FakeNode())
    with pytest.raises(KeyboardInterrupt):
        client.send_goal([1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], result_timeout_sec=30.0)

    assert events["cancel_calls"] == 1
    assert len(events["flush_timeouts"]) == 2
    assert all(
        t == pytest.approx(ccac_mod.INTERRUPT_CANCEL_POLL_SEC)
        for t in events["flush_timeouts"]
    )
    assert client._active_goal_handle is None
    # Subsequent cancel_active_goal() is idempotent and does not double-cancel.
    assert client.cancel_active_goal() is False
    assert events["cancel_calls"] == 1


def test_main_initializes_rclpy_with_signal_handler_options_no(tmp_path: Path, monkeypatch):
    import sys
    import types

    run_trial, state = _install_fake_ros_for_main(monkeypatch)
    no_sentinel = object()
    init_kwargs = {}

    fake_rclpy = sys.modules["rclpy"]
    fake_rclpy.signals = types.SimpleNamespace(
        SignalHandlerOptions=types.SimpleNamespace(NO=no_sentinel)
    )
    fake_rclpy.init = lambda **kwargs: init_kwargs.update(kwargs)

    out_root = tmp_path / "results"
    monkeypatch.setattr(
        run_trial,
        "run_one",
        lambda _n, _sp, scenario, trial_dir, *_a: _make_fake_summary(scenario, trial_dir),
    )

    rc = run_trial.main(
        [
            "--pattern",
            "a",
            "--method",
            "replan_minco",
            "--speed",
            "0.15",
            "--repeat",
            "1",
            "--out",
            str(out_root),
        ]
    )

    assert rc == 0
    assert init_kwargs == {"signal_handler_options": no_sentinel}
    assert state["destroyed"] is True
    assert state["shutdown"] is True


def test_graceful_stop_file_zero_completed_trials_exits_zero(
    tmp_path: Path, monkeypatch, capsys
):
    run_trial, state = _install_fake_ros_for_main(monkeypatch)
    stop_file = tmp_path / "STOP"
    stop_file.write_text("stop before first trial\n", encoding="utf-8")
    out_root = tmp_path / "results"
    executed = []

    monkeypatch.setattr(
        run_trial,
        "run_one",
        lambda _n, _sp, scenario, trial_dir, *_a: executed.append(trial_dir),
    )

    rc = run_trial.main(
        [
            "--pattern",
            "a",
            "--method",
            "replan_minco",
            "--speed",
            "0.15",
            "--repeat",
            "2",
            "--out",
            str(out_root),
            "--stop-file",
            str(stop_file),
        ]
    )

    out = capsys.readouterr().out
    assert rc == 0
    assert executed == []
    assert "[graceful-stop]" in out
    assert state["destroyed"] is True
    assert state["shutdown"] is True

    run_dirs = [p for p in out_root.iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    assert json.loads((run_dirs[0] / "all_summaries.json").read_text(encoding="utf-8")) == []
    assert not (run_dirs[0] / "aggregate.json").exists()


@pytest.mark.parametrize("stage", ["preflight", "first_trial"])
def test_keyboard_interrupt_zero_completed_trials_writes_no_empty_summary(
    tmp_path: Path, monkeypatch, capsys, stage
):
    import signal
    import sys

    run_trial, state = _install_fake_ros_for_main(monkeypatch)
    out_root = tmp_path / "results"
    prev_handler = signal.getsignal(signal.SIGUSR1) if hasattr(signal, "SIGUSR1") else None

    if stage == "preflight":
        sys.modules["eval.gazebo.ros.preflight"].run_preflight = lambda *_a, **_kw: (
            _ for _ in ()
        ).throw(KeyboardInterrupt())
        monkeypatch.setattr(
            run_trial,
            "run_one",
            lambda *_a, **_kw: pytest.fail("run_one should not run after preflight interrupt"),
        )
    else:
        monkeypatch.setattr(
            run_trial,
            "run_one",
            lambda *_a, **_kw: (_ for _ in ()).throw(KeyboardInterrupt()),
        )

    rc = run_trial.main(
        [
            "--pattern",
            "a",
            "--method",
            "replan_minco",
            "--speed",
            "0.15",
            "--repeat",
            "2",
            "--out",
            str(out_root),
        ]
    )

    out = capsys.readouterr().out
    assert rc == 130
    assert "[graceful-stop]" in out
    assert state["destroyed"] is True
    assert state["shutdown"] is True
    if hasattr(signal, "SIGUSR1"):
        assert signal.getsignal(signal.SIGUSR1) == prev_handler
    assert list(out_root.rglob("all_summaries.json")) == []


def test_run_one_finally_deletes_spawned_even_when_recorder_stop_raises(
    tmp_path: Path, monkeypatch, capsys
):
    import sys
    import types

    from eval.gazebo import run_trial
    from eval.gazebo.core.scenario import Scenario

    events = {"motion_stopped": False, "recorder_stopped": False, "deleted": None}

    class _FakeMotionDriver:
        def __init__(self, _node, _spawned, _obstacles):
            pass

        def mark_departure(self, _t):
            pass

        def stop(self):
            events["motion_stopped"] = True

    class _FakeRecorder:
        def __init__(self, *_a, **_kw):
            self.reference_route = []
            self.log_path = None

        def stop(self):
            events["recorder_stopped"] = True
            raise RuntimeError("recorder stop failed")

    class _FakeSpawner:
        def spawn(self, _scenario, _trial_id, phase=None):
            return [{"name": "obs_1", "type": "box"}]

        def delete(self, records):
            events["deleted"] = list(records)

    class _FakeNode:
        def get_clock(self):
            return types.SimpleNamespace(now=lambda: types.SimpleNamespace(nanoseconds=1_000_000_000))

    fake_goal_client = types.ModuleType("eval.gazebo.ros.goal_client")
    fake_goal_client.location_xyz = lambda _n, _g: ([2.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
    fake_trial_setup = types.ModuleType("eval.gazebo.ros.trial_setup")
    fake_trial_setup.apply_method = lambda _n, _s: {}
    fake_trial_setup.check_depth = lambda _n, _s: {}
    fake_trial_setup.depth_topic = lambda _src: "/depth"
    fake_motion_driver_mod = types.ModuleType("eval.gazebo.ros.motion_driver")
    fake_motion_driver_mod.ObstacleMotionDriver = _FakeMotionDriver
    fake_recorder_mod = types.ModuleType("eval.gazebo.ros.recorder")
    fake_recorder_mod.TrialRecorder = _FakeRecorder
    fake_spawner_mod = types.ModuleType("eval.gazebo.ros.spawner")
    fake_spawner_mod.spin_until = lambda _n, _s, _fn: True

    fake_ros_pkg = types.ModuleType("eval.gazebo.ros")
    fake_ros_pkg.goal_client = fake_goal_client
    fake_ros_pkg.trial_setup = fake_trial_setup
    monkeypatch.setitem(sys.modules, "eval.gazebo.ros", fake_ros_pkg)
    monkeypatch.setitem(sys.modules, "eval.gazebo.ros.goal_client", fake_goal_client)
    monkeypatch.setitem(sys.modules, "eval.gazebo.ros.trial_setup", fake_trial_setup)
    monkeypatch.setitem(sys.modules, "eval.gazebo.ros.motion_driver", fake_motion_driver_mod)
    monkeypatch.setitem(sys.modules, "eval.gazebo.ros.recorder", fake_recorder_mod)
    monkeypatch.setitem(sys.modules, "eval.gazebo.ros.spawner", fake_spawner_mod)

    monkeypatch.setattr(
        run_trial,
        "_return_to_start",
        lambda _n, _s: (np.zeros(3), {"position_m": 0.0, "attitude_deg": 0.0}),
    )
    monkeypatch.setattr(run_trial, "_wait_for_depth", lambda _n, _t: None)
    monkeypatch.setattr(
        run_trial,
        "_send_goal_with_reason",
        lambda *_a, **_kw: (_ for _ in ()).throw(KeyboardInterrupt()),
    )

    scenario = Scenario("a", "replan_minco", 0.15)
    trial_dir = str(tmp_path / "trial_000")
    with pytest.raises(KeyboardInterrupt):
        run_trial.run_one(_FakeNode(), _FakeSpawner(), scenario, trial_dir, 300.0, 0.0, None)

    assert events["motion_stopped"] is True
    assert events["recorder_stopped"] is True
    assert events["deleted"] == [{"name": "obs_1", "type": "box"}]
    assert "recorder.stop() failed" in capsys.readouterr().err


def test_spawner_spawn_obstacles_rolls_back_on_keyboard_interrupt(monkeypatch):
    import types

    from eval.gazebo.core.scenario import ObstacleSpec
    from eval.gazebo.ros import spawner as spawner_mod

    class _FakeNode:
        def create_subscription(self, *_a, **_kw):
            return object()

        def create_client(self, *_a, **_kw):
            return object()

        def create_publisher(self, *_a, **_kw):
            return types.SimpleNamespace(publish=lambda _m: None)

        def get_clock(self):
            return types.SimpleNamespace(now=lambda: types.SimpleNamespace(nanoseconds=1_000_000_000))

    spawner = spawner_mod.HumanSpawner(_FakeNode())

    iss_pose = types.SimpleNamespace(
        position=types.SimpleNamespace(x=0.0, y=0.0, z=0.0),
        orientation=types.SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
    )
    iss_twist = types.SimpleNamespace(
        linear=types.SimpleNamespace(x=0.0, y=0.0, z=0.0),
        angular=types.SimpleNamespace(x=0.0, y=0.0, z=0.0),
    )
    fake_states = types.SimpleNamespace(
        name=[spawner_mod.ISS_MODEL],
        pose=[iss_pose],
        twist=[iss_twist],
    )
    monkeypatch.setattr(spawner, "_latest_states", lambda: fake_states)

    call_count = {"n": 0}
    deleted_records = []

    def _fake_call(_client, _request):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return types.SimpleNamespace(success=True, status_message="ok")
        raise KeyboardInterrupt()

    monkeypatch.setattr(spawner, "_call", _fake_call)
    monkeypatch.setattr(spawner, "delete", lambda records: deleted_records.extend(records))

    obstacles = [
        ObstacleSpec(
            slot="box_1",
            type="box",
            position=(0.5, 0.0, 0.0),
            rotation_rpy=(0.0, 0.0, 0.0),
            size=(0.2, 0.2, 0.2),
            mass=1.0,
        ),
        ObstacleSpec(
            slot="box_2",
            type="box",
            position=(1.0, 0.0, 0.0),
            rotation_rpy=(0.0, 0.0, 0.0),
            size=(0.2, 0.2, 0.2),
            mass=1.0,
        ),
    ]

    with pytest.raises(KeyboardInterrupt):
        spawner.spawn_obstacles(obstacles, trial_id="t000", phase=None)

    assert call_count["n"] == 2
    assert len(deleted_records) == 1
    assert deleted_records[0]["slot"] == "box_1"
def test_provenance_records_sfc_backends_commit_timeout_and_first_collision(
    tmp_path: Path, monkeypatch
):
    """Verify provenance fields, no-HEAD resummarize, and first_collision_sim_time."""
    import importlib
    import sys
    import types

    from eval.gazebo import run_trial
    from eval.gazebo.metrics import clearance as clearance_mod
    from eval.gazebo.metrics import mesh_distance as md_mod
    from eval.gazebo.metrics import summary as summary_mod
    from eval.gazebo.recording import schema

    # 1. resolve_code_commit returns git hash when git succeeds and "unknown" on failure
    monkeypatch.setattr(
        run_trial.subprocess,
        "run",
        lambda *a, **kw: types.SimpleNamespace(returncode=0, stdout="0123456789abcdef\n"),
    )
    assert run_trial.resolve_code_commit() == "0123456789abcdef"
    monkeypatch.setattr(
        run_trial.subprocess,
        "run",
        lambda *a, **kw: (_ for _ in ()).throw(OSError("git unavailable")),
    )
    assert run_trial.resolve_code_commit() == "unknown"

    # 2. read_sfc_backend_params works without ROS 2 installed
    assert run_trial.SFC_BACKEND_PARAMS == (
        "guidance.gcopter_sfc_backend",
        "guidance.ipc_mpc_sfc_backend",
    )
    assert run_trial.read_sfc_backend_params(None) == {
        "guidance.gcopter_sfc_backend": None,
        "guidance.ipc_mpc_sfc_backend": None,
    }

    # Test get_parameters_best_effort itself (with ROS stubs if rclpy/rcl_interfaces.srv absent)
    if "rcl_interfaces.srv" not in sys.modules:
        try:
            import rcl_interfaces.srv  # noqa: F401
        except ImportError:
            srv_mod = types.ModuleType("rcl_interfaces.srv")

            class _GetParameters:
                class Request:
                    def __init__(self, names=None):
                        self.names = list(names or [])

            class _SetParameters:
                class Request:
                    def __init__(self, parameters=None):
                        self.parameters = list(parameters or [])

            srv_mod.GetParameters = _GetParameters
            srv_mod.SetParameters = _SetParameters
            monkeypatch.setitem(sys.modules, "rcl_interfaces.srv", srv_mod)
            if "rcl_interfaces" in sys.modules:
                monkeypatch.setattr(sys.modules["rcl_interfaces"], "srv", srv_mod, raising=False)

    if "rclpy.parameter" not in sys.modules:
        try:
            import rclpy.parameter  # noqa: F401
        except ImportError:
            rclpy_mod = sys.modules.get("rclpy") or types.ModuleType("rclpy")
            param_mod = types.ModuleType("rclpy.parameter")
            param_mod.Parameter = object
            param_mod.parameter_value_to_python = lambda v: v
            rclpy_mod.parameter = param_mod
            monkeypatch.setitem(sys.modules, "rclpy", rclpy_mod)
            monkeypatch.setitem(sys.modules, "rclpy.parameter", param_mod)

    if "eval.gazebo.ros.spawner" not in sys.modules:
        try:
            import eval.gazebo.ros.spawner  # noqa: F401
        except ImportError:
            sp_mod = types.ModuleType("eval.gazebo.ros.spawner")
            sp_mod.spin_until = lambda *a, **kw: True
            monkeypatch.setitem(sys.modules, "eval.gazebo.ros.spawner", sp_mod)

    params_mod = importlib.import_module("eval.gazebo.ros.params")
    # node=None returns all None without calling service
    assert params_mod.get_parameters_best_effort(None, "/guidance_node", run_trial.SFC_BACKEND_PARAMS) == {
        "guidance.gcopter_sfc_backend": None,
        "guidance.ipc_mpc_sfc_backend": None,
    }
    # Service failure falls back cleanly in a single call (no N x 5s serial waits)
    call_count = {"n": 0}

    def _failing_call(*a, **kw):
        call_count["n"] += 1
        raise RuntimeError("service /guidance_node/get_parameters unavailable")

    monkeypatch.setattr(params_mod, "_call", _failing_call)
    assert params_mod.get_parameters_best_effort(object(), "/guidance_node", run_trial.SFC_BACKEND_PARAMS) == {
        "guidance.gcopter_sfc_backend": None,
        "guidance.ipc_mpc_sfc_backend": None,
    }
    assert call_count["n"] == 1

    # Batched success returns all 2 values
    monkeypatch.setattr(
        params_mod,
        "_call",
        lambda *a, **kw: types.SimpleNamespace(values=["emvp", "firi"]),
    )
    monkeypatch.setattr(params_mod, "parameter_value_to_python", lambda v: v)
    assert run_trial.read_sfc_backend_params(object()) == {
        "guidance.gcopter_sfc_backend": "emvp",
        "guidance.ipc_mpc_sfc_backend": "firi",
    }

    # 3. summarize_trial: provenance, no git HEAD backfill on legacy trial, first_collision_sim_time
    def _write_trial(tdir: Path, wall_dists, *, code_commit="deadbeef1234", spawned=None, humans_rows=None):
        tdir.mkdir(parents=True, exist_ok=True)
        trial = {
            "label": "a_replan_gcopter_v0.15_d3",
            "scenario": {
                "pattern": "a",
                "method": "replan_gcopter",
                "speed_mps": 0.15,
                "max_depth_m": 3.0,
                "attitude_mode": "face_travel",
            },
            "start_xyz": [0.0, 0.0, 0.0],
            "goal_xyz": [1.0, 0.0, 0.0],
            "goal_sent_sim_time": 0.0,
            "timeout_sim_s": 300.0,
            "goal_reached": True,
            "applied_params": {
                "guidance.gcopter_sfc_backend": "emvp",
                "guidance.ipc_mpc_sfc_backend": "firi",
            },
            "spawned": spawned or [],
        }
        if code_commit is not None:
            trial["code_commit"] = code_commit
        (tdir / "trial.json").write_text(json.dumps(trial), encoding="utf-8")

        t_vals = [0.0, 1.0, 2.0, 3.0, 4.0]
        xs = [0.0, 0.25, 0.5, 0.75, 1.0]
        ctrl_cols = list(schema.CONTROL_COLUMNS)
        ctrl_lines = [",".join(ctrl_cols)]
        for tv, xv in zip(t_vals, xs):
            row = {c: 0.0 for c in ctrl_cols}
            row["sim_time"] = tv
            row["x"] = xv
            row["qw"] = 1.0
            row["ref_x"] = xv
            row["ref_qw"] = 1.0
            ctrl_lines.append(",".join(str(row[c]) for c in ctrl_cols))
        (tdir / schema.CONTROL_CSV).write_text("\n".join(ctrl_lines) + "\n", encoding="utf-8")

        world_cols = list(schema.WORLD_COLUMNS)
        world_lines = [",".join(world_cols)]
        for tv, xv in zip(t_vals, xs):
            row = {c: 0.0 for c in world_cols}
            row["sim_time"] = tv
            row["ib2_x"] = xv
            row["ib2_qw"] = 1.0
            row["iss_qw"] = 1.0
            world_lines.append(",".join(str(row[c]) for c in world_cols))
        (tdir / schema.WORLD_CSV).write_text("\n".join(world_lines) + "\n", encoding="utf-8")

        h_lines = [",".join(schema.HUMANS_COLUMNS)]
        for hname in humans_rows or []:
            for tv in t_vals:
                h_lines.append(f"{tv},{hname},0.5,0.0,0.0,0.0,0.0,0.0,1.0")
        (tdir / schema.HUMANS_CSV).write_text("\n".join(h_lines) + "\n", encoding="utf-8")

        monkeypatch.setattr(
            clearance_mod,
            "wall_clearance",
            lambda world, mesh_dir=None: (np.asarray(t_vals, dtype=float), np.asarray(wall_dists, dtype=float)),
        )
        return summary_mod.summarize_trial(str(tdir))

    # (a) Earliest raw contact wins (t=2.0 even though deeper minimum at t=3.0)
    s_col = _write_trial(tmp_path / "trial_col", [0.5, 0.3, 0.0005, 0.0, 0.2])
    assert s_col["collision"] is True
    assert s_col["first_collision_sim_time"] == pytest.approx(2.0)
    assert s_col["provenance"] == {
        "code_commit": "deadbeef1234",
        "timeout_sim_s": 300.0,
        "gcopter_sfc_backend": "emvp",
        "ipc_mpc_sfc_backend": "firi",
    }

    # (b) Legacy trial without code_commit must NOT backfill current git HEAD
    s_legacy = _write_trial(tmp_path / "trial_legacy", [0.5, 0.4, 0.3, 0.4, 0.5], code_commit=None)
    assert s_legacy["collision"] is False
    assert s_legacy["first_collision_sim_time"] is None
    assert s_legacy["provenance"]["code_commit"] == "unknown"

    # (c) Substep interpolated contact (raw > 0.001 m, interpolated <= 0.001 m)
    monkeypatch.setattr(md_mod, "mesh_root", lambda: str(tmp_path))
    monkeypatch.setattr(md_mod, "load_bvh", lambda path: object())
    monkeypatch.setattr(md_mod, "wall_pose", lambda pose: pose)
    monkeypatch.setattr(
        md_mod,
        "mesh_distance",
        lambda ib2, p_ib2, obs, p_obs: 0.0002 if 0.30 <= p_ib2[0][0] <= 0.40 else 0.03,
    )
    # Between t=1.0 (x=0.25) and t=2.0 (x=0.50), raw distances are 0.02 (>0.001, <=0.05) -> triggers interp
    s_interp = _write_trial(tmp_path / "trial_interp", [0.5, 0.02, 0.02, 0.5, 0.5])
    assert s_interp["collision"] is True
    assert s_interp["first_collision_sim_time"] is not None
    assert 1.0 < s_interp["first_collision_sim_time"] < 2.0

    # (d) Multiple obstacles: earliest collision across wall + obs1 + obs2 wins
    monkeypatch.setattr(md_mod, "mesh_distance", lambda *a, **kw: 0.2)
    monkeypatch.setattr(
        clearance_mod,
        "box_clearance",
        lambda world, obs, size, mesh_dir=None: (
            np.asarray([0.0, 1.0, 2.0, 3.0, 4.0], dtype=float),
            np.asarray([0.5, 0.0, 0.5, 0.5, 0.5], dtype=float)
            if size == [0.2, 0.2, 0.2]
            else np.asarray([0.5, 0.5, 0.5, 0.0, 0.5], dtype=float),
        ),
    )
    s_multi = _write_trial(
        tmp_path / "trial_multi",
        [0.5, 0.5, 0.0, 0.5, 0.5],
        spawned=[
            {"name": "box_early", "slot": "obs_1", "type": "box", "size": [0.2, 0.2, 0.2]},
            {"name": "box_late", "slot": "obs_2", "type": "box", "size": [0.3, 0.3, 0.3]},
        ],
        humans_rows=["box_early", "box_late"],
    )
    assert s_multi["collision"] is True
    assert s_multi["first_collision_sim_time"] == pytest.approx(1.0)


def test_aggregate_excludes_collided_goal_reached_from_success_stats(tmp_path: Path):
    """Verify avoidance_success guard, legacy fallback, contradictory flags, and error.json merge."""
    from eval.gazebo.core import aggregate as agg

    run_dir = tmp_path / "run_h05"
    base_scenario = {
        "pattern": "dyn_patrol_2",
        "method": "direct_dial_mpc",
        "envelope": None,
        "speed_mps": 0.15,
        "max_depth_m": 3.0,
        "depth_source": "virtual",
        "look_at_camera": "main",
        "attitude_mode": "face_travel",
    }
    prov = {
        "gcopter_sfc_backend": "box",
        "ipc_mpc_sfc_backend": "firi",
        "code_commit": "abc1234",
        "timeout_sim_s": 300.0,
    }
    trials = [
        (
            "trial_000",
            {
                "scenario": base_scenario,
                "goal_reached": True,
                "collision": False,
                "avoidance_success": True,
                "provenance": prov,
                "motion": {"travel_time_s": 40.0, "total_time_s": 42.0, "path_length_m": 5.2},
            },
        ),
        (
            "trial_001",
            {
                "scenario": base_scenario,
                "goal_reached": True,
                "collision": True,
                "avoidance_success": False,
                "provenance": prov,
                "motion": {"travel_time_s": 90.0, "total_time_s": 95.0, "path_length_m": 12.0},
            },
        ),
        # Contradictory legacy/corrupted record: goal=True, collision=True, avoidance_success=True -> MUST be failure
        (
            "trial_002",
            {
                "scenario": base_scenario,
                "goal_reached": True,
                "collision": True,
                "avoidance_success": True,
                "provenance": prov,
                "motion": {"travel_time_s": 100.0, "total_time_s": 105.0, "path_length_m": 15.0},
            },
        ),
        # Legacy record missing avoidance_success key -> fallback to goal_reached and not collision (= True)
        (
            "trial_003",
            {
                "scenario": base_scenario,
                "goal_reached": True,
                "collision": False,
                "provenance": prov,
                "motion": {"travel_time_s": 50.0, "total_time_s": 52.0, "path_length_m": 6.0},
            },
        ),
    ]
    for name, payload in trials:
        tdir = run_dir / name
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / "summary.json").write_text(json.dumps(payload), encoding="utf-8")

    # Legacy error.json WITHOUT provenance in the same run_dir must merge into the existing group (no ghost row!)
    err_dir = run_dir / "trial_004"
    err_dir.mkdir(parents=True, exist_ok=True)
    (err_dir / "error.json").write_text(
        json.dumps({"scenario": base_scenario, "error": "RuntimeError('boom')"}),
        encoding="utf-8",
    )

    result = agg.aggregate(str(run_dir))
    assert len(result) == 1
    row = result[0]
    assert row["trials"] == 4
    assert row["success_trials"] == 2
    assert row["failed_trials"] == 1
    assert row["avoidance_success_rate"] == pytest.approx(0.5)
    assert row["goal_reached_rate"] == pytest.approx(1.0)
    assert row["collision_rate"] == pytest.approx(0.5)
    assert row["metrics"]["travel_time_s"]["n"] == 2
    assert row["metrics"]["travel_time_s"]["mean"] == pytest.approx(45.0)
    assert row["metrics"]["travel_time_s"]["median"] == pytest.approx(45.0)
    assert row["metrics"]["path_length_m"]["n"] == 2
    assert row["metrics"]["path_length_m"]["mean"] == pytest.approx(5.6)
    assert row["metrics"]["path_length_m"]["median"] == pytest.approx(5.6)


def test_aggregate_detects_duplicates_and_separates_provenance_and_run_dirs(
    tmp_path: Path,
):
    """Verify duplicate warnings, provenance/run_dir separation, Variant table column, and dedup."""
    import warnings
    from eval.gazebo.core import aggregate as agg

    sc = {
        "pattern": "h2",
        "method": "replan_gcopter",
        "envelope": None,
        "speed_mps": 0.15,
        "max_depth_m": 3.0,
        "depth_source": "virtual",
        "look_at_camera": "main",
        "attitude_mode": "face_travel",
    }

    def _make_run(name: str, travel_s: float, provenance=None, scenario_override=None):
        rdir = tmp_path / name
        tdir = rdir / "h2_replan_gcopter_v0.15_d3_000"
        tdir.mkdir(parents=True, exist_ok=True)
        payload = {
            "scenario": {**sc, **(scenario_override or {})},
            "goal_reached": True,
            "collision": False,
            "avoidance_success": True,
            "motion": {"travel_time_s": travel_s, "path_length_m": 5.5},
        }
        if provenance is not None:
            payload["provenance"] = provenance
        (tdir / "summary.json").write_text(json.dumps(payload), encoding="utf-8")
        return str(rdir)

    # Case 1: distinct SFC backends -> emits UserWarning, separates into 2 rows, and Variant column distinguishes them
    d_emvp = _make_run(
        "gcopter_emvp",
        43.0,
        {
            "gcopter_sfc_backend": "emvp",
            "ipc_mpc_sfc_backend": "firi",
            "code_commit": "aaa1111222",
            "timeout_sim_s": 300.0,
        },
    )
    d_firi = _make_run(
        "gcopter_firi",
        47.0,
        {
            "gcopter_sfc_backend": "firi",
            "ipc_mpc_sfc_backend": "firi",
            "code_commit": "aaa1111222",
            "timeout_sim_s": 300.0,
        },
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rows = agg.aggregate([d_emvp, d_firi])
    assert any("Duplicate (pattern, method, speed)" in str(w.message) for w in caught)
    assert len(rows) == 2
    assert {r["provenance"]["gcopter_sfc_backend"] for r in rows} == {"emvp", "firi"}
    assert all(r["duplicate_across_run_dirs"] is True for r in rows)

    md = agg.summary_markdown_table(rows)
    assert "| Variant |" in md
    assert "gcopter=emvp" in md
    assert "gcopter=firi" in md
    labels = [agg.condition_label(r) for r in rows]
    assert len(set(labels)) == 2

    # Case 2: legacy runs without provenance -> detect_duplicate_conditions + separate_by_run_dir=True
    d_old = _make_run("legacy_run_1", 50.0)
    d_new = _make_run("legacy_run_2", 45.0)
    dups = agg.detect_duplicate_conditions([d_old, d_new])
    assert ("h2", "replan_gcopter", 0.15, "virtual", "face_travel") in dups
    # Passing same run_dir twice must NOT trigger false duplicate
    assert agg.detect_duplicate_conditions([d_old, d_old]) == {}
    with warnings.catch_warnings(record=True) as caught_sep:
        warnings.simplefilter("always")
        sep_rows = agg.aggregate([d_old, d_new], separate_by_run_dir=True)
    assert any("Duplicate (pattern, method, speed)" in str(w.message) for w in caught_sep)
    assert len(sep_rows) == 2
    assert {r["metrics"]["travel_time_s"]["mean"] for r in sep_rows} == {50.0, 45.0}
    sep_md = agg.summary_markdown_table(sep_rows)
    assert "dir=legacy_run_1" in sep_md
    assert "dir=legacy_run_2" in sep_md

    # Case 3: different attitude_mode across run_dirs must NOT false-warn as duplicate
    d_lookat = _make_run("run_lookat", 44.0, scenario_override={"attitude_mode": "look_at"})
    assert agg.detect_duplicate_conditions([d_old, d_lookat]) == {}
