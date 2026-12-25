"""Unit tests for eval.gazebo: SSOT patterns, 9-method param mapping, DirectForce/look_at metrics, aggregate, check_patterns, rclpy-free imports."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import yaml

from eval.gazebo import check_patterns
from eval.gazebo.core import aggregate as agg
from eval.gazebo.core import iss_phase, spawn_pose
from eval.gazebo.core.scenario import (
    LOOK_AT_COMPATIBLE_METHODS,
    METHODS,
    STATIC_METHODS,
    Scenario,
    build_box_sdf,
    expand_methods,
    method_parameters,
)
from eval.gazebo.metrics.direct_force import direct_force_stats
from eval.gazebo.metrics.look_at import compute_trial_look_at
from eval.gazebo.recording import schema
from eval.gazebo.recording.csv_writer import CsvWriter, load_direct_force_csv

REPO_ROOT = Path(__file__).resolve().parents[3]
GNC_PARAMS_YAML = REPO_ROOT / "gnc_py" / "config" / "gnc_params.yaml"


def _flatten_yaml_keys(d: dict, prefix: str = "") -> set[str]:
    keys: set[str] = set()
    for k, v in d.items():
        full = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            keys.add(full)
            keys |= _flatten_yaml_keys(v, full)
        else:
            keys.add(full)
    return keys


def test_ssot_yaml_loading_and_case_insensitive_rules_yaml_parity():
    sc_upper = Scenario("A", "replan_minco", 0.15)
    sc_lower = Scenario("a", "replan_minco", 0.15)
    assert sc_upper.pattern == "a"
    assert sc_upper.obstacles == sc_lower.obstacles
    assert len(sc_upper.obstacles) == 1
    assert sc_upper.obstacles[0].slot == "human_pos_1"
    assert sc_upper.obstacles[0].mesh == "float2_orange.dae"
    assert sc_upper.obstacles[0].position == pytest.approx((10.8, -6.0, 4.8))
    assert sc_upper.obstacles[0].rotation_rpy == pytest.approx((0.0, 0.0, 1.57))

    sc_b = Scenario("B", "replan_gcopter", 0.15)
    assert len(sc_b.obstacles) == 2
    assert sc_b.obstacles[0].position == pytest.approx((10.8, -6.0, 4.8))
    assert sc_b.obstacles[1].position == pytest.approx((11.6, -7.0, 5.2))
    assert [o.mesh for o in sc_b.obstacles] == ["float2_blue.dae", "float2_green.dae"]

    sc_none = Scenario("NONE", "static_minco", 0.15)
    assert sc_none.obstacles == ()


def test_custom_pattern_file_mesh_and_box_plus_sdf(tmp_path: Path):
    custom_yaml = tmp_path / "custom.yaml"
    custom_yaml.write_text(
        yaml.safe_dump(
            {
                "patterns": {
                    "cargo_mix": [
                        {
                            "slot": "human_1",
                            "type": "mesh",
                            "mesh": "float_purple.dae",
                            "position": [10.8, -5.8, 5.0],
                            "rotation_rpy": [0.0, 0.0, 1.57],
                        },
                        {
                            "slot": "box_1",
                            "type": "box",
                            "size": [0.4, 0.3, 0.5],
                            "position": [11.1, -6.6, 5.0],
                            "rotation_rpy": [0.0, 0.0, 0.0],
                            "mass": 2.0,
                        },
                    ]
                }
            }
        ),
        encoding="utf-8",
    )

    sc = Scenario("CARGO_MIX", "replan_gcopter", 0.15, pattern_file=str(custom_yaml))
    assert sc.pattern == "cargo_mix"
    assert len(sc.obstacles) == 2
    assert sc.obstacles[0].type == "mesh"
    assert sc.obstacles[1].type == "box"
    assert sc.obstacles[1].size == pytest.approx((0.4, 0.3, 0.5))
    assert sc.obstacles[1].mass == pytest.approx(2.0)

    sdf_xml = build_box_sdf("vbox_0.400x0.300x0.500_t000_1", sc.obstacles[1].size, sc.obstacles[1].mass)
    root = ET.fromstring(sdf_xml)
    assert root.tag == "sdf"
    assert root.find(".//static").text.strip() == "false"
    assert root.find(".//gravity").text.strip() == "false"
    assert root.find(".//collision/geometry/box/size").text.strip() == "0.4 0.3 0.5"
    assert float(root.find(".//inertial/mass").text) == pytest.approx(2.0)


def test_all_methods_param_mappings_match_gnc_params_yaml():
    assert len(METHODS) == 14
    assert expand_methods(["all"]) == list(METHODS)

    with GNC_PARAMS_YAML.open("r", encoding="utf-8") as f:
        raw_params = yaml.safe_load(f)["/**"]["ros__parameters"]
    valid_keys = _flatten_yaml_keys(raw_params)

    for method in METHODS:
        sc = Scenario("a", method, 0.15)
        batches = method_parameters(sc)
        assert len(batches) == 2
        assert batches[0] == {"guidance.motion_profile": "custom"}
        overrides = batches[1]
        expected_mode = (
            "replan_space_gcopter" if method.startswith("replan_space_gcopter_wls")
            else "replan_gusto" if method == "replan_gusto_x_wls"
            else method
        )
        assert overrides["guidance.trajectory_tracking_mode"] == expected_mode
        expected_gp = "straight" if method in STATIC_METHODS else "astar"
        assert overrides["guidance.global_planner"] == expected_gp
        if method == "replan_minco":
            assert overrides["guidance.minco_obstacle_avoidance"] is True
            assert overrides["guidance.minco_local_max_vel"] == pytest.approx(0.15)
        elif method == "replan_rrt_star":
            assert overrides["guidance.rrt_star_lookahead_m"] == pytest.approx(1.8 * 0.15)
        elif method in STATIC_METHODS:
            assert overrides["guidance.target_speed"] == pytest.approx(0.15)
            if method == "static_min_snap":
                assert overrides["guidance.attitude_reference_mode"] == "fixed"
        assert overrides["guidance.pre_align"] is (method != "static_min_snap")
        assert overrides["guidance.align_at_arrival"] is (method != "static_min_snap")

        for batch in batches:
            for key in batch:
                assert key in valid_keys, f"{method}: parameter {key!r} not found in gnc_params.yaml"


def test_method_parameters_restore_pre_align_and_align_at_arrival():
    snap_overrides = method_parameters(Scenario("a", "static_min_snap", 0.15))[1]
    assert snap_overrides["guidance.pre_align"] is False
    assert snap_overrides["guidance.align_at_arrival"] is False

    minco_overrides = method_parameters(Scenario("a", "replan_minco", 0.15))[1]
    assert minco_overrides["guidance.pre_align"] is True
    assert minco_overrides["guidance.align_at_arrival"] is True

    rrt_face_overrides = method_parameters(
        Scenario("a", "replan_rrt_star", 0.15, attitude_mode="face_travel")
    )[1]
    assert rrt_face_overrides["guidance.pre_align"] is True
    assert rrt_face_overrides["guidance.align_at_arrival"] is True

    rrt_look_overrides = method_parameters(
        Scenario("a", "replan_rrt_star", 0.15, attitude_mode="look_at", look_at_frame="laptop")
    )[1]
    assert rrt_look_overrides["guidance.pre_align"] is True
    assert rrt_look_overrides["guidance.align_at_arrival"] is False

    # static_min_snap + look_at: keep look_at (not "fixed") and pre-align to the target first.
    snap_look_overrides = method_parameters(
        Scenario("none", "static_min_snap", 0.15, attitude_mode="look_at",
                 look_at_frame="equipment_sobits")
    )[1]
    assert snap_look_overrides["guidance.attitude_reference_mode"] == "look_at"
    assert snap_look_overrides["guidance.pre_align"] is True
    assert snap_look_overrides["guidance.align_at_arrival"] is False
    assert snap_look_overrides["guidance.look_at_target_frame"] == "equipment_sobits"
    assert snap_look_overrides["guidance.target_speed"] == pytest.approx(0.15)


def test_look_at_compatibility_validation():
    for method in sorted(LOOK_AT_COMPATIBLE_METHODS):
        sc_frame = Scenario(
            "a", method, 0.15, attitude_mode="look_at", look_at_frame="laptop"
        )
        batches = method_parameters(sc_frame)
        assert batches[1]["guidance.attitude_reference_mode"] == "look_at"
        assert batches[1]["guidance.look_at_target_frame"] == "laptop"
        assert batches[1]["guidance.look_at_target_position"] == []

        sc_pos = Scenario(
            "a", method, 0.15, attitude_mode="look_at", look_at_pos=(10.9, -8.3, 5.0)
        )
        assert method_parameters(sc_pos)[1]["guidance.look_at_target_position"] == pytest.approx(
            [10.9, -8.3, 5.0]
        )

        with pytest.raises(ValueError, match="requires --look-at-frame or --look-at-pos"):
            Scenario("a", method, 0.15, attitude_mode="look_at")

    for method in METHODS:
        if method in LOOK_AT_COMPATIBLE_METHODS:
            continue
        with pytest.raises(ValueError, match="does not support attitude_mode='look_at'"):
            Scenario("a", method, 0.15, attitude_mode="look_at", look_at_frame="laptop")


def test_direct_force_and_look_at_metrics_and_summary_table_md(tmp_path: Path):
    assert schema.RECORDING_VERSION == 4

    # 1. DirectForce CSV + metrics
    df_csv = tmp_path / schema.DIRECT_FORCE_CSV
    w = CsvWriter(str(df_csv), schema.DIRECT_FORCE_COLUMNS)
    rows = [
        [0.0, 0.0, 0.0, 0.0, 0.0, "HOLD"],
        [1.0, 0.10, 0.0, 0.0, 1.0, "DIRECT_FORCE"],
        [2.0, 0.0, 0.20, 0.0, 1.0, "DIRECT_FORCE"],
        [3.0, 0.0, 0.0, 0.0, 0.0, "TRAJECTORY"],
        [4.0, 0.0, 0.0, 0.15, 1.0, "DIRECT_FORCE"],
        [5.0, 0.0, 0.0, 0.0, 0.0, "TRAJECTORY"],
    ]
    for r in rows:
        w.write(r)
    w.close()

    loaded_df = load_direct_force_csv(str(df_csv))
    df_stats = direct_force_stats(loaded_df, t_start=1.0, t_end=5.0)
    assert df_stats is not None
    assert df_stats["direct_force_mode_frac"] == pytest.approx(3.0 / 5.0)
    assert df_stats["fallback_to_trajectory_count"] == 2
    assert df_stats["force_norm_mean_n"] == pytest.approx((0.10 + 0.20 + 0.15) / 3.0)
    assert df_stats["force_norm_max_n"] == pytest.approx(0.20)

    # 2. Look-at metrics via guidance.evaluation.look_at_metrics
    n = 10
    control = {
        "sim_time": np.linspace(0.0, 4.5, n),
        "x": np.zeros(n),
        "y": np.zeros(n),
        "z": np.zeros(n),
        "qx": np.zeros(n),
        "qy": np.zeros(n),
        "qz": np.zeros(n),
        "qw": np.ones(n),
    }
    la_summary = compute_trial_look_at(
        control=control,
        mask=np.ones(n, dtype=bool),
        camera="main",
        target_frame="",
        target_pos=[2.0, 0.0, 0.0],
    )
    assert la_summary is not None
    assert la_summary["theta_err_mean_deg"] == pytest.approx(0.0, abs=1e-6)
    assert la_summary["fov_ratio"] == pytest.approx(100.0)
    assert la_summary["fov_drop_count"] == 0

    # 3. Aggregate + summary_table.md
    run_dir = tmp_path / "run_001"
    for label, method, att, extra in [
        (
            "a_direct_dial_mpc_v0.15_d3_000",
            "direct_dial_mpc",
            "face_travel",
            {"direct_force": df_stats},
        ),
        (
            "a_replan_rrt_star_v0.15_d3_lookat_001",
            "replan_rrt_star",
            "look_at",
            {"look_at": la_summary},
        ),
    ]:
        tdir = run_dir / label
        tdir.mkdir(parents=True)
        summary = {
            "label": label,
            "scenario": {
                "pattern": "a",
                "method": method,
                "envelope": None,
                "speed_mps": 0.15,
                "max_depth_m": 3.0,
                "depth_source": "virtual",
                "look_at_camera": "main",
                "attitude_mode": att,
            },
            "goal_reached": True,
            "collision": False,
            "avoidance_success": True,
            "goal_position_reached": True,
            "closest_approach": {"wall": {"distance_m": 0.35}, "human_pos_1": {"distance_m": 0.25}},
            "motion": {
                "travel_time_s": 38.0,
                "path_length_m": 5.5,
                "speed_max_mps": 0.15,
                "speed_mean_mps": 0.14,
            },
            "tracking": {
                "position_cross_track_m": {"rms": 0.02, "max": 0.05},
                "attitude_deg": {"rms": 1.5, "max": 4.0},
            },
            "fan_duty": {"mean": 0.3, "max": 0.8, "saturated_fraction": 0.05},
            **extra,
        }
        (tdir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

    result, json_path, md_path = agg.write_aggregate_outputs(str(run_dir))
    assert len(result) == 2
    assert Path(json_path).is_file()
    assert Path(md_path).is_file()
    md_text = Path(md_path).read_text(encoding="utf-8")
    assert "direct_dial_mpc" in md_text
    assert "replan_rrt_star" in md_text
    assert "DF Mode" in md_text
    assert "LookAt Err (deg)" in md_text


def test_check_patterns_interference_and_non_interference_and_plot(tmp_path: Path):
    # Create two box patterns: one well-separated in the JEM corridor (PASS),
    # one with overlapping boxes and a box touching start (FAIL).
    pat_yaml = tmp_path / "check_test.yaml"
    pat_yaml.write_text(
        yaml.safe_dump(
            {
                "patterns": {
                    "safe_boxes": [
                        {
                            "slot": "box_safe_1",
                            "type": "box",
                            "size": [0.25, 0.25, 0.25],
                            "position": [10.95, -5.00, 5.00],
                            "rotation_rpy": [0.0, 0.0, 0.0],
                        },
                        {
                            "slot": "box_safe_2",
                            "type": "box",
                            "size": [0.25, 0.25, 0.25],
                            "position": [10.95, -6.50, 5.00],
                            "rotation_rpy": [0.0, 0.0, 0.0],
                        },
                    ],
                    "colliding_boxes": [
                        {
                            "slot": "box_overlap_1",
                            "type": "box",
                            "size": [0.40, 0.40, 0.40],
                            "position": [10.95, -5.50, 5.00],
                            "rotation_rpy": [0.0, 0.0, 0.0],
                        },
                        {
                            "slot": "box_overlap_2",
                            "type": "box",
                            "size": [0.40, 0.40, 0.40],
                            "position": [10.95, -5.60, 5.00],
                            "rotation_rpy": [0.0, 0.0, 0.0],
                        },
                        {
                            "slot": "box_on_start",
                            "type": "box",
                            "size": [0.30, 0.30, 0.30],
                            "position": [10.936, -3.030, 5.000],
                            "rotation_rpy": [0.0, 0.0, 0.0],
                        },
                    ],
                }
            }
        ),
        encoding="utf-8",
    )

    rep_ok = check_patterns.check_pattern("safe_boxes", pattern_file=pat_yaml, mesh_dir=str(tmp_path))
    assert rep_ok.passed
    assert len(rep_ok.obstacles) == 2
    assert all(o.wall_ok and o.obstacle_ok and o.robot_ok for o in rep_ok.obstacles)

    rep_bad = check_patterns.check_pattern(
        "colliding_boxes", pattern_file=pat_yaml, mesh_dir=str(tmp_path)
    )
    assert not rep_bad.passed
    by_slot = {o.slot: o for o in rep_bad.obstacles}
    assert not by_slot["box_overlap_1"].obstacle_ok
    assert not by_slot["box_overlap_2"].obstacle_ok
    assert not by_slot["box_on_start"].robot_ok

    table_str = check_patterns.format_report_table(rep_bad)
    assert "FAIL" in table_str
    assert "box_overlap_1" in table_str

    # 3-view preview PNG generation
    out_png = tmp_path / "preview_3view.png"
    saved = check_patterns.plot_pattern_three_view(
        "safe_boxes", out_png, report=rep_ok, pattern_file=pat_yaml, mesh_dir=str(tmp_path)
    )
    assert saved.is_file()
    assert saved.stat().st_size > 1000


def test_iss_phase_and_spawn_pose_pure_math():
    t_next = iss_phase.next_time_at_phase(10.0, iss_phase.DEFAULT_SPAWN_PHASE_DEG)
    assert t_next >= 10.0
    assert iss_phase.phase_deg(t_next) == pytest.approx(iss_phase.DEFAULT_SPAWN_PHASE_DEG, abs=1e-4)

    pos, quat = spawn_pose.world_spawn_pose(
        [1.0, 2.0, 3.0], [0.0, 0.0, 0.0, 1.0], [10.8, -6.0, 4.8], [0.0, 0.0, 1.57]
    )
    assert np.allclose(pos, [11.8, -4.0, 7.8])
    assert np.linalg.norm(quat) == pytest.approx(1.0)


def test_core_modules_importable_without_rclpy():
    code = (
        "import sys; sys.modules['rclpy'] = None; "
        "import eval.gazebo.core.scenario; "
        "import eval.gazebo.core.iss_phase; "
        "import eval.gazebo.core.spawn_pose; "
        "import eval.gazebo.core.aggregate; "
        "import eval.gazebo.core.plotting; "
        "import eval.gazebo.recording.schema; "
        "import eval.gazebo.recording.csv_writer; "
        "import eval.gazebo.recording.log_scan; "
        "import eval.gazebo.metrics.direct_force; "
        "import eval.gazebo.metrics.look_at; "
        "import eval.gazebo.metrics.summary; "
        "import eval.gazebo.check_patterns; "
        "import eval.gazebo.run_trial; "
        "print('OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Import without rclpy failed: {proc.stderr}"
    assert "OK" in proc.stdout


def test_motion_schema_physics_constraint_and_profiles(tmp_path: Path):
    from eval.headless.core.motion import MotionController, evaluate_profile
    from eval.headless.core.scenarios import load_patterns

    # 1. mode='physics' with sine or waypoints MUST fail immediately on YAML load
    for bad_profile, extra in [
        ("sine", {"amplitude": [0.2, 0.0, 0.0], "period_s": 4.0}),
        ("waypoints", {"points": [[11.0, -6.0, 5.0]], "speed_mps": 0.1}),
    ]:
        bad_yaml = tmp_path / f"bad_physics_{bad_profile}.yaml"
        bad_yaml.write_text(
            yaml.safe_dump(
                {
                    "patterns": {
                        "bad": [
                            {
                                "slot": "obs_1",
                                "type": "box",
                                "size": [0.2, 0.2, 0.2],
                                "position": [10.9, -5.5, 5.0],
                                "motion": {"mode": "physics", "profile": bad_profile, **extra},
                            }
                        ]
                    }
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="physics"):
            load_patterns(bad_yaml)

    # 2. Valid physics linear + kinematic sine + kinematic waypoints with triggers
    good_yaml = tmp_path / "good_motion.yaml"
    good_yaml.write_text(
        yaml.safe_dump(
            {
                "patterns": {
                    "dyn": [
                        {
                            "slot": "phys_lin",
                            "type": "box",
                            "size": [0.2, 0.2, 0.2],
                            "position": [10.9, -5.5, 5.0],
                            "publish_tf": True,
                            "tf_frame": "dyn_obs_lin",
                            "motion": {
                                "mode": "physics",
                                "trigger": {"type": "time", "after_departure_s": 2.0},
                                "profile": "linear",
                                "velocity": [0.05, 0.0, 0.0],
                            },
                        },
                        {
                            "slot": "kin_sine",
                            "type": "box",
                            "size": [0.2, 0.2, 0.2],
                            "position": [10.9, -6.0, 5.0],
                            "motion": {
                                "mode": "kinematic",
                                "trigger": {"type": "distance", "within_m": 1.5},
                                "profile": "sine",
                                "amplitude": [0.2, 0.0, 0.0],
                                "period_s": 4.0,
                            },
                        },
                        {
                            "slot": "kin_wp",
                            "type": "box",
                            "size": [0.2, 0.2, 0.2],
                            "position": [10.9, -6.5, 5.0],
                            "motion": {
                                "mode": "kinematic",
                                "trigger": {"type": "immediate"},
                                "profile": "waypoints",
                                "points": [[11.1, -6.5, 5.0], [11.1, -6.3, 5.0]],
                                "speed_mps": 0.1,
                                "loop": False,
                            },
                        },
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    pats = load_patterns(good_yaml)
    specs = {o.slot: o for o in pats["dyn"]}

    assert specs["phys_lin"].publish_tf is True
    assert specs["phys_lin"].resolved_tf_frame == "dyn_obs_lin"
    assert specs["kin_sine"].publish_tf is False

    # Time trigger
    ctrl_t = MotionController(specs["phys_lin"].position, specs["phys_lin"].motion)
    pos, vel, trig = ctrl_t.evaluate(1.5)
    assert not trig and np.allclose(pos, [10.9, -5.5, 5.0]) and np.allclose(vel, [0.0, 0.0, 0.0])
    pos, vel, trig = ctrl_t.evaluate(4.0)
    assert trig and np.allclose(pos, [10.9, -5.5, 5.0])  # latched at t=4.0 -> tau=0
    pos, vel, trig = ctrl_t.evaluate(6.0)
    assert trig and np.allclose(pos, [11.0, -5.5, 5.0]) and np.allclose(vel, [0.05, 0.0, 0.0])

    # Distance trigger latches even after robot moves away
    ctrl_d = MotionController(specs["kin_sine"].position, specs["kin_sine"].motion)
    _, _, trig = ctrl_d.evaluate(0.5, robot_pos_iss=np.array([10.9, -3.0, 5.0]))
    assert not trig
    _, _, trig = ctrl_d.evaluate(1.0, robot_pos_iss=np.array([10.9, -5.0, 5.0]))
    assert trig
    pos_peak, _, trig2 = ctrl_d.evaluate(2.0, robot_pos_iss=np.array([10.9, -9.0, 5.0]))
    assert trig2 and np.allclose(pos_peak, [11.1, -6.0, 5.0], atol=1e-6)

    # Waypoints profile
    pos_mid, vel_mid = evaluate_profile(specs["kin_wp"].position, specs["kin_wp"].motion, 1.0)
    assert np.allclose(pos_mid, [11.0, -6.5, 5.0], atol=1e-6)
    assert np.allclose(vel_mid, [0.1, 0.0, 0.0], atol=1e-6)
    pos_end, vel_end = evaluate_profile(specs["kin_wp"].position, specs["kin_wp"].motion, 10.0)
    assert np.allclose(pos_end, [11.1, -6.3, 5.0], atol=1e-6)
    assert np.allclose(vel_end, [0.0, 0.0, 0.0], atol=1e-6)


def test_world_velocity_from_iss_body_with_rotation_and_angular_twist():
    from scipy.spatial.transform import Rotation

    from eval.headless.core.motion import iss_body_pose_from_world, world_velocity_from_iss_body

    # 90 deg yaw about Z
    iss_rot = Rotation.from_euler("z", np.pi / 2.0)
    q_iss = iss_rot.as_quat()
    p_iss = np.array([1.0, 2.0, 3.0])
    v_iss_lin = np.array([0.1, -0.2, 0.05])
    omega_iss = np.array([0.0, 0.0, 0.5])
    p_obs_world = np.array([3.0, 2.0, 3.0])  # r = p_obs - p_iss = [2, 0, 0]
    v_iss = np.array([1.0, 0.0, 0.0])  # R_iss @ v_iss = [0, 1, 0]

    # omega x r = [0, 0, 0.5] x [2, 0, 0] = [0, 1.0, 0]
    expected = np.array([0.0, 1.0, 0.0]) + v_iss_lin + np.array([0.0, 1.0, 0.0])
    got = world_velocity_from_iss_body(q_iss, p_iss, v_iss_lin, omega_iss, p_obs_world, v_iss)
    assert np.allclose(got, expected, atol=1e-9)

    # Round-trip world <-> iss_body pose
    p_rel, q_rel = iss_body_pose_from_world(p_iss, q_iss, p_obs_world, q_iss)
    assert np.allclose(p_rel, [0.0, -2.0, 0.0], atol=1e-9)
    assert np.allclose(q_rel, [0.0, 0.0, 0.0, 1.0], atol=1e-9)


def test_check_patterns_motion_trajectory_wall_collision(tmp_path: Path):
    pat_yaml = tmp_path / "motion_wall.yaml"
    pat_yaml.write_text(
        yaml.safe_dump(
            {
                "patterns": {
                    "hits_wall": [
                        {
                            "slot": "drifter_into_wall",
                            "type": "box",
                            "size": [0.25, 0.25, 0.25],
                            "position": [10.936, -5.5, 5.0],
                            "motion": {
                                "mode": "physics",
                                "profile": "linear",
                                "velocity": [0.25, 0.0, 0.0],  # +2.5m in 10s -> hits JEM wall
                            },
                        }
                    ],
                    "stays_safe": [
                        {
                            "slot": "gentle_sine",
                            "type": "box",
                            "size": [0.20, 0.20, 0.20],
                            "position": [10.936, -5.5, 5.0],
                            "motion": {
                                "mode": "kinematic",
                                "profile": "sine",
                                "amplitude": [0.15, 0.0, 0.0],
                                "period_s": 6.0,
                            },
                        }
                    ],
                }
            }
        ),
        encoding="utf-8",
    )

    rep_bad = check_patterns.check_pattern("hits_wall", pattern_file=pat_yaml, mesh_dir=str(tmp_path))
    assert not rep_bad.passed
    assert rep_bad.obstacles[0].wall_ok is True  # t=0 is clear
    assert rep_bad.obstacles[0].motion_wall_ok is False  # hits wall during linear horizon

    rep_ok = check_patterns.check_pattern("stays_safe", pattern_file=pat_yaml, mesh_dir=str(tmp_path))
    assert rep_ok.passed
    assert rep_ok.obstacles[0].motion_wall_ok is True
    assert rep_ok.obstacles[0].motion_wall_clearance_m is not None

    out_png = tmp_path / "motion_3view.png"
    saved = check_patterns.plot_pattern_three_view(
        "stays_safe", out_png, report=rep_ok, pattern_file=pat_yaml, mesh_dir=str(tmp_path)
    )
    assert saved.is_file() and saved.stat().st_size > 1000


def test_publish_tf_frame_collision_with_iss_location_yaml(tmp_path: Path):
    from eval.headless.core.scenarios import find_tf_frame_collisions, load_patterns

    tf_yaml = tmp_path / "tf_check.yaml"
    tf_yaml.write_text(
        yaml.safe_dump(
            {
                "patterns": {
                    "tf_collide": [
                        {
                            "slot": "obs_bad_tf",
                            "type": "box",
                            "size": [0.2, 0.2, 0.2],
                            "position": [10.936, -5.5, 5.0],
                            "publish_tf": True,
                            "tf_frame": "above_dock",  # exists in iss_location.yaml
                        }
                    ],
                    "tf_dup": [
                        {
                            "slot": "obs_a",
                            "type": "box",
                            "size": [0.2, 0.2, 0.2],
                            "position": [10.936, -5.0, 5.0],
                            "publish_tf": True,
                            "tf_frame": "custom_shared",
                        },
                        {
                            "slot": "obs_b",
                            "type": "box",
                            "size": [0.2, 0.2, 0.2],
                            "position": [10.936, -6.5, 5.0],
                            "publish_tf": True,
                            "tf_frame": "custom_shared",
                        },
                    ],
                    "tf_ok": [
                        {
                            "slot": "obs_good_tf",
                            "type": "box",
                            "size": [0.2, 0.2, 0.2],
                            "position": [10.936, -5.5, 5.0],
                            "publish_tf": True,
                            "tf_frame": "moving_target_01",
                        }
                    ],
                }
            }
        ),
        encoding="utf-8",
    )

    pats = load_patterns(tf_yaml)
    assert "obs_bad_tf" in find_tf_frame_collisions(pats["tf_collide"])
    assert "obs_b" in find_tf_frame_collisions(pats["tf_dup"])
    assert find_tf_frame_collisions(pats["tf_ok"]) == {}

    rep_bad = check_patterns.check_pattern("tf_collide", pattern_file=tf_yaml, mesh_dir=str(tmp_path))
    assert not rep_bad.passed
    assert rep_bad.obstacles[0].tf_frame_collision is not None

    rep_ok = check_patterns.check_pattern("tf_ok", pattern_file=tf_yaml, mesh_dir=str(tmp_path))
    assert rep_ok.passed
    assert rep_ok.obstacles[0].tf_frame_collision is None


def test_motion_driver_cleanup_and_sim_time_tf_and_physics_impulse():
    from types import SimpleNamespace

    from eval.gazebo.ros.motion_driver import ObstacleMotionDriver
    from eval.headless.core.motion import MotionSpec, MotionTriggerSpec
    from eval.headless.core.scenarios import ObstacleSpec

    class FakeTime:
        def __init__(self, sec: float):
            self.nanoseconds = int(sec * 1e9)

        def to_msg(self):
            sec = int(self.nanoseconds // 1_000_000_000)
            nsec = int(self.nanoseconds % 1_000_000_000)
            from builtin_interfaces.msg import Time as TimeMsg

            return TimeMsg(sec=sec, nanosec=nsec)

    class FakeClock:
        def __init__(self):
            self.t = 10.0

        def now(self):
            return FakeTime(self.t)

    class FakeTimer:
        def __init__(self, cb):
            self.cb = cb
            self.canceled = False

        def cancel(self):
            self.canceled = True

    class FakeNode:
        def __init__(self):
            self._clock = FakeClock()
            self.timers = []
            self.subs = []
            self.destroyed = []

        def get_clock(self):
            return self._clock

        def create_subscription(self, msg_type, topic, cb, qos):
            sub = SimpleNamespace(topic=topic, cb=cb)
            self.subs.append(sub)
            return sub

        def create_timer(self, period, cb):
            tm = FakeTimer(cb)
            self.timers.append(tm)
            return tm

        def destroy_timer(self, tm):
            self.destroyed.append(("timer", tm))

        def destroy_subscription(self, sub):
            self.destroyed.append(("sub", sub))

        def destroy_client(self, cli):
            self.destroyed.append(("client", cli))

    class FakeClient:
        def __init__(self):
            self.requests = []

        def call_async(self, req):
            self.requests.append(req)
            return None

    class FakeBroadcaster:
        def __init__(self):
            self.transforms = []

        def sendTransform(self, tf_msg):
            self.transforms.append(tf_msg)

    node = FakeNode()
    client = FakeClient()
    broadcaster = FakeBroadcaster()

    spec = ObstacleSpec(
        slot="box_phys",
        type="box",
        position=(10.9, -5.5, 5.0),
        size=(0.2, 0.2, 0.2),
        publish_tf=True,
        tf_frame="dyn_box_01",
        motion=MotionSpec(
            mode="physics",
            trigger=MotionTriggerSpec(type="time", after_departure_s=1.0),
            profile="linear",
            velocity=(0.1, 0.0, 0.0),
        ),
    )
    driver = ObstacleMotionDriver(
        node,
        [{"name": "vbox_0.200x0.200x0.200_t1_0", "slot": "box_phys"}],
        [spec],
        set_state_client=client,
        tf_broadcaster=broadcaster,
    )
    assert driver.active

    def _make_pose(p, q=(0.0, 0.0, 0.0, 1.0)):
        return SimpleNamespace(
            position=SimpleNamespace(x=p[0], y=p[1], z=p[2]),
            orientation=SimpleNamespace(x=q[0], y=q[1], z=q[2], w=q[3]),
        )

    def _make_twist(lin=(0.0, 0.0, 0.0), ang=(0.0, 0.0, 0.0)):
        return SimpleNamespace(
            linear=SimpleNamespace(x=lin[0], y=lin[1], z=lin[2]),
            angular=SimpleNamespace(x=ang[0], y=ang[1], z=ang[2]),
        )

    states = SimpleNamespace(
        name=["iss", "ib2", "vbox_0.200x0.200x0.200_t1_0"],
        pose=[
            _make_pose([0.0, 0.0, 0.0]),
            _make_pose([10.9, -3.5, 5.0]),
            _make_pose([10.9, -5.5, 5.0]),
        ],
        twist=[
            _make_twist(lin=[0.0, 0.0, 0.0], ang=[0.0, 0.0, 0.01]),
            _make_twist(),
            _make_twist(),
        ],
    )
    node.subs[0].cb(states)

    # Before departure: TF is published with sim time, no physics impulse yet
    driver.step()
    assert len(broadcaster.transforms) == 1
    assert broadcaster.transforms[0].header.frame_id == "iss_body"
    assert broadcaster.transforms[0].child_frame_id == "dyn_box_01"
    assert broadcaster.transforms[0].header.stamp.sec == 10
    assert len(client.requests) == 0

    # Mark departure at t=10.0, advance to t=11.2 (>= after_departure_s=1.0)
    driver.mark_departure(10.0)
    node._clock.t = 11.2
    driver.step()
    assert len(client.requests) == 1
    lin = client.requests[0].model_state.twist.linear
    # omega x r = [0, 0, 0.01] x [10.9, -5.5, 5.0] = [0.055, 0.109, 0.0]
    assert np.allclose([lin.x, lin.y, lin.z], [0.155, 0.109, 0.0], atol=1e-6)

    # Second tick does NOT re-send physics impulse
    node._clock.t = 11.5
    driver.step()
    assert len(client.requests) == 1

    # Idempotent stop() cleans up timer, subscription, client, and entries
    driver.stop()
    assert not driver.active
    assert node.timers[0].canceled is True
    assert ("timer", node.timers[0]) in node.destroyed
    assert ("sub", node.subs[0]) in node.destroyed
    assert ("client", client) in node.destroyed
    driver.stop()  # second call must be safe no-op


def test_motion_driver_rejects_tf_frame_collisions():
    from types import SimpleNamespace

    from eval.gazebo.ros.motion_driver import ObstacleMotionDriver
    from eval.headless.core.scenarios import ObstacleSpec

    dummy_node = SimpleNamespace()
    # Collision with iss_location.yaml ("above_dock")
    bad_spec = ObstacleSpec(
        slot="obs_bad",
        type="box",
        position=(10.9, -5.5, 5.0),
        size=(0.2, 0.2, 0.2),
        publish_tf=True,
        tf_frame="above_dock",
    )
    with pytest.raises(ValueError, match="TF frame collision"):
        ObstacleMotionDriver(dummy_node, [{"name": "vbox_t0_0"}], [bad_spec])

    # Duplicate tf_frame within the same pattern
    dup_a = ObstacleSpec(
        slot="obs_a",
        type="box",
        position=(10.9, -5.0, 5.0),
        size=(0.2, 0.2, 0.2),
        publish_tf=True,
        tf_frame="dup_target_frame",
    )
    dup_b = ObstacleSpec(
        slot="obs_b",
        type="box",
        position=(10.9, -6.5, 5.0),
        size=(0.2, 0.2, 0.2),
        publish_tf=True,
        tf_frame="dup_target_frame",
    )
    with pytest.raises(ValueError, match="TF frame collision"):
        ObstacleMotionDriver(
            dummy_node,
            [{"name": "vbox_t0_0"}, {"name": "vbox_t0_1"}],
            [dup_a, dup_b],
        )


def test_summary_handles_empty_world_and_control_csvs(tmp_path: Path):
    import csv

    from eval.gazebo.metrics.summary import summarize_trial
    from eval.gazebo.recording import schema

    trial_dir = tmp_path / "empty_trial"
    trial_dir.mkdir()
    (trial_dir / "trial.json").write_text(
        json.dumps(
            {
                "label": "empty_test",
                "scenario": {
                    "pattern": "none",
                    "method": "replan_minco",
                    "speed_mps": 0.15,
                    "max_depth_m": 3.0,
                    "attitude_mode": "face_travel",
                },
                "start_xyz": [10.936, -3.03, 5.0],
                "goal_xyz": [10.936, -8.33, 5.0],
                "goal_sent_sim_time": 1.0,
                "goal_reached": False,
                "spawned": [],
            }
        ),
        encoding="utf-8",
    )
    with (trial_dir / schema.CONTROL_CSV).open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(schema.CONTROL_COLUMNS)
    with (trial_dir / schema.WORLD_CSV).open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(schema.WORLD_COLUMNS)
    with (trial_dir / schema.HUMANS_CSV).open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(schema.HUMANS_COLUMNS)

    summary = summarize_trial(str(trial_dir), mesh_dir=str(tmp_path))
    assert summary["final_goal_error_m"] is None
    assert summary["goal_position_reached"] is False
    assert summary["avoidance_success"] is False
    assert summary["closest_approach"]["wall"]["distance_m"] is None


def test_aggregate_stats_filters_non_finite_values():
    from eval.gazebo.core import aggregate as agg

    st = agg._stats([1.0, float("nan"), 3.0, float("inf"), None, -float("inf")])
    assert st["n"] == 2
    assert st["mean"] == pytest.approx(2.0)
    assert st["min"] == pytest.approx(1.0)
    assert st["max"] == pytest.approx(3.0)
    assert st["values"] == [1.0, None, 3.0, None, None, None]

    st_all_nan = agg._stats([float("nan"), float("inf")])
    assert st_all_nan["n"] == 0
    assert st_all_nan["mean"] is None
    assert st_all_nan["values"] == [None, None]


def test_preflight_control_authority_row_only_passes_for_gnc():
    from eval.gazebo.ros.preflight import control_authority_row
    from sobits_intball2_gnc.common.utils.control_authority import judge_control_authority

    ok, detail = control_authority_row(judge_control_authority(True, 188.0, 0))
    assert ok and detail.startswith("gnc:")
    for node_present, rate, status in (
        (False, 188.0, 10),  # JAXA ctl_only driving
        (True, 188.0, 10),  # JAXA driving while the GNC node is held
        (False, 0.0, 0),  # nobody driving
        (True, 0.0, 0),  # node exists but nothing reaches /ctl/wrench
        (True, None, None),  # not observed
    ):
        ok, detail = control_authority_row(judge_control_authority(node_present, rate, status))
        assert not ok, (node_present, rate, status)


def test_default_start_and_goal_exist_in_iss_location_yaml():
    from pathlib import Path

    import yaml
    from eval.gazebo.core.scenario import GOAL_LOCATION, START_LOCATION

    path = Path(__file__).resolve().parents[3] / "gnc_py" / "maps" / "iss_location.yaml"
    poses = yaml.safe_load(path.read_text(encoding="utf-8"))["location_pose"]
    assert START_LOCATION in poses and GOAL_LOCATION in poses
    # eval.headless and check_patterns use the same JAXA paper coordinates.
    from eval.headless.core.scenarios import JAXA_PAPER_GOAL, JAXA_PAPER_START

    for name, xyz in ((START_LOCATION, JAXA_PAPER_START), (GOAL_LOCATION, JAXA_PAPER_GOAL)):
        t = poses[name]["translation"]
        assert [t["x"], t["y"], t["z"]] == pytest.approx(list(xyz), abs=1e-3)


def test_wrench_usage_stats_use_the_current_envelope_module():
    from eval.gazebo.metrics import wrench_usage
    from eval.gazebo.recording import schema

    n = 20
    small = {c: np.full(n, 1e-3 if c.startswith("f") else 1e-6) for c in schema.WRENCH_COLUMNS}
    stats = wrench_usage.usage_stats(small, 0, n - 1)
    assert set(stats) == {"total", "force", "torque"}
    assert 0.0 < stats["total"]["max"] < 1.0
    assert stats["total"]["saturated_fraction"] == 0.0

    huge = {c: np.full(n, 50.0) for c in schema.WRENCH_COLUMNS}
    assert wrench_usage.usage_stats(huge, 0, n - 1)["total"]["saturated_fraction"] == 1.0
    assert wrench_usage.usage_stats({}, 0, n - 1) is None


def test_preflight_look_at_target_row():
    from eval.gazebo.ros.preflight import look_at_target_row

    never = lambda _frame: False  # noqa: E731
    always = lambda _frame: True  # noqa: E731

    face = Scenario("a", "replan_rrt_star", 0.15)
    assert look_at_target_row(face, never)[0]

    fixed = Scenario(
        "a", "replan_rrt_star", 0.15, attitude_mode="look_at", look_at_pos=(11.0, -5.0, 5.0)
    )
    assert look_at_target_row(fixed, never)[0]

    missing = Scenario(
        "a", "replan_rrt_star", 0.15, attitude_mode="look_at", look_at_frame="laptop"
    )
    ok, detail = look_at_target_row(missing, never)
    assert not ok and "laptop" in detail and "--look-at-pos" in detail
    assert look_at_target_row(missing, always)[0]

    # A frame published by the pattern itself needs no TF yet (spawned per trial).
    published = Scenario(
        "look_marker", "replan_rrt_star", 0.15, attitude_mode="look_at", look_at_frame="look_target"
    )
    ok, detail = look_at_target_row(published, never)
    assert ok and "published by pattern" in detail


def test_object_obstacle_pattern_and_spawn_xml():
    pytest.importorskip("intball2_programs")
    from eval.headless.core.scenarios import ObstacleSpec
    from eval.gazebo.ros.preflight import LEFTOVER
    from eval.gazebo.ros.spawner import object_model_xml

    sc = Scenario(
        "laptop", "replan_rrt_star", 0.15, attitude_mode="look_at", look_at_frame="laptop"
    )
    laptop = next(o for o in sc.obstacles if o.slot == "laptop")
    assert laptop.type == "object" and laptop.model == "laptop" and not laptop.collision
    assert laptop.publish_tf and laptop.resolved_tf_frame == "laptop"

    xml = object_model_xml("laptop", "obj_laptop_t000", laptop.size, collision_enabled=False)
    assert 'name="obj_laptop_t000"' in xml
    assert LEFTOVER.match("obj_laptop_t000") and LEFTOVER.match("obj_ctb_1023_chk3_1")

    with pytest.raises(RuntimeError, match="no intball2_programs model template"):
        object_model_xml("no_such_model", "x", (0.1, 0.1, 0.1), False)
    with pytest.raises(ValueError, match="requires a non-empty 'model'"):
        ObstacleSpec(slot="x", type="object", position=(0, 0, 0), size=(0.1, 0.1, 0.1))


def test_object_model_xml_collision_block_only_when_enabled():
    pytest.importorskip("intball2_programs")
    from eval.gazebo.ros.spawner import object_model_xml

    off = object_model_xml("laptop", "obj_laptop_t000", (0.35, 0.25, 0.03), False)
    on = object_model_xml("laptop", "obj_laptop_t000", (0.35, 0.25, 0.03), True)
    assert "<box><size>0.35 0.25 0.03</size></box>" in on
    assert "<box><size>" not in off


def test_object_marker_follows_tf_frame_or_sits_at_the_spec_pose():
    from eval.headless.core.scenarios import ObstacleSpec
    from eval.gazebo.ros.spawner import OBJECT_MARKER_FRAME, OBJECT_MARKER_NS, object_marker

    tf_obj = ObstacleSpec(
        slot="laptop", type="object", model="laptop", size=(0.35, 0.25, 0.03),
        position=(11.5, -4.5, 5.5), publish_tf=True, tf_frame="laptop",
    )
    m = object_marker(tf_obj, 3)
    assert (m.ns, m.id, m.header.frame_id) == (OBJECT_MARKER_NS, 3, "laptop")
    assert m.frame_locked and m.pose.orientation.w == 1.0 and m.pose.position.x == 0.0
    assert (m.scale.x, m.scale.y, m.scale.z) == (0.35, 0.25, 0.03)

    fixed = ObstacleSpec(
        slot="cube", type="object", model="laptop", size=(0.1, 0.1, 0.1),
        position=(11.5, -4.5, 5.5), rotation_rpy=(0.0, 0.0, 1.5707963),
    )
    m = object_marker(fixed, 0)
    assert m.header.frame_id == OBJECT_MARKER_FRAME
    assert (m.pose.position.x, m.pose.position.y, m.pose.position.z) == (11.5, -4.5, 5.5)
    assert abs(m.pose.orientation.z - 0.7071) < 1e-3 and abs(m.pose.orientation.w - 0.7071) < 1e-3


def test_compose_pose_applies_the_mount_offset_in_the_body_frame():
    from scipy.spatial.transform import Rotation
    from eval.gazebo.ros.tf_cache import compose_pose

    # Body yawed 90 deg at (1, 2, 3); camera mounted 0.1 m ahead (+x) and pitched 10 deg.
    body_q = Rotation.from_euler("z", 90.0, degrees=True).as_quat()
    mount_q = Rotation.from_euler("y", 10.0, degrees=True).as_quat()
    pos, quat = compose_pose([1.0, 2.0, 3.0], body_q, [0.1, 0.0, 0.0], mount_q)
    assert pos == pytest.approx([1.0, 2.1, 3.0], abs=1e-9)  # +x of the body is +y of the world
    expect = Rotation.from_euler("z", 90.0, degrees=True) * Rotation.from_euler("y", 10.0, degrees=True)
    assert (Rotation.from_quat(quat).inv() * expect).magnitude() < 1e-9


def test_face_travel_heading_tracking_errors_and_aggregate():
    from eval.gazebo.metrics.tracking import heading_tracking_errors

    # Stationary first 3 samples, then moving +X at 0.2 m/s (camera +X aligned -> 0 deg),
    # then yawed 90 deg about +Z while still moving +X (90 deg heading error).
    t = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5], dtype=float)
    x = np.array([0.0, 0.0, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5], dtype=float)
    y = np.zeros_like(x)
    z = np.zeros_like(x)
    n = len(t)
    qx = np.zeros(n)
    qy = np.zeros(n)
    qz = np.zeros(n)
    qw = np.ones(n)
    # Last 2 samples yawed 90 deg
    qz[-2:] = np.sin(np.pi / 4.0)
    qw[-2:] = np.cos(np.pi / 4.0)

    control = {"sim_time": t, "x": x, "y": y, "z": z, "qx": qx, "qy": qy, "qz": qz, "qw": qw}
    # Mask excludes transition sample index 2; samples 3,4,5 are 0 deg and 6,7 are 90 deg
    mask = np.array([True, True, False, True, True, True, True, True], dtype=bool)
    res = heading_tracking_errors(control, mask=mask, forward_axis=(1.0, 0.0, 0.0))
    expected_rms = float(np.sqrt(np.mean(np.array([0.0, 0.0, 0.0, 90.0, 90.0]) ** 2)))
    assert res["heading_err_rms_deg"] == pytest.approx(expected_rms, abs=1e-6)
    assert res["heading_err_max_deg"] == pytest.approx(90.0, abs=1e-6)

    # All-stopped -> None
    control_stop = {**control, "x": np.zeros_like(x)}
    res_stop = heading_tracking_errors(control_stop, mask=np.ones(n, dtype=bool))
    assert res_stop["heading_err_rms_deg"] is None
    assert res_stop["heading_err_max_deg"] is None

    # Aggregate metric extractors
    fake_summary = {"tracking": {"heading_err_rms_deg": 12.5, "heading_err_max_deg": 45.0}}
    assert agg.METRICS["heading_err_rms_deg"](fake_summary) == pytest.approx(12.5)
    assert agg.METRICS["heading_err_max_deg"](fake_summary) == pytest.approx(45.0)


def test_default_out_dir_points_to_eval_gazebo_results():
    from eval.gazebo.run_trial import default_out_dir

    assert Path(default_out_dir()) == REPO_ROOT / "eval" / "gazebo" / "results"


def test_trial_setup_static_phase1a_guard(monkeypatch):
    import types
    from unittest import mock

    if "eval.gazebo.ros.params" not in sys.modules:
        stub_params = types.ModuleType("eval.gazebo.ros.params")
        stub_params.get_parameter = lambda *a, **kw: None
        stub_params.set_parameters = lambda *a, **kw: None
        monkeypatch.setitem(sys.modules, "eval.gazebo.ros.params", stub_params)
    from eval.gazebo.ros import trial_setup

    sc_x = Scenario("a", "replan_space_gcopter", 0.15)
    sc_v1 = Scenario("a", "replan_gcopter", 0.15)

    # Default node (Phase 1A OFF) accepts replan_gcopter, rejects replan_space_gcopter
    stored_off = {
        (trial_setup.GUIDANCE_NODE, "guidance.esdf_startup_load"): False,
        (trial_setup.GUIDANCE_NODE, "guidance.obstacle_grid_separate_inflation"): False,
        (trial_setup.GUIDANCE_NODE, "guidance.depth.wall_gate_enabled"): False,
        (trial_setup.GUIDANCE_NODE, "guidance.depth.init_unknown"): False,
        (trial_setup.GUIDANCE_NODE, "guidance.depth.ttl_s"): 0.0,
        (trial_setup.GUIDANCE_NODE, "guidance.depth.max_range"): 3.0,
        (trial_setup.CONTROL_NODE, trial_setup.OPTIMAL_ALLOC_PARAM): False,
    }

    def fake_set(node, target, values):
        for k, v in values.items():
            stored_off[(target, k)] = v

    def fake_get(node, target, name):
        return stored_off[(target, name)]

    with mock.patch.object(trial_setup, "set_parameters", side_effect=fake_set), mock.patch.object(
        trial_setup, "get_parameter", side_effect=fake_get
    ):
        applied = trial_setup.apply_method(object(), sc_v1, v1_baseline=True)
        assert applied["guidance.esdf_startup_load"] is False
        with pytest.raises(RuntimeError, match="static Phase 1A parameter mismatch"):
            trial_setup.apply_method(object(), sc_x)


def test_aggregate_human_closest_m_filters_none_and_non_finite():
    fn = agg.METRICS["human_closest_m"]
    assert fn({"closest_approach": {"wall": {"distance_m": 0.1}, "h1": {"distance_m": None}}}) is None
    assert (
        fn(
            {
                "closest_approach": {
                    "wall": {"distance_m": 0.05},
                    "h1": {"distance_m": None},
                    "h2": {"distance_m": float("nan")},
                    "h3": {"distance_m": float("inf")},
                    "h4": {"distance_m": True},
                    "h5": {"distance_m": 0.42},
                    "h6": {"distance_m": 0.75},
                }
            }
        )
        == pytest.approx(0.42)
    )
    assert fn({"closest_approach": {"h1": {"distance_m": float("nan")}}}) is None
    assert fn({"closest_approach": None}) is None


def test_speed_limit_exceeded_uses_tolerance_limit():
    from eval.gazebo.metrics import summary as summary_mod

    target = 0.20
    # 0.20 < 0.208 <= 1.05 * 0.20 (0.21): time_over_s == 0.0 -> exceeded must be False
    truth_within = {
        "sim_time": np.array([0.0, 1.0, 2.0]),
        "x": np.array([0.0, 0.208, 0.208]),
        "y": np.array([0.0, 0.0, 0.0]),
        "z": np.array([0.0, 0.0, 0.0]),
    }
    res_within = summary_mod._speed_limit(truth_within, {"scenario": {"speed_mps": target}}, 0, 2)
    assert res_within["limit_mps"] == pytest.approx(1.05 * target)
    assert res_within["time_over_s"] == pytest.approx(0.0)
    assert res_within["exceeded"] is False

    # 0.22 > 1.05 * 0.20 (0.21): exceeded must be True and time_over_s > 0
    truth_over = {
        "sim_time": np.array([0.0, 1.0, 2.0]),
        "x": np.array([0.0, 0.22, 0.22]),
        "y": np.array([0.0, 0.0, 0.0]),
        "z": np.array([0.0, 0.0, 0.0]),
    }
    res_over = summary_mod._speed_limit(truth_over, {"scenario": {"speed_mps": target}}, 0, 2)
    assert res_over["limit_mps"] == pytest.approx(1.05 * target)
    assert res_over["time_over_s"] > 0.0
    assert res_over["exceeded"] is True


def test_da3_depth_source_downstream_wiring(monkeypatch):
    import datetime as dt
    import types
    from eval.gazebo import run_trial

    if "eval.gazebo.ros.params" not in sys.modules:
        stub_params = types.ModuleType("eval.gazebo.ros.params")
        stub_params.get_parameter = lambda *a, **kw: None
        stub_params.set_parameters = lambda *a, **kw: None
        monkeypatch.setitem(sys.modules, "eval.gazebo.ros.params", stub_params)
    from eval.gazebo.ros import preflight, trial_setup

    assert trial_setup.DEPTH_SOURCE_NODES["da3"] == {
        "topic": "/depth/depth_raw",
        "node": "/depth_node",
        "max_param": "clipping_max",
    }
    assert trial_setup.depth_topic("da3") == "/depth/depth_raw"
    assert preflight.DEPTH_NODE_NAMES["da3"] == "depth_node"

    sc_da3 = Scenario("a", "replan_space_gcopter", 0.15, max_depth_m=2.5, depth_source="da3")
    assert sc_da3.label.endswith("_dda3")
    assert "_dda3" in run_trial.run_dir_name(
        dt.datetime(2026, 12, 18, 1, 0, 0),
        ["a"],
        ["replan_space_gcopter"],
        [0.15],
        2.5,
        1,
        depth_source="da3",
    )
    assert " depth=da3" in agg.condition_label(
        {
            "pattern": "a",
            "method": "replan_space_gcopter",
            "envelope": None,
            "speed_mps": 0.15,
            "max_depth_m": 2.5,
            "depth_source": "da3",
        }
    )

    sc_stereo = Scenario("a", "replan_space_gcopter", 0.15, max_depth_m=2.5, depth_source="stereo")
    assert sc_stereo.look_at_camera == "stereo"
    assert sc_stereo.label.endswith("_dstereo_cstereo")
    sc_stereo_main = Scenario(
        "a", "replan_space_gcopter", 0.15, max_depth_m=2.5, depth_source="stereo", look_at_camera="main"
    )
    assert sc_stereo_main.look_at_camera == "main"
    assert sc_stereo_main.label.endswith("_dstereo")
    sc_virtual = Scenario("a", "replan_space_gcopter", 0.15, max_depth_m=2.5, depth_source="virtual")
    assert "_dvirtual" not in sc_virtual.label and "_dstereo" not in sc_virtual.label


def test_da3_stereo_depth_source_wiring_and_stereo_max_range(monkeypatch, tmp_path):
    import datetime as dt
    import json
    import types
    from eval.gazebo import run_trial
    from eval.gazebo.core import scenario as scenario_mod

    assert scenario_mod.DEPTH_SOURCES == ("virtual", "stereo", "da3", "da3_stereo", "stereo_da3")
    assert scenario_mod.AUX_STEREO_MAX_DEPTH_M == pytest.approx(2.0)
    assert scenario_mod.AUX_DA3_MAX_DEPTH_M == pytest.approx(2.5)
    assert scenario_mod.DEFAULT_MAX_DEPTH_BY_SOURCE == {
        "virtual": 2.5,
        "stereo": 2.0,
        "da3": 2.5,
        "da3_stereo": 2.5,
        "stereo_da3": 2.0,
    }

    if "eval.gazebo.ros.params" not in sys.modules:
        stub_params = types.ModuleType("eval.gazebo.ros.params")
        stub_params.get_parameter = lambda *a, **kw: None
        stub_params.set_parameters = lambda *a, **kw: None
        monkeypatch.setitem(sys.modules, "eval.gazebo.ros.params", stub_params)
    from eval.gazebo.ros import preflight, trial_setup

    assert trial_setup.DEPTH_SOURCE_NODES["da3_stereo"]["topic"] == "/depth/depth_raw"
    assert trial_setup.DEPTH_SOURCE_NODES["da3_stereo"]["aux_topic"] == "/stereo/depth"
    assert trial_setup.DEPTH_SOURCE_NODES["da3_stereo"]["aux_node"] == "/stereo_node"
    assert trial_setup.DEPTH_SOURCE_NODES["da3_stereo"]["aux_max_param"] == "depth.max_depth_m"
    assert trial_setup.depth_topic("da3_stereo") == "/depth/depth_raw"
    assert trial_setup.depth_topics("da3_stereo") == ("/depth/depth_raw", "/stereo/depth")
    assert trial_setup.depth_topics("da3") == ("/depth/depth_raw",)
    assert trial_setup.depth_topics("stereo") == ("/stereo/depth",)

    assert preflight.DEPTH_NODE_NAMES["da3_stereo"] == ("depth_node", "stereo_node")
    assert preflight.required_depth_nodes("da3_stereo") == ("depth_node", "stereo_node")
    assert preflight.required_depth_nodes("da3") == ("depth_node",)

    sc_dual = Scenario("a", "replan_space_gcopter", 0.15, max_depth_m=2.5, depth_source="da3_stereo")
    assert sc_dual.label.endswith("_dda3_stereo")
    assert "_dda3_stereo" in run_trial.run_dir_name(
        dt.datetime(2026, 12, 18, 1, 0, 0),
        ["a"],
        ["replan_space_gcopter"],
        [0.15],
        2.5,
        1,
        depth_source="da3_stereo",
    )
    assert " depth=da3_stereo" in agg.condition_label(
        {
            "pattern": "a",
            "method": "replan_space_gcopter",
            "envelope": None,
            "speed_mps": 0.15,
            "max_depth_m": 2.5,
            "depth_source": "da3_stereo",
        }
    )

    # Stereo single-sensor static Phase 1A check expects 2.0 m and rejects 2.5 m
    sc_stereo = Scenario("a", "replan_space_gcopter", 0.15, max_depth_m=2.0, depth_source="stereo")
    stereo_params_ok = {
        "guidance.esdf_startup_load": True,
        "guidance.obstacle_grid_separate_inflation": True,
        "guidance.depth.wall_gate_enabled": True,
        "guidance.depth.init_unknown": True,
        "guidance.depth.ttl_s": 4.5,
        "guidance.depth.max_range": 2.0,
    }
    monkeypatch.setattr(trial_setup, "get_parameter", lambda _n, _t, k: stereo_params_ok[k])
    rb = trial_setup.check_static_phase1a_params(object(), sc_stereo)
    assert rb["guidance.depth.max_range"] == pytest.approx(2.0)

    stereo_params_bad = dict(stereo_params_ok, **{"guidance.depth.max_range": 2.5})
    monkeypatch.setattr(trial_setup, "get_parameter", lambda _n, _t, k: stereo_params_bad[k])
    with pytest.raises(RuntimeError, match="guidance.depth.max_range"):
        trial_setup.check_static_phase1a_params(object(), sc_stereo)

    # Dual-sensor live_depth_ranges, check_depth, check_guidance_depth_topic, check_da3_pointcloud_disabled
    extra_ok = json.dumps([
        {
            "name": "stereo_aux",
            "topic": "/stereo/depth",
            "profile": "stereo",
            "role": "auxiliary",
            "max_range": 2.0,
        }
    ])
    dual_params = {
        ("/depth_node", "clipping_max"): 2.5,
        ("/depth_node", "publish_cloud_input"): False,
        ("/stereo_node", "depth.max_depth_m"): 2.0,
        ("/guidance_node", "guidance.depth.max_range"): 2.5,
        ("/guidance_node", "guidance.depth.topic"): "/depth/depth_raw",
        ("/guidance_node", "guidance.depth.extra_sources"): extra_ok,
    }
    monkeypatch.setattr(trial_setup, "get_parameter", lambda _n, node_name, k: dual_params[(node_name, k)])

    assert trial_setup.live_depth_ranges(object(), "da3_stereo") == {
        "da3": pytest.approx(2.5),
        "stereo": pytest.approx(2.0),
        "guidance": pytest.approx(2.5),
    }
    assert trial_setup.check_depth(object(), sc_dual)["stereo"] == pytest.approx(2.0)
    assert trial_setup.check_guidance_depth_topic(object(), sc_dual) == "/depth/depth_raw"
    assert trial_setup.check_da3_pointcloud_disabled(object(), sc_dual) is True

    # Mismatched auxiliary stereo max_depth_m fails check_depth
    dual_params[("/stereo_node", "depth.max_depth_m")] = 2.5
    with pytest.raises(RuntimeError, match="stereo"):
        trial_setup.check_depth(object(), sc_dual)
    dual_params[("/stereo_node", "depth.max_depth_m")] = 2.0

    # Missing or wrong extra_sources fails check_guidance_depth_topic with publish_cloud_input:=false hint
    dual_params[("/guidance_node", "guidance.depth.extra_sources")] = ""
    with pytest.raises(RuntimeError, match="publish_cloud_input:=false"):
        trial_setup.check_guidance_depth_topic(object(), sc_dual)

    # publish_cloud_input=True fails check_da3_pointcloud_disabled
    dual_params[("/depth_node", "publish_cloud_input")] = True
    with pytest.raises(RuntimeError, match="publish_cloud_input:=false"):
        trial_setup.check_da3_pointcloud_disabled(object(), sc_dual)

    # run_trial.run_one waits on both topics for da3_stereo
    waited_topics = []

    class _FakeMotionDriver:
        def __init__(self, *_a):
            pass

        def mark_departure(self, _t):
            pass

        def stop(self):
            pass

    class _FakeRecorder:
        def __init__(self, *_a, **_kw):
            self.reference_route = []
            self.log_path = None

        def stop(self):
            pass

    class _FakeSpawner:
        def spawn(self, *_a, **_kw):
            return []

        def delete(self, *_a):
            pass

    class _FakeNode:
        def get_clock(self):
            return types.SimpleNamespace(now=lambda: types.SimpleNamespace(nanoseconds=1_000_000_000))

    fake_goal_client = types.ModuleType("eval.gazebo.ros.goal_client")
    fake_goal_client.location_xyz = lambda _n, _g: ([2.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
    fake_trial_setup_mod = types.ModuleType("eval.gazebo.ros.trial_setup")
    fake_trial_setup_mod.apply_method = lambda _n, _s: {}
    fake_trial_setup_mod.check_depth = lambda _n, _s: {"da3": 2.5, "stereo": 2.0, "guidance": 2.5}
    fake_trial_setup_mod.depth_topic = trial_setup.depth_topic
    fake_trial_setup_mod.depth_topics = trial_setup.depth_topics
    fake_motion_driver_mod = types.ModuleType("eval.gazebo.ros.motion_driver")
    fake_motion_driver_mod.ObstacleMotionDriver = _FakeMotionDriver
    fake_recorder_mod = types.ModuleType("eval.gazebo.ros.recorder")
    fake_recorder_mod.TrialRecorder = _FakeRecorder
    fake_spawner_mod = types.ModuleType("eval.gazebo.ros.spawner")
    fake_spawner_mod.spin_until = lambda _n, _s, _fn: True
    fake_ros_pkg = types.ModuleType("eval.gazebo.ros")
    fake_ros_pkg.goal_client = fake_goal_client
    fake_ros_pkg.trial_setup = fake_trial_setup_mod

    monkeypatch.setitem(sys.modules, "eval.gazebo.ros", fake_ros_pkg)
    monkeypatch.setitem(sys.modules, "eval.gazebo.ros.goal_client", fake_goal_client)
    monkeypatch.setitem(sys.modules, "eval.gazebo.ros.trial_setup", fake_trial_setup_mod)
    monkeypatch.setitem(sys.modules, "eval.gazebo.ros.motion_driver", fake_motion_driver_mod)
    monkeypatch.setitem(sys.modules, "eval.gazebo.ros.recorder", fake_recorder_mod)
    monkeypatch.setitem(sys.modules, "eval.gazebo.ros.spawner", fake_spawner_mod)
    monkeypatch.setattr(
        run_trial,
        "_return_to_start",
        lambda _n, _s: (np.zeros(3), {"position_m": 0.0, "attitude_deg": 0.0}),
    )
    monkeypatch.setattr(run_trial, "_wait_for_depth", lambda _n, topic: waited_topics.append(topic))
    monkeypatch.setattr(run_trial, "_send_goal_with_reason", lambda *_a, **_kw: (True, 1, None))
    monkeypatch.setattr(run_trial, "summarize_trial", lambda _d: {"goal_reached": True})
    monkeypatch.setattr(run_trial, "plot_trial", lambda *_a: None)

    run_trial.run_one(
        _FakeNode(),
        _FakeSpawner(),
        sc_dual,
        str(tmp_path / "trial_000"),
        300.0,
        0.0,
        None,
    )
    assert waited_topics == ["/depth/depth_raw", "/stereo/depth"]


def test_look_at_camera_auto_resolution_by_depth_source():
    """--look-at-camera defaults to 'stereo' for depth_source=='stereo' and 'main' otherwise."""
    import datetime as dt
    from eval.gazebo import run_trial
    from eval.gazebo.core.scenario import default_look_at_camera

    assert default_look_at_camera("stereo") == "stereo"
    assert default_look_at_camera("virtual") == "main"
    assert default_look_at_camera("da3") == "main"
    assert default_look_at_camera("da3_stereo") == "main"
    assert default_look_at_camera("stereo_da3") == "stereo"

    assert Scenario("a", "replan_space_gcopter", 0.15, depth_source="stereo").look_at_camera == "stereo"
    assert Scenario("a", "replan_space_gcopter", 0.15, depth_source="virtual").look_at_camera == "main"
    assert Scenario("a", "replan_space_gcopter", 0.15, depth_source="da3").look_at_camera == "main"
    assert Scenario("a", "replan_space_gcopter", 0.15, depth_source="da3_stereo").look_at_camera == "main"
    assert Scenario("a", "replan_space_gcopter", 0.15, depth_source="stereo_da3").look_at_camera == "stereo"
    assert (
        Scenario("a", "replan_space_gcopter", 0.15, depth_source="stereo", look_at_camera="main").look_at_camera
        == "main"
    )
    assert (
        Scenario("a", "replan_space_gcopter", 0.15, depth_source="da3", look_at_camera="stereo").look_at_camera
        == "stereo"
    )

    parser = run_trial.build_parser()
    args_stereo = parser.parse_args(["--pattern", "a", "--method", "replan_space_gcopter", "--depth-source", "stereo"])
    assert args_stereo.look_at_camera is None
    args_explicit = parser.parse_args(
        ["--pattern", "a", "--method", "replan_space_gcopter", "--depth-source", "stereo", "--look-at-camera", "main"]
    )
    assert args_explicit.look_at_camera == "main"

    built_stereo = run_trial.build_scenarios(["a"], ["replan_space_gcopter"], [0.15], 2.0, depth_source="stereo")
    assert len(built_stereo) == 1 and built_stereo[0].look_at_camera == "stereo"
    built_da3 = run_trial.build_scenarios(["a"], ["replan_space_gcopter"], [0.15], 2.5, depth_source="da3")
    assert len(built_da3) == 1 and built_da3[0].look_at_camera == "main"
    built_dual = run_trial.build_scenarios(["a"], ["replan_space_gcopter"], [0.15], 2.5, depth_source="da3_stereo")
    assert len(built_dual) == 1 and built_dual[0].look_at_camera == "main"
    built_stereo_da3 = run_trial.build_scenarios(["a"], ["replan_space_gcopter"], [0.15], 2.0, depth_source="stereo_da3")
    assert len(built_stereo_da3) == 1 and built_stereo_da3[0].look_at_camera == "stereo"
    built_override = run_trial.build_scenarios(
        ["a"], ["replan_space_gcopter"], [0.15], 2.0, depth_source="stereo", look_at_camera="main"
    )
    assert built_override[0].look_at_camera == "main"

    now = dt.datetime(2026, 12, 18, 12, 0, 0)
    assert "_dstereo_cstereo" in run_trial.run_dir_name(
        now, ["a"], ["replan_space_gcopter"], [0.15], 2.0, 1, depth_source="stereo"
    )
    assert "_cstereo" not in run_trial.run_dir_name(
        now, ["a"], ["replan_space_gcopter"], [0.15], 2.0, 1, depth_source="stereo", look_at_camera="main"
    )
    assert "_cstereo" not in run_trial.run_dir_name(
        now, ["a"], ["replan_space_gcopter"], [0.15], 2.5, 1, depth_source="da3"
    )
    assert "_cstereo" not in run_trial.run_dir_name(
        now, ["a"], ["replan_space_gcopter"], [0.15], 2.5, 1, depth_source="da3_stereo"
    )
    assert "_dstereo_da3_cstereo" in run_trial.run_dir_name(
        now, ["a"], ["replan_space_gcopter"], [0.15], 2.0, 1, depth_source="stereo_da3"
    )


def test_stereo_da3_depth_source_wiring_and_aux_da3_max_range(monkeypatch):
    import json
    import types
    from eval.gazebo.core import scenario as scenario_mod

    assert scenario_mod.AUX_DA3_MAX_DEPTH_M == pytest.approx(2.5)
    assert scenario_mod.DEFAULT_MAX_DEPTH_BY_SOURCE["stereo_da3"] == pytest.approx(2.0)
    assert scenario_mod.default_look_at_camera("stereo_da3") == "stereo"

    if "eval.gazebo.ros.params" not in sys.modules:
        stub_params = types.ModuleType("eval.gazebo.ros.params")
        stub_params.get_parameter = lambda *a, **kw: None
        stub_params.set_parameters = lambda *a, **kw: None
        monkeypatch.setitem(sys.modules, "eval.gazebo.ros.params", stub_params)
    from eval.gazebo.ros import preflight, trial_setup

    cfg = trial_setup.DEPTH_SOURCE_NODES["stereo_da3"]
    assert cfg["topic"] == "/stereo/depth"
    assert cfg["node"] == "/stereo_node"
    assert cfg["max_param"] == "depth.max_depth_m"
    assert cfg["publish_cloud_input"] is False
    assert cfg["aux_topic"] == "/depth/depth_raw"
    assert cfg["aux_node"] == "/depth_node"
    assert cfg["aux_max_param"] == "clipping_max"
    assert cfg["aux_max_depth_m"] == pytest.approx(2.5)

    assert trial_setup.depth_topic("stereo_da3") == "/stereo/depth"
    assert trial_setup.depth_topics("stereo_da3") == ("/stereo/depth", "/depth/depth_raw")
    assert preflight.DEPTH_NODE_NAMES["stereo_da3"] == ("stereo_node", "depth_node")
    assert preflight.required_depth_nodes("stereo_da3") == ("stereo_node", "depth_node")

    sc_dual = Scenario("a", "replan_space_gcopter_wls", 0.15, max_depth_m=2.0, depth_source="stereo_da3")
    assert sc_dual.look_at_camera == "stereo"
    assert sc_dual.label.endswith("_dstereo_da3_cstereo")

    extra_ok = json.dumps([
        {
            "name": "da3",
            "topic": "/depth/depth_raw",
            "profile": "da3",
            "role": "auxiliary",
            "max_range": 2.5,
        }
    ])
    dual_params = {
        ("/stereo_node", "depth.max_depth_m"): 2.0,
        ("/depth_node", "clipping_max"): 2.5,
        ("/depth_node", "publish_cloud_input"): False,
        ("/guidance_node", "guidance.depth.max_range"): 2.0,
        ("/guidance_node", "guidance.depth.topic"): "/stereo/depth",
        ("/guidance_node", "guidance.depth.extra_sources"): extra_ok,
        ("/guidance_node", "guidance.esdf_startup_load"): True,
        ("/guidance_node", "guidance.obstacle_grid_separate_inflation"): True,
        ("/guidance_node", "guidance.depth.wall_gate_enabled"): True,
        ("/guidance_node", "guidance.depth.init_unknown"): True,
        ("/guidance_node", "guidance.depth.ttl_s"): 10.0,
    }
    monkeypatch.setattr(trial_setup, "get_parameter", lambda _n, node_name, k: dual_params[(node_name, k)])

    assert trial_setup.live_depth_ranges(object(), "stereo_da3") == {
        "stereo": pytest.approx(2.0),
        "da3": pytest.approx(2.5),
        "guidance": pytest.approx(2.0),
    }
    assert trial_setup.check_depth(object(), sc_dual)["da3"] == pytest.approx(2.5)
    assert trial_setup.check_guidance_depth_topic(object(), sc_dual) == "/stereo/depth"
    assert trial_setup.check_da3_pointcloud_disabled(object(), sc_dual) is True
    assert trial_setup.check_static_phase1a_params(object(), sc_dual)["guidance.depth.max_range"] == pytest.approx(2.0)

    dual_params[("/depth_node", "clipping_max")] = 2.0
    with pytest.raises(RuntimeError, match="da3"):
        trial_setup.check_depth(object(), sc_dual)
    dual_params[("/depth_node", "clipping_max")] = 2.5

    dual_params[("/guidance_node", "guidance.depth.extra_sources")] = ""
    with pytest.raises(RuntimeError, match="publish_cloud_input:=false"):
        trial_setup.check_guidance_depth_topic(object(), sc_dual)
    dual_params[("/guidance_node", "guidance.depth.extra_sources")] = extra_ok

    dual_params[("/depth_node", "publish_cloud_input")] = True
    with pytest.raises(RuntimeError, match="publish_cloud_input:=false"):
        trial_setup.check_da3_pointcloud_disabled(object(), sc_dual)
