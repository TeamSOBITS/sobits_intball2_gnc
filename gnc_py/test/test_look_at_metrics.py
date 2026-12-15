"""Unit tests for ROS-independent look_at evaluation metrics and CLI defaults."""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from sobits_intball2_gnc.guidance.evaluation import (
    CAMERA_LINK_FORWARD_AXIS,
    CAMERA_LINK_FRAMES,
    DEFAULT_HALF_FOV_DEG,
    SnapshotTrigger,
    compute_pointing_error_deg,
    evaluate_look_at,
    resolve_camera_link_frame,
)


def _quat_from_axis_angle(axis, angle_deg):
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    half = math.radians(angle_deg) * 0.5
    s = math.sin(half)
    return np.array([axis[0] * s, axis[1] * s, axis[2] * s, math.cos(half)], dtype=np.float64)


def _load_move_to_full_analysis_module():
    script_path = (
        Path(__file__).resolve().parents[1]
        / "tools"
        / "gazebo"
        / "move_to_full_analysis.py"
    )
    spec = importlib.util.spec_from_file_location("move_to_full_analysis", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestCameraFrameResolution:
    def test_main_and_stereo_frames(self):
        assert CAMERA_LINK_FRAMES == {"main": "cameraF_link", "stereo": "cameraL_link"}
        assert resolve_camera_link_frame("main") == "cameraF_link"
        assert resolve_camera_link_frame("stereo") == "cameraL_link"
        assert DEFAULT_HALF_FOV_DEG == pytest.approx(40.0)
        assert CAMERA_LINK_FORWARD_AXIS == (1.0, 0.0, 0.0)

    def test_unknown_camera_raises(self):
        with pytest.raises(ValueError, match="Unknown camera"):
            resolve_camera_link_frame("rear")


class TestPointingErrorGeometry:
    def test_cardinal_angles_identity_orientation(self):
        cam_pos = np.array([0.0, 0.0, 0.0])
        q_id = np.array([0.0, 0.0, 0.0, 1.0])

        assert compute_pointing_error_deg(cam_pos, q_id, [2.0, 0.0, 0.0]) == pytest.approx(
            0.0, abs=1e-9
        )
        assert compute_pointing_error_deg(cam_pos, q_id, [0.0, 2.0, 0.0]) == pytest.approx(
            90.0, abs=1e-9
        )
        assert compute_pointing_error_deg(cam_pos, q_id, [-2.0, 0.0, 0.0]) == pytest.approx(
            180.0, abs=1e-9
        )

    def test_boundary_40_deg(self):
        cam_pos = np.array([0.0, 0.0, 0.0])
        q_id = np.array([0.0, 0.0, 0.0, 1.0])
        rad40 = math.radians(40.0)
        target = np.array([math.cos(rad40), math.sin(rad40), 0.0])
        err = compute_pointing_error_deg(cam_pos, q_id, target)
        assert err == pytest.approx(40.0, abs=1e-9)

    def test_rotated_quaternion(self):
        # Camera rotated +90 deg around Z -> +X forward points along +Y
        cam_pos = np.array([1.0, 2.0, 3.0])
        q_yaw90 = _quat_from_axis_angle([0.0, 0.0, 1.0], 90.0)
        target_front = cam_pos + np.array([0.0, 5.0, 0.0])
        target_right = cam_pos + np.array([5.0, 0.0, 0.0])
        assert compute_pointing_error_deg(cam_pos, q_yaw90, target_front) == pytest.approx(
            0.0, abs=1e-9
        )
        assert compute_pointing_error_deg(cam_pos, q_yaw90, target_right) == pytest.approx(
            90.0, abs=1e-9
        )

    def test_zero_distance_and_nan_return_nan_without_raising(self):
        q_id = np.array([0.0, 0.0, 0.0, 1.0])
        assert math.isnan(compute_pointing_error_deg([1.0, 2.0, 3.0], q_id, [1.0, 2.0, 3.0]))
        assert math.isnan(compute_pointing_error_deg([1.0, math.nan, 0.0], q_id, [2.0, 0.0, 0.0]))
        assert math.isnan(compute_pointing_error_deg([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0]))

        batch = compute_pointing_error_deg(
            np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]]),
            np.array([q_id, q_id, q_id]),
            np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 1.0], [np.nan, 0.0, 0.0]]),
        )
        assert batch.shape == (3,)
        assert batch[0] == pytest.approx(0.0, abs=1e-9)
        assert math.isnan(batch[1])
        assert math.isnan(batch[2])


class TestEvaluateLookAt:
    def test_moving_target_tracking(self):
        t = np.linspace(0.0, 4.0, 9)
        # Camera moves along +X while looking at a target moving in parallel at +Y=2.0
        cam_pos = np.column_stack([t * 0.5, np.zeros_like(t), np.zeros_like(t)])
        target_pos = np.column_stack([t * 0.5, np.full_like(t, 2.0), np.zeros_like(t)])
        q_yaw90 = _quat_from_axis_angle([0.0, 0.0, 1.0], 90.0)
        cam_quat = np.tile(q_yaw90, (len(t), 1))

        res = evaluate_look_at(
            t,
            cam_pos,
            cam_quat,
            target_pos,
            camera="stereo",
            target_frame="moving_target",
        )
        summary = res["summary"]
        assert summary["camera"] == "stereo"
        assert summary["target_frame"] == "moving_target"
        assert summary["total_samples"] == len(t)
        assert summary["valid_samples"] == len(t)
        assert summary["theta_err_mean_deg"] == pytest.approx(0.0, abs=1e-9)
        assert summary["theta_err_max_deg"] == pytest.approx(0.0, abs=1e-9)
        assert summary["fov_ratio"] == pytest.approx(100.0)
        assert summary["fov_drop_count"] == 0
        assert np.all(res["in_fov"] == 1)
        assert np.all(res["target_valid"] == 1)

    def test_tf_missing_and_nan_excluded_from_stats(self):
        t = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        cam_pos = np.zeros((5, 3))
        cam_quat = np.tile([0.0, 0.0, 0.0, 1.0], (5, 1))
        # Angles: 0 deg, 90 deg (invalid via target_valid=0), 40 deg, NaN, 50 deg
        rad40 = math.radians(40.0)
        rad50 = math.radians(50.0)
        target_pos = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [math.cos(rad40), math.sin(rad40), 0.0],
                [np.nan, 0.0, 0.0],
                [math.cos(rad50), math.sin(rad50), 0.0],
            ]
        )
        target_valid = np.array([1, 0, 1, 1, 1], dtype=np.int8)

        res = evaluate_look_at(
            t,
            cam_pos,
            cam_quat,
            target_pos,
            target_valid=target_valid,
            half_fov_deg=40.0,
        )
        summary = res["summary"]
        assert summary["total_samples"] == 5
        assert summary["valid_samples"] == 3
        assert summary["theta_err_mean_deg"] == pytest.approx(30.0, abs=1e-6)
        assert summary["theta_err_median_deg"] == pytest.approx(40.0, abs=1e-6)
        assert summary["theta_err_max_deg"] == pytest.approx(50.0, abs=1e-6)
        # 2 of 3 valid samples (0 deg and 40 deg) are <= 40 deg
        assert summary["fov_ratio"] == pytest.approx(200.0 / 3.0, abs=1e-6)
        assert summary["fov_drop_count"] == 1

        # Invalid sample at index 1 must be forced to NaN (no stale value reuse)
        assert math.isnan(res["theta_err_deg"][1])
        assert math.isnan(res["theta_err_deg"][3])
        assert list(res["target_valid"]) == [1, 0, 1, 0, 1]
        assert list(res["in_fov"]) == [1, 0, 1, 0, 0]

    def test_fov_drop_count_transitions(self):
        # Valid angles: 10 (in), 15 (in), 60 (out -> drop #1), 70 (out),
        #               20 (in), (invalid), 10 (in -> no drop), 55 (out -> drop #2)
        angles_deg = [10.0, 15.0, 60.0, 70.0, 20.0, 90.0, 10.0, 55.0]
        target_valid = [1, 1, 1, 1, 1, 0, 1, 1]
        t = np.arange(len(angles_deg), dtype=np.float64)
        cam_pos = np.zeros((len(angles_deg), 3))
        cam_quat = np.tile([0.0, 0.0, 0.0, 1.0], (len(angles_deg), 1))
        target_pos = np.array(
            [[math.cos(math.radians(a)), math.sin(math.radians(a)), 0.0] for a in angles_deg]
        )

        res = evaluate_look_at(
            t, cam_pos, cam_quat, target_pos, target_valid=target_valid, half_fov_deg=40.0
        )
        assert res["summary"]["valid_samples"] == 7
        assert res["summary"]["fov_drop_count"] == 2
        assert res["summary"]["fov_ratio"] == pytest.approx(100.0 * 4.0 / 7.0, abs=1e-6)


class TestSnapshotTrigger:
    def test_start_distance_angle_skip_and_end(self):
        trig = SnapshotTrigger(dist_m=0.4, angle_deg=20.0)
        q0 = np.array([0.0, 0.0, 0.0, 1.0])

        # Start trigger
        assert trig.should_capture([0.0, 0.0, 0.0], q0, is_start=True) == "start"
        assert trig.cumulative_dist_m == pytest.approx(0.0)

        # Below both thresholds -> skip
        q_small = _quat_from_axis_angle([0.0, 0.0, 1.0], 10.0)
        assert trig.should_capture([0.2, 0.0, 0.0], q_small) is None
        assert trig.cumulative_dist_m == pytest.approx(0.2)

        # Distance >= 0.4 m -> trigger
        assert trig.should_capture([0.45, 0.0, 0.0], q_small) == "distance"
        assert trig.cumulative_dist_m == pytest.approx(0.45)

        # In-place rotation >= 20 deg from last capture (q_small is 10 deg -> 35 deg is +25 deg)
        q_rot = _quat_from_axis_angle([0.0, 0.0, 1.0], 35.0)
        assert trig.should_capture([0.45, 0.0, 0.0], q_rot) == "angle"

        # Below thresholds again -> skip
        assert trig.should_capture([0.50, 0.0, 0.0], q_rot) is None

        # End trigger always fires
        assert trig.should_capture([0.52, 0.0, 0.0], q_rot, is_end=True) == "end"
        assert trig.cumulative_dist_m == pytest.approx(0.52)


class TestMoveToFullAnalysisCliDefaults:
    def test_arg_parser_defaults(self):
        mod = _load_move_to_full_analysis_module()
        parser = mod.build_arg_parser()
        args = parser.parse_args(["nav_entry"])

        assert args.location_name == "nav_entry"
        assert args.look_at_frame == ""
        assert args.look_at_camera == "main"
        assert args.half_fov_deg == pytest.approx(40.0)
        assert args.save_snapshots is False
        assert args.snapshot_dist_m == pytest.approx(0.4)
        assert args.snapshot_angle_deg == pytest.approx(20.0)
        assert args.snapshot_topic == ""

        assert mod.resolve_snapshot_topic("main") == "/camera_main/image_raw"
        assert mod.resolve_snapshot_topic("stereo") == "/camera_left/image_raw"
        assert (
            mod.resolve_snapshot_topic("main", "/custom/image_raw")
            == "/custom/image_raw"
        )


class TestDualBodyAndCameraMetrics:
    def test_dual_metrics_reports_both_body_and_camera_los_error(self):
        from sobits_intball2_gnc.guidance.evaluation.look_at_metrics import (
            compute_camera_pos_from_body,
            evaluate_look_at_dual,
        )
        from sobits_intball2_gnc.guidance.utils.attitude_reference import compute_look_at_quat

        t_bc = np.array([0.14, 0.05, 0.0])
        target = np.array([2.0, 0.0, 0.0])
        body_pos = np.array([[0.0, 0.0, 0.0], [0.5, 0.2, 0.0], [1.0, -0.3, 0.1]])
        body_quat = np.array([
            compute_look_at_quat(bp, target, camera_offset_body=t_bc)
            for bp in body_pos
        ])
        t = np.array([0.0, 1.0, 2.0])

        dual = evaluate_look_at_dual(
            t, body_pos, body_quat, target, camera_offset_body=t_bc, camera="stereo"
        )
        # Camera-frame LOS error is ~0 deg; body-center pointing error reflects lateral parallax (> 1 deg)
        assert dual["summary"]["theta_err_mean_deg"] < 1e-5
        assert dual["summary"]["camera_theta_err_mean_deg"] == pytest.approx(
            dual["summary"]["theta_err_mean_deg"], abs=1e-12
        )
        assert dual["summary"]["body_theta_err_mean_deg"] > 1.0
        assert dual["body_theta_err_deg"].shape == (3,)

        # Backwards compatibility: evaluate_look_at without body_pos/body_quat keeps legacy keys
        cam_pos = compute_camera_pos_from_body(body_pos, body_quat, camera_offset_body=t_bc)
        legacy = evaluate_look_at(t, cam_pos, body_quat, target, camera="stereo")
        assert "body_theta_err_deg" not in legacy
        assert "body_theta_err_mean_deg" not in legacy["summary"]
        assert legacy["summary"]["theta_err_mean_deg"] < 1e-5
