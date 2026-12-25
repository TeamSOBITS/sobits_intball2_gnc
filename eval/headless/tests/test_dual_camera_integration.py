"""Integration tests for dual cameras, look_at metrics, departure anchor, and screening.yaml."""

from __future__ import annotations

import numpy as np
import pytest
import yaml

from sobits_intball2_gnc.guidance.executor.guidance_executor import (
    STATUS_ABORTED,
    STATUS_SUCCESS,
)
from sobits_intball2_gnc.guidance.executor.reference_route_runner import (
    REFERENCE_DEPTH_FRAMES,
)

from eval.headless.core.defaults import load_defaults
from eval.headless.core.esdf import JemEsdf
from eval.headless.core.executor_harness import InMemoryGncHarness
from eval.headless.core.human_mesh import build_box_obstacle
from eval.headless.core.method_presets import list_methods
from eval.headless.core.motion import MotionSpec, MotionTriggerSpec
from eval.headless.core.scenarios import REPO_ROOT, build_scenario

SCREENING_PATH = REPO_ROOT / "eval" / "headless" / "configs" / "screening.yaml"
EXPECTED_PATTERNS = (
    "gz_narrow_2h",
    "gz_patrol_1",
    "gz_cross_1",
    "dead_end_blocked",
    "gz_predepart_retry",
    "gz_headon_corridor_pass",
)


def _load_env():
    ssot = load_defaults()
    esdf = JemEsdf(ssot.maps_dir)
    return ssot, esdf


def test_screening_methods_are_valid_presets() -> None:
    cfg = yaml.safe_load(SCREENING_PATH.read_text(encoding="utf-8"))
    valid = set(list_methods())
    methods = cfg.get("methods", [])
    assert methods, "screening.yaml must define non-empty methods list"
    invalid = [m for m in methods if m not in valid]
    assert not invalid, f"Invalid methods in screening.yaml: {invalid} (valid: {sorted(valid)})"


@pytest.mark.slow
def test_dual_camera_enabled_satisfies_depth_contract() -> None:
    ssot, esdf = _load_env()
    scenario = build_scenario(
        ssot,
        pattern="a",
        level="nominal",
        max_time_s=120.0,
        seed=0,
    )
    harness = InMemoryGncHarness(
        scenario,
        ssot,
        esdf,
        method="replan_space_gcopter_wls",
        enabled_cameras=("stereo", "main"),
    )
    res = harness.run()
    primary_frames = harness.obstacle_map.depth_source_frame_count("primary")
    stereo_frames = harness.obstacle_map.depth_source_frame_count("stereo")
    assert primary_frames >= REFERENCE_DEPTH_FRAMES, f"primary frames={primary_frames}"
    assert stereo_frames >= REFERENCE_DEPTH_FRAMES, f"stereo frames={stereo_frames}"
    assert res.executor_status in (STATUS_SUCCESS, STATUS_ABORTED)
    assert res.executor_status == STATUS_SUCCESS


def test_look_at_target_propagates_to_compute_trial_metrics() -> None:
    ssot, esdf = _load_env()
    target = np.array([10.936, -8.330, 5.000], dtype=np.float64)
    scenario = build_scenario(
        ssot,
        pattern="none",
        level="nominal",
        attitude_mode="look_at",
        look_at_target=target,
        max_time_s=1.0,
        seed=0,
    )
    harness = InMemoryGncHarness(
        scenario,
        ssot,
        esdf,
        method="replan_rrt_star",
    )
    harness._record_sample(harness.clock.now_seconds())
    harness.clock.step_one_tick()
    harness._record_sample(harness.clock.now_seconds())
    res = harness._build_result(STATUS_SUCCESS)
    assert "look_at" in res.metrics
    assert isinstance(res.metrics["look_at"], dict)
    assert "fov_ratio" in res.metrics["look_at"]
    assert "theta_err_rms_deg" in res.metrics["look_at"]


def test_flight_metrics_use_the_gazebo_window() -> None:
    """Only depart (2 cm off the start) to arrive (5 cm from the goal) counts, as in eval/gazebo."""
    ssot, esdf = _load_env()
    goal = np.array([10.936, -8.330, 5.000])
    scenario = build_scenario(
        ssot, pattern="none", level="nominal", attitude_mode="look_at",
        look_at_target=goal + [0.0, -1.0, 0.0], max_time_s=1.0, seed=0,
    )
    aligned = np.array([0.0, 0.0, -np.sqrt(0.5), np.sqrt(0.5)])  # body +x toward -y (the target)
    # distance flown toward the goal [m], on target?, commanded force [N]
    total = float(scenario.start[1] - goal[1])
    flown = [
        (0.03, False, 0.09),  # drift over 2 cm while still turning: not a departure
        (0.0, True, 0.08),
        (0.5, True, 0.02),  # depart
        (total - 0.2, True, 0.03),  # inside the 0.25 m success radius, not arrived yet
        (total - 0.04, True, 0.02),  # arrive
        (total, False, 0.09),  # after arrival
    ]
    harness = InMemoryGncHarness(scenario, ssot, esdf, method="static_min_snap")
    turning = harness.quat.copy()
    for dist, on_target, _force in flown:
        harness.pos = np.asarray(scenario.start) + [0.0, -dist, 0.0]
        harness.quat = aligned if on_target else turning
        harness._record_sample(harness.clock.now_seconds())
        harness.clock.step_one_tick()
    harness._logs["force_body_cmd"] = [np.array([f, 0.0, 0.0]) for _d, _on, f in flown]
    times = harness._logs["t"]

    harness._first_traj_t = harness.clock.t0 + times[1]
    m = harness._build_result(STATUS_SUCCESS).metrics
    assert m["travel_time_s"] == pytest.approx(times[4] - times[2])
    assert m["look_at"]["theta_err_max_deg"] < 5.0
    peak = m["wrench_usage_max"]

    # Never departed: no window, so every sample counts.
    harness._first_traj_t = harness.clock.t0 + times[-1] + 1.0
    m = harness._build_result(STATUS_SUCCESS).metrics
    assert m["travel_time_s"] is None
    assert m["look_at"]["theta_err_max_deg"] > 45.0
    assert m["wrench_usage_max"] == pytest.approx(3.0 * peak)


def test_after_departure_s_anchors_to_goal_sent_t0() -> None:
    ssot, esdf = _load_env()
    motion = MotionSpec(
        mode="kinematic",
        trigger=MotionTriggerSpec(type="time", after_departure_s=2.0),
        profile="linear",
        velocity=(0.5, 0.0, 0.0),
    )
    obs = build_box_obstacle(
        "delayed_box",
        np.array([10.936, -5.000, 5.000], dtype=np.float64),
        (0.3, 0.3, 0.3),
        motion=motion,
    )
    scenario = build_scenario(ssot, pattern="none", level="nominal", max_time_s=10.0, seed=0)
    scenario.obstacles = [obs]

    harness = InMemoryGncHarness(scenario, ssot, esdf, method="replan_space_gcopter_wls")
    obs.reset_motion()

    t0 = harness.clock.t0
    # Matches Gazebo (eval/gazebo/run_trial.py:651-652, motion_driver.py:219):
    # time triggers are anchored to goal_sent (clock.t0), NOT departure_callback.
    # 1.0s after t0 (< after_departure_s=2.0): still at base.
    pos_1s = obs.center_at(harness._obs_time_s(obs, t0 + 1.0), robot_pos=harness.pos)
    np.testing.assert_allclose(pos_1s, obs.position)

    # 2.0s after t0 (exact trigger threshold): latches at base.
    pos_2s = obs.center_at(harness._obs_time_s(obs, t0 + 2.0), robot_pos=harness.pos)
    np.testing.assert_allclose(pos_2s, obs.position)

    # 3.0s after t0 (1.0s past trigger at 2.0s): moved by 0.5 * 1.0 = 0.5m in +X,
    # even when departure_callback has not fired yet.
    assert harness._departure_sim_t is None
    pos_3s = obs.center_at(harness._obs_time_s(obs, t0 + 3.0), robot_pos=harness.pos)
    np.testing.assert_allclose(pos_3s, obs.position + np.array([0.5, 0.0, 0.0]))

    # Firing departure_callback later does NOT reset the obstacle clock.
    harness._on_departure(t0 + 5.0)
    pos_4s = obs.center_at(harness._obs_time_s(obs, t0 + 4.0), robot_pos=harness.pos)
    np.testing.assert_allclose(pos_4s, obs.position + np.array([1.0, 0.0, 0.0]))


@pytest.mark.slow
@pytest.mark.parametrize("pattern_name", EXPECTED_PATTERNS)
def test_screening_gazebo_scenarios_wls(pattern_name: str) -> None:
    ssot, esdf = _load_env()
    scenario = build_scenario(
        ssot,
        pattern=pattern_name,
        pattern_file=SCREENING_PATH,
        level="nominal",
        max_time_s=120.0,
        seed=0,
        require_dae=True,
    )
    harness = InMemoryGncHarness(
        scenario,
        ssot,
        esdf,
        method="replan_space_gcopter_wls",
    )
    res = harness.run()
    print(
        f"[SCENARIO] {pattern_name}: status={res.executor_status} "
        f"flight_time_s={res.flight_time_s:.3f} min_clearance_m={res.min_clearance_m:.4f}"
    )
    if pattern_name == "dead_end_blocked":
        assert res.executor_status == STATUS_ABORTED, (
            f"Expected dead_end_blocked to abort, got {res.executor_status}"
        )
    else:
        assert res.executor_status == STATUS_SUCCESS, (
            f"Expected {pattern_name} to succeed, got {res.executor_status}"
        )
