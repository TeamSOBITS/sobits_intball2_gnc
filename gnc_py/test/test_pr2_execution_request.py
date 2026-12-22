"""PR-2 unit tests: frozen domain configs, ExecutionRequest, and transparent passthrough."""

from dataclasses import FrozenInstanceError
import inspect
from types import SimpleNamespace

import numpy as np
import pytest

from sobits_intball2_gnc.guidance.executor.guidance_executor import GuidanceExecutor
from sobits_intball2_gnc.guidance.guidance_params import (
    DepthSourceConfig,
    GUIDANCE_PARAM_DEFAULTS,
)
from sobits_intball2_gnc.guidance.params import (
    DEFAULT_DIRECT_FORCE_STALE_TIMEOUT_S,
    DepthSourceSpec,
    EscapeFovConfig,
    ExecutionRequest,
    MotionConfig,
    PerceptionConfig,
    PlannerConfig,
    SafetyConfig,
)
from sobits_intball2_gnc.guidance.planners.minco.replan_minco_tracker import (
    DEFAULT_LOCAL_REPLAN_PERIOD_S,
    DEFAULT_PLANNING_HORIZON_M,
)


def _fake_node(**overrides):
    values = dict(GUIDANCE_PARAM_DEFAULTS)
    for k, v in overrides.items():
        key = k if k.startswith("guidance.") else f"guidance.{k}"
        values[key] = v
    return SimpleNamespace(get_parameter=lambda name: SimpleNamespace(value=values[name]))


def test_domain_configs_and_request_are_frozen():
    spec = DepthSourceSpec(name="stereo", topic="/stereo/depth")
    req = ExecutionRequest(perception=PerceptionConfig(depth_sources=(spec,)))

    for obj, attr, val in (
        (spec, "name", "other"),
        (req.motion, "pre_align", False),
        (req.planner, "trajectory_tracking_mode", "replan_space_gcopter"),
        (req.safety, "safety_robot_radius_m", 0.99),
        (req.escape_fov, "static_escape_speed_mps", 0.99),
        (req.perception, "reference_route_visible_free_prefix_m", 9.9),
        (req, "motion", MotionConfig()),
    ):
        with pytest.raises(FrozenInstanceError):
            setattr(obj, attr, val)


def test_execute_signature_is_compressed_to_five_explicit_args():
    sig = inspect.signature(GuidanceExecutor.execute)
    explicit = [
        name
        for name, param in sig.parameters.items()
        if name != "self" and param.kind != inspect.Parameter.VAR_KEYWORD
    ]
    assert explicit == [
        "p_target",
        "q_target",
        "feedback_cb",
        "is_cancel_requested",
        "request",
    ]


def test_defaults_match_pre_pr2_execute_signature_bit_for_bit():
    req = ExecutionRequest()
    expected = {
        "target_speed": 0.5,
        "face_travel": True,
        "attitude_mode": None,
        "look_at_camera": "main",
        "align_at_arrival": True,
        "pre_align": True,
        "look_at_target_frame": "",
        "look_at_target_position": (),
        "look_at_target_fn": None,
        "align_at_arrival_camera": "main",
        "via_waypoints": None,
        "trajectory_tracking_mode": "replan_space_gcopter",
        "global_planner": "astar",
        "minco_via_half_width": 0.0,
        "minco_attitude_resample_spacing_m": 0.3,
        "minco_wrench_safety_margin": 0.7,
        "minco_freetime": False,
        "minco_local_replan_period": DEFAULT_LOCAL_REPLAN_PERIOD_S,
        "minco_planning_horizon_m": 4.0,
        "minco_local_max_vel": 0.15,
        "minco_async_replan": True,
        "minco_obstacle_avoidance": False,
        "minco_local_piece_length_m": 1.5,
        "minco_obstacle_clearance_soft": 0.2,
        "minco_obstacle_clearance": 0.1,
        "minco_obstacle_lbfgs_delta": 1e-3,
        "minco_report_wrench_use": True,
        "minco_envelope": True,
        "minco_accel_limit": 0.0563,
        "minco_ang_accel_limit": 0.602,
        "min_snap_order": 4,
        "min_snap_optimize_segment_times": True,
        "rrt_star_lookahead_m": 0.11,
        "rrt_star_ompl_solve_time_s": 0.1,
        "rrt_star_max_attempts": 50,
        "rrt_star_collision_check_period": 0.05,
        "rrt_star_goal_facing_hold_m": 0.3,
        "rrt_star_path_facing_ahead_m": 0.5,
        "rrt_star_path_facing_max_rate_deg": 20.0,
        "rrt_star_bounds": (9.6, -11.9, 3.6, 12.3, -2.4, 6.0),
        "gcopter_local_max_vel": 0.15,
        "gcopter_replan_period": 1.0,
        "gcopter_goal_facing_hold_m": 0.3,
        "gcopter_path_facing_max_rate_deg": 20.0,
        "gcopter_use_physical_stop_envelope": True,
        "gcopter_rho_stop": 0.88,
        "gcopter_strict_hold_clearance": True,
        "gcopter_sfc_fallback_to_box": True,
        "gcopter_human_hard_floor_m": 0.25,
        "gcopter_clearance_aware_astar": True,
        "gcopter_clearance_preserving_shortcut": True,
        "gcopter_truncate_fix_stub": True,
        "gcopter_low_speed_stretch_guard": True,
        "gcopter_overextension_guard": True,
        "smooth_low_speed_heading": True,
        "fov_alignment_enabled": True,
        "fov_alignment_max_angle_deg": 35.0,
        "fov_alignment_min_speed_mps": 0.02,
        "fov_alignment_retreat_max_speed_mps": 0.05,
        "braking_cap_enabled": True,
        "braking_tau_gk_s": 0.50,
        "braking_c_poly": 1.875,
        "braking_margin_m": 0.120,
        "braking_rho_stop": 0.88,
        "static_escape_enabled": True,
        "static_escape_speed_mps": 0.04,
        "static_escape_max_dist_m": 0.25,
        "static_escape_look_timeout_s": 6.0,
        "static_escape_push_timeout_s": 9.25,
        "static_escape_max_attempts": 2,
        "static_escape_align_tol_deg": 15.0,
        "safety_gatekeeper_enabled": True,
        "safety_monitor_rate_hz": 10.0,
        "safety_lookahead_s": 2.0,
        "safety_robot_radius_m": 0.10,
        "safety_human_hard_floor_m": 0.09,
        "safety_safe_hold_resume_m": 0.145,
        "safety_static_hard_floor_m": 0.04,
        "safety_static_resume_margin_m": 0.02,
        "safety_backup_stop_resume_s": 0.5,
        "safety_stop_max_duration_s": 12.0,
        "safety_backup_require_known_free": True,
        "safety_unknown_gap_tolerance_cells": -1,
        "replan_forward_dt": 1.0,
        "replan_solve_overrun_s": 3.0,
        "safety_cluster_radius_m": 0.35,
        "safety_cluster_reappear_window_s": 10.0,
        "safety_cluster_move_range_m": 0.60,
        "safety_retreat_min_dist_m": 0.05,
        "safety_retreat_max_dist_m": 0.15,
        "safety_retreat_max_speed_mps": 0.05,
        "safety_max_retreat_attempts": 2,
        "safety_safe_hold_max_duration_s": 10.0,
        "safety_max_safe_hold_entries": 3,
        "safety_progress_check_enabled": True,
        "safety_progress_window_s": 18.0,
        "safety_progress_min_net_dist_m": 0.08,
        "safety_progress_min_angle_deg": 15.0,
        "safety_progress_hard_window_s": 60.0,
        "safety_depth_delay_margin_gt_m": 0.13,
        "safety_depth_delay_margin_stereo_m": 0.31,
        "safety_depth_delay_margin_da3_m": 0.22,
        "gusto_local_max_vel": 0.15,
        "gusto_replan_period": 1.0,
        "gusto_goal_facing_hold_m": 0.3,
        "gusto_path_facing_max_rate_deg": 20.0,
        "gusto_clearance_aware_astar": False,
        "gusto_clearance_preserving_shortcut": False,
        "scvx_local_max_vel": 0.15,
        "scvx_replan_period": 1.0,
        "scvx_goal_facing_hold_m": 0.3,
        "scvx_path_facing_max_rate_deg": 20.0,
        "scvx_clearance_aware_astar": False,
        "scvx_clearance_preserving_shortcut": False,
        "dial_mpc_local_max_vel": 0.15,
        "dial_mpc_control_dt": 0.10,
        "dial_mpc_horizon": 25,
        "dial_mpc_n_sample": 256,
        "dial_mpc_n_diffuse": 3,
        "dial_mpc_goal_facing_hold_m": 0.30,
        "dial_mpc_path_facing_max_rate_deg": 18.0,
        "dial_mpc_stale_timeout": DEFAULT_DIRECT_FORCE_STALE_TIMEOUT_S,
        "ipc_local_max_vel": 0.15,
        "ipc_control_dt": 0.10,
        "ipc_horizon": 20,
        "ipc_mpc_dt": 0.35,
        "ipc_goal_facing_hold_m": 0.30,
        "ipc_path_facing_max_rate_deg": 18.0,
        "ipc_stale_timeout": DEFAULT_DIRECT_FORCE_STALE_TIMEOUT_S,
        "ipc_human_hard_floor_m": 0.0,
        "ipc_clearance_aware_astar": False,
        "ipc_clearance_preserving_shortcut": False,
        "reference_route_visible_free_prefix_m": 1.5,
        "reference_route_allow_start_escape": True,
        "reference_route_start_escape_max_m": 0.25,
        "required_sources": None,
    }
    flat = {}
    for domain in (req.motion, req.planner, req.safety, req.escape_fov, req.perception):
        for k, v in vars(domain).items():
            if k != "depth_sources":
                flat[k] = v
    assert flat == expected


def test_transparent_passthrough_executor_to_tracker_builder():
    captured = {}

    class _FakeBuilder:
        def build(self, *args, **kwargs):
            captured["request"] = kwargs["request"]
            captured["keys"] = set(kwargs.keys())
            raise RuntimeError("stop_after_capture")

    exe = GuidanceExecutor(
        tf_client=SimpleNamespace(
            get_pose=lambda: (np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0, 1.0]), 1.0)
        ),
        setpoint_publisher=SimpleNamespace(publish=lambda *_a, **_k: None),
        checkpoint_publisher=SimpleNamespace(publish=lambda *_a, **_k: None),
        clock_seconds_fn=lambda: 1.0,
        spin_fn=lambda *_a: None,
        logger=SimpleNamespace(info=lambda *_a: None, warn=lambda *_a: None, error=lambda *_a: None),
        target_speed=0.1,
        max_accel=0.05,
    )
    exe._tracker_builder = _FakeBuilder()

    req = ExecutionRequest(
        planner=PlannerConfig(trajectory_tracking_mode="replan_gcopter", global_planner="straight"),
        safety=SafetyConfig(safety_max_retreat_attempts=7, replan_forward_dt=0.65),
        escape_fov=EscapeFovConfig(fov_alignment_enabled=True, static_escape_enabled=False),
    )
    with pytest.raises(RuntimeError, match="stop_after_capture"):
        exe.execute(
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            lambda *_a: None,
            lambda: False,
            request=req,
        )

    assert captured["request"] is req
    for removed_opt in ("gcopter_options", "gusto_options", "scvx_options", "rrt_star_options", "dial_mpc_options", "ipc_options"):
        assert removed_opt not in captured["keys"]


def test_execute_rejects_unexpected_keyword_arguments():
    exe = GuidanceExecutor(
        tf_client=SimpleNamespace(get_pose=lambda: None),
        setpoint_publisher=SimpleNamespace(publish=lambda *_a, **_k: None),
        checkpoint_publisher=SimpleNamespace(publish=lambda *_a, **_k: None),
        clock_seconds_fn=lambda: 1.0,
        spin_fn=lambda *_a: None,
        logger=SimpleNamespace(info=lambda *_a: None, warn=lambda *_a: None, error=lambda *_a: None),
    )
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        exe.execute(
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            lambda *_a: None,
            lambda: False,
            request=ExecutionRequest(),
            pre_align=False,
        )
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        exe.execute(
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            lambda *_a: None,
            lambda: False,
            pre_align=False,
        )


def test_from_kwargs_rejects_unknown_argument():
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        ExecutionRequest.from_kwargs(does_not_exist=123)


def test_from_guidance_node_and_depth_source_spec():
    node = _fake_node(motion_profile="custom", trajectory_tracking_mode="replan_gcopter")
    src = DepthSourceSpec.from_config(DepthSourceConfig(name="da3", topic="/da3/depth", profile="da3"))
    profile, mode, req = ExecutionRequest.from_guidance_node(
        node, via_waypoints=[[0.1, 0.2, 0.3]], depth_sources=(src,)
    )
    assert profile == "custom"
    assert mode == req.motion.attitude_mode
    assert req.planner.trajectory_tracking_mode == "replan_gcopter"
    assert req.motion.via_waypoints == ([0.1, 0.2, 0.3],)
    assert req.perception.depth_sources == (src,)

    _p, rel_mode, rel_req = ExecutionRequest.from_guidance_node(node, relative=True)
    assert rel_mode == "fixed"
    assert rel_req.motion.face_travel is False
    assert rel_req.motion.pre_align is False
    assert rel_req.planner.trajectory_tracking_mode == "static_minco"


def test_to_tracker_options_and_reference_route_clearance():
    req = ExecutionRequest.from_kwargs(
        trajectory_tracking_mode="replan_space_gcopter",
        gcopter_clearance_aware_astar=None,
        gcopter_clearance_preserving_shortcut=False,
        gusto_clearance_aware_astar=True,
        scvx_clearance_preserving_shortcut=True,
        ipc_clearance_aware_astar=True,
        safety_max_retreat_attempts=4,
    )
    assert req.reference_route_clearance_options("replan_space_gcopter") == (True, False)
    assert req.reference_route_clearance_options("replan_gcopter") == (False, False)
    assert req.reference_route_clearance_options("replan_gusto") == (True, False)
    assert req.reference_route_clearance_options("replan_scvx") == (False, True)
    assert req.reference_route_clearance_options("direct_ipc") == (True, False)
    assert req.reference_route_clearance_options("static_minco") == (False, False)

    for mode in ("replan_gcopter", "replan_gusto", "replan_scvx"):
        opts = req.to_tracker_options(mode)
        assert opts["safety_max_retreat_attempts"] == 4
