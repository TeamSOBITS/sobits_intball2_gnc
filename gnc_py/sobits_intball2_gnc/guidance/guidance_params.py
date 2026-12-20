#!/usr/bin/env python3
"""guidance_node parameters: in-code defaults, the read-only set, and the per-goal
read that feeds ``GuidanceExecutor.execute()``.

Split out of ``guidance.py``. The values normally come from
``config/gnc_params.yaml`` (``launch/guidance.launch.py``); a bare ``ros2 run``
uses the defaults here.
"""
from dataclasses import dataclass
import json
import logging
import math
from typing import Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)
_warned_omitted_profile_names: set[str] = set()

GUIDANCE_PARAM_DEFAULTS = {
    "guidance.target_speed": 0.5,
    "guidance.attitude_speed_threshold": 0.02,
    "guidance.align_tolerance_deg": 3.0,
    "guidance.align_timeout": 60.0,
    "guidance.align_settle_time": 0.5,
    "guidance.align_pos_tolerance_m": 0.05,
    "guidance.align_pos_settle_time": 0.5,
    "guidance.align_pos_timeout": 10.0,
    "guidance.tf_staleness_timeout": 1.0,
    "guidance.rate": 50.0,
    "guidance.velocity_estimate_rate": 10.0,
    "guidance.velocity_estimate_alpha": 0.3,
    "guidance.camera_forward_axis.main": [1.0, 0.0, 0.0],
    "guidance.camera_forward_axis.stereo": [0.0, 1.0, 0.0],
    "guidance.motion_profile": "fast",
    "guidance.attitude_reference_mode": "face_travel",
    "guidance.pre_align": True,
    "guidance.align_at_arrival": True,
    "guidance.look_at_target_frame": "",
    "guidance.look_at_target_position": [],
    "guidance.look_at_camera": "main",
    "guidance.events_jsonl_path": "",
    # Optional ordered interior relay points (docs/
    # 2026-08-25_guidance_waypoint_insertion_curve_verification.md,
    # generalized from a single point to a list 2026-08-31, docs/
    # 2026-08-31_curve_aware_realtime_replanning_design_discussion.md): TF
    # frame names (e.g. maps/iss_location.yaml entries), resolved in order
    # via self._tf at goal receipt in _execute_fn, same Category B latching
    # as the other per-goal options here. [] (default) means no via
    # waypoints -- unchanged prior 2-waypoint behavior.
    "guidance.via_waypoints": [""],
    # "static_minco"/"replan_minco" only: MincoTrajectory's via-point
    # free-variable box half-width [m] (docs/
    # 2026-08-30_static_minco_face_travel_gap.md 追記3 -- was a hardcoded
    # C++ constant in minco_solver.cpp, now tunable without a rebuild). 0.0
    # pins every via waypoint exactly (TOPPRA-style hard pass-through) --
    # default (2026-09-01, prior default was 0.3): via waypoints should be
    # hit exactly unless a goal explicitly opts into slack. Same Category B
    # per-goal latching as via_waypoints above.
    "guidance.minco_via_half_width": 0.0,
    # MOVE_TO_RELATIVE_TARGET translation limit [m]: a typo guard, not a
    # collision check (docs/archive/achieved/2026-09-29_move_relative_design.md).
    "guidance.relative_move_max_distance": 10.0,
    # "static_minco"/"replan_minco" only:
    # MincoTrajectory's attitude_resample_spacing_m (docs/
    # 2026-08-30_static_minco_face_travel_gap.md 追記4). 0.0 means "off"
    # (None -- attitude only seeded at the given waypoints, prior behavior);
    # a positive value densifies face-travel attitude seeding every that
    # many meters along each segment without changing the position path
    # shape. Default 0.3 (2026-09-01, prior default was 0.0): attitude
    # tracking observed to lag badly over long legs (e.g. nav_entry ->
    # inspection_entry_1, ~4.7m) with seeding only at waypoints. Same
    # Category B per-goal latching as via_waypoints above.
    "guidance.minco_attitude_resample_spacing_m": 0.3,
    "guidance.align_at_arrival_camera": "main",
    # Expert setting; the selected motion_profile overrides it per goal.
    "guidance.trajectory_tracking_mode": "replan_space_gcopter",
    # q_des rate limit (docs/archive/achieved/
    # 2026-08-24_trajectory_state_carryover_design.md 3-4節). First-cut
    # default, not yet tuned against real tracking performance.
    "guidance.max_angular_rate_deg": 90.0,
    # SLERP+trapezoid align ramp (docs/2026-08-27_align_slerp_trapezoid_
    # next_steps.md): _align_to() feeds the checkpoint a moving intermediate
    # target along this profile instead of stepping straight to the goal
    # attitude, removing composite-axis overshoot (docs/
    # 2026-08-27_composite_axis_overshoot_summary_and_plan.md). Read-only
    # (see STATIC_PARAMS below): only read at GuidanceExecutor construction,
    # and align_angular_accel_deg specifically does not auto-track
    # control_node gain changes -- re-derive by hand if those gains change.
    "guidance.align_angular_speed_deg": 15.0,
    "guidance.align_angular_accel_deg": 2.4,
    "guidance.align_traj_publish_rate_hz": 20.0,
    # static mode: shrinks wrench_envelope_halfspaces (see that function's
    # docstring and docs/2026-08-28_toppra_static_path_attitude_overshoot_
    # incident.md "追記（2026-08-28 その5/6）"). Only read once at
    # wrench_envelope construction in guidance.py -- static like the fan geometry it's
    # paired with. static_minco/replan_minco reuse this same value,
    # forwarded to MincoTrajectory's wrench_safety_margin each goal (docs/
    # 2026-08-30_static_minco_face_travel_gap.md 追記2) -- one physical
    # meaning (feedback headroom against the fan envelope), one parameter,
    # rather than a second minco-specific margin that could drift from this
    # one.
    "guidance.wrench_envelope_safety_margin": 0.7,
    # Post-cancel brake (docs/archive/achieved/2026-09-24_cancel_stopping_profile_implementation_and_sim_verification.md),
    # JAXA ctl.yaml values. eta reuses wrench_envelope_safety_margin.
    "guidance.stopping.x_threshold": 0.05,
    "guidance.stopping.theta_threshold": 0.017453292519943,
    "guidance.stopping.f_max": 181.0032e-3,
    "guidance.stopping.t_max": 8.1904e-3,
    "guidance.stopping.tolerance_pos": 0.30,
    "guidance.stopping.tolerance_att": 1.0,
    "guidance.stopping.duration_goal": 3.0,
    "guidance.stopping.wait_cancel": 10.0,
    # "replan_minco" only: forwarded to
    # GuidanceExecutor.execute()'s minco_freetime (see that method's
    # docstring). False (default, unchanged prior behavior) uses this
    # mode's configured target_speed/max_accel (plan_minco_heuristic_time)
    # for the global build; True switches the global build to
    # MincoTrajectory's free-time plan_minco path instead
    # (docs/2026-09-20_minco_global_replan_freetime_switch_offline_
    # investigation.md).
    "guidance.minco_freetime": False,
    # "replan_minco" only: forwarded to the tracker's
    # local_replan_period/planning_horizon_m. Category B, latched per goal.
    "guidance.minco_local_replan_period": 1.0,
    "guidance.minco_planning_horizon_m": 4.0,
    "guidance.minco_local_max_vel": 0.15,
    "guidance.minco_async_replan": True,
    # "replan_minco" only. True (default): the planner keeps the plan inside the fan wrench envelope
    # (scaled by wrench_envelope_safety_margin). False: the envelope is off and the plan is only limited by
    # |acceleration| <= minco_accel_limit and |angular acceleration| <=
    # minco_ang_accel_limit (EGO-Planner v2 style, for measuring what the envelope buys);
    # the two limits are ignored while the envelope is on. Defaults: the envelope's largest per-axis
    # force / torque (0.181 N, 0.00819 N*m) over mass 3.216 kg / inertia 0.0136 kg*m^2. Latched per goal.
    "guidance.minco_envelope": True,
    "guidance.minco_accel_limit": 0.0563,
    "guidance.minco_ang_accel_limit": 0.602,
    # "static_min_snap" only (Mellinger & Kumar 2011, guidance/planners/min_snap/
    # min_snap_trajectory.py). Defaults are the paper's: minimize snap (order 4;
    # 3 = jerk, 2 = acceleration) and optimize the segment-time ratio (paper V-C (14)).
    # Latched per goal.
    "guidance.min_snap_order": 4,
    "guidance.min_snap_optimize_segment_times": True,
    # "replan_rrt_star" only (Nishishita et al., IAC 2022; optional OMPL via
    # install_scripts/ompl_rrt.sh). Attitude uses the shared
    # guidance.attitude_reference_mode. lookahead d = v * kd/kp:
    # 0.11 = 0.06 m/s (paper), 0.27 = 0.15, 0.36 = 0.20.
    "guidance.rrt_star_lookahead_m": 0.11,
    "guidance.rrt_star_ompl_solve_time_s": 0.1,
    "guidance.rrt_star_max_attempts": 50,
    "guidance.rrt_star_collision_check_period": 0.05,
    "guidance.rrt_star_goal_facing_hold_m": 0.3,
    "guidance.rrt_star_path_facing_ahead_m": 0.5,
    "guidance.rrt_star_path_facing_max_rate_deg": 20.0,
    "guidance.rrt_star_bounds": [9.6, -11.9, 3.6, 12.3, -2.4, 6.0],  # RRT* sampling box (JEM)
    # "replan_gcopter" only (GCOPTER corridor + 6-DoF MINCO, face_travel only,
    # needs global_planner=astar and the depth obstacle source). Latched per goal.
    "guidance.gcopter_local_max_vel": 0.15,
    "guidance.gcopter_replan_period": 1.0,
    "guidance.gcopter_goal_facing_hold_m": 0.3,
    "guidance.gcopter_path_facing_max_rate_deg": 20.0,
    "guidance.gcopter_sfc_backend": "box",
    # Phase 1B (v2.0 replan_space_gcopter) GCOPTER controls -- enabled for v2.0 SSOT parity.
    "guidance.gcopter_use_physical_stop_envelope": True,
    "guidance.gcopter_rho_stop": 0.88,
    "guidance.gcopter_strict_hold_clearance": True,
    # Phase 2B (v2.0 replan_space_gcopter) GCOPTER controls -- enabled for v2.0 SSOT parity.
    "guidance.gcopter_sfc_fallback_to_box": True,
    "guidance.gcopter_human_hard_floor_m": 0.25,
    "guidance.gcopter_clearance_aware_astar": True,
    "guidance.gcopter_clearance_preserving_shortcut": True,
    "guidance.gcopter_truncate_fix_stub": True,
    # Phase 3B (v2.0 replan_space_gcopter) low-speed stability & 10 Hz safety gatekeeper -- enabled for v2.0 SSOT parity.
    "guidance.gcopter_low_speed_stretch_guard": True,
    "guidance.gcopter_overextension_guard": True,
    "guidance.smooth_low_speed_heading": True,
    "guidance.safety_gatekeeper_enabled": True,
    "guidance.safety_monitor_rate_hz": 10.0,
    "guidance.safety_lookahead_s": 2.0,
    "guidance.safety_robot_radius_m": 0.10,
    "guidance.safety_human_hard_floor_m": 0.09,
    "guidance.safety_safe_hold_resume_m": 0.145,
    "guidance.safety_static_hard_floor_m": 0.04,
    "guidance.safety_static_resume_margin_m": 0.02,
    "guidance.safety_backup_stop_resume_s": 0.5,
    "guidance.safety_stop_max_duration_s": 12.0,
    "guidance.safety_backup_require_known_free": True,
    "guidance.safety_unknown_gap_tolerance_cells": -1,
    "guidance.replan_forward_dt": 1.0,
    "guidance.replan_solve_overrun_s": 3.0,
    "guidance.safety_cluster_radius_m": 0.35,
    "guidance.safety_cluster_reappear_window_s": 10.0,
    "guidance.safety_cluster_move_range_m": 0.60,
    "guidance.safety_retreat_min_dist_m": 0.05,
    "guidance.safety_retreat_max_dist_m": 0.15,
    "guidance.safety_retreat_max_speed_mps": 0.05,
    "guidance.safety_max_retreat_attempts": 2,
    "guidance.safety_safe_hold_max_duration_s": 10.0,
    "guidance.safety_max_safe_hold_entries": 3,
    "guidance.safety_progress_check_enabled": True,
    "guidance.safety_progress_window_s": 18.0,
    "guidance.safety_progress_min_net_dist_m": 0.08,
    "guidance.safety_progress_min_angle_deg": 15.0,
    "guidance.safety_progress_hard_window_s": 60.0,
    "guidance.safety_depth_delay_margin_gt_m": 0.13,
    "guidance.safety_depth_delay_margin_stereo_m": 0.31,
    "guidance.safety_depth_delay_margin_da3_m": 0.22,
    # Pillar 2 (FOV alignment & axis-aware braking speed cap) -- enabled for v2.0 SSOT parity.
    "guidance.fov_alignment_enabled": True,
    "guidance.fov_alignment_max_angle_deg": 35.0,
    "guidance.fov_alignment_min_speed_mps": 0.02,
    "guidance.fov_alignment_retreat_max_speed_mps": 0.05,
    "guidance.braking_cap_enabled": True,
    "guidance.braking_tau_gk_s": 0.50,
    "guidance.braking_c_poly": 1.875,
    "guidance.braking_margin_m": 0.120,
    "guidance.braking_rho_stop": 0.88,
    # Trial 2 two-phase static wall escape; enabled for v2.0 SSOT parity.
    "guidance.static_escape_enabled": True,
    "guidance.static_escape_speed_mps": 0.04,
    "guidance.static_escape_max_dist_m": 0.25,
    "guidance.static_escape_look_timeout_s": 6.0,
    "guidance.static_escape_push_timeout_s": 9.25,
    "guidance.static_escape_max_attempts": 2,
    "guidance.static_escape_align_tol_deg": 15.0,
    # "replan_gusto" only (GuSTO SCP, optional OSQP via install_scripts/osqp.sh;
    # same conditions as replan_gcopter). Latched per goal.
    "guidance.gusto_local_max_vel": 0.15,
    "guidance.gusto_replan_period": 1.0,
    "guidance.gusto_goal_facing_hold_m": 0.3,
    "guidance.gusto_path_facing_max_rate_deg": 20.0,
    "guidance.gusto_clearance_aware_astar": False,
    "guidance.gusto_clearance_preserving_shortcut": False,
    # "replan_scvx" only (FOH-SCvx, Malyuta et al. 2022, optional OSQP; same
    # conditions as replan_gcopter). Latched per goal.
    "guidance.scvx_local_max_vel": 0.15,
    "guidance.scvx_replan_period": 1.0,
    "guidance.scvx_goal_facing_hold_m": 0.3,
    "guidance.scvx_path_facing_max_rate_deg": 20.0,
    "guidance.scvx_clearance_aware_astar": False,
    "guidance.scvx_clearance_preserving_shortcut": False,
    # "direct_dial_mpc" only (10 Hz diffusion-annealed sampling MPC with direct force).
    "guidance.dial_mpc_local_max_vel": 0.15,
    "guidance.dial_mpc_control_dt": 0.10,
    "guidance.dial_mpc_horizon": 25,
    "guidance.dial_mpc_n_sample": 256,
    "guidance.dial_mpc_n_diffuse": 3,
    "guidance.dial_mpc_goal_facing_hold_m": 0.30,
    "guidance.dial_mpc_path_facing_max_rate_deg": 18.0,
    "guidance.dial_mpc_stale_timeout": 0.80,
    # "direct_ipc" only (10 Hz OSQP SFC + sparse linear MPC with direct force).
    "guidance.ipc_local_max_vel": 0.15,
    "guidance.ipc_control_dt": 0.10,
    "guidance.ipc_horizon": 20,
    "guidance.ipc_mpc_dt": 0.35,
    "guidance.ipc_goal_facing_hold_m": 0.30,
    "guidance.ipc_path_facing_max_rate_deg": 18.0,
    "guidance.ipc_stale_timeout": 0.80,
    "guidance.ipc_mpc_sfc_backend": "firi",
    "guidance.ipc_human_hard_floor_m": 0.0,
    "guidance.ipc_clearance_aware_astar": False,
    "guidance.ipc_clearance_preserving_shortcut": False,
    # replan_minco obstacle avoidance (docs/2026-09-24_obstacle_avoidance_
    # production_integration_plan.md). The map/grid ones are read once at startup;
    # the minco_* ones latch per goal like the rest.
    "guidance.obstacle_map_file": "jem_octomap.bt",  # relative = share/maps/; "" = no static map
    "guidance.obstacle_grid_resolution": 0.05,
    # Robot radius 0.1 m + 0.1 m margin, applied in whole cells (0.15 = 0.2 at 0.1 m resolution).
    "guidance.obstacle_grid_inflation": 0.2,
    # Phase 1A (v2.0 replan_space_gcopter) static ESDF & separate inflation -- enabled for v2.0 SSOT parity.
    "guidance.esdf_startup_load": True,
    "guidance.esdf_file": "jem_esdf.npy",
    "guidance.obstacle_grid_separate_inflation": True,
    "guidance.obstacle_grid_static_inflation": 0.18,
    "guidance.obstacle_grid_depth_inflation": 0.25,
    "guidance.obstacle_grid_sphere_inflation": True,
    "guidance.minco_obstacle_avoidance": False,
    # "straight": the local planner aims along the chord to the goal, as
    # EGO-Planner v2 does. "astar": an A*6 route planned once before departure,
    # shared with the JAXA baseline so the two differ only in the local layer
    # (docs/minco_astar_reference_global.md 2).
    "guidance.global_planner": "astar",
    # Pillar 5 (pre-departure verification convergence)
    "guidance.reference_route_visible_free_prefix_m": 1.5,
    "guidance.reference_route_allow_start_escape": True,
    "guidance.reference_route_start_escape_max_m": 0.25,
    "guidance.minco_local_piece_length_m": 1.5,
    "guidance.minco_obstacle_clearance_soft": 0.2,
    # Hard clearance from the rebound guide path, the floor the local solve
    # actually enforces (cubic penalty). Must stay below the soft one, which
    # penalties.cpp drops once the hard one reaches it.
    "guidance.minco_obstacle_clearance": 0.1,
    # L-BFGS stop (relative cost decrease) of the obstacle-avoiding local solve only; the global and
    # obstacle-free solves keep 1e-8. The 1e-8 rebound solves took up to ~5 s in narrow gaps and the late
    # plan made the reference jump; 1e-3 keeps them under ~0.5 s but can let the plan pass a few cm
    # closer.
    "guidance.minco_obstacle_lbfgs_delta": 1e-3,
    # Log the share of the planning envelope each adopted local needs (wrench_use), computed in the
    # background solve thread (synchronous solves log nan). False skips it.
    "guidance.minco_report_wrench_use": True,
    # Obstacles from boxes (/guidance/virtual_obstacles) or the depth camera
    # (docs/archive/2026-09-28_virtual_camera_depth_mapping_plan.md). Read once at startup.
    "guidance.obstacle_source": "depth",
    "guidance.depth.source": "gt",
    "guidance.depth.topic": "/virtual_camera/main/depth",
    "guidance.depth.extra_sources": "",
    # No integrated frame for this long (on the TF stamps' clock) -> stop and hold.
    # <= 0 auto (1.0 s GT/DA3, 1.8 s Stereo); > 0 explicit override.
    "guidance.depth.timeout": -1.0,
    "guidance.depth.expire_period": 0.2,
    "guidance.depth.skip_pixel": 1,
    "guidance.depth.min_range": 0.25,
    "guidance.depth.max_range": 2.5,
    "guidance.depth.ttl_s": 4.5,
    "guidance.depth.init_unknown": True,
    "guidance.depth.near_out_of_fov_keep_radius_m": 2.5,
    "guidance.depth.near_out_of_fov_max_ttl_s": 30.0,
    "guidance.depth.p_hit": 0.65,
    "guidance.depth.p_miss": 0.35,
    "guidance.depth.p_min": 0.12,
    "guidance.depth.p_max": 0.90,
    "guidance.depth.p_occ": 0.80,
    "guidance.depth.marker_period": 1.0,
    # Phase 1A (v2.0 replan_space_gcopter) depth wall-gate -- enabled for v2.0 SSOT parity.
    "guidance.depth.wall_gate_enabled": True,
    "guidance.depth.wall_gate_tol_hard": 0.12,
    "guidance.depth.wall_gate_tol_soft": 0.20,
    "guidance.depth.wall_gate_anchor_radius": 0.15,
}

# Timer periods are only ever read at node construction (guidance.py), so
# changing them at runtime would silently have no effect -- read-only
# like guidance.rate (docs/guidance_velocity_estimator_design.md 5 節).
STATIC_PARAMS = frozenset({
    "guidance.rate", "guidance.velocity_estimate_rate",
    # max_angular_rate_deg: no dynamic-reconfigure design has been
    # done for it yet (docs/archive/achieved/
    # 2026-08-24_trajectory_state_carryover_design.md only decided the
    # value/semantics, not a Category-A wiring) -- read-only until
    # that's explicitly designed.
    "guidance.max_angular_rate_deg",
    # Only read at GuidanceExecutor construction (see the ramp's own
    # comment above); no Category-A wiring exists for these either.
    "guidance.align_angular_speed_deg", "guidance.align_angular_accel_deg",
    "guidance.align_traj_publish_rate_hz",
    "guidance.wrench_envelope_safety_margin",
    "guidance.stopping.x_threshold", "guidance.stopping.theta_threshold",
    "guidance.stopping.f_max", "guidance.stopping.t_max",
    "guidance.stopping.tolerance_pos", "guidance.stopping.tolerance_att",
    "guidance.stopping.duration_goal", "guidance.stopping.wait_cancel",
    "guidance.obstacle_map_file", "guidance.obstacle_grid_resolution",
    "guidance.obstacle_grid_inflation", "guidance.obstacle_source",
    "guidance.depth.topic", "guidance.depth.extra_sources", "guidance.depth.timeout", "guidance.depth.skip_pixel",
    "guidance.depth.min_range", "guidance.depth.max_range", "guidance.depth.ttl_s", "guidance.depth.init_unknown", "guidance.depth.p_hit",
    "guidance.depth.near_out_of_fov_keep_radius_m", "guidance.depth.near_out_of_fov_max_ttl_s",
    "guidance.depth.p_miss", "guidance.depth.p_min", "guidance.depth.p_max",
    "guidance.depth.p_occ", "guidance.depth.marker_period",
    "guidance.esdf_startup_load", "guidance.esdf_file",
    "guidance.obstacle_grid_separate_inflation",
    "guidance.obstacle_grid_static_inflation",
    "guidance.obstacle_grid_depth_inflation",
    "guidance.obstacle_grid_sphere_inflation",
    "guidance.depth.wall_gate_enabled",
    "guidance.depth.wall_gate_tol_hard",
    "guidance.depth.wall_gate_tol_soft",
    "guidance.depth.wall_gate_anchor_radius",
    "guidance.relative_move_max_distance",
})

OBSTACLE_SOURCES = frozenset({"boxes", "depth"})

ATTITUDE_REFERENCE_MODES = frozenset({"fixed", "face_travel", "look_at"})
CAMERA_NAMES = frozenset({"main", "stereo"})
SFC_BACKENDS = frozenset({"box", "emvp", "firi"})
SFC_BACKEND_PARAM_KEYS = {
    "guidance.gcopter_sfc_backend": "gcopter",
    "guidance.ipc_mpc_sfc_backend": "ipc_mpc",
}
SFC_BACKEND_PARAMS = frozenset(SFC_BACKEND_PARAM_KEYS.keys())
MOTION_PROFILES = {
    "fast": {
        "attitude_reference_mode": "fixed",
        "trajectory_tracking_mode": "static_minco",
        "pre_align": False,
        "align_at_arrival": False,
        "minco_obstacle_avoidance": False,
        "global_planner": "straight",
    },
    "avoidance": {
        "attitude_reference_mode": "face_travel",
        "trajectory_tracking_mode": "replan_minco",
        "pre_align": True,
        "align_at_arrival": True,
        "minco_local_max_vel": 0.15,
        "minco_local_replan_period": 1.0,
        "minco_planning_horizon_m": 4.0,
        "minco_async_replan": True,
        "minco_obstacle_avoidance": True,
        "minco_local_piece_length_m": 1.5,
        "minco_obstacle_clearance_soft": 0.2,
        "minco_obstacle_clearance": 0.1,
        "minco_obstacle_lbfgs_delta": 1e-3,
        # In the profile so that setting the profile always brings the envelope back on
        # (an earlier envelope-off override must not leak into the next goal).
        "minco_envelope": True,
        "global_planner": "astar",
    },
    # Disables profile overrides so individual guidance.* parameters
    # (static_min_snap, replan_rrt_star, look_at, etc.) take effect directly.
    "custom": {},
}
MOTION_PROFILE_FIELDS = frozenset(
    field for profile in MOTION_PROFILES.values() for field in profile
)

# execute() keyword -> (guidance.* parameter, type), read at goal receipt so each
# goal latches the values in effect at that moment (Category B,
# docs/archive/achieved/2026-08-21_dynamic_parameter_classification.md).
_GOAL_EXECUTE_PARAMS = {
    "target_speed": ("target_speed", float),
    "minco_via_half_width": ("minco_via_half_width", float),
    "minco_wrench_safety_margin": ("wrench_envelope_safety_margin", float),
    "pre_align": ("pre_align", bool),
    "align_at_arrival": ("align_at_arrival", bool),
    "look_at_target_frame": ("look_at_target_frame", str),
    # rclpy leaves a [] default untyped (NOT_SET), so the node reads None here.
    "look_at_target_position": (
        "look_at_target_position", lambda v: [] if v is None else [float(x) for x in v]),
    "look_at_camera": ("look_at_camera", str),
    "align_at_arrival_camera": ("align_at_arrival_camera", str),
    "trajectory_tracking_mode": ("trajectory_tracking_mode", str),
    "minco_freetime": ("minco_freetime", bool),
    "minco_local_replan_period": ("minco_local_replan_period", float),
    "minco_planning_horizon_m": ("minco_planning_horizon_m", float),
    "minco_local_max_vel": ("minco_local_max_vel", float),
    "minco_async_replan": ("minco_async_replan", bool),
    "minco_envelope": ("minco_envelope", bool),
    "minco_accel_limit": ("minco_accel_limit", float),
    "minco_ang_accel_limit": ("minco_ang_accel_limit", float),
    "minco_obstacle_avoidance": ("minco_obstacle_avoidance", bool),
    "global_planner": ("global_planner", str),
    "reference_route_visible_free_prefix_m": ("reference_route_visible_free_prefix_m", float),
    "reference_route_allow_start_escape": ("reference_route_allow_start_escape", bool),
    "reference_route_start_escape_max_m": ("reference_route_start_escape_max_m", float),
    "min_snap_order": ("min_snap_order", int),
    "min_snap_optimize_segment_times": ("min_snap_optimize_segment_times", bool),
    "minco_local_piece_length_m": ("minco_local_piece_length_m", float),
    "minco_obstacle_clearance_soft": ("minco_obstacle_clearance_soft", float),
    "minco_obstacle_clearance": ("minco_obstacle_clearance", float),
    "minco_obstacle_lbfgs_delta": ("minco_obstacle_lbfgs_delta", float),
    "minco_report_wrench_use": ("minco_report_wrench_use", bool),
    "rrt_star_lookahead_m": ("rrt_star_lookahead_m", float),
    "rrt_star_ompl_solve_time_s": ("rrt_star_ompl_solve_time_s", float),
    "rrt_star_max_attempts": ("rrt_star_max_attempts", int),
    "rrt_star_collision_check_period": ("rrt_star_collision_check_period", float),
    "rrt_star_goal_facing_hold_m": ("rrt_star_goal_facing_hold_m", float),
    "rrt_star_path_facing_ahead_m": ("rrt_star_path_facing_ahead_m", float),
    "rrt_star_path_facing_max_rate_deg": ("rrt_star_path_facing_max_rate_deg", float),
    "rrt_star_bounds": ("rrt_star_bounds", lambda v: [float(x) for x in v]),
    "gcopter_local_max_vel": ("gcopter_local_max_vel", float),
    "gcopter_replan_period": ("gcopter_replan_period", float),
    "gcopter_goal_facing_hold_m": ("gcopter_goal_facing_hold_m", float),
    "gcopter_path_facing_max_rate_deg": ("gcopter_path_facing_max_rate_deg", float),
    "gcopter_use_physical_stop_envelope": ("gcopter_use_physical_stop_envelope", bool),
    "gcopter_rho_stop": ("gcopter_rho_stop", float),
    "gcopter_strict_hold_clearance": ("gcopter_strict_hold_clearance", bool),
    "gcopter_sfc_fallback_to_box": ("gcopter_sfc_fallback_to_box", bool),
    "gcopter_human_hard_floor_m": ("gcopter_human_hard_floor_m", float),
    "gcopter_clearance_aware_astar": ("gcopter_clearance_aware_astar", bool),
    "gcopter_clearance_preserving_shortcut": ("gcopter_clearance_preserving_shortcut", bool),
    "gcopter_truncate_fix_stub": ("gcopter_truncate_fix_stub", bool),
    "gcopter_low_speed_stretch_guard": ("gcopter_low_speed_stretch_guard", bool),
    "gcopter_overextension_guard": ("gcopter_overextension_guard", bool),
    "smooth_low_speed_heading": ("smooth_low_speed_heading", bool),
    "safety_gatekeeper_enabled": ("safety_gatekeeper_enabled", bool),
    "safety_monitor_rate_hz": ("safety_monitor_rate_hz", float),
    "safety_lookahead_s": ("safety_lookahead_s", float),
    "safety_robot_radius_m": ("safety_robot_radius_m", float),
    "safety_human_hard_floor_m": ("safety_human_hard_floor_m", float),
    "safety_safe_hold_resume_m": ("safety_safe_hold_resume_m", float),
    "safety_static_hard_floor_m": ("safety_static_hard_floor_m", float),
    "safety_static_resume_margin_m": ("safety_static_resume_margin_m", float),
    "safety_backup_stop_resume_s": ("safety_backup_stop_resume_s", float),
    "safety_stop_max_duration_s": ("safety_stop_max_duration_s", float),
    "safety_backup_require_known_free": ("safety_backup_require_known_free", bool),
    "safety_unknown_gap_tolerance_cells": ("safety_unknown_gap_tolerance_cells", int),
    "replan_forward_dt": ("replan_forward_dt", float),
    "replan_solve_overrun_s": ("replan_solve_overrun_s", float),
    "safety_cluster_radius_m": ("safety_cluster_radius_m", float),
    "safety_cluster_reappear_window_s": ("safety_cluster_reappear_window_s", float),
    "safety_cluster_move_range_m": ("safety_cluster_move_range_m", float),
    "safety_retreat_min_dist_m": ("safety_retreat_min_dist_m", float),
    "safety_retreat_max_dist_m": ("safety_retreat_max_dist_m", float),
    "safety_retreat_max_speed_mps": ("safety_retreat_max_speed_mps", float),
    "safety_max_retreat_attempts": ("safety_max_retreat_attempts", int),
    "safety_safe_hold_max_duration_s": ("safety_safe_hold_max_duration_s", float),
    "safety_max_safe_hold_entries": ("safety_max_safe_hold_entries", int),
    "safety_progress_check_enabled": ("safety_progress_check_enabled", bool),
    "safety_progress_window_s": ("safety_progress_window_s", float),
    "safety_progress_min_net_dist_m": ("safety_progress_min_net_dist_m", float),
    "safety_progress_min_angle_deg": ("safety_progress_min_angle_deg", float),
    "safety_progress_hard_window_s": ("safety_progress_hard_window_s", float),
    "safety_depth_delay_margin_gt_m": ("safety_depth_delay_margin_gt_m", float),
    "safety_depth_delay_margin_stereo_m": ("safety_depth_delay_margin_stereo_m", float),
    "safety_depth_delay_margin_da3_m": ("safety_depth_delay_margin_da3_m", float),
    "fov_alignment_enabled": ("fov_alignment_enabled", bool),
    "fov_alignment_max_angle_deg": ("fov_alignment_max_angle_deg", float),
    "fov_alignment_min_speed_mps": ("fov_alignment_min_speed_mps", float),
    "fov_alignment_retreat_max_speed_mps": ("fov_alignment_retreat_max_speed_mps", float),
    "braking_cap_enabled": ("braking_cap_enabled", bool),
    "braking_tau_gk_s": ("braking_tau_gk_s", float),
    "braking_c_poly": ("braking_c_poly", float),
    "braking_margin_m": ("braking_margin_m", float),
    "braking_rho_stop": ("braking_rho_stop", float),
    "static_escape_enabled": ("static_escape_enabled", bool),
    "static_escape_speed_mps": ("static_escape_speed_mps", float),
    "static_escape_max_dist_m": ("static_escape_max_dist_m", float),
    "static_escape_look_timeout_s": ("static_escape_look_timeout_s", float),
    "static_escape_push_timeout_s": ("static_escape_push_timeout_s", float),
    "static_escape_max_attempts": ("static_escape_max_attempts", int),
    "static_escape_align_tol_deg": ("static_escape_align_tol_deg", float),
    "gusto_local_max_vel": ("gusto_local_max_vel", float),
    "gusto_replan_period": ("gusto_replan_period", float),
    "gusto_goal_facing_hold_m": ("gusto_goal_facing_hold_m", float),
    "gusto_path_facing_max_rate_deg": ("gusto_path_facing_max_rate_deg", float),
    "gusto_clearance_aware_astar": ("gusto_clearance_aware_astar", bool),
    "gusto_clearance_preserving_shortcut": ("gusto_clearance_preserving_shortcut", bool),
    "scvx_local_max_vel": ("scvx_local_max_vel", float),
    "scvx_replan_period": ("scvx_replan_period", float),
    "scvx_goal_facing_hold_m": ("scvx_goal_facing_hold_m", float),
    "scvx_path_facing_max_rate_deg": ("scvx_path_facing_max_rate_deg", float),
    "scvx_clearance_aware_astar": ("scvx_clearance_aware_astar", bool),
    "scvx_clearance_preserving_shortcut": ("scvx_clearance_preserving_shortcut", bool),
    "dial_mpc_local_max_vel": ("dial_mpc_local_max_vel", float),
    "dial_mpc_control_dt": ("dial_mpc_control_dt", float),
    "dial_mpc_horizon": ("dial_mpc_horizon", int),
    "dial_mpc_n_sample": ("dial_mpc_n_sample", int),
    "dial_mpc_n_diffuse": ("dial_mpc_n_diffuse", int),
    "dial_mpc_goal_facing_hold_m": ("dial_mpc_goal_facing_hold_m", float),
    "dial_mpc_path_facing_max_rate_deg": ("dial_mpc_path_facing_max_rate_deg", float),
    "dial_mpc_stale_timeout": ("dial_mpc_stale_timeout", float),
    "ipc_local_max_vel": ("ipc_local_max_vel", float),
    "ipc_control_dt": ("ipc_control_dt", float),
    "ipc_horizon": ("ipc_horizon", int),
    "ipc_mpc_dt": ("ipc_mpc_dt", float),
    "ipc_goal_facing_hold_m": ("ipc_goal_facing_hold_m", float),
    "ipc_path_facing_max_rate_deg": ("ipc_path_facing_max_rate_deg", float),
    "ipc_stale_timeout": ("ipc_stale_timeout", float),
    "ipc_human_hard_floor_m": ("ipc_human_hard_floor_m", float),
    "ipc_clearance_aware_astar": ("ipc_clearance_aware_astar", bool),
    "ipc_clearance_preserving_shortcut": ("ipc_clearance_preserving_shortcut", bool),
}


# Relative goals are simple teleop: hold attitude and go straight, whatever the
# move_to options are (docs/archive/achieved/2026-09-29_move_relative_design.md). face_travel is
# forced off separately; replan_minco's obstacle avoidance requires it.
RELATIVE_GOAL_OVERRIDES = {
    "trajectory_tracking_mode": "static_minco",
    "pre_align": False,
    "align_at_arrival": True,
    "align_at_arrival_camera": "main",
    "minco_obstacle_avoidance": False,
}


DYNAMIC_TYPING_PARAMS = frozenset({
    "guidance.look_at_target_position",
})


@dataclass(frozen=True)
class DepthSourceConfig:
    """Validated configuration for one extra depth camera source."""

    name: str
    topic: str
    camera_info_topic: Optional[str] = None
    profile: str = "gt"
    role: str = "auxiliary"
    # Pillar 4b-2: default changed False -> True so auxiliary cameras also clear
    # receding dynamic obstacles to KNOWN_FREE instead of leaving stale ghosts;
    # set allow_free_clear: false explicitly on sources that must only mark hits.
    allow_free_clear: bool = True
    min_range: Optional[float] = None
    max_range: Optional[float] = None
    skip_pixel: Optional[int] = None
    timeout: Optional[float] = None
    pose_wait_s: Optional[float] = None
    max_pending: Optional[int] = None


_EXTRA_DEPTH_SOURCE_ALLOWED_KEYS = frozenset({
    "name",
    "topic",
    "camera_info_topic",
    "profile",
    "role",
    "allow_free_clear",
    "min_range",
    "max_range",
    "skip_pixel",
    "timeout",
    "pose_wait_s",
    "max_pending",
})


_EXTRA_DEPTH_SOURCE_ROLES = frozenset({"required", "auxiliary"})


def resolve_depth_source_defaults(depth_source: str) -> dict:
    """Map ``guidance.depth.source`` (virtual/gt, stereo, da3) to Pillar 4b-1/5 defaults."""
    key = str(depth_source or "gt").strip().lower()
    if key in ("", "gt", "virtual"):
        return {
            "profile": "gt",
            "allow_free_clear": True,
            "unknown_gap_tolerance_cells": 0,
            "pose_wait_s": 0.5,
            "max_pending": 2,
            "depth_timeout_s": 1.0,
            "require_known_free": True,
            "post_align_depth_frames": 5,
            "post_align_depth_timeout_s": 0.8,
        }
    if key == "stereo":
        return {
            "profile": "stereo",
            "allow_free_clear": True,
            "unknown_gap_tolerance_cells": 1,
            "pose_wait_s": 0.8,
            "max_pending": 6,
            "depth_timeout_s": 1.8,
            "require_known_free": True,
            "post_align_depth_frames": 4,
            "post_align_depth_timeout_s": 1.6,
        }
    if key == "da3":
        return {
            "profile": "da3",
            "allow_free_clear": True,
            "unknown_gap_tolerance_cells": 0,
            "pose_wait_s": 0.8,
            "max_pending": 4,
            "depth_timeout_s": 2.5,
            "require_known_free": True,
            "post_align_depth_frames": 2,
            "post_align_depth_timeout_s": 2.5,
        }
    raise ValueError(f"unknown depth_source {depth_source!r} (expected gt/virtual, stereo, da3)")


def resolve_unknown_gap_tolerance_cells(
    raw_value: int,
    depth_source: str,
    extra_sources: Sequence[DepthSourceConfig] = (),
) -> int:
    """Resolve ``safety_unknown_gap_tolerance_cells`` (``-1`` = auto).

    Auto returns ``1`` when the primary ``depth_source`` or any ``extra_sources``
    entry uses the ``stereo`` profile, and ``0`` otherwise (pure ``gt`` / ``da3``).
    Note: When Stereo is present, ``gap_tol=1`` is applied to all axes (including
    DA3 ``+X``) via the unified occupancy grid raycast.
    """
    val = int(raw_value)
    if val >= 0:
        return val
    gap = int(resolve_depth_source_defaults(depth_source)["unknown_gap_tolerance_cells"])
    # Stereo 含有時は全軸（DA3 +X 含む）に gap_tol=1 を適用して単一セル欠損での誤停止を防ぐ。
    if gap == 0 and any(str(getattr(src, "profile", "") or "").strip().lower() == "stereo" for src in extra_sources):
        return 1
    return gap


def resolve_depth_timeout(raw_timeout: float, depth_source: str) -> float:
    """Resolve ``guidance.depth.timeout``: ``<= 0`` uses profile default (1.0 s GT/DA3, 1.8 s stereo)."""
    val = float(raw_timeout)
    if val > 0.0:
        return val
    return float(resolve_depth_source_defaults(depth_source)["depth_timeout_s"])


def parse_extra_depth_sources(
    raw: str,
    *,
    default_min_range: Optional[float] = None,
    default_max_range: Optional[float] = None,
) -> list[DepthSourceConfig]:
    """Parse ``guidance.depth.extra_sources`` JSON string into validated configs.

    ``""`` or ``"[]"`` returns ``[]``. Raises ``ValueError`` on invalid JSON,
    unrecognized keys, invalid types/ranges (including effective range bounds
    against ``default_min_range`` / ``default_max_range`` when provided),
    duplicate names, or reserved ``"primary"`` name.
    """
    if not isinstance(raw, str):
        raise ValueError("guidance.depth.extra_sources must be a JSON string")
    text = raw.strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"guidance.depth.extra_sources invalid JSON: {exc}") from exc
    if not isinstance(parsed, list):
        raise ValueError("guidance.depth.extra_sources must decode to a JSON list")

    configs: list[DepthSourceConfig] = []
    seen_names: set[str] = set()
    for idx, entry in enumerate(parsed):
        if not isinstance(entry, dict):
            raise ValueError(f"guidance.depth.extra_sources[{idx}] must be a dict")
        unknown_keys = sorted(set(entry.keys()) - _EXTRA_DEPTH_SOURCE_ALLOWED_KEYS)
        if unknown_keys:
            raise ValueError(
                f"guidance.depth.extra_sources[{idx}] has unrecognized keys: {unknown_keys}"
            )

        topic_raw = entry.get("topic")
        if not isinstance(topic_raw, str) or not topic_raw.strip():
            raise ValueError(f"guidance.depth.extra_sources[{idx}].topic must be a non-empty string")
        topic = topic_raw.strip()

        if "name" not in entry or entry["name"] is None:
            name = f"extra_{idx}"
        else:
            name_raw = entry["name"]
            if not isinstance(name_raw, str) or not name_raw.strip():
                raise ValueError(f"guidance.depth.extra_sources[{idx}].name must be a non-empty string")
            name = name_raw.strip()
        if name == "primary":
            raise ValueError("guidance.depth.extra_sources cannot use reserved name 'primary'")
        if name in seen_names:
            raise ValueError(f"guidance.depth.extra_sources has duplicate source name {name!r}")
        seen_names.add(name)

        cam_info_raw = entry.get("camera_info_topic", None)
        if cam_info_raw is None:
            camera_info_topic = None
        elif isinstance(cam_info_raw, str) and cam_info_raw.strip():
            camera_info_topic = cam_info_raw.strip()
        else:
            raise ValueError(
                f"guidance.depth.extra_sources[{idx}].camera_info_topic must be a non-empty string or null"
            )

        profile_raw = entry.get("profile", None)
        if profile_raw is None:
            # Infer legacy YAML entries that omit 'profile' from source name to avoid
            # shrinking stereo defaults (pose_wait_s=0.8, max_pending=6) to GT (0.5, 2).
            name_lower = name.lower()
            if "stereo" in name_lower:
                profile_str = "stereo"
            elif "da3" in name_lower:
                profile_str = "da3"
            else:
                profile_str = "gt"
            if name not in _warned_omitted_profile_names:
                _warned_omitted_profile_names.add(name)
                logger.warning(
                    "guidance.depth.extra_sources[%d] (%r) omitted 'profile'; inferred %r from name",
                    idx,
                    name,
                    profile_str,
                )
        elif isinstance(profile_raw, str) and profile_raw.strip():
            profile_str = profile_raw.strip()
        else:
            raise ValueError(
                f"guidance.depth.extra_sources[{idx}].profile must be a non-empty string or null"
            )
        try:
            profile_defaults = resolve_depth_source_defaults(profile_str)
        except ValueError as exc:
            raise ValueError(f"guidance.depth.extra_sources[{idx}].profile invalid: {exc}") from exc
        profile = str(profile_defaults["profile"])

        role_raw = entry.get("role", None)
        if role_raw is None:
            role = "auxiliary"
        elif isinstance(role_raw, str) and role_raw.strip().lower() in _EXTRA_DEPTH_SOURCE_ROLES:
            role = role_raw.strip().lower()
        else:
            raise ValueError(
                f"guidance.depth.extra_sources[{idx}].role must be 'required' or 'auxiliary'"
            )

        if "allow_free_clear" not in entry or entry["allow_free_clear"] is None:
            # Profile default is True (Pillar 4b-2) to clear receding obstacle ghosts;
            # explicit YAML boolean overrides this per source.
            allow_free_clear_raw = bool(profile_defaults["allow_free_clear"])
        else:
            allow_free_clear_raw = entry["allow_free_clear"]
            if not isinstance(allow_free_clear_raw, bool):
                raise ValueError(
                    f"guidance.depth.extra_sources[{idx}].allow_free_clear must be a bool"
                )

        min_range_raw = entry.get("min_range", None)
        if min_range_raw is None:
            min_range = None
        elif isinstance(min_range_raw, (int, float)) and not isinstance(min_range_raw, bool):
            min_range = float(min_range_raw)
            if not math.isfinite(min_range) or min_range < 0.0:
                raise ValueError(
                    f"guidance.depth.extra_sources[{idx}].min_range must be finite >= 0.0"
                )
        else:
            raise ValueError(f"guidance.depth.extra_sources[{idx}].min_range must be a number or null")

        max_range_raw = entry.get("max_range", None)
        if max_range_raw is None:
            max_range = None
        elif isinstance(max_range_raw, (int, float)) and not isinstance(max_range_raw, bool):
            max_range = float(max_range_raw)
            if not math.isfinite(max_range) or max_range <= 0.0:
                raise ValueError(
                    f"guidance.depth.extra_sources[{idx}].max_range must be finite > 0.0"
                )
        else:
            raise ValueError(f"guidance.depth.extra_sources[{idx}].max_range must be a number or null")

        eff_min = min_range if min_range is not None else default_min_range
        eff_max = max_range if max_range is not None else default_max_range
        if eff_min is not None and eff_max is not None and eff_min >= eff_max:
            raise ValueError(
                f"guidance.depth.extra_sources[{idx}] requires effective min_range ({eff_min}) < max_range ({eff_max})"
            )

        skip_pixel_raw = entry.get("skip_pixel", None)
        if skip_pixel_raw is None:
            skip_pixel = None
        elif isinstance(skip_pixel_raw, int) and not isinstance(skip_pixel_raw, bool):
            if skip_pixel_raw < 1:
                raise ValueError(f"guidance.depth.extra_sources[{idx}].skip_pixel must be >= 1")
            skip_pixel = int(skip_pixel_raw)
        else:
            raise ValueError(f"guidance.depth.extra_sources[{idx}].skip_pixel must be an int >= 1 or null")

        timeout_raw = entry.get("timeout", None)
        if timeout_raw is None:
            timeout = float(profile_defaults["depth_timeout_s"])
        elif isinstance(timeout_raw, (int, float)) and not isinstance(timeout_raw, bool):
            timeout = float(timeout_raw)
            if not math.isfinite(timeout) or timeout <= 0.0:
                raise ValueError(
                    f"guidance.depth.extra_sources[{idx}].timeout must be finite > 0.0"
                )
        else:
            raise ValueError(f"guidance.depth.extra_sources[{idx}].timeout must be a number or null")

        pose_wait_raw = entry.get("pose_wait_s", None)
        if pose_wait_raw is None:
            pose_wait_s = float(profile_defaults["pose_wait_s"])
        elif isinstance(pose_wait_raw, (int, float)) and not isinstance(pose_wait_raw, bool):
            pose_wait_s = float(pose_wait_raw)
            if not math.isfinite(pose_wait_s) or pose_wait_s < 0.0:
                raise ValueError(
                    f"guidance.depth.extra_sources[{idx}].pose_wait_s must be finite >= 0.0"
                )
        else:
            raise ValueError(f"guidance.depth.extra_sources[{idx}].pose_wait_s must be a number or null")

        max_pending_raw = entry.get("max_pending", None)
        if max_pending_raw is None:
            max_pending = int(profile_defaults["max_pending"])
        elif isinstance(max_pending_raw, int) and not isinstance(max_pending_raw, bool):
            if max_pending_raw < 1:
                raise ValueError(f"guidance.depth.extra_sources[{idx}].max_pending must be >= 1")
            max_pending = int(max_pending_raw)
        else:
            raise ValueError(f"guidance.depth.extra_sources[{idx}].max_pending must be an int >= 1 or null")

        configs.append(
            DepthSourceConfig(
                name=name,
                topic=topic,
                camera_info_topic=camera_info_topic,
                profile=profile,
                role=role,
                allow_free_clear=allow_free_clear_raw,
                min_range=min_range,
                max_range=max_range,
                skip_pixel=skip_pixel,
                timeout=timeout,
                pose_wait_s=pose_wait_s,
                max_pending=max_pending,
            )
        )
    return configs


def validate_sfc_backend(name, value):
    """Validate an ``sfc_backend`` ROS 2 parameter value.

    Accepts strings in :data:`SFC_BACKENDS` (``{"box", "emvp", "firi"}``),
    normalized to stripped lowercase. Raises ``ValueError`` otherwise.
    """
    if not isinstance(value, str):
        raise ValueError(
            "%s must be one of %s (got %r)" % (name, sorted(SFC_BACKENDS), value)
        )
    normalized = value.strip().lower()
    if normalized not in SFC_BACKENDS:
        raise ValueError(
            "%s must be one of %s (got %r)" % (name, sorted(SFC_BACKENDS), value)
        )
    return normalized


def goal_sfc_backends(node):
    """Read and validate the latched per-planner ``sfc_backend`` parameters."""
    return {
        key: validate_sfc_backend(param_name, node.get_parameter(param_name).value)
        for param_name, key in SFC_BACKEND_PARAM_KEYS.items()
    }


def validate_look_at_target_position(value):
    """Validate ``guidance.look_at_target_position`` (``[]`` or finite ``[x, y, z]``).

    Returns ``None`` when unset (``None`` or empty sequence), or a float
    ``np.ndarray`` of shape ``(3,)``. Raises ``ValueError`` otherwise.
    """
    if value is None:
        return None
    if isinstance(value, (str, bytes)):
        raise ValueError("guidance.look_at_target_position must be [] or [x, y, z]")
    try:
        items = list(value)
    except TypeError as exc:
        raise ValueError("guidance.look_at_target_position must be [] or [x, y, z]") from exc
    if len(items) == 0:
        return None
    if len(items) != 3:
        raise ValueError(
            "guidance.look_at_target_position must have 0 or 3 elements (got %d)"
            % len(items)
        )
    try:
        arr = np.array([float(x) for x in items], dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("guidance.look_at_target_position entries must be numbers") from exc
    if not np.all(np.isfinite(arr)):
        raise ValueError("guidance.look_at_target_position entries must be finite")
    return arr


def build_look_at_target_fn(tf_client, target_frame="", target_position=None):
    """Build a per-goal ``() -> np.ndarray | None`` callback for ``attitude_mode="look_at"``.

    Priority: non-empty ``target_frame`` (live TF lookup against
    ``tf_client.reference_frame``, returning ``None`` when TF is unavailable),
    otherwise a latched fixed 3D ``target_position``. Raises ``ValueError`` if
    both are unset or ``target_position`` is invalid.
    """
    frame = "" if target_frame is None else str(target_frame).strip()
    pos = validate_look_at_target_position(target_position)
    if frame:
        if tf_client is None:
            raise ValueError("look_at_target_frame=%r requires a TF client" % frame)

        def _lookup_tf():
            transform = tf_client.get_transform(
                target_frame=tf_client.reference_frame, source_frame=frame
            )
            if transform is None:
                return None
            tr = transform.transform.translation
            return np.array([float(tr.x), float(tr.y), float(tr.z)], dtype=float)

        return _lookup_tf
    if pos is not None:
        latched = pos.copy()
        return lambda: latched.copy()
    raise ValueError(
        "attitude_reference_mode='look_at' requires guidance.look_at_target_frame "
        "or guidance.look_at_target_position"
    )


def declare_guidance_params(node, static_descriptor, dynamic_descriptor=None):
    for name, default in GUIDANCE_PARAM_DEFAULTS.items():
        if name in STATIC_PARAMS:
            descriptor = static_descriptor
        elif name in DYNAMIC_TYPING_PARAMS:
            descriptor = dynamic_descriptor
        else:
            descriptor = None
        node.declare_parameter(name, default, descriptor)


def goal_motion_profile(node, overrides=()):
    """Return the selected profile, its attitude mode, and goal execute options.

    ``overrides`` contains profile fields explicitly set after the selected
    profile. Their current parameter values take precedence for the next goal.
    """
    profile = str(node.get_parameter("guidance.motion_profile").value)
    selected_values = MOTION_PROFILES.get(profile)
    if selected_values is None:
        raise ValueError("guidance.motion_profile must be one of %s" % sorted(MOTION_PROFILES))
    kwargs = {key: kind(node.get_parameter("guidance." + name).value)
              for key, (name, kind) in _GOAL_EXECUTE_PARAMS.items()}
    spacing = float(node.get_parameter("guidance.minco_attitude_resample_spacing_m").value)
    kwargs["minco_attitude_resample_spacing_m"] = spacing if spacing > 0.0 else None
    profile_values = dict(selected_values)
    direct_overrides = frozenset(overrides)
    attitude_mode = profile_values.pop(
        "attitude_reference_mode",
        str(node.get_parameter("guidance.attitude_reference_mode").value),
    )
    if "attitude_reference_mode" in direct_overrides:
        attitude_mode = str(node.get_parameter("guidance.attitude_reference_mode").value)
    for key in direct_overrides:
        if key != "attitude_reference_mode" and key in kwargs:
            profile_values[key] = kwargs[key]
    kwargs.update(profile_values)
    if attitude_mode == "look_at" and "align_at_arrival" not in direct_overrides:
        kwargs["align_at_arrival"] = False
    return profile, attitude_mode, kwargs
