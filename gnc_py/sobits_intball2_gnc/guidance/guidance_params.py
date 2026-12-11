#!/usr/bin/env python3
"""guidance_node parameters: in-code defaults, the read-only set, and the per-goal
read that feeds ``GuidanceExecutor.execute()``.

Split out of ``guidance.py``. The values normally come from
``config/gnc_params.yaml`` (``launch/guidance.launch.py``); a bare ``ros2 run``
uses the defaults here.
"""
import numpy as np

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
    "guidance.trajectory_tracking_mode": "static_minco",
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
    # "replan_gusto" only (GuSTO SCP, optional OSQP via install_scripts/osqp.sh;
    # same conditions as replan_gcopter). Latched per goal.
    "guidance.gusto_local_max_vel": 0.15,
    "guidance.gusto_replan_period": 1.0,
    "guidance.gusto_goal_facing_hold_m": 0.3,
    "guidance.gusto_path_facing_max_rate_deg": 20.0,
    # "replan_ct_scvx" only (continuous-time SCvx, optional OSQP; same conditions
    # as replan_gcopter). Latched per goal.
    "guidance.ct_scvx_local_max_vel": 0.15,
    "guidance.ct_scvx_replan_period": 1.0,
    "guidance.ct_scvx_goal_facing_hold_m": 0.3,
    "guidance.ct_scvx_path_facing_max_rate_deg": 20.0,
    # "replan_corridor_qp" only (piecewise-quintic corridor QP, optional OSQP;
    # same conditions as replan_gcopter). Latched per goal.
    "guidance.corridor_qp_local_max_vel": 0.15,
    "guidance.corridor_qp_replan_period": 1.0,
    "guidance.corridor_qp_goal_facing_hold_m": 0.3,
    "guidance.corridor_qp_path_facing_max_rate_deg": 20.0,
    # "replan_astrobee_qp" only (degree-7 Hermite corridor QP, optional OSQP;
    # same conditions as replan_gcopter). Latched per goal.
    "guidance.astrobee_qp_local_max_vel": 0.15,
    "guidance.astrobee_qp_replan_period": 1.0,
    "guidance.astrobee_qp_goal_facing_hold_m": 0.3,
    "guidance.astrobee_qp_path_facing_max_rate_deg": 20.0,
    # "replan_dynus" only (ST-SFC MINVO Bezier QP + safe/contingency + yaw B-spline,
    # optional OSQP; supports face_travel and look_at, needs global_planner=astar
    # and obstacle_source=depth). Latched per goal.
    "guidance.dynus_local_max_vel": 0.15,
    "guidance.dynus_replan_period": 1.0,
    "guidance.dynus_goal_facing_hold_m": 0.3,
    "guidance.dynus_path_facing_max_rate_deg": 20.0,
    # "direct_dial_mpc" only (10 Hz diffusion-annealed sampling MPC with direct force).
    "guidance.dial_mpc_local_max_vel": 0.15,
    "guidance.dial_mpc_control_dt": 0.10,
    "guidance.dial_mpc_horizon": 25,
    "guidance.dial_mpc_n_sample": 256,
    "guidance.dial_mpc_n_diffuse": 3,
    "guidance.dial_mpc_goal_facing_hold_m": 0.30,
    "guidance.dial_mpc_path_facing_max_rate_deg": 18.0,
    "guidance.dial_mpc_stale_timeout": 0.30,
    # "direct_mppi" only (1-stage MPPI preset of DIAL-MPC with direct force).
    "guidance.mppi_local_max_vel": 0.15,
    "guidance.mppi_control_dt": 0.10,
    "guidance.mppi_horizon": 25,
    "guidance.mppi_n_sample": 512,
    "guidance.mppi_goal_facing_hold_m": 0.30,
    "guidance.mppi_path_facing_max_rate_deg": 18.0,
    "guidance.mppi_stale_timeout": 0.30,
    # "direct_ipc" only (10 Hz OSQP SFC + sparse linear MPC with direct force).
    "guidance.ipc_local_max_vel": 0.15,
    "guidance.ipc_control_dt": 0.10,
    "guidance.ipc_horizon": 20,
    "guidance.ipc_mpc_dt": 0.35,
    "guidance.ipc_goal_facing_hold_m": 0.30,
    "guidance.ipc_path_facing_max_rate_deg": 18.0,
    "guidance.ipc_stale_timeout": 0.30,
    # replan_minco obstacle avoidance (docs/2026-09-24_obstacle_avoidance_
    # production_integration_plan.md). The map/grid ones are read once at startup;
    # the minco_* ones latch per goal like the rest.
    "guidance.obstacle_map_file": "jem_octomap.bt",  # relative = share/maps/; "" = no static map
    "guidance.obstacle_grid_resolution": 0.05,
    # Robot radius 0.1 m + 0.1 m margin, applied in whole cells (0.15 = 0.2 at 0.1 m resolution).
    "guidance.obstacle_grid_inflation": 0.2,
    "guidance.minco_obstacle_avoidance": False,
    # "straight": the local planner aims along the chord to the goal, as
    # EGO-Planner v2 does. "astar": an A*6 route planned once before departure,
    # shared with the JAXA baseline so the two differ only in the local layer
    # (docs/minco_astar_reference_global.md 2).
    "guidance.global_planner": "straight",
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
    "guidance.obstacle_source": "boxes",
    "guidance.depth.topic": "/virtual_camera/main/depth",
    # No integrated frame for this long (on the TF stamps' clock) -> stop and hold.
    "guidance.depth.timeout": 1.0,
    "guidance.depth.skip_pixel": 1,
    "guidance.depth.min_range": 0.25,
    "guidance.depth.max_range": 3.0,
    "guidance.depth.p_hit": 0.65,
    "guidance.depth.p_miss": 0.35,
    "guidance.depth.p_min": 0.12,
    "guidance.depth.p_max": 0.90,
    "guidance.depth.p_occ": 0.80,
    "guidance.depth.marker_period": 1.0,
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
    "guidance.depth.topic", "guidance.depth.timeout", "guidance.depth.skip_pixel",
    "guidance.depth.min_range", "guidance.depth.max_range", "guidance.depth.p_hit",
    "guidance.depth.p_miss", "guidance.depth.p_min", "guidance.depth.p_max",
    "guidance.depth.p_occ", "guidance.depth.marker_period",
    "guidance.relative_move_max_distance",
})

OBSTACLE_SOURCES = frozenset({"boxes", "depth"})

ATTITUDE_REFERENCE_MODES = frozenset({"fixed", "face_travel", "look_at"})
CAMERA_NAMES = frozenset({"main", "stereo"})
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
    "gusto_local_max_vel": ("gusto_local_max_vel", float),
    "gusto_replan_period": ("gusto_replan_period", float),
    "gusto_goal_facing_hold_m": ("gusto_goal_facing_hold_m", float),
    "gusto_path_facing_max_rate_deg": ("gusto_path_facing_max_rate_deg", float),
    "ct_scvx_local_max_vel": ("ct_scvx_local_max_vel", float),
    "ct_scvx_replan_period": ("ct_scvx_replan_period", float),
    "ct_scvx_goal_facing_hold_m": ("ct_scvx_goal_facing_hold_m", float),
    "ct_scvx_path_facing_max_rate_deg": ("ct_scvx_path_facing_max_rate_deg", float),
    "corridor_qp_local_max_vel": ("corridor_qp_local_max_vel", float),
    "corridor_qp_replan_period": ("corridor_qp_replan_period", float),
    "corridor_qp_goal_facing_hold_m": ("corridor_qp_goal_facing_hold_m", float),
    "corridor_qp_path_facing_max_rate_deg": ("corridor_qp_path_facing_max_rate_deg", float),
    "astrobee_qp_local_max_vel": ("astrobee_qp_local_max_vel", float),
    "astrobee_qp_replan_period": ("astrobee_qp_replan_period", float),
    "astrobee_qp_goal_facing_hold_m": ("astrobee_qp_goal_facing_hold_m", float),
    "astrobee_qp_path_facing_max_rate_deg": ("astrobee_qp_path_facing_max_rate_deg", float),
    "dynus_local_max_vel": ("dynus_local_max_vel", float),
    "dynus_replan_period": ("dynus_replan_period", float),
    "dynus_goal_facing_hold_m": ("dynus_goal_facing_hold_m", float),
    "dynus_path_facing_max_rate_deg": ("dynus_path_facing_max_rate_deg", float),
    "dial_mpc_local_max_vel": ("dial_mpc_local_max_vel", float),
    "dial_mpc_control_dt": ("dial_mpc_control_dt", float),
    "dial_mpc_horizon": ("dial_mpc_horizon", int),
    "dial_mpc_n_sample": ("dial_mpc_n_sample", int),
    "dial_mpc_n_diffuse": ("dial_mpc_n_diffuse", int),
    "dial_mpc_goal_facing_hold_m": ("dial_mpc_goal_facing_hold_m", float),
    "dial_mpc_path_facing_max_rate_deg": ("dial_mpc_path_facing_max_rate_deg", float),
    "dial_mpc_stale_timeout": ("dial_mpc_stale_timeout", float),
    "mppi_local_max_vel": ("mppi_local_max_vel", float),
    "mppi_control_dt": ("mppi_control_dt", float),
    "mppi_horizon": ("mppi_horizon", int),
    "mppi_n_sample": ("mppi_n_sample", int),
    "mppi_goal_facing_hold_m": ("mppi_goal_facing_hold_m", float),
    "mppi_path_facing_max_rate_deg": ("mppi_path_facing_max_rate_deg", float),
    "mppi_stale_timeout": ("mppi_stale_timeout", float),
    "ipc_local_max_vel": ("ipc_local_max_vel", float),
    "ipc_control_dt": ("ipc_control_dt", float),
    "ipc_horizon": ("ipc_horizon", int),
    "ipc_mpc_dt": ("ipc_mpc_dt", float),
    "ipc_goal_facing_hold_m": ("ipc_goal_facing_hold_m", float),
    "ipc_path_facing_max_rate_deg": ("ipc_path_facing_max_rate_deg", float),
    "ipc_stale_timeout": ("ipc_stale_timeout", float),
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
