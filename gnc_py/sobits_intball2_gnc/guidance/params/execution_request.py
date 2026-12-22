"""Immutable domain parameter dataclasses and ``ExecutionRequest`` middleware.

PR-2 (``[Pure Refactor]``): every field default matches the pre-PR-2
``GuidanceExecutor.execute()`` signature bit-for-bit so that
``guidance.py -> guidance_executor.py -> tracker_builder.py`` can pass a single
:class:`ExecutionRequest` transparently without changing runtime behavior.
"""

from dataclasses import dataclass, field, fields
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

from sobits_intball2_gnc.guidance.guidance_params import (
    RELATIVE_GOAL_OVERRIDES,
    goal_motion_profile,
)
from sobits_intball2_gnc.guidance.planners.minco.replan_minco_tracker import (
    DEFAULT_LOCAL_REPLAN_PERIOD_S,
    DEFAULT_PLANNING_HORIZON_M,
)

DEFAULT_DIRECT_FORCE_STALE_TIMEOUT_S = 0.80


def _opt_bool(value: Any) -> Optional[bool]:
    return None if value is None else bool(value)


def _opt_float(value: Any) -> Optional[float]:
    return None if value is None else float(value)


@dataclass(frozen=True)
class DepthSourceSpec:
    """Immutable spec for one depth camera source (mirrors ``DepthSourceConfig``)."""

    name: str
    topic: str
    camera_info_topic: Optional[str] = None
    profile: str = "gt"
    role: str = "auxiliary"
    allow_free_clear: bool = True
    min_range: Optional[float] = None
    max_range: Optional[float] = None
    skip_pixel: Optional[int] = None
    timeout: Optional[float] = None
    pose_wait_s: Optional[float] = None
    max_pending: Optional[int] = None

    @classmethod
    def from_config(cls, cfg: Any) -> "DepthSourceSpec":
        """Build from a ``guidance_params.DepthSourceConfig`` (or duck-typed object)."""
        return cls(
            name=cfg.name,
            topic=cfg.topic,
            camera_info_topic=getattr(cfg, "camera_info_topic", None),
            profile=getattr(cfg, "profile", "gt"),
            role=getattr(cfg, "role", "auxiliary"),
            allow_free_clear=bool(getattr(cfg, "allow_free_clear", True)),
            min_range=getattr(cfg, "min_range", None),
            max_range=getattr(cfg, "max_range", None),
            skip_pixel=getattr(cfg, "skip_pixel", None),
            timeout=getattr(cfg, "timeout", None),
            pose_wait_s=getattr(cfg, "pose_wait_s", None),
            max_pending=getattr(cfg, "max_pending", None),
        )


@dataclass(frozen=True)
class MotionConfig:
    """Goal motion, alignment, and attitude-reference parameters."""

    target_speed: Optional[float] = 0.5
    face_travel: bool = True
    attitude_mode: Optional[str] = None
    look_at_camera: str = "main"
    align_at_arrival: bool = True
    pre_align: bool = True
    look_at_target_frame: str = ""
    look_at_target_position: Tuple[float, ...] = ()
    look_at_target_fn: Optional[Callable[[], Any]] = None
    align_at_arrival_camera: str = "main"
    via_waypoints: Optional[Tuple[Any, ...]] = None


@dataclass(frozen=True)
class PlannerConfig:
    """Global route and local trajectory planner parameters."""

    trajectory_tracking_mode: str = "replan_space_gcopter"
    global_planner: str = "astar"

    # MINCO
    minco_via_half_width: float = 0.0
    minco_attitude_resample_spacing_m: Optional[float] = 0.3
    minco_wrench_safety_margin: float = 0.7
    minco_freetime: bool = False
    minco_local_replan_period: float = DEFAULT_LOCAL_REPLAN_PERIOD_S
    minco_planning_horizon_m: float = 4.0
    minco_local_max_vel: Optional[float] = 0.15
    minco_async_replan: bool = True
    minco_obstacle_avoidance: bool = False
    minco_local_piece_length_m: Optional[float] = 1.5
    minco_obstacle_clearance_soft: float = 0.2
    minco_obstacle_clearance: Optional[float] = 0.1
    minco_obstacle_lbfgs_delta: float = 1e-3
    minco_report_wrench_use: bool = True
    minco_envelope: bool = True
    minco_accel_limit: float = 0.0563
    minco_ang_accel_limit: float = 0.602

    # Minimum snap
    min_snap_order: int = 4
    min_snap_optimize_segment_times: bool = True

    # RRT*
    rrt_star_lookahead_m: float = 0.11
    rrt_star_ompl_solve_time_s: float = 0.1
    rrt_star_max_attempts: int = 50
    rrt_star_collision_check_period: float = 0.05
    rrt_star_goal_facing_hold_m: float = 0.3
    rrt_star_path_facing_ahead_m: float = 0.5
    rrt_star_path_facing_max_rate_deg: float = 20.0
    rrt_star_bounds: Tuple[float, ...] = (9.6, -11.9, 3.6, 12.3, -2.4, 6.0)

    # GCOPTER
    gcopter_local_max_vel: float = 0.15
    gcopter_replan_period: float = 1.0
    gcopter_goal_facing_hold_m: float = 0.3
    gcopter_path_facing_max_rate_deg: float = 20.0
    gcopter_use_physical_stop_envelope: Optional[bool] = True
    gcopter_rho_stop: Optional[float] = 0.88
    gcopter_strict_hold_clearance: Optional[bool] = True
    gcopter_sfc_fallback_to_box: Optional[bool] = True
    gcopter_human_hard_floor_m: Optional[float] = 0.25
    gcopter_clearance_aware_astar: Optional[bool] = True
    gcopter_clearance_preserving_shortcut: Optional[bool] = True
    gcopter_truncate_fix_stub: Optional[bool] = True
    gcopter_low_speed_stretch_guard: Optional[bool] = True
    gcopter_overextension_guard: Optional[bool] = True

    # GuSTO
    gusto_local_max_vel: float = 0.15
    gusto_replan_period: float = 1.0
    gusto_goal_facing_hold_m: float = 0.3
    gusto_path_facing_max_rate_deg: float = 20.0
    gusto_clearance_aware_astar: Optional[bool] = False
    gusto_clearance_preserving_shortcut: Optional[bool] = False

    # SCvx
    scvx_local_max_vel: float = 0.15
    scvx_replan_period: float = 1.0
    scvx_goal_facing_hold_m: float = 0.3
    scvx_path_facing_max_rate_deg: float = 20.0
    scvx_clearance_aware_astar: Optional[bool] = False
    scvx_clearance_preserving_shortcut: Optional[bool] = False

    # DIAL-MPC
    dial_mpc_local_max_vel: float = 0.15
    dial_mpc_control_dt: float = 0.10
    dial_mpc_horizon: int = 25
    dial_mpc_n_sample: int = 256
    dial_mpc_n_diffuse: int = 3
    dial_mpc_goal_facing_hold_m: float = 0.30
    dial_mpc_path_facing_max_rate_deg: float = 18.0
    dial_mpc_stale_timeout: float = DEFAULT_DIRECT_FORCE_STALE_TIMEOUT_S

    # IPC-MPC
    ipc_local_max_vel: float = 0.15
    ipc_control_dt: float = 0.10
    ipc_horizon: int = 20
    ipc_mpc_dt: float = 0.35
    ipc_goal_facing_hold_m: float = 0.30
    ipc_path_facing_max_rate_deg: float = 18.0
    ipc_stale_timeout: float = DEFAULT_DIRECT_FORCE_STALE_TIMEOUT_S
    ipc_human_hard_floor_m: Optional[float] = 0.0
    ipc_clearance_aware_astar: Optional[bool] = False
    ipc_clearance_preserving_shortcut: Optional[bool] = False


@dataclass(frozen=True)
class SafetyConfig:
    """Safety Gatekeeper, braking cap, and replan-timing parameters."""

    braking_cap_enabled: Optional[bool] = True
    braking_tau_gk_s: float = 0.50
    braking_c_poly: float = 1.875
    braking_margin_m: float = 0.120
    braking_rho_stop: float = 0.88

    safety_gatekeeper_enabled: Optional[bool] = True
    safety_monitor_rate_hz: float = 10.0
    safety_lookahead_s: float = 2.0
    safety_robot_radius_m: float = 0.10
    safety_human_hard_floor_m: float = 0.09
    safety_safe_hold_resume_m: float = 0.145
    safety_static_hard_floor_m: float = 0.04
    safety_static_resume_margin_m: float = 0.02
    safety_backup_stop_resume_s: float = 0.5
    safety_stop_max_duration_s: float = 12.0
    safety_backup_require_known_free: bool = True
    safety_unknown_gap_tolerance_cells: int = -1

    replan_forward_dt: float = 1.0
    replan_solve_overrun_s: float = 3.0

    safety_cluster_radius_m: float = 0.35
    safety_cluster_reappear_window_s: float = 10.0
    safety_cluster_move_range_m: float = 0.60
    safety_retreat_min_dist_m: float = 0.05
    safety_retreat_max_dist_m: float = 0.15
    safety_retreat_max_speed_mps: float = 0.05
    safety_max_retreat_attempts: int = 2
    safety_safe_hold_max_duration_s: float = 10.0
    safety_max_safe_hold_entries: int = 3
    safety_progress_check_enabled: bool = True
    safety_progress_window_s: float = 18.0
    safety_progress_min_net_dist_m: float = 0.08
    safety_progress_min_angle_deg: float = 15.0
    safety_progress_hard_window_s: Optional[float] = 60.0
    safety_depth_delay_margin_gt_m: float = 0.13
    safety_depth_delay_margin_stereo_m: float = 0.31
    safety_depth_delay_margin_da3_m: float = 0.22


@dataclass(frozen=True)
class EscapeFovConfig:
    """Static escape, FOV alignment, and low-speed heading smoothing parameters."""

    smooth_low_speed_heading: Optional[bool] = True
    fov_alignment_enabled: Optional[bool] = True
    fov_alignment_max_angle_deg: float = 35.0
    fov_alignment_min_speed_mps: float = 0.02
    fov_alignment_retreat_max_speed_mps: float = 0.05

    static_escape_enabled: Optional[bool] = True
    static_escape_speed_mps: float = 0.04
    static_escape_max_dist_m: float = 0.25
    static_escape_look_timeout_s: float = 6.0
    static_escape_push_timeout_s: float = 9.25
    static_escape_max_attempts: int = 2
    static_escape_align_tol_deg: float = 15.0


@dataclass(frozen=True)
class PerceptionConfig:
    """Reference-route visibility/start-escape and depth-source specifications."""

    reference_route_visible_free_prefix_m: float = 1.5
    reference_route_allow_start_escape: bool = True
    reference_route_start_escape_max_m: float = 0.25
    depth_sources: Tuple[DepthSourceSpec, ...] = ()
    required_sources: Optional[Tuple[str, ...]] = None


_DOMAIN_FIELD_MAP: Dict[str, str] = {}
for _domain_name, _domain_cls in (
    ("motion", MotionConfig),
    ("planner", PlannerConfig),
    ("safety", SafetyConfig),
    ("escape_fov", EscapeFovConfig),
    ("perception", PerceptionConfig),
):
    for _f in fields(_domain_cls):
        if _domain_name == "perception" and _f.name == "depth_sources":
            continue
        _DOMAIN_FIELD_MAP[_f.name] = _domain_name


@dataclass(frozen=True)
class ExecutionRequest:
    """Single immutable request bundling all 5 guidance parameter domains."""

    motion: MotionConfig = field(default_factory=MotionConfig)
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    escape_fov: EscapeFovConfig = field(default_factory=EscapeFovConfig)
    perception: PerceptionConfig = field(default_factory=PerceptionConfig)

    @classmethod
    def from_kwargs(
        cls,
        depth_sources: Sequence[DepthSourceSpec] = (),
        **kwargs: Any,
    ) -> "ExecutionRequest":
        """Build an :class:`ExecutionRequest` from flat legacy ``execute()`` kwargs."""
        unknown = sorted(k for k in kwargs if k not in _DOMAIN_FIELD_MAP)
        if unknown:
            raise TypeError(
                "ExecutionRequest.from_kwargs() got unexpected keyword argument(s): %s"
                % ", ".join(repr(k) for k in unknown)
            )
        buckets: Dict[str, Dict[str, Any]] = {
            "motion": {},
            "planner": {},
            "safety": {},
            "escape_fov": {},
            "perception": {},
        }
        for key, value in kwargs.items():
            buckets[_DOMAIN_FIELD_MAP[key]][key] = value
        if depth_sources:
            buckets["perception"]["depth_sources"] = tuple(depth_sources)
        return cls(
            motion=MotionConfig(**buckets["motion"]),
            planner=PlannerConfig(**buckets["planner"]),
            safety=SafetyConfig(**buckets["safety"]),
            escape_fov=EscapeFovConfig(**buckets["escape_fov"]),
            perception=PerceptionConfig(**buckets["perception"]),
        )

    @classmethod
    def from_guidance_node(
        cls,
        node: Any,
        overrides: Sequence[str] = (),
        *,
        via_waypoints: Optional[Sequence[Any]] = None,
        look_at_target_fn: Optional[Callable[[], Any]] = None,
        relative: bool = False,
        depth_sources: Sequence[DepthSourceSpec] = (),
    ) -> Tuple[str, str, "ExecutionRequest"]:
        """Construct ``(profile, attitude_mode, ExecutionRequest)`` from ``GuidanceNode``."""
        profile, mode, execute_kwargs = goal_motion_profile(node, overrides)
        if relative:
            execute_kwargs.update(RELATIVE_GOAL_OVERRIDES)
            mode = "fixed"
            look_at_target_fn = None
        execute_kwargs["face_travel"] = mode == "face_travel"
        execute_kwargs["attitude_mode"] = mode
        execute_kwargs["look_at_target_fn"] = look_at_target_fn
        if via_waypoints is not None:
            execute_kwargs["via_waypoints"] = tuple(via_waypoints)
        return profile, mode, cls.from_kwargs(depth_sources=depth_sources, **execute_kwargs)

    def _shared_replan_local_options(self) -> Dict[str, Any]:
        """Single source for the safety/escape/FOV/braking options shared by replan local planners."""
        s = self.safety
        ef = self.escape_fov
        p = self.planner
        return {
            "rho_stop": _opt_float(p.gcopter_rho_stop),
            "human_hard_floor_m": _opt_float(p.gcopter_human_hard_floor_m),
            "smooth_low_speed_heading": _opt_bool(ef.smooth_low_speed_heading),
            "fov_alignment_enabled": _opt_bool(ef.fov_alignment_enabled),
            "fov_alignment_max_angle_deg": float(ef.fov_alignment_max_angle_deg),
            "fov_alignment_min_speed_mps": float(ef.fov_alignment_min_speed_mps),
            "fov_alignment_retreat_max_speed_mps": float(ef.fov_alignment_retreat_max_speed_mps),
            "braking_cap_enabled": _opt_bool(s.braking_cap_enabled),
            "braking_tau_gk_s": float(s.braking_tau_gk_s),
            "braking_c_poly": float(s.braking_c_poly),
            "braking_margin_m": float(s.braking_margin_m),
            "braking_rho_stop": float(s.braking_rho_stop),
            "static_escape_enabled": _opt_bool(ef.static_escape_enabled),
            "static_escape_speed_mps": float(ef.static_escape_speed_mps),
            "static_escape_max_dist_m": float(ef.static_escape_max_dist_m),
            "static_escape_look_timeout_s": float(ef.static_escape_look_timeout_s),
            "static_escape_push_timeout_s": float(ef.static_escape_push_timeout_s),
            "static_escape_max_attempts": int(ef.static_escape_max_attempts),
            "static_escape_align_tol_deg": float(ef.static_escape_align_tol_deg),
            "safety_gatekeeper_enabled": _opt_bool(s.safety_gatekeeper_enabled),
            "safety_monitor_rate_hz": float(s.safety_monitor_rate_hz),
            "safety_lookahead_s": float(s.safety_lookahead_s),
            "safety_robot_radius_m": float(s.safety_robot_radius_m),
            "safety_human_hard_floor_m": float(s.safety_human_hard_floor_m),
            "safety_safe_hold_resume_m": float(s.safety_safe_hold_resume_m),
            "safety_static_hard_floor_m": float(s.safety_static_hard_floor_m),
            "safety_static_resume_margin_m": float(s.safety_static_resume_margin_m),
            "safety_backup_stop_resume_s": float(s.safety_backup_stop_resume_s),
            "safety_stop_max_duration_s": float(s.safety_stop_max_duration_s),
            "safety_backup_require_known_free": bool(s.safety_backup_require_known_free),
            "safety_unknown_gap_tolerance_cells": int(s.safety_unknown_gap_tolerance_cells),
            "replan_forward_dt": float(s.replan_forward_dt),
            "replan_solve_overrun_s": float(s.replan_solve_overrun_s),
            "safety_cluster_radius_m": float(s.safety_cluster_radius_m),
            "safety_cluster_reappear_window_s": float(s.safety_cluster_reappear_window_s),
            "safety_cluster_move_range_m": float(s.safety_cluster_move_range_m),
            "safety_retreat_min_dist_m": float(s.safety_retreat_min_dist_m),
            "safety_retreat_max_dist_m": float(s.safety_retreat_max_dist_m),
            "safety_retreat_max_speed_mps": float(s.safety_retreat_max_speed_mps),
            "safety_max_retreat_attempts": int(s.safety_max_retreat_attempts),
            "safety_safe_hold_max_duration_s": float(s.safety_safe_hold_max_duration_s),
            "safety_max_safe_hold_entries": int(s.safety_max_safe_hold_entries),
            "safety_progress_check_enabled": bool(s.safety_progress_check_enabled),
            "safety_progress_window_s": float(s.safety_progress_window_s),
            "safety_progress_min_net_dist_m": float(s.safety_progress_min_net_dist_m),
            "safety_progress_min_angle_deg": float(s.safety_progress_min_angle_deg),
            "safety_progress_hard_window_s": _opt_float(s.safety_progress_hard_window_s),
            "safety_depth_delay_margin_gt_m": float(s.safety_depth_delay_margin_gt_m),
            "safety_depth_delay_margin_stereo_m": float(s.safety_depth_delay_margin_stereo_m),
            "safety_depth_delay_margin_da3_m": float(s.safety_depth_delay_margin_da3_m),
        }

    def to_tracker_options(self, mode: Optional[str] = None) -> Dict[str, Any]:
        """Build the single mode-specific ``options`` dict for ``TrackerBuilder``."""
        p = self.planner
        active_mode = p.trajectory_tracking_mode if mode is None else mode
        if active_mode == "static_minco":
            return {
                "via_half_width": p.minco_via_half_width,
                "attitude_resample_spacing_m": p.minco_attitude_resample_spacing_m,
                "wrench_safety_margin": p.minco_wrench_safety_margin,
            }
        if active_mode == "replan_minco":
            return {
                "via_half_width": p.minco_via_half_width,
                "attitude_resample_spacing_m": p.minco_attitude_resample_spacing_m,
                "wrench_safety_margin": p.minco_wrench_safety_margin,
                "freetime": p.minco_freetime,
                "local_replan_period": p.minco_local_replan_period,
                "planning_horizon_m": p.minco_planning_horizon_m,
                "local_max_vel": p.minco_local_max_vel,
                "async_replan": p.minco_async_replan,
                "obstacle_avoidance": p.minco_obstacle_avoidance,
                "local_piece_length_m": p.minco_local_piece_length_m,
                "obstacle_clearance_soft": p.minco_obstacle_clearance_soft,
                "obstacle_clearance": p.minco_obstacle_clearance,
                "obstacle_lbfgs_delta": p.minco_obstacle_lbfgs_delta,
                "scalar_limits": (
                    None
                    if p.minco_envelope
                    else (p.minco_accel_limit, p.minco_ang_accel_limit)
                ),
                "report_wrench_use": p.minco_report_wrench_use,
            }
        if active_mode == "static_min_snap":
            return {
                "order": p.min_snap_order,
                "optimize_segment_times": p.min_snap_optimize_segment_times,
            }
        if active_mode == "replan_rrt_star":
            return {
                "lookahead_m": p.rrt_star_lookahead_m,
                "ompl_solve_time_s": p.rrt_star_ompl_solve_time_s,
                "max_attempts": int(p.rrt_star_max_attempts),
                "collision_check_period": p.rrt_star_collision_check_period,
                "goal_facing_hold_m": p.rrt_star_goal_facing_hold_m,
                "bounds": list(p.rrt_star_bounds),
                "path_facing_ahead_m": p.rrt_star_path_facing_ahead_m,
                "path_facing_max_rate_deg": p.rrt_star_path_facing_max_rate_deg,
            }
        if active_mode in ("replan_gcopter", "replan_space_gcopter"):
            opts = self._shared_replan_local_options()
            opts.update(
                local_max_vel=p.gcopter_local_max_vel,
                replan_period=p.gcopter_replan_period,
                goal_facing_hold_m=p.gcopter_goal_facing_hold_m,
                path_facing_max_rate_deg=p.gcopter_path_facing_max_rate_deg,
                use_physical_stop_envelope=_opt_bool(p.gcopter_use_physical_stop_envelope),
                strict_hold_clearance=_opt_bool(p.gcopter_strict_hold_clearance),
                sfc_fallback_to_box=_opt_bool(p.gcopter_sfc_fallback_to_box),
                clearance_aware_astar=_opt_bool(p.gcopter_clearance_aware_astar),
                clearance_preserving_shortcut=_opt_bool(p.gcopter_clearance_preserving_shortcut),
                truncate_fix_stub=_opt_bool(p.gcopter_truncate_fix_stub),
                low_speed_stretch_guard=_opt_bool(p.gcopter_low_speed_stretch_guard),
                overextension_guard=_opt_bool(p.gcopter_overextension_guard),
            )
            return opts
        if active_mode == "replan_gusto":
            opts = self._shared_replan_local_options()
            opts.update(
                local_max_vel=p.gusto_local_max_vel,
                replan_period=p.gusto_replan_period,
                goal_facing_hold_m=p.gusto_goal_facing_hold_m,
                path_facing_max_rate_deg=p.gusto_path_facing_max_rate_deg,
                clearance_aware_astar=_opt_bool(p.gusto_clearance_aware_astar),
                clearance_preserving_shortcut=_opt_bool(p.gusto_clearance_preserving_shortcut),
            )
            return opts
        if active_mode == "replan_scvx":
            opts = self._shared_replan_local_options()
            opts.update(
                local_max_vel=p.scvx_local_max_vel,
                replan_period=p.scvx_replan_period,
                goal_facing_hold_m=p.scvx_goal_facing_hold_m,
                path_facing_max_rate_deg=p.scvx_path_facing_max_rate_deg,
                clearance_aware_astar=_opt_bool(p.scvx_clearance_aware_astar),
                clearance_preserving_shortcut=_opt_bool(p.scvx_clearance_preserving_shortcut),
            )
            return opts
        if active_mode == "direct_dial_mpc":
            return {
                "local_max_vel": p.dial_mpc_local_max_vel,
                "control_dt": p.dial_mpc_control_dt,
                "horizon": int(p.dial_mpc_horizon),
                "n_sample": int(p.dial_mpc_n_sample),
                "n_diffuse": int(p.dial_mpc_n_diffuse),
                "goal_facing_hold_m": p.dial_mpc_goal_facing_hold_m,
                "path_facing_max_rate_deg": p.dial_mpc_path_facing_max_rate_deg,
                "stale_timeout": p.dial_mpc_stale_timeout,
            }
        if active_mode == "direct_ipc":
            return {
                "local_max_vel": p.ipc_local_max_vel,
                "control_dt": p.ipc_control_dt,
                "horizon": int(p.ipc_horizon),
                "mpc_dt": p.ipc_mpc_dt,
                "goal_facing_hold_m": p.ipc_goal_facing_hold_m,
                "path_facing_max_rate_deg": p.ipc_path_facing_max_rate_deg,
                "stale_timeout": p.ipc_stale_timeout,
                "human_hard_floor_m": _opt_float(p.ipc_human_hard_floor_m),
                "clearance_aware_astar": _opt_bool(p.ipc_clearance_aware_astar),
                "clearance_preserving_shortcut": _opt_bool(p.ipc_clearance_preserving_shortcut),
            }
        return {}

    def reference_route_clearance_options(self, mode: Optional[str] = None) -> Tuple[bool, bool]:
        """Resolve ``(clearance_aware_astar, clearance_preserving_shortcut)`` for reference routing."""
        p = self.planner
        active_mode = p.trajectory_tracking_mode if mode is None else mode
        if active_mode == "replan_space_gcopter":
            return (
                True if p.gcopter_clearance_aware_astar is None else bool(p.gcopter_clearance_aware_astar),
                True if p.gcopter_clearance_preserving_shortcut is None else bool(p.gcopter_clearance_preserving_shortcut),
            )
        if active_mode == "replan_gcopter":
            return (
                bool(p.gcopter_clearance_aware_astar),
                bool(p.gcopter_clearance_preserving_shortcut),
            )
        if active_mode == "replan_gusto":
            return (
                bool(p.gusto_clearance_aware_astar),
                bool(p.gusto_clearance_preserving_shortcut),
            )
        if active_mode == "replan_scvx":
            return (
                bool(p.scvx_clearance_aware_astar),
                bool(p.scvx_clearance_preserving_shortcut),
            )
        if active_mode in ("replan_ipc", "direct_ipc"):
            return (
                bool(p.ipc_clearance_aware_astar),
                bool(p.ipc_clearance_preserving_shortcut),
            )
        return False, False
