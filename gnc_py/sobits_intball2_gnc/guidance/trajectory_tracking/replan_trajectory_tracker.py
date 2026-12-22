#!/usr/bin/env python3
"""Generic replanning trajectory tracker for local planners (ROS-agnostic).

Every ``replan_period`` the local trajectory is re-solved by ``planner``
from the measured position and the reference velocity. A finite-difference
velocity estimate from bridged TF spikes on irregular timestamps, and the
planner's speed check admits max(v_max, |v0|), which would inflate planned
speeds; because the vehicle tracks the reference within millimetres, the
reference velocity is the cleaner estimate. With ``async_replan`` the solve runs in a
background thread while the current trajectory is followed; the adopted plan
is timed from the moment its start state was measured, so the solve lag is
skipped rather than replayed.

Async replan execution/adoption lives in :mod:`replan_async` and Gatekeeper /
depth-TTL / StaticEscape bridging lives in :mod:`replan_gk_bridge`.
"""
import logging
import threading
import time
import weakref
from collections import deque

import numpy as np

from sobits_intball2_gnc.guidance.align.fov_aligner import FovAligner
from sobits_intball2_gnc.guidance.align.heading_aligner import (
    HeadingAligner,
    LOW_SPEED_YAW_LOOKAHEAD_S,
    LOW_SPEED_YAW_MIN_DISP_M,
    LOW_SPEED_YAW_SPEED_THRESH_MPS,
    body_angular_rate as _body_angular_rate,
    rate_limit_quat as _rate_limit_quat,
)
from sobits_intball2_gnc.guidance.planners.common.local_plan import LocalPlanError
from sobits_intball2_gnc.guidance.safety import (
    BrakingLimiter,
    FreezeTimeoutReason,
    GatekeeperState,
    RecoverySupervisor,
    ReplanFailureReason,
    StaticEscapeEngine,
    StaticEscapeTrajectory,
)
from sobits_intball2_gnc.guidance.trajectory_tracking.goal_checker import (
    DEFAULT_GOAL_POS_TOL_M,
    DEFAULT_V_GOAL_TOL_MPS,
    GoalChecker,
)
from sobits_intball2_gnc.guidance.trajectory_tracking.replan_async import (
    _solve_plan_stateless,
    adopt as _async_adopt,
    detect_t_now_support as _async_detect_t_now_support,
    is_hard_floor_replan_failure as _async_is_hard_floor_replan_failure,
    poll_pending_replan as _async_poll_pending_replan,
    post_recovery_eff_timeout_s as _async_post_recovery_eff_timeout_s,
    record_fallback as _async_record_fallback,
    record_post_recovery_failure as _async_record_post_recovery_failure,
    record_replan_failure_limit as _async_record_replan_failure_limit,
    solve as _async_solve,
    solve_in_background as _async_solve_in_background,
    start_replan as _async_start_replan,
)
from sobits_intball2_gnc.guidance.trajectory_tracking.replan_gk_bridge import (
    acquire_gk_depth_ttl_hold as _gk_acquire_depth_ttl_hold,
    compute_eval_kinematics as _gk_compute_eval_kinematics,
    current_depth_obs_token as _gk_current_depth_obs_token,
    current_escape_depth_obs_token as _gk_current_escape_depth_obs_token,
    evaluate_gatekeeper_stage as _gk_evaluate_stage,
    exit_fallback_ttl_cm as _gk_exit_fallback_ttl_cm,
    gk_non_nominal_escape_output as _gk_non_nominal_escape_output,
    handle_sensor_stale as _gk_handle_sensor_stale,
    read_depth_for_gk as _gk_read_depth,
    read_velocity_for_gk as _gk_read_velocity,
    release_gk_depth_ttl_hold as _gk_release_depth_ttl_hold,
    run_gk_evaluate as _gk_run_evaluate,
    step_static_escape as _gk_step_static_escape,
)
from sobits_intball2_gnc.guidance.utils.braking_cap import (
    DEFAULT_A_MAX_AXIS,
    DEFAULT_C_POLY,
    DEFAULT_MARGIN_M,
    DEFAULT_MAX_ANGLE_DEG,
    DEFAULT_MIN_SPEED_MPS,
    DEFAULT_RETREAT_MAX_SPEED_MPS,
    DEFAULT_RHO_STOP,
    DEFAULT_TAU_GK_S,
)

_ZERO3 = np.zeros(3)
_StaticEscapeTrajectory = StaticEscapeTrajectory
logger = logging.getLogger(__name__)
# Spacing of the RViz preview path sampled from the active trajectory.
_PATH_PREVIEW_DT = 0.2
# Upper bound on retained fallback_events entries to prevent unbounded growth.
_MAX_FALLBACK_EVENTS = 1000


class ReplanTrajectoryTracker:
    """Args:
        p0, p_target: start and goal positions.
        pose_fn: ``() -> (pos, quat, stamp)`` or ``None`` (TF).
        tf_fresh_fn: ``(stamp) -> bool``; stale poses hold the last setpoint.
        q0: current attitude (its roll is kept).
        planner: local planner exposing ``grid`` and ``plan(p, v, static, depth, active=..., t_active=...)``.
        obstacle_map: :class:`ObstacleMap` (static points, depth cells and
            ``sensor_fresh_fn``).
        forward_axis: body axis turned toward the travel direction.
        replan_period: [s] between replans.
        goal_facing_hold_m, path_facing_max_rate_deg: see module docstring.
        async_replan: solve replans in a background thread.

    Raises :class:`LocalPlanError` if the initial plan fails.
    """

    def __init__(self, p0, p_target, pose_fn, tf_fresh_fn, q0, planner,
                 obstacle_map, forward_axis=(1.0, 0.0, 0.0), replan_period=1.0,
                 goal_facing_hold_m=0.3, path_facing_max_rate_deg=20.0, async_replan=True,
                 max_fallback_events=_MAX_FALLBACK_EVENTS,
                 max_consecutive_failures=None, replan_failure_timeout_s=None,
                 safety_gatekeeper=None, smooth_low_speed_heading=False,
                 post_recovery_timeout_s=None, post_recovery_max_failures=None,
                 fov_alignment_enabled=False,
                 fov_alignment_max_angle_deg=DEFAULT_MAX_ANGLE_DEG,
                 fov_alignment_min_speed_mps=DEFAULT_MIN_SPEED_MPS,
                 fov_alignment_retreat_max_speed_mps=DEFAULT_RETREAT_MAX_SPEED_MPS,
                 braking_cap_enabled=False,
                 braking_tau_gk_s=DEFAULT_TAU_GK_S,
                 braking_c_poly=DEFAULT_C_POLY,
                 braking_margin_m=DEFAULT_MARGIN_M,
                 braking_rho_stop=DEFAULT_RHO_STOP,
                 braking_a_max_axis=DEFAULT_A_MAX_AXIS,
                 braking_max_visible_range_m=2.5,
                 unknown_gap_tolerance_cells=0,
                 freeze_timeout_s=5.0,
                 fov_hysteresis_deg=5.0,
                 velocity_fn=None,
                 tf_staleness_timeout=None,
                 replan_forward_dt=None,
                 replan_solve_overrun_s=None,
                 departure_look_enabled=True,
                 departure_look_commit_dist_m=1.0,
                 departure_look_align_tol_deg=15.0,
                 departure_look_frame_wait_s=1.5,
                 departure_look_timeout_s=6.0,
                 departure_look_max_wait_s=10.0,
                 post_recovery_hard_floor_wait_s=5.0,
                 post_recovery_hard_floor_ttl_grace_s=1.0,
                 post_recovery_reobserve_s=5.5,
                 static_escape_enabled=False,
                 static_escape_speed_mps=0.04,
                 static_escape_max_dist_m=0.25,
                 static_escape_look_timeout_s=6.0,
                 static_escape_push_timeout_s=9.25,
                 static_escape_max_attempts=2,
                 static_escape_align_tol_deg=15.0,
                 static_hard_floor_m=0.04,
                 static_resume_margin_m=0.02,
                 robot_radius_m=0.10,
                 plan_hard_static_m=0.08,
                 goal_pos_tolerance_m=DEFAULT_GOAL_POS_TOL_M,
                 v_goal_tol=DEFAULT_V_GOAL_TOL_MPS,
                 tf_abort_timeout_s=None,
                 replan_scheduler_factory=None):
        if replan_period <= 0.0 or path_facing_max_rate_deg <= 0.0:
            raise ValueError("replan_period and path_facing_max_rate_deg must be positive")
        if freeze_timeout_s is not None and float(freeze_timeout_s) <= 0.0:
            raise ValueError("freeze_timeout_s must be positive or None")
        if max_fallback_events is not None and int(max_fallback_events) <= 0:
            raise ValueError("max_fallback_events must be positive or None")
        if max_consecutive_failures is not None and int(max_consecutive_failures) <= 0:
            raise ValueError("max_consecutive_failures must be positive or None")
        if replan_failure_timeout_s is not None and float(replan_failure_timeout_s) <= 0.0:
            raise ValueError("replan_failure_timeout_s must be positive or None")
        if post_recovery_timeout_s is not None and float(post_recovery_timeout_s) <= 0.0:
            raise ValueError("post_recovery_timeout_s must be positive or None")
        if post_recovery_max_failures is not None and int(post_recovery_max_failures) <= 0:
            raise ValueError("post_recovery_max_failures must be positive or None")

        self._goal = np.asarray(p_target, dtype=float)
        self._goal_checker = GoalChecker(
            pos_tolerance_m=float(goal_pos_tolerance_m),
            v_goal_tol=float(v_goal_tol),
        )
        self._pose_fn = pose_fn
        self._tf_fresh_fn = tf_fresh_fn
        self._velocity_fn = velocity_fn
        self._tf_staleness_timeout = (
            None if tf_staleness_timeout is None else float(tf_staleness_timeout)
        )
        if tf_abort_timeout_s is not None:
            self._tf_abort_timeout_s = max(0.0, float(tf_abort_timeout_s))
        elif self._tf_staleness_timeout is not None:
            self._tf_abort_timeout_s = max(3.0 * self._tf_staleness_timeout, 5.0)
        else:
            self._tf_abort_timeout_s = None
        self._tf_stale_since_t = None
        self._replan_forward_dt = (
            None if replan_forward_dt is None else float(replan_forward_dt)
        )
        self._replan_solve_overrun_s = (
            None if replan_solve_overrun_s is None else float(replan_solve_overrun_s)
        )
        self._committed_ts_WT = None
        self._recovery_gen = 0
        self._gen_lock = threading.Lock()
        self._goal_gen = 0
        self._closed = False
        self._planner = planner
        self._map = obstacle_map
        self._forward_axis = np.asarray(forward_axis, dtype=float)
        self._period = float(replan_period)
        self._hold_m = float(goal_facing_hold_m)
        self._max_rate = np.radians(float(path_facing_max_rate_deg))
        self._async = bool(async_replan)
        self._replan_scheduler_factory = replan_scheduler_factory
        self._scheduler = (
            replan_scheduler_factory() if replan_scheduler_factory is not None else None
        )
        self._q = np.asarray(q0, dtype=float).copy()
        p0_arr = np.asarray(p0, dtype=float)
        self._p_hold = p0_arr.copy()
        self._last_t = None
        self._t_active = None  # tracker time at which the active plan starts
        self._since_replan = 0.0
        self._goal_reached_t = None
        self._played_out_since_t = None
        self._pending_thread = None
        self._pending_result = None
        self._pending_start_t = None
        self._pending_lag = 0.0
        self._pending_force_no_reuse = False
        self._pending_gen = 0
        self._pending_recovery_gen = 0
        self._pending_seq = 0
        self._max_fallback_events = None if max_fallback_events is None else int(max_fallback_events)
        self._max_consecutive_failures = (
            None if max_consecutive_failures is None else int(max_consecutive_failures)
        )
        self._replan_failure_timeout_s = (
            None if replan_failure_timeout_s is None else float(replan_failure_timeout_s)
        )
        self._consecutive_replan_failures = 0
        self._first_replan_failure_t = None
        self.failed = None
        self.fallback_events = []
        self.fallback_event_count = 0
        self.last_body_angular = (_ZERO3.copy(), _ZERO3.copy())
        self.last_replan_occurred = False
        self.last_replan_solve_seconds = None
        self.last_replan_lag_seconds = None
        self.last_replan_source = None
        self.last_replan_collides = False
        self.plans = []
        self._sfc_version = 0
        self._planner_accepts_t_now = self._detect_t_now_support(planner)
        self._gatekeeper = safety_gatekeeper
        self._state_lock = threading.Lock()

        # 50 Hz zero-copy traversed history: store read-only copies and refresh
        # the immutable tuple snapshot only when a new point is appended.
        p0_ro = p0_arr.copy()
        p0_ro.setflags(write=False)
        self._traversed_history = deque([p0_ro], maxlen=500)
        self._traversed_history_cache = (p0_ro,)

        self.replan_requested = False
        self._last_gatekeeper_decision = None
        self._last_replan_failed = False
        self._hold_clearance_violated_pending = False
        self._gk_depth_ttl_cm = None
        self._depth_ttl_owners: set[str] = set()
        self._post_recovery_timeout_s = (
            max(2.0 * float(replan_period), 3.0)
            if post_recovery_timeout_s is None
            else float(post_recovery_timeout_s)
        )
        self._post_recovery_max_failures = (
            (int(max_consecutive_failures) if max_consecutive_failures is not None else 3)
            if post_recovery_max_failures is None
            else int(post_recovery_max_failures)
        )
        self._awaiting_post_recovery_replan = False
        self._post_recovery_t = None
        self._post_recovery_failures = 0
        self._post_recovery_hard_floor_wait = False
        self._post_recovery_hard_floor_wait_s = max(0.0, float(post_recovery_hard_floor_wait_s))
        self._post_recovery_hard_floor_ttl_grace_s = max(0.0, float(post_recovery_hard_floor_ttl_grace_s))
        self._post_recovery_reobserve_s = max(0.0, float(post_recovery_reobserve_s))

        # Four extracted subcontrollers (no TickContext / SubControllerResult).
        self._heading_aligner = HeadingAligner(
            goal=self._goal,
            forward_axis=self._forward_axis,
            goal_facing_hold_m=self._hold_m,
            max_rate_rad_s=self._max_rate,
            smooth_low_speed_heading=smooth_low_speed_heading,
            fov_alignment_enabled=fov_alignment_enabled,
            fov_min_speed_mps=fov_alignment_min_speed_mps,
        )
        self._fov_aligner = FovAligner(
            forward_axis=self._forward_axis,
            fov_alignment_enabled=fov_alignment_enabled,
            fov_alignment_max_angle_deg=fov_alignment_max_angle_deg,
            fov_alignment_min_speed_mps=fov_alignment_min_speed_mps,
            fov_alignment_retreat_max_speed_mps=fov_alignment_retreat_max_speed_mps,
            fov_hysteresis_deg=fov_hysteresis_deg,
            departure_look_enabled=departure_look_enabled,
            departure_look_commit_dist_m=departure_look_commit_dist_m,
            departure_look_align_tol_deg=departure_look_align_tol_deg,
            departure_look_frame_wait_s=departure_look_frame_wait_s,
            departure_look_timeout_s=departure_look_timeout_s,
            departure_look_max_wait_s=departure_look_max_wait_s,
            unknown_gap_tolerance_cells=unknown_gap_tolerance_cells,
        )
        self._braking_limiter = BrakingLimiter(
            braking_cap_enabled=braking_cap_enabled,
            braking_tau_gk_s=braking_tau_gk_s,
            braking_c_poly=braking_c_poly,
            braking_margin_m=braking_margin_m,
            braking_rho_stop=braking_rho_stop,
            braking_a_max_axis=braking_a_max_axis,
            braking_max_visible_range_m=braking_max_visible_range_m,
            unknown_gap_tolerance_cells=unknown_gap_tolerance_cells,
            freeze_timeout_s=freeze_timeout_s,
            path_facing_max_rate_deg=path_facing_max_rate_deg,
        )
        self._static_escape = StaticEscapeEngine(
            goal=self._goal,
            forward_axis=self._forward_axis,
            obstacle_map=self._map,
            enabled=static_escape_enabled,
            speed_mps=static_escape_speed_mps,
            max_dist_m=static_escape_max_dist_m,
            look_timeout_s=static_escape_look_timeout_s,
            push_timeout_s=static_escape_push_timeout_s,
            max_attempts=static_escape_max_attempts,
            align_tol_deg=static_escape_align_tol_deg,
            static_hard_floor_m=static_hard_floor_m,
            static_resume_margin_m=static_resume_margin_m,
            robot_radius_m=robot_radius_m,
            plan_hard_static_m=plan_hard_static_m,
        )

        self._recovery_supervisor = RecoverySupervisor(
            static_escape=self._static_escape,
            replan_period_s=self._period,
            max_consecutive_failures=max_consecutive_failures,
            post_recovery_timeout_s=post_recovery_timeout_s,
            post_recovery_max_failures=post_recovery_max_failures,
            post_recovery_hard_floor_wait_s=post_recovery_hard_floor_wait_s,
            post_recovery_hard_floor_ttl_grace_s=post_recovery_hard_floor_ttl_grace_s,
            post_recovery_reobserve_s=post_recovery_reobserve_s,
        )

        # Unidirectional weakref callback so Gatekeeper never retains a strong ref to Tracker.
        self._gk_reset_cb = None
        if self._gatekeeper is not None and hasattr(self._gatekeeper, "register_reset_callback"):
            self_ref = weakref.ref(self)

            def _on_gk_reset():
                obj = self_ref()
                if obj is not None:
                    obj._release_gk_depth_ttl_hold()
                    obj._clear_post_recovery_hold()
                    obj._fov_aligner.clear_departure_look()
                    obj._fov_aligner.departure_look_armed = False

            self._gk_reset_cb = _on_gk_reset
            self._gatekeeper.register_reset_callback(_on_gk_reset)

        static_esdf_obj = getattr(self._map, "static_esdf", None)
        cpp_esdf_fn = getattr(static_esdf_obj, "cpp_esdf_view", None)
        self._cpp_esdf_view = cpp_esdf_fn() if callable(cpp_esdf_fn) else None

        t0 = time.perf_counter()
        try:
            self._active = self._solve(p0_arr, _ZERO3.copy(), None, 0.0, t_now=0.0)
        except LocalPlanError:
            if (
                self._static_escape.enabled
                and self._static_escape.is_triggered(p0_arr)
            ):
                self._active = None
            else:
                raise
        self.last_replan_solve_seconds = time.perf_counter() - t0
        if self._active is not None:
            self.plans.append(self._active.info)
            if getattr(self._active, "sfc_halfspaces", None):
                self._sfc_version = 1
        if self._fov_aligner.enabled or self._active is None:
            # Preserve actual initial attitude q0 so in-place rotation aligns FOV
            # before forward translation begins.
            self._q = np.asarray(q0, dtype=float).copy()
        else:
            q_init = self._sample_active_quat(0.0)
            if q_init is not None:
                self._q = q_init
            else:
                self._q = self._heading_aligner.facing(
                    self._q, self._active.trajectory.sample(0.0)[1], p0_arr, rate_limited=False
                )

    # ---- Public telemetry properties ----

    @property
    def total_duration(self):
        if self._active is None:
            return float("inf")
        if self._goal_reached_t is not None:
            return self._goal_reached_t
        if self._played_out_since_t is not None:
            return self._played_out_since_t
        return float("inf")

    @property
    def replan_failure_reason(self) -> ReplanFailureReason:
        return self._recovery_supervisor.replan_failure_reason

    @property
    def freeze_timeout_reason(self) -> FreezeTimeoutReason:
        return self._recovery_supervisor.freeze_timeout_reason

    @property
    def goal_position(self):
        return self._goal

    @property
    def replanning_stopped(self):
        return self.failed is not None

    @property
    def path(self):
        """Positions of the active trajectory, for the RViz preview."""
        if self._active is None:
            return np.zeros((0, 3), dtype=float)
        traj = self._active.trajectory
        times = np.append(np.arange(0.0, traj.duration, _PATH_PREVIEW_DT), traj.duration)
        return traj.sample_many(times)[0]

    @property
    def local_speed_samples(self):
        """``[(pos, speed), ...]`` samples of the active trajectory for RViz speed coloring."""
        if self._active is None:
            return []
        traj = self._active.trajectory
        times = np.append(np.arange(0.0, traj.duration, _PATH_PREVIEW_DT), traj.duration)
        positions, velocities, _accels = traj.sample_many(times)
        speeds = np.linalg.norm(velocities, axis=1)
        return [(p.tolist(), float(s)) for p, s in zip(positions, speeds)]

    @property
    def static_escape_state(self) -> str:
        """Current Trial 2 static wall-escape FSM state."""
        return self._static_escape.state

    @property
    def static_escape_attempts(self) -> int:
        """Number of static wall-escape attempts started for this goal."""
        return int(self._static_escape.attempts)

    @property
    def static_escape_direction(self):
        """Frozen unit escape direction during/after escape, or None."""
        return None if self._static_escape.direction is None else self._static_escape.direction.copy()

    @property
    def sfc_halfspaces(self):
        """Safe Flight Corridor ``[(A, b), ...]`` of the active plan, if any."""
        return getattr(self._active, "sfc_halfspaces", None)

    @property
    def sfc_version(self) -> int:
        """Monotonic counter incremented only when a new plan updates the SFC."""
        return int(self._sfc_version)

    @property
    def gatekeeper_state(self):
        """Current Gatekeeper FSM state (``NOMINAL`` when disabled)."""
        if self._gatekeeper is None or not self._gatekeeper.config.enabled:
            return GatekeeperState.NOMINAL
        return self._gatekeeper.state

    @property
    def gatekeeper_metrics(self):
        """Gatekeeper dwell times and transition telemetry (or None if disabled)."""
        if self._gatekeeper is None or not self._gatekeeper.config.enabled:
            return None
        return self._gatekeeper.metrics

    @property
    def active_aux_trajectory(self):
        """Active Gatekeeper auxiliary trajectory (``pi_stop``), or ``None``."""
        if (
            self._gatekeeper is not None
            and self._gatekeeper.config.enabled
            and self._gatekeeper.state == GatekeeperState.BACKUP_STOP
        ):
            return self._gatekeeper.active_aux_trajectory
        return None

    # ---- Subcontroller telemetry views (read/write where existing code inspects) ----

    @property
    def last_fov_angle_deg(self) -> float:
        return self._fov_aligner.last_angle_deg

    @last_fov_angle_deg.setter
    def last_fov_angle_deg(self, val: float) -> None:
        self._fov_aligner.last_angle_deg = float(val)

    @property
    def last_fov_hold(self) -> bool:
        return self._fov_aligner.last_hold

    @last_fov_hold.setter
    def last_fov_hold(self, val: bool) -> None:
        self._fov_aligner.last_hold = bool(val)

    @property
    def last_departure_look_active(self) -> bool:
        return self._fov_aligner.last_departure_look_active

    @last_departure_look_active.setter
    def last_departure_look_active(self, val: bool) -> None:
        self._fov_aligner.last_departure_look_active = bool(val)

    @property
    def last_braking_v_cap_mps(self):
        return self._braking_limiter.last_braking_v_cap_mps

    @last_braking_v_cap_mps.setter
    def last_braking_v_cap_mps(self, val) -> None:
        self._braking_limiter.last_braking_v_cap_mps = val

    @property
    def last_d_visible_free_m(self):
        return self._braking_limiter.last_d_visible_free_m

    @last_d_visible_free_m.setter
    def last_d_visible_free_m(self, val) -> None:
        self._braking_limiter.last_d_visible_free_m = val

    @property
    def last_retreat_capped(self) -> bool:
        return self._braking_limiter.last_retreat_capped

    @last_retreat_capped.setter
    def last_retreat_capped(self, val: bool) -> None:
        self._braking_limiter.last_retreat_capped = bool(val)

    @property
    def freeze_timeout_triggered(self) -> bool:
        return self._braking_limiter.freeze_timeout_triggered

    @freeze_timeout_triggered.setter
    def freeze_timeout_triggered(self, val: bool) -> None:
        self._braking_limiter.freeze_timeout_triggered = bool(val)

    @property
    def freeze_timeout_count(self) -> int:
        return self._braking_limiter.freeze_timeout_count

    @freeze_timeout_count.setter
    def freeze_timeout_count(self, val: int) -> None:
        self._braking_limiter.freeze_timeout_count = int(val)

    @property
    def last_freeze_timeout_message(self):
        return self._braking_limiter.last_freeze_timeout_message

    @last_freeze_timeout_message.setter
    def last_freeze_timeout_message(self, val) -> None:
        self._braking_limiter.last_freeze_timeout_message = val

    # ---- Depth-TTL lease management ----

    def acquire_depth_ttl_lease(self, owner: str) -> None:
        """Acquire a named depth-TTL hold lease on the underlying obstacle map."""
        self._acquire_gk_depth_ttl_hold(owner=owner)

    def release_depth_ttl_lease(self, owner: str) -> None:
        """Release a named depth-TTL hold lease on the underlying obstacle map."""
        self._release_gk_depth_ttl_hold(owner=owner)


    # ---- Lifecycle ----

    def close(self, join_timeout_s: float = 0.5) -> None:
        """Release active resources idempotently and discard any in-flight async replan."""
        with self._gen_lock:
            if self._closed:
                return
            self._closed = True
            self._goal_gen += 1
            self._recovery_gen += 1
            pending = self._pending_thread
            self._pending_thread = None
            scheduler = self._scheduler
            self._pending_result = None
            self._pending_force_no_reuse = False
        if (
            pending is not None
            and pending is not threading.current_thread()
            and pending.is_alive()
        ):
            pending.join(timeout=max(0.0, float(join_timeout_s)))
        if scheduler is not None:
            scheduler.close(join_timeout_s=join_timeout_s)
        if self._gatekeeper is not None and self._gk_reset_cb is not None:
            if hasattr(self._gatekeeper, "unregister_reset_callback"):
                self._gatekeeper.unregister_reset_callback(self._gk_reset_cb)
            self._gk_reset_cb = None
        self._release_gk_depth_ttl_hold(include_sensor_stale=True)
        self._clear_post_recovery_hold()
        self._fov_aligner.clear_departure_look()

    def reset(self) -> None:
        """Reset Gatekeeper state, invalidate in-flight replans, and release depth-TTL leases."""
        with self._gen_lock:
            self._goal_gen += 1
            self._pending_thread = None
            scheduler = self._scheduler
            self._pending_result = None
            self._pending_force_no_reuse = False
        if scheduler is not None:
            scheduler.close(join_timeout_s=0.0)
            self._scheduler = (
                self._replan_scheduler_factory()
                if self._replan_scheduler_factory is not None
                else None
            )
        if self._gatekeeper is not None and hasattr(self._gatekeeper, "reset"):
            self._gatekeeper.reset()
        self._release_gk_depth_ttl_hold(include_sensor_stale=True)
        self._clear_post_recovery_hold()
        self._fov_aligner.reset()
        self._braking_limiter.reset()
        self._pending_force_no_reuse = False
        self._committed_ts_WT = None
        self._recovery_gen = 0
        self._tf_stale_since_t = None
        self._recovery_supervisor.reset()

    def _clear_post_recovery_hold(self):
        self._awaiting_post_recovery_replan = False
        self._post_recovery_t = None
        self._post_recovery_failures = 0
        self._post_recovery_hard_floor_wait = False

    def __del__(self):
        try:
            self._release_gk_depth_ttl_hold()
        except Exception:
            pass

    def set_obstacle_grid(self, grid):
        # Depth mode integrates into one grid in place; the planner reads it each solve.
        self._planner.grid = grid


    # ---- Delegations to replan_gk_bridge & replan_async (test compatibility) ----

    def _acquire_gk_depth_ttl_hold(self, owner: str = "gk_non_nominal") -> None:
        _gk_acquire_depth_ttl_hold(self, owner=owner)

    def _release_gk_depth_ttl_hold(self, owner: str = None, *, include_sensor_stale: bool = False) -> None:
        _gk_release_depth_ttl_hold(self, owner=owner, include_sensor_stale=include_sensor_stale)

    def _exit_fallback_ttl_cm(self) -> None:
        _gk_exit_fallback_ttl_cm(self)

    def _current_depth_obs_token(self):
        return _gk_current_depth_obs_token(self)

    def _current_escape_depth_obs_token(self):
        return _gk_current_escape_depth_obs_token(self)

    def _read_depth_for_gk(self, t, replan_failed: bool):
        return _gk_read_depth(self, t, replan_failed)

    def _read_velocity_for_gk(self, pose, t, v_eval):
        return _gk_read_velocity(self, pose, t, v_eval)

    def _handle_sensor_stale(self, t, dt, pose):
        # Why: matches Stage 9's invariant that non-NOMINAL clears any prior post-recovery
        # hold so _post_recovery_t cannot tick through a sensor-stale outage.
        self._clear_post_recovery_hold()
        return _gk_handle_sensor_stale(self, t, dt, pose)

    def _run_gk_evaluate(self, *args, **kwargs):
        return _gk_run_evaluate(self, *args, **kwargs)

    def _gk_non_nominal_escape_output(self, t, pos_now, gk_dec):
        return _gk_non_nominal_escape_output(self, t, pos_now, gk_dec)

    def _step_static_escape(self, t, dt, pose, gk_enabled, gk_non_nominal):
        return _gk_step_static_escape(self, t, dt, pose, gk_enabled, gk_non_nominal)

    def _compute_eval_kinematics(self, t, gk_non_nominal, p_ref, v_ref, a_ref, played_out):
        return _gk_compute_eval_kinematics(self, t, gk_non_nominal, p_ref, v_ref, a_ref, played_out)

    def _evaluate_gatekeeper_stage(self, *args, **kwargs):
        return _gk_evaluate_stage(self, *args, **kwargs)

    @staticmethod
    def _is_hard_floor_replan_failure(detail) -> bool:
        return _async_is_hard_floor_replan_failure(detail)

    @staticmethod
    def _detect_t_now_support(planner):
        return _async_detect_t_now_support(planner)

    def _solve(self, p, v, active, t_active, t_now=None):
        return _async_solve(self, p, v, active, t_active, t_now=t_now)

    def _record_fallback(self, reason: str, detail: str = "") -> None:
        _async_record_fallback(self, reason, detail)

    def _solve_in_background(self, *args, **kwargs):
        return _async_solve_in_background(self, *args, **kwargs)

    def _poll_pending_replan(self, dt: float) -> None:
        _async_poll_pending_replan(self, dt, scheduler=self._scheduler)

    def _start_replan(self, t, p, v_ref):
        _async_start_replan(self, t, p, v_ref, scheduler=self._scheduler)

    def _post_recovery_eff_timeout_s(self) -> float:
        return _async_post_recovery_eff_timeout_s(self)

    def _record_post_recovery_failure(self, start_t, detail, fallback_label):
        _async_record_post_recovery_failure(self, start_t, detail, fallback_label)

    def _record_replan_failure_limit(self, start_t, detail):
        return _async_record_replan_failure_limit(self, start_t, detail)

    def _adopt(self, *args, **kwargs):
        kwargs.setdefault("scheduler", getattr(self, "_scheduler", None))
        return _async_adopt(self, *args, **kwargs)


    def _sample_active_quat(self, tau):
        if self._active is None:
            return None
        fn = getattr(self._active, "sample_quat", None)
        if fn is None:
            fn = getattr(self._active.trajectory, "sample_quat", None)
        if callable(fn):
            q = fn(tau)
            if q is not None:
                return np.asarray(q, dtype=float)
        return None

    def _hold_output(self, pos=None):
        if pos is not None:
            self._p_hold = np.asarray(pos, dtype=float)
        self.last_body_angular = (_ZERO3.copy(), _ZERO3.copy())
        return self._p_hold.copy(), _ZERO3.copy(), _ZERO3.copy(), self._q.copy()

    def _rotate_toward(self, direction, p_ref, dt, *, force_full_rate=False):
        q_prev = self._q.copy()
        q_next = self._heading_aligner.facing(
            q_prev, direction, p_ref, rate_limited=True, dt=dt, force_full_rate=force_full_rate
        )
        with self._state_lock:
            self._q = q_next
        return _body_angular_rate(q_prev, self._q, dt, self._max_rate)


    def _update_nominal_attitude(self, dt, traj, tau, p_ref, v_ref, played_out, gk_non_nominal, intended_dir):
        q_prev = self._q.copy()
        q_plan = self._sample_active_quat(tau)
        fov = self._fov_aligner
        eligible = (
            not gk_non_nominal
            and not self._awaiting_post_recovery_replan
            and not played_out
            and intended_dir is not None
            and np.linalg.norm(self._goal - p_ref) > self._hold_m
        )
        if q_plan is not None:
            if fov.enabled and eligible:
                if fov.update_qplan_override(q_plan, intended_dir):
                    q_next = self._heading_aligner.facing(
                        q_prev, intended_dir, p_ref, rate_limited=True, dt=dt, force_full_rate=True
                    )
                else:
                    q_next = _rate_limit_quat(q_prev, q_plan, dt, self._max_rate)
            else:
                fov.qplan_override_active = False
                q_next = _rate_limit_quat(q_prev, q_plan, dt, self._max_rate)
            with self._state_lock:
                self._q = q_next
            self.last_body_angular = (
                (_ZERO3.copy(), _ZERO3.copy())
                if played_out
                else (_body_angular_rate(q_prev, self._q, dt, self._max_rate), _ZERO3.copy())
            )
            return eligible

        fov.qplan_override_active = False
        if fov.enabled and not gk_non_nominal and not self._awaiting_post_recovery_replan:
            if eligible:
                q_next = self._heading_aligner.facing(
                    q_prev, intended_dir, p_ref, rate_limited=True, dt=dt, force_full_rate=True
                )
                with self._state_lock:
                    self._q = q_next
                self.last_body_angular = (_body_angular_rate(q_prev, self._q, dt, self._max_rate), _ZERO3.copy())
            else:
                self.last_body_angular = (_ZERO3.copy(), _ZERO3.copy())
            return eligible

        if played_out or np.linalg.norm(self._goal - p_ref) <= self._hold_m:
            self.last_body_angular = (_ZERO3.copy(), _ZERO3.copy())
            return eligible
        heading_vec = self._heading_aligner.select_velocity_heading_vec(traj, tau, p_ref, v_ref)
        if heading_vec is None:
            self.last_body_angular = (_ZERO3.copy(), _ZERO3.copy())
        else:
            q_next = self._heading_aligner.facing(q_prev, heading_vec, p_ref, rate_limited=True, dt=dt)
            with self._state_lock:
                self._q = q_next
            self.last_body_angular = (_body_angular_rate(q_prev, self._q, dt, self._max_rate), _ZERO3.copy())
        return eligible

    # ---- Main 50 Hz control pipeline (13 stages, priority order preserved) ----

    def sample(self, t):
        # Stage 1: Advance clocks and collect completed async replan.
        if self._t_active is None:
            self._t_active = t
        dt = 0.0 if self._last_t is None else max(0.0, t - self._last_t)
        self._last_t = t
        self.last_replan_occurred = False
        self._since_replan += dt
        self._poll_pending_replan(dt)

        # Stage 2: Read pose, update zero-copy traversed history cache, reset tick flags.
        pose = self._pose_fn()
        fresh = pose is not None and self._tf_fresh_fn(pose[2])
        if fresh and (self._fov_aligner.enabled or self._braking_limiter.enabled):
            p_meas = np.asarray(pose[0], dtype=float).reshape(3)
            with self._state_lock:
                if (not self._traversed_history) or float(np.linalg.norm(p_meas - self._traversed_history[-1])) >= 0.05:
                    p_ro = p_meas.copy()
                    p_ro.setflags(write=False)
                    self._traversed_history.append(p_ro)
                    self._traversed_history_cache = tuple(self._traversed_history)
        self._fov_aligner.reset_tick_flags()
        self._braking_limiter.reset_tick_flags()

        # Stage 3: Check terminal failure / stale TF (with explicit ABORT ceiling).
        sensor_fn = getattr(self._map, "sensor_fresh_fn", None)
        sensor_stale = (sensor_fn is not None and not sensor_fn())
        if self.failed is not None:
            self._release_gk_depth_ttl_hold(include_sensor_stale=True)
            return self._hold_output()
        if not fresh:
            if self._tf_stale_since_t is None:
                self._tf_stale_since_t = float(t)
            stale_elapsed = max(0.0, float(t) - float(self._tf_stale_since_t))
            if (
                self._tf_abort_timeout_s is not None
                and stale_elapsed >= self._tf_abort_timeout_s - 1e-9
            ):
                self._release_gk_depth_ttl_hold(include_sensor_stale=True)
                self.failed = f"gatekeeper_abort: tf_stale_timeout ({stale_elapsed:.2f}s >= {self._tf_abort_timeout_s:.2f}s)"
            return self._hold_output()
        self._tf_stale_since_t = None

        # Stage 4: Sensor stale TTL lease + emergency stop / backup stop.
        if sensor_stale:
            return self._handle_sensor_stale(t, dt, pose)

        # Stage 5: Depth recovered -> wait for Stage 2 stop confirmation before releasing
        # sensor_stale lease (prevents TTL drop during braking recovery), then verify
        # epoch re-observation (step 4); step Static Escape FSM.
        if "sensor_stale" in self._depth_ttl_owners:
            has_vel_source = callable(self._velocity_fn) or callable(
                getattr(self._gatekeeper, "_velocity_fn", None)
            )
            if has_vel_source and self._recovery_supervisor.sensor_stale_stage < 2:
                v_meas_raw, v_meas_stale, _ = self._read_velocity_for_gk(pose, t, _ZERO3)
                self._recovery_supervisor.on_sensor_stale_tick(
                    acquire_lease_fn=lambda owner: self._acquire_gk_depth_ttl_hold(owner=owner),
                    v_meas_vec=v_meas_raw,
                    v_meas_stale=v_meas_stale,
                )
            if (not has_vel_source) or self._recovery_supervisor.sensor_stale_stage >= 2:
                self._recovery_supervisor.on_sensor_recovered(
                    release_lease_fn=lambda o: self._release_gk_depth_ttl_hold(owner=o, include_sensor_stale=True),
                    obstacle_map=self._map,
                )
        reobs_ready = True
        if self._recovery_supervisor.sensor_stale_stage == 3:
            reobs_ready = self._recovery_supervisor.check_epoch_reobserved(self._map)
        elif self._recovery_supervisor.sensor_stale_stage in (1, 2):
            reobs_ready = False
        gk_enabled = self._gatekeeper is not None and self._gatekeeper.config.enabled
        gk_non_nominal = gk_enabled and self._gatekeeper.state != GatekeeperState.NOMINAL
        esc_handled, esc_out = self._step_static_escape(t, dt, pose, gk_enabled, gk_non_nominal)
        if esc_handled:
            return esc_out

        # Stage 6: Pause nominal clock when non-nominal / post-recovery; sample active traj.
        if gk_non_nominal or self._awaiting_post_recovery_replan:
            self._t_active += dt
        if self._active is not None:
            traj = self._active.trajectory
            tau = t - self._t_active
            p_ref, v_ref, a_ref = traj.sample(tau)
            played_out = tau >= traj.duration
        else:
            traj, tau, played_out = None, 0.0, True
            p_ref, v_ref, a_ref = self._p_hold.copy(), _ZERO3.copy(), _ZERO3.copy()
        v_eval, a_eval = self._compute_eval_kinematics(t, gk_non_nominal, p_ref, v_ref, a_ref, played_out)

        # Stage 7: Trigger replan if due (gated on Stage 4 re-observation); resample immediately if active switched.
        replan_busy = self._scheduler.is_busy if self._scheduler is not None else self._pending_thread is not None
        if (not replan_busy and self._goal_reached_t is None
                and reobs_ready
                and self._since_replan >= self._period - 1e-9):
            self._since_replan = 0.0
            prev_active = self._active
            self._start_replan(t, np.asarray(pose[0], dtype=float), v_eval)
            if self.failed is not None:
                self._release_gk_depth_ttl_hold()
                return self._hold_output(pose[0])
            if self._active is not prev_active and self._active is not None:
                traj = self._active.trajectory
                tau = t - self._t_active
                p_ref, v_ref, a_ref = traj.sample(tau)
                played_out = tau >= traj.duration
                if not gk_non_nominal:
                    v_eval = _ZERO3.copy() if played_out else np.asarray(v_ref, dtype=float)
                    a_eval = _ZERO3.copy() if played_out else np.asarray(a_ref, dtype=float)

        # Stage 8: Post-recovery replan timeout guard (only while GK is NOMINAL).
        if (
            self._awaiting_post_recovery_replan
            and not gk_non_nominal
            and self._post_recovery_t is not None
            and (float(t) - float(self._post_recovery_t)) >= self._post_recovery_eff_timeout_s() - 1e-9
        ):
            elapsed_hold = float(t) - float(self._post_recovery_t)
            n_fail = self._post_recovery_failures
            self._clear_post_recovery_hold()
            self._release_gk_depth_ttl_hold()
            self.failed = f"post-recovery replan timed out after {elapsed_hold:.2f}s (failures={n_fail})"
            return self._hold_output(pose[0])

        # Stage 9: SafetyGatekeeper evaluation and state handling.
        preserve_heading = False
        if gk_enabled:
            handled, gk_out, preserve_heading, p_ref, v_ref, a_ref, played_out = self._evaluate_gatekeeper_stage(
                t, dt, pose, traj, tau, v_eval, a_eval, p_ref, v_ref, a_ref, played_out
            )
            if handled:
                return gk_out
        elif played_out:
            v_ref, a_ref = _ZERO3.copy(), _ZERO3.copy()
            if self._active is not None and self._active.reaches_goal and self._goal_reached_t is None:
                self._goal_reached_t = t
        if not played_out:
            self._played_out_since_t = None

        # Stage 10: Departure look-before-moving + release non-stale TTL leases when nominal.
        gk_nominal_now = (not gk_enabled) or (self._gatekeeper.state == GatekeeperState.NOMINAL)
        if (
            gk_nominal_now
            and not self._awaiting_post_recovery_replan
            and self._goal_reached_t is None
            and not played_out
            and (self._fov_aligner.departure_look_armed or self._fov_aligner.departure_look_active)
        ):
            look_was_active = self._fov_aligner.departure_look_active
            look_active, look_fail, _qn, omega_look, p_hold_ovr = self._fov_aligner.step_departure_look(
                t=t,
                pos_now=np.asarray(pose[0], dtype=float),
                q_curr=self._q,
                grid=getattr(self._map, "grid", None),
                traj=traj,
                tau=tau,
                obs_token=self._current_depth_obs_token(),
                acquire_lease_fn=lambda o: self._acquire_gk_depth_ttl_hold(owner=o),
                release_lease_fn=lambda o: self._release_gk_depth_ttl_hold(owner=o),
                record_fallback_fn=self._record_fallback,
                rotate_fn=lambda d: (None, self._rotate_toward(d, self._p_hold, dt, force_full_rate=True)),
            )
            if p_hold_ovr is not None:
                self._p_hold = p_hold_ovr
            if look_was_active or self._fov_aligner.departure_look_active:
                self._t_active += dt
            if look_fail is not None:
                self.failed = look_fail
                return self._hold_output()
            if look_active:
                self.last_body_angular = (
                    (omega_look, _ZERO3.copy()) if omega_look is not None else (_ZERO3.copy(), _ZERO3.copy())
                )
                return self._p_hold.copy(), _ZERO3.copy(), _ZERO3.copy(), self._q.copy()
        if gk_nominal_now and not self._awaiting_post_recovery_replan and not self._fov_aligner.departure_look_active:
            self._release_gk_depth_ttl_hold(include_sensor_stale=False)

        # Stage 11: Preserve-heading retreat path (capped speed + braking cap, single clock rewind).
        if preserve_heading:
            with self._state_lock:
                history_snapshot = self._traversed_history_cache
                q_snapshot = self._q.copy()
            v_retreat, a_retreat, alpha_eff = self._braking_limiter.apply_retreat_cap(
                v_ref=v_ref, a_ref=a_ref,
                pos_query=np.asarray(pose[0], dtype=float),
                q_snapshot=q_snapshot,
                grid=getattr(self._map, "grid", None),
                history_snapshot=history_snapshot,
                fov_alignment_enabled=self._fov_aligner.enabled,
                fov_retreat_max_speed_mps=self._fov_aligner.retreat_max_speed_mps,
                played_out=played_out,
            )
            if alpha_eff < 1.0 - 1e-12 and not gk_non_nominal and not self._awaiting_post_recovery_replan:
                self._t_active += (1.0 - alpha_eff) * dt
            self.last_body_angular = (_ZERO3.copy(), _ZERO3.copy())
            self._p_hold = np.asarray(p_ref, dtype=float)
            return self._p_hold.copy(), v_retreat, a_retreat, self._q.copy()

        # Stage 12: Heading alignment + camera FOV gating hold.
        intended_dir = (
            self._heading_aligner.intended_travel_direction(traj, tau, p_ref, v_ref)
            if (self._fov_aligner.enabled or self._braking_limiter.enabled) and not played_out
            else None
        )
        eligible = self._update_nominal_attitude(
            dt, traj, tau, p_ref, v_ref, played_out, gk_non_nominal, intended_dir
        )
        if self._fov_aligner.evaluate_fov_hold(self._q, intended_dir, eligible):
            self._t_active += dt
            v_ref, a_ref = _ZERO3.copy(), _ZERO3.copy()

        # Stage 13: Visual braking cap + Pillar 2 freeze watchdog.
        braking_frozen = False
        if (
            self._braking_limiter.enabled
            and not gk_non_nominal
            and not self._awaiting_post_recovery_replan
            and not played_out
            and not self.last_fov_hold
        ):
            with self._state_lock:
                history_snapshot = self._traversed_history_cache
                q_snapshot = self._q.copy()
            v_ref, a_ref, t_delta, braking_frozen = self._braking_limiter.apply_nominal_cap(
                v_ref=v_ref, a_ref=a_ref,
                pos_query=np.asarray(pose[0], dtype=float),
                q_snapshot=q_snapshot,
                grid=getattr(self._map, "grid", None),
                history_snapshot=history_snapshot,
                dt=dt,
            )
            self._t_active += t_delta
        early_replan, freeze_timed_out = self._braking_limiter.update_freeze_watchdogs(
            dt=dt,
            last_fov_hold=self.last_fov_hold,
            last_fov_angle_deg=self.last_fov_angle_deg,
            braking_frozen=braking_frozen,
        )
        if early_replan:
            self.replan_requested = True
            self._since_replan = self._period
        if freeze_timed_out:
            self.replan_requested = True
            self._since_replan = self._period
            self._last_replan_failed = True
            self._recovery_supervisor.record_freeze_timeout(
                FreezeTimeoutReason.FOV_HOLD_TIMEOUT
                if self.last_fov_hold
                else FreezeTimeoutReason.BRAKING_FREEZE_TIMEOUT
            )
            if self.last_fov_hold and not gk_enabled:
                self._fov_aligner.hold_active = False
                self.last_fov_hold = False

        self._p_hold = np.asarray(p_ref, dtype=float)
        return self._p_hold.copy(), np.asarray(v_ref, dtype=float), np.asarray(a_ref, dtype=float), self._q.copy()
