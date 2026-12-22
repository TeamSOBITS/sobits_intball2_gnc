#!/usr/bin/env python3
"""Guidance move-to-target executor (ROS-agnostic orchestration logic).

Implements the ``execute_fn`` body for
:class:`~sobits_intball2_gnc.guidance.ros.ctl_command_action_server.CtlCommandActionServer`
(``docs/archive/achieved/2026-08-20_guidance_node_implementation_plan.md``): current pose (TF) -> target
pose -> a trajectory tracker (:class:`~sobits_intball2_gnc.guidance.
executor.tracker_builder.TrackerBuilder`) -> a sim-clock-paced publish loop onto
``/gnc/trajectory_setpoint``, folding in the pre-/post-alignment steps that
``test/manual/send_curve_via_naventry_to_*_facing_direction.py`` scripts have
so far done ad hoc per-script.

Like :class:`~sobits_intball2_gnc.control.controllers.tracking_controller.JaxaTrackingController`,
this class does not subclass ``Node`` or import ``rclpy``: it is driven by
already-constructed ROS I/O wrappers (``tf_client``, ``setpoint_publisher``,
``checkpoint_publisher``) and two injected callables (``clock_seconds_fn``,
``spin_fn``) so it is directly unit-testable with fakes, following this
package's DI convention (see ``docs/arch/architecture_guidelines.md``).

Only a ``(current_pose, [via_waypoints...], p_target)`` trajectory is
generated per call -- no global path planning is invoked (``docs/
guidance_node_implementation_plan.md`` decision 1). ``via_waypoints`` is an
optional ordered list of interior relay points (``docs/
2026-08-25_guidance_waypoint_insertion_curve_verification.md``, generalized
from a single point 2026-08-31), passed through this goal's ``execute()``
call as already TF-resolved positions -- resolving a further chain of
several *separate goals* (a client streaming several ``CtlCommand`` goals in
a row stops at each one, same granularity as ``PoseCorrector``'s existing
checkpoint chaining) is still out of scope here.
"""
from typing import Optional
import uuid

import numpy as np

from sobits_intball2_gnc.guidance.align.attitude_aligner import AttitudeAligner
from sobits_intball2_gnc.guidance.executor import executor_telemetry as _telemetry
from sobits_intball2_gnc.guidance.executor import reference_route_runner as _ref_runner
from sobits_intball2_gnc.guidance.executor.cancel_brake import CancelBrake
from sobits_intball2_gnc.guidance.executor.executor_telemetry import (
    _ClockStamp,
    _NS_PER_SEC,
    _is_nonzero_stamp,
    _seconds_to_stamp,
)
from sobits_intball2_gnc.guidance.executor.reference_route_runner import (
    REFERENCE_DEPTH_FRAMES,
    REFERENCE_DEPTH_TIMEOUT_S,
    REFERENCE_ROUTE_MAX_ATTEMPTS,
    REFERENCE_ROUTE_TIME_BUDGET_S,
    AlignmentAborted,
    ReferenceRouteError,
    _resolve_reference_route_clearance_options,
)
from sobits_intball2_gnc.guidance.executor.tracker_builder import (
    TrackerBuilder,
    TrajectoryBuildError,
)
from sobits_intball2_gnc.guidance.guidance_params import (
    build_look_at_target_fn,
)
from sobits_intball2_gnc.guidance.params import ExecutionRequest
from sobits_intball2_gnc.guidance.safety.event_logger import (
    NULL_EVENT_LOGGER,
    StructuredEventLogger,
)
from sobits_intball2_gnc.guidance.utils.attitude_reference import (
    compute_camera_relative_quat,
    compute_look_at_q_des,
    compute_q_des,
    resolve_attitude_mode,
)

STATUS_SUCCESS = "success"
STATUS_ABORTED = "aborted"
STATUS_CANCELED = "canceled"
STATUS_PLANNING_FAILED = "planning_failed"

# Below this, a goal is an in-place reorientation: TOPP-RA can't parameterize a
# zero-length path, and face_travel would chase sensor noise's direction.
IN_PLACE_TRANSLATION_M = 0.01

DEFAULT_CAMERA_FORWARD_AXIS = {
    "main": (1.0, 0.0, 0.0),
    "stereo": (0.0, 1.0, 0.0),
}



DEFAULT_DIRECT_FORCE_STALE_TIMEOUT_S = 0.80
DIRECT_FORCE_MODES = frozenset({"direct_dial_mpc", "direct_ipc"})
def _goal_position(tracker, p_target):
    """The tracker's own goal when it can move it (an obstacle over the requested one)."""
    goal = getattr(tracker, "goal_position", None)
    return np.asarray(p_target if goal is None else goal, dtype=float)


def _mode_has_local_replan(mode: str) -> bool:
    """Return True for replanning modes that can revise the route mid-flight."""
    return str(mode or "").strip().lower().startswith("replan_")


class GuidanceExecutor:
    """Drive one ``CtlCommand`` move-to-target goal to completion.

    Args:
        tf_client: current-pose source (``get_pose() -> (pos, quat, stamp)``
            or ``None``).
        setpoint_publisher: ``MultiDOFJointTrajectoryPublisher``-shaped
            object (``publish(p_des, v_des, a_des, q_des)``).
        checkpoint_publisher: ``CheckpointPublisher``-shaped object
            (``publish(pos, quat)``, ``wait_for_subscriber(timeout_sec)``).
        clock_seconds_fn: callable returning the current sim-clock time [s]
            (e.g. ``lambda: node.get_clock().now().nanoseconds * 1e-9``) --
            sim time, not wall-clock, for the reason documented in
            ``docs/archive/achieved/2026-08-19_recording_cpu_load_control_degradation.md``.
        spin_fn: callable ``spin_fn(seconds)`` invoked once per loop tick to
            let ROS callbacks run and pace the loop (e.g. ``rclpy.spin_once``
            + a short sleep); this class never touches ``rclpy`` directly.
        logger: object with ``.info``/``.warn`` (e.g. a node's logger).
        target_speed/attitude_speed_threshold/align_tolerance_deg/
            align_timeout/rate/tf_staleness_timeout: see
            ``config/gnc_params.yaml``'s ``guidance`` section.
        camera_forward_axis: ``{camera_name: [x, y, z]}`` body-frame forward
            axis per ``look_at_camera`` option (default:
            ``DEFAULT_CAMERA_FORWARD_AXIS``, TF-measured 2026-08-20).
        velocity_fn: optional callable returning the latest
            ``VelocityEstimator.get()`` result (``docs/
            guidance_velocity_estimator_design.md``); :meth:`brake`'s v0.
        angular_velocity_fn: optional callable returning the latest
            body-frame gyro ``[wx, wy, wz]`` or ``None``; :meth:`brake`'s w0.
        allocator: ``ThrustAllocator`` configured like control's; required
            by :meth:`brake`.
        stopping_profile_kwargs: extra ``StoppingProfile`` keyword args
            (``eta``, ``f_max``, ``x_threshold``, ``max_axis_force`` ...).
        stopping_tolerance_pos/att, stopping_duration_goal,
            stopping_wait_cancel: :meth:`brake`'s end conditions (JAXA
            ``ctl.tolerance_pos_stop``/``tolerance_att_stop``/
            ``duration_goal``/``wait_cancel``).
        obstacle_map: optional ``ObstacleMap``; ``replan_minco`` goals
            with ``minco_obstacle_avoidance`` avoid its grid, and grids it
            rebuilds mid-goal are handed to the running tracker.
    """

    def __init__(self, tf_client, setpoint_publisher, checkpoint_publisher,
                 clock_seconds_fn, spin_fn, logger,
                 target_speed=0.5, attitude_speed_threshold=0.02,
                 align_tolerance_deg=3.0, align_timeout=60.0,
                 align_settle_time=0.5, rate=50.0,
                 camera_forward_axis=None, speed_path_publisher=None,
                 local_speed_path_publisher=None, local_plan_path_publisher=None,
                 tracking_point_publisher=None, sfc_marker_publisher=None,
                 look_at_marker_publisher=None,
                 backup_trajectory_publisher=None,
                 path_preview_points=20, max_accel=None,
                 align_pos_tolerance_m=0.05, align_pos_settle_time=0.5,
                 align_pos_timeout=10.0, tf_staleness_timeout=1.0,
                 velocity_fn=None, max_angular_rate=None,
                 align_angular_speed_deg=None, align_angular_accel_deg=None,
                 align_traj_publish_rate_hz=20.0,
                 wrench_envelope=None, mass=None, inertia=None,
                 physical_wrench_envelope=None,
                 wrench_envelope_safety_margin=0.7,
                 angular_velocity_fn=None, allocator=None,
                 stopping_profile_kwargs=None, stopping_tolerance_pos=0.30,
                 stopping_tolerance_att=1.0, stopping_duration_goal=3.0,
                 stopping_wait_cancel=10.0, obstacle_map=None,
                 reference_route_callback=None,
                 direct_force_publisher=None,
                 stamp_fn=None,
                 direct_force_stale_timeout=DEFAULT_DIRECT_FORCE_STALE_TIMEOUT_S,
                 event_logger=None,
                 replan_scheduler_factory=None,
                 hold_delay_hook=None,
                 departure_callback=None):
        self._tf = tf_client
        self._setpoint_pub = setpoint_publisher
        self._direct_force_pub = direct_force_publisher
        self._stamp_fn = stamp_fn
        self._direct_force_stale_timeout = float(direct_force_stale_timeout)
        self._checkpoint_pub = checkpoint_publisher
        self._clock_seconds = clock_seconds_fn
        self._spin = spin_fn
        self._obstacle_map = obstacle_map
        self._velocity_fn = velocity_fn
        self._reference_route_callback = reference_route_callback
        self._replan_scheduler_factory = replan_scheduler_factory
        self._hold_delay_hook = hold_delay_hook
        self._departure_callback = departure_callback
        self._log = logger
        self._event_logger = event_logger if event_logger is not None else NULL_EVENT_LOGGER
        self._active_goal_id = None
        # Latest adopted replan lag, read by the node for the RViz overlay.
        self.last_replan_lag_s = None
        # Latest Gatekeeper metrics snapshot (None when Gatekeeper is disabled).
        self.last_gatekeeper_metrics = None
        self._target_speed = float(target_speed)
        # Vehicle's achievable acceleration [m/s^2], e.g.
        # trajectory_controller.max_force / mass -- replan_minco's
        # heuristic segment times must allow a rest-to-rest profile at it.
        self._max_accel = None if max_accel is None else float(max_accel)
        self._attitude_speed_threshold = float(attitude_speed_threshold)
        # Position-error counterpart of AttitudeAligner's align_tolerance_rad/
        # align_settle_time/align_timeout trio, but kept as separate
        # parameters (not shared) -- position and attitude correction have
        # different loop dynamics (mass vs. inertia, kp_pos vs. kp_att), same
        # reasoning PoseCorrector already applies by keeping its own
        # align_tolerance_deg/align_settle_time independent of this class's.
        # See docs/align_at_arrival_position_based_plan.md.
        self._align_pos_tolerance_m = float(align_pos_tolerance_m)
        self._align_pos_settle_time = float(align_pos_settle_time)
        # Deliberately much shorter than align_timeout (60s default): this
        # only waits out the residual translation error left after
        # _run_trajectory's planned duration elapses (expected: a few cm,
        # settled by the existing P+D trajectory_controller in a few
        # seconds), not a whole goal's worth of safety margin.
        self._align_pos_timeout = float(align_pos_timeout)
        # TF liveness (docs/archive/achieved/2026-08-25_guidance_realtime_replanning_design.md 6-8/7-4):
        # a TF lookup is a pull from tf2's buffer and keeps succeeding after
        # the publisher stops, so liveness is judged by whether the stamp
        # itself advances, timed on this class's own sim clock -- mirrors
        # PoseCorrector._classify's convention (control/utils/
        # pose_corrector.py). _tf_last_stamp/_tf_last_advance_t persist for
        # this executor's whole lifetime (spanning multiple goals), same as
        # PoseCorrector's equivalent state.
        self._tf_staleness_timeout = float(tf_staleness_timeout)
        self._tf_last_stamp = None
        self._tf_last_advance_t = None
        self._dt = 1.0 / float(rate)
        # q_des rate limit for TOPP-RA's face-travel attitude (docs/archive/
        # achieved/2026-08-24_trajectory_state_carryover_design.md 3-4節).
        self._max_angular_rate = (
            None if max_angular_rate is None else float(max_angular_rate)
        )
        self._camera_forward_axis = dict(
            camera_forward_axis or DEFAULT_CAMERA_FORWARD_AXIS
        )
        # Optional: a SpeedPathPublisher (guidance/ros/speed_path_publisher.py)
        # for RViz-only visualization of the planned trajectory, colored by
        # speed -- has no bearing on control behavior, see that module's
        # docstring.
        self._speed_path_pub = speed_path_publisher
        self._local_speed_path_pub = local_speed_path_publisher
        # Optional RViz-only views: local plan path (PathPublisher), tracking point
        # (PointMarkerPublisher), Safe Flight Corridor (SfcMarkerPublisher), and
        # look-at frustum/LOS (LookAtMarkerPublisher).
        self._local_plan_path_pub = local_plan_path_publisher
        self._tracking_point_pub = tracking_point_publisher
        self._sfc_marker_pub = sfc_marker_publisher
        self._look_at_marker_pub = look_at_marker_publisher
        self._backup_trajectory_pub = backup_trajectory_publisher
        self._backup_marker_warn_last_t = None
        self._path_preview_points = int(path_preview_points)
        # Real actuator-derived budget for wrench-constrained trajectories (docs/
        # 2026-08-28_constrained_trajectory_generation_research.md,
        # docs/archive/achieved/2026-08-28_toppra_static_path_attitude_overshoot_incident.md
        # "追記（2026-08-28 その2）").
        # wrench_envelope is a static (F, g) half-space pair from
        # wrench_envelope.wrench_envelope_halfspaces -- passed straight
        # through to wrench-constrained planners, not touched here.
        self._wrench_envelope = wrench_envelope
        self._physical_wrench_envelope = physical_wrench_envelope
        self._wrench_envelope_safety_margin = float(wrench_envelope_safety_margin)
        self._mass = None if mass is None else float(mass)
        self._inertia = None if inertia is None else float(inertia)
        # Attitude-only alignment (pre_align/align_at_arrival), extracted out
        # of this class (docs/archive/2026-08-29_guidance_dir_and_dead_code_survey.md)
        # -- constructed last since it needs self._dt and self._tf_pose_fresh,
        # both set above.
        # velocity_fn: Guidance-side TF velocity estimate (docs/
        # guidance_velocity_estimator_design.md), independent of
        # TrajectoryController's own estimator (one-way Guidance -> Control
        # data flow). Fed by a low-rate timer on another thread.
        self._brake = CancelBrake(
            tf_client, self._tf_pose_fresh, setpoint_publisher, checkpoint_publisher,
            clock_seconds_fn, spin_fn, logger, self._dt, allocator, self._mass,
            self._inertia, stopping_profile_kwargs, stopping_tolerance_pos,
            stopping_tolerance_att, stopping_duration_goal, stopping_wait_cancel,
            velocity_fn=velocity_fn, angular_velocity_fn=angular_velocity_fn,
        )
        self._tracker_builder = TrackerBuilder(
            tf_client, self._tf_pose_fresh, logger, self._target_speed, self._max_accel,
            self._max_angular_rate, self._wrench_envelope,
            self._mass, self._inertia, obstacle_map=self._obstacle_map,
            stop_profile_fn=self._brake.profile_from if self._brake.available else None,
            velocity_fn=velocity_fn,
            angular_velocity_fn=angular_velocity_fn,
            physical_wrench_envelope=self._physical_wrench_envelope,
            wrench_envelope_safety_margin=self._wrench_envelope_safety_margin,
            tf_staleness_timeout=self._tf_staleness_timeout,
            replan_scheduler_factory=self._replan_scheduler_factory,
        )
        self._aligner = AttitudeAligner(
            tf_client, checkpoint_publisher, spin_fn, clock_seconds_fn, logger,
            tf_fresh_fn=self._tf_pose_fresh, dt=self._dt,
            align_tolerance_deg=align_tolerance_deg, align_timeout=align_timeout,
            align_settle_time=align_settle_time,
            align_angular_speed_deg=align_angular_speed_deg,
            align_angular_accel_deg=align_angular_accel_deg,
            align_traj_publish_rate_hz=align_traj_publish_rate_hz,
        )

    def set_gains(self, align_tolerance_deg=None, align_timeout=None,
                  align_settle_time=None, align_pos_tolerance_m=None,
                  align_pos_settle_time=None, align_pos_timeout=None,
                  tf_staleness_timeout=None) -> None:
        """Update the align convergence threshold/timeout in place (dynamic
        reconfiguration, see docs/archive/achieved/2026-08-21_dynamic_parameter_classification.md
        category A). The align-wait loop in :meth:`execute` reads these
        instance attributes every iteration, so a change here is picked up
        mid-align on the very next loop tick -- it is not restricted to
        goal boundaries, unlike ``target_speed``/``attitude_speed_threshold``
        (category B, latched via a fresh trajectory generation instead).
        """
        self._aligner.set_gains(
            align_tolerance_deg=align_tolerance_deg, align_timeout=align_timeout,
            align_settle_time=align_settle_time,
        )
        if align_pos_tolerance_m is not None:
            self._align_pos_tolerance_m = float(align_pos_tolerance_m)
        if align_pos_settle_time is not None:
            self._align_pos_settle_time = float(align_pos_settle_time)
        if align_pos_timeout is not None:
            self._align_pos_timeout = float(align_pos_timeout)
        if tf_staleness_timeout is not None:
            self._tf_staleness_timeout = float(tf_staleness_timeout)
            self._tracker_builder.set_tf_staleness_timeout(self._tf_staleness_timeout)

    def set_sfc_backends(self, **kwargs) -> None:
        """Forward SFC backend configuration to the tracker builder."""
        self._tracker_builder.set_sfc_backends(**kwargs)

    def set_event_logger(self, path: str) -> None:
        """Safely switch the structured event logger (empty path disables it)."""
        prev = self._event_logger
        new_path = str(path or "").strip()
        if prev is not None and prev is not NULL_EVENT_LOGGER:
            close_fn = getattr(prev, "close", None)
            if callable(close_fn):
                close_fn()
        if not new_path:
            self._event_logger = NULL_EVENT_LOGGER
            return
        self._event_logger = StructuredEventLogger(new_path)
        if self._active_goal_id is not None:
            self._event_logger.set_goal_id(self._active_goal_id)

    def close(self) -> None:
        """Close any active structured event logger."""
        prev = self._event_logger
        self._event_logger = NULL_EVENT_LOGGER
        if prev is not None and prev is not NULL_EVENT_LOGGER:
            close_fn = getattr(prev, "close", None)
            if callable(close_fn):
                close_fn()

    def _tf_pose_fresh(self, stamp) -> bool:
        """Return whether ``stamp`` (get_pose()'s third element) indicates a
        live TF stream, updating this executor's liveness state as a side
        effect.

        Mirrors ``PoseCorrector._classify``'s convention: a TF lookup pulls
        from tf2's buffer and keeps succeeding after the publisher stops, so
        liveness is judged by whether the stamp *advances*, timed on this
        class's own sim clock -- never by comparing the stamp directly
        against that clock (the stamp may be on an unrelated clock epoch,
        see ``TfClient.get_pose()``'s docstring).
        """
        stamp = float(stamp)
        if stamp == 0.0:
            # A zero stamp means "unset" in ROS, not "time zero" -- tf2 can
            # hand one back for an early lookup while the listener is still
            # filling in the transform chain (see tf_race_investigation.md).
            return False
        t = self._clock_seconds()
        if self._tf_last_advance_t is not None and t < self._tf_last_advance_t:
            # Sim clock rewound (e.g. simulator restart): resync to safe side.
            self._tf_last_stamp = stamp
            self._tf_last_advance_t = t
            return False
        if stamp != self._tf_last_stamp:
            # Either the stamp is genuinely advancing (the normal case), or
            # it went backwards (a simulator restart) -- either way, adopt
            # it as the new reference point rather than reporting a stall.
            self._tf_last_stamp = stamp
            self._tf_last_advance_t = t
            return True
        return (t - self._tf_last_advance_t) <= self._tf_staleness_timeout

    def execute(self, p_target, q_target, feedback_cb, is_cancel_requested,
                request: Optional[ExecutionRequest] = None):
        """Run one move-to-target goal; returns a ``STATUS_*`` constant.

        ``rrt_star_*``: ``"replan_rrt_star"`` only (Nishishita et al., IAC 2022).
        ``gcopter_*`` / ``gusto_*`` / ``scvx_*``: ``"replan_gcopter"`` /
        ``"replan_gusto"`` / ``"replan_scvx"`` only.

        ``via_waypoints``: an optional ordered list of interior relay points
        (already TF-resolved to ``[x, y, z]`` positions by the caller, e.g.
        ``guidance.py``'s ``guidance.via_waypoints`` param), inserted between
        ``p0`` and ``p_target`` in order (``docs/
        2026-08-25_guidance_waypoint_insertion_curve_verification.md``,
        generalized from a single point 2026-08-31). Their own orientation
        is not used for anything -- only their positions feed the
        ``(2 + len(via_waypoints))``-waypoint trajectory and ``pre_align``'s
        initial facing direction (the first via point). ``None``/``[]``
        (default) reproduces the prior 2-waypoint behavior exactly.

        ``minco_via_half_width``: ``"static_minco"``/``"replan_minco"``
        only -- forwarded to ``MincoTrajectory``'s ``via_half_width`` (see
        that class's docstring and ``docs/
        2026-08-30_static_minco_face_travel_gap.md`` 追記3). ``0.0`` pins
        each via point exactly (TOPPRA-style hard pass-through, default,
        matching ``GUIDANCE_PARAM_DEFAULTS["guidance.minco_via_half_width"]``).
        Ignored
        by every other mode.

        ``minco_attitude_resample_spacing_m``: ``"static_minco"``/
        ``"replan_minco"`` only -- forwarded to ``MincoTrajectory``'s
        ``attitude_resample_spacing_m`` (docs/
        2026-08-30_static_minco_face_travel_gap.md 追記4). ``None``
        (default) reproduces prior behavior (attitude only seeded at the
        given waypoints). Ignored by every other mode.

        ``minco_wrench_safety_margin``: ``"static_minco"``/
        ``"replan_minco"`` only -- forwarded to ``MincoTrajectory``'s
        ``wrench_safety_margin`` (docs/
        2026-08-30_static_minco_face_travel_gap.md 追記2). ``1.0`` (default)
        reproduces prior behavior (envelope unshrunk). Ignored by every
        other mode.

        ``minco_freetime``: ``"replan_minco"`` only -- if ``True``,
        the (one-time) global build solves with
        ``target_speed=None, max_accel=None``
        (``MincoTrajectory``'s free-time ``plan_minco`` path -- segment
        times optimized jointly with waypoints, not fixed by a heuristic +
        analytic stretch) instead of this executor's configured
        ``target_speed``/``max_accel``. Bypasses the mode's own
        ``max_accel``-required fallback-to-``"static_minco"`` check (that check
        exists for the heuristic-time path, which needs ``max_accel`` to
        size its initial guess -- free-time doesn't). Ignored by every
        other mode. ``False`` (default) reproduces prior behavior.

        ``minco_local_replan_period``/``minco_planning_horizon_m``:
        ``"replan_minco"`` only -- forwarded to
        ``ReplanMincoTracker``'s ``local_replan_period``/
        ``planning_horizon_m``. Non-positive values fall back to
        ``"static_minco"``. Ignored by every other mode.

        ``minco_local_max_vel``: ``"replan_minco"`` only -- speed cap [m/s]
        when ``attitude_mode="face_travel"``.

        ``minco_async_replan``: ``"replan_minco"`` only --
        ``ReplanMincoTracker``'s ``async_replan`` (local solve off the
        setpoint loop). ``False`` (default) solves inside ``sample()``.

        ``minco_obstacle_avoidance``/``minco_local_piece_length_m``/
        ``minco_obstacle_clearance_soft``: ``"replan_minco"`` with face
        travel only -- the tracker avoids the ``obstacle_map`` grid (EGO-Planner
        v2 rebound, multi-piece local of this piece length) and emergency-stops
        along a ``StoppingProfile`` when a replan cannot clear a collision.
        Ignored without an ``obstacle_map``.

        ``attitude_mode`` / ``look_at_target_frame`` / ``look_at_target_position`` /
        ``look_at_camera`` / ``look_at_target_fn``: unified attitude reference
        (``"fixed"`` / ``"face_travel"`` / ``"look_at"``). When ``attitude_mode``
        is ``"look_at"``, ``look_at_target_frame`` (live TF) takes priority over
        ``look_at_target_position`` (latched fixed 3D point).

        ``align_at_arrival_camera``: on arrival, align to whatever
        orientation the goal's ``q_target`` implies for this camera's axis
        -- ``"main"`` aligns to ``q_target`` as-is; any other camera (e.g.
        ``"stereo"``) aligns so that camera's axis ends up facing where the
        main camera would have under ``q_target`` (:func:`compute_
        camera_relative_quat`), i.e. "show me through a different camera
        whatever the main camera would have seen".

        ``trajectory_tracking_mode``: ``"static_minco"`` (default) samples a single
        open-loop MINCO trajectory generated at goal start (no TF-driven
        re-planning).

        ``"static_min_snap"`` is also a single open-loop trajectory, backed by
        ``MinSnapTrajectory`` (Mellinger & Kumar 2011): the position path
        minimizes the integral of the squared ``min_snap_order``-th derivative
        (4 = snap) under ``|v| <= target_speed`` and ``|a| <= max_accel`` only
        (no wrench envelope), with the segment-time ratio optimized when
        ``min_snap_optimize_segment_times``. Attitude is held at ``q0`` --
        ``face_travel`` is ignored. Needs ``max_accel``.

        ``"replan_minco"`` (``docs/
        2026-09-20_ego_v2_style_replan_migration_plan.md``): an
        EGO-Planner-v2-style global/local tracker (:class:`~sobits_
        intball2_gnc.guidance.trajectory_tracking.replan_minco_tracker.
        ReplanMincoTracker`) where the global layer is solved **once**
        and the local layer is a periodically (every ``local_replan_period``
        seconds) re-solved free-time segment, started from the previous
        local trajectory's reference state, that *is* the tracked
        trajectory. Attitude is out of scope for this mode (always commands
        ``q0``). Needs no ``velocity_fn``; needs ``max_accel`` unless
        ``minco_freetime=True``. Falls back to ``"static_minco"`` if ``max_accel``
        is missing or the initial global/local solve is infeasible.

        Returns ``STATUS_PLANNING_FAILED`` (the caller brakes) when no
        trajectory can be built, including an unrecognized mode.
        """
        if request is None:
            request = ExecutionRequest()
        if self._event_logger.enabled:
            self._active_goal_id = "goal-%s" % uuid.uuid4().hex[:12]
            self._event_logger.set_goal_id(self._active_goal_id)
        motion = request.motion
        planner = request.planner
        safety = request.safety
        escape_fov = request.escape_fov
        perception = request.perception
        trajectory_tracking_mode = planner.trajectory_tracking_mode
        look_at_camera = motion.look_at_camera
        look_at_target_fn = motion.look_at_target_fn

        pose = self._tf.get_pose()
        if pose is None:
            self._log.warn("[GuidanceExecutor] no TF pose available, aborting")
            return STATUS_ABORTED
        p0, q0, stamp = pose
        if not self._tf_pose_fresh(stamp):
            self._log.warn(
                "[GuidanceExecutor] TF pose is stale (stamp not advancing "
                "for >%.1fs), aborting" % self._tf_staleness_timeout
            )
            return STATUS_ABORTED
        via_waypoints = [] if motion.via_waypoints is None else list(motion.via_waypoints)

        translation = np.linalg.norm(np.asarray(p_target, dtype=float) - np.asarray(p0, dtype=float))
        if not via_waypoints and translation < IN_PLACE_TRANSLATION_M:
            self._log.info(
                "[GuidanceExecutor] translation %.1fmm < %.0fmm, reorienting in place"
                % (translation * 1e3, IN_PLACE_TRANSLATION_M * 1e3)
            )
            if not motion.align_at_arrival:
                return STATUS_SUCCESS
            return self._align_at_arrival(
                p_target, q_target, motion.align_at_arrival_camera, is_cancel_requested)

        try:
            mode = resolve_attitude_mode(motion.attitude_mode, face_travel=motion.face_travel)
        except ValueError as exc:
            self._log.warn("[GuidanceExecutor] %s, aborting" % exc)
            return STATUS_ABORTED
        if mode == "look_at" and trajectory_tracking_mode in DIRECT_FORCE_MODES:
            self._log.error(
                "[GuidanceExecutor] %s does not support attitude_mode='look_at' yet; "
                "use 'face_travel' or 'fixed', aborting" % trajectory_tracking_mode
            )
            return STATUS_PLANNING_FAILED
        effective_face_travel = mode == "face_travel"

        forward_axis = self._camera_forward_axis.get(look_at_camera)
        if mode in ("face_travel", "look_at") and forward_axis is None:
            self._log.warn(
                "[GuidanceExecutor] unknown look_at_camera=%r, "
                "falling back to 'main'" % look_at_camera
            )
            forward_axis = self._camera_forward_axis["main"]
        resolved_forward_axis = forward_axis or DEFAULT_CAMERA_FORWARD_AXIS["main"]

        if mode == "look_at" and look_at_target_fn is None:
            try:
                look_at_target_fn = build_look_at_target_fn(
                    self._tf,
                    target_frame=motion.look_at_target_frame,
                    target_position=motion.look_at_target_position,
                )
            except ValueError as exc:
                self._log.warn("[GuidanceExecutor] %s, aborting" % exc)
                return STATUS_ABORTED

        if effective_face_travel and motion.pre_align:
            # Use the chord to the target, not a sampled trajectory
            # velocity: v(0) == 0 at rest-to-rest start, so an early-in-the-segment
            # velocity sample can land below attitude_speed_threshold and
            # get silently treated as "no direction change needed" by
            # compute_q_des's low-speed guard -- this previously made
            # pre_align skip entirely for a target straight behind the
            # vehicle (see
            # docs/archive/achieved/2026-08-21_pre_align_skipped_low_speed_bug.md).
            # For a 2-waypoint, at-rest-at-both-ends straight trajectory,
            # every non-zero v(t) already points p0 -> p_target.
            #
            # With via_waypoints, face the first leg's chord (p0 -> first via)
            # since that's the direction of imminent travel -- unlike the
            # 2-point case this is only an approximation once the via
            # points' interior tangents are nonzero (docs/
            # 2026-08-25_guidance_waypoint_insertion_curve_verification.md),
            # but it's a reasonable initial facing since face_travel's
            # continuous per-tick compute_q_des (below) takes over once
            # translation starts.
            #
            # Pass q0 (not None) so compute_q_des fills the pointing task's
            # free roll DOF to match the vehicle's current roll instead of
            # the shortest-arc convention's incidental value -- otherwise
            # pre_align chases a functionally unnecessary roll change (see
            # docs/archive/achieved/2026-08-21_tf_correction_align_optimization.md 8節).
            pre_align_target = via_waypoints[0] if via_waypoints else p_target
            status, p0, q0, _rotated = self._pre_align_toward(
                pre_align_target, p0, q0, resolved_forward_axis, is_cancel_requested)
            if status != STATUS_SUCCESS:
                return status
        elif mode == "look_at" and motion.pre_align:
            look_at_target = look_at_target_fn()
            if look_at_target is not None:
                status, p0, q0, _rotated = self._pre_align_look_at(
                    look_at_target, p0, q0, resolved_forward_axis, is_cancel_requested)
                if status != STATUS_SUCCESS:
                    return status

        reference_route = None
        if planner.global_planner == "astar":
            ref_clearance_astar, ref_clearance_shortcut = request.reference_route_clearance_options(
                trajectory_tracking_mode
            )
            try:
                effective_visible_free_prefix_m = (
                    float(perception.reference_route_visible_free_prefix_m)
                    if _mode_has_local_replan(trajectory_tracking_mode)
                    else 0.0
                )
                reference_route, p0, q0 = self._plan_reference_route(
                    p0,
                    q0,
                    p_target,
                    resolved_forward_axis,
                    can_align=bool(effective_face_travel and motion.pre_align),
                    is_cancel_requested=is_cancel_requested,
                    clearance_aware_astar=ref_clearance_astar,
                    clearance_preserving_shortcut=ref_clearance_shortcut,
                    visible_free_prefix_m=effective_visible_free_prefix_m,
                    allow_start_escape=perception.reference_route_allow_start_escape,
                    start_escape_max_m=perception.reference_route_start_escape_max_m,
                    required_sources=perception.required_sources,
                )
            except ReferenceRouteError as exc:
                self._log.error("[GuidanceExecutor] %s, aborting" % exc)
                return STATUS_PLANNING_FAILED
            except AlignmentAborted as exc:
                return exc.status

        if trajectory_tracking_mode == "replan_minco":
            # What this goal actually uses (the experiments read it back as the proof of the condition).
            self._log.info(
                "[GuidanceExecutor] latched options: envelope=%s, local_max_vel=%s, accel_limit=%.4f, "
                "ang_accel_limit=%.4f" % (bool(planner.minco_envelope), planner.minco_local_max_vel,
                                          planner.minco_accel_limit, planner.minco_ang_accel_limit))
            if self._event_logger.enabled:
                self._event_logger.emit(
                    "latched_options",
                    goal_id=self._active_goal_id,
                    sim_t=self._clock_seconds(),
                    envelope=bool(planner.minco_envelope),
                    local_max_vel=planner.minco_local_max_vel,
                    accel_limit=float(planner.minco_accel_limit),
                    ang_accel_limit=float(planner.minco_ang_accel_limit),
                )
        try:
            tracker, traj = self._tracker_builder.build(
                p0, q0, p_target, via_waypoints, trajectory_tracking_mode,
                resolved_forward_axis, effective_face_travel,
                reference_route=reference_route,
                attitude_mode=mode,
                look_at_target_fn=look_at_target_fn,
                target_speed=motion.target_speed,
                request=request,
            )
        except TrajectoryBuildError as exc:
            self._log.error("[GuidanceExecutor] %s, aborting" % exc)
            return STATUS_PLANNING_FAILED

        tracker_closed = False
        try:
            if mode != "look_at" and self._look_at_marker_pub is not None:
                self._look_at_marker_pub.clear()
            if self._speed_path_pub is not None and traj is not None:
                self._publish_speed_path_preview(traj)
            self._publish_local_speed_path_preview(tracker)
            self._publish_local_plan_path(tracker)
            self._publish_sfc_markers(tracker)

            status = self._run_trajectory(
                tracker,
                p_target,
                feedback_cb,
                is_cancel_requested,
                attitude_mode=mode,
                look_at_target_fn=look_at_target_fn,
                forward_axis=resolved_forward_axis,
                close_tracker=False,
            )
            if status != STATUS_SUCCESS:
                return status
            p_arrival = _goal_position(tracker, p_target)
        finally:
            if self._look_at_marker_pub is not None:
                self._look_at_marker_pub.clear()
            if not tracker_closed:
                tracker_closed = True
                close_fn = getattr(tracker, "close", None)
                if callable(close_fn):
                    close_fn()

        if motion.align_at_arrival:
            return self._align_at_arrival(
                p_arrival, q_target, motion.align_at_arrival_camera, is_cancel_requested)
        return STATUS_SUCCESS

    def _pre_align_toward(self, point, p0, q0, forward_axis, is_cancel_requested):
        """Rotate to face ``point`` along the initial tangent and re-read TF."""
        q_align = compute_q_des(
            np.asarray(point, dtype=float) - np.asarray(p0, dtype=float),
            q0, self._attitude_speed_threshold, forward_axis
        )
        return self._pre_align_to_quat(
            q_align, p0, q0, is_cancel_requested,
            "[GuidanceExecutor] pre-aligning to initial tangent direction before departure",
        )

    def _pre_align_look_at(self, target_pos, p0, q0, forward_axis, is_cancel_requested):
        """Rotate to face the ``look_at`` target before departure and re-read TF."""
        q_align = compute_look_at_q_des(
            p0, target_pos, q0, forward_axis=forward_axis
        )
        return self._pre_align_to_quat(
            q_align, p0, q0, is_cancel_requested,
            "[GuidanceExecutor] pre-aligning to look_at target before departure",
        )

    def _pre_align_to_quat(self, q_align, p0, q0, is_cancel_requested, log_msg):
        """Rotate to ``q_align`` if needed and re-read TF. Returns
        ``(status, p0, q0, rotated)``; ``p0``/``q0`` are unchanged unless the
        status is ``STATUS_SUCCESS``."""
        rotated = self._aligner.needs_align(q0, q_align)
        if rotated:
            self._log.info(log_msg)
            status = self._aligner.align_to(p0, q_align, is_cancel_requested)
            if status != STATUS_SUCCESS:
                return status, p0, q0, rotated

            # Re-read TF: pre_align may have just rotated the vehicle to
            # q_align, but (p0, q0) above are from BEFORE that rotation.
            # Without this re-read, the tracker's q0 below seeds
            # face-travel's reference with the STALE pre-pre_align attitude
            # -- once translation speed crosses attitude_speed_threshold,
            # compute_q_des then has to visibly (rate-limited) catch up from
            # that stale value to q_align, commanding a large, functionally
            # unnecessary re-orientation away from where the vehicle
            # actually already is. Confirmed in sim: pre_align correctly
            # converges to q_align, yet the very first in-flight q_des
            # differs from the vehicle's actual (already-aligned) attitude
            # by ~127 degrees -- see docs/
            # guidance_attitude_saturation_investigation.md 7節.
            pose = self._tf.get_pose()
            if pose is None:
                self._log.warn(
                    "[GuidanceExecutor] no TF pose available after "
                    "pre_align, aborting"
                )
                return STATUS_ABORTED, p0, q0, rotated
            p0, q0, stamp = pose
            if not self._tf_pose_fresh(stamp):
                self._log.warn(
                    "[GuidanceExecutor] TF pose is stale after pre_align "
                    "(stamp not advancing for >%.1fs), aborting"
                    % self._tf_staleness_timeout
                )
                return STATUS_ABORTED, p0, q0, rotated
        return STATUS_SUCCESS, p0, q0, rotated

    def _plan_reference_route(self, p0, q0, p_target, forward_axis, can_align,
                              is_cancel_requested,
                              clearance_aware_astar=False,
                              clearance_preserving_shortcut=False,
                              visible_free_prefix_m=1.5,
                              allow_start_escape=True,
                              start_escape_max_m=0.25,
                              required_sources=None):
        return _ref_runner.plan_reference_route_with_retry(
            self, p0, q0, p_target, forward_axis, can_align, is_cancel_requested,
            clearance_aware_astar=clearance_aware_astar,
            clearance_preserving_shortcut=clearance_preserving_shortcut,
            visible_free_prefix_m=visible_free_prefix_m,
            allow_start_escape=allow_start_escape,
            start_escape_max_m=start_escape_max_m,
            hold_delay_hook=self._hold_delay_hook,
            required_sources=required_sources,
            departure_callback=self._departure_callback,
        )

    def _obstacle_snapshot(self):
        return _ref_runner.obstacle_snapshot(self)

    def _fetch_static_esdf_and_depth_points(self):
        return _ref_runner.fetch_static_esdf_and_depth_points(self)

    def _solve_route(self, p0, p_target,
                     clearance_aware_astar=False,
                     clearance_preserving_shortcut=False,
                     allow_start_escape=True,
                     start_escape_max_m=0.25):
        return _ref_runner.solve_route(
            self, p0, p_target,
            clearance_aware_astar=clearance_aware_astar,
            clearance_preserving_shortcut=clearance_preserving_shortcut,
            allow_start_escape=allow_start_escape,
            start_escape_max_m=start_escape_max_m,
        )

    def _wait_for_depth(self, *, post_align=False, required_sources=None,
                        required_frames=None, timeout_s=None,
                        after_stamp_s=None, is_cancel_requested=None):
        return _ref_runner.wait_for_depth(
            self, post_align=post_align, required_sources=required_sources,
            required_frames=required_frames, timeout_s=timeout_s,
            after_stamp_s=after_stamp_s,
            is_cancel_requested=is_cancel_requested,
        )

    def _align_at_arrival(self, p_arrival, q_target, align_at_arrival_camera,
                          is_cancel_requested):
        current = self._tf.get_pose()
        cur_quat = (
            current[1]
            if current is not None and self._tf_pose_fresh(current[2])
            else q_target
        )
        arrival_target_quat = self._resolve_arrival_target_quat(
            q_target, align_at_arrival_camera,
        )
        if self._aligner.needs_align(cur_quat, arrival_target_quat):
            self._log.info(
                "[GuidanceExecutor] aligning to target attitude on arrival"
            )
            return self._aligner.align_to(
                p_arrival, arrival_target_quat, is_cancel_requested
            )
        return STATUS_SUCCESS

    def brake(self):
        """Stop along a JAXA ``stoppingProfile`` from the measured state, then
        hold its end pose (:class:`~sobits_intball2_gnc.guidance.executor.
        cancel_brake.CancelBrake`). Returns a ``STATUS_*``."""
        return STATUS_SUCCESS if self._brake.run() else STATUS_ABORTED

    def _resolve_arrival_target_quat(self, q_target, camera):
        """Return the quaternion ``align_at_arrival`` should converge to.

        ``camera == "main"`` (default) is just ``q_target``. Any other known
        camera name aligns so that camera's axis faces where the main
        camera's axis would have under ``q_target`` (:func:`compute_
        camera_relative_quat`); falls back to ``q_target`` with a warning
        if the camera name is unknown.
        """
        main_axis = self._camera_forward_axis.get("main",
                                                    DEFAULT_CAMERA_FORWARD_AXIS["main"])
        forward_axis = self._camera_forward_axis.get(camera)
        if forward_axis is None:
            self._log.warn(
                "[GuidanceExecutor] unknown align_at_arrival_camera=%r, "
                "falling back to 'main'" % camera
            )
            return q_target
        return compute_camera_relative_quat(q_target, main_axis, forward_axis)

    @staticmethod
    def _has_local_speed_visualization(tracker) -> bool:
        return _telemetry.has_local_speed_visualization(tracker)

    def _publish_local_speed_path_preview(self, tracker):
        return _telemetry.publish_local_speed_path_preview(self, tracker)

    def _publish_local_plan_path(self, tracker):
        return _telemetry.publish_local_plan_path(self, tracker)

    def _publish_sfc_markers(self, tracker):
        return _telemetry.publish_sfc_markers(self, tracker)

    def _publish_look_at_markers(self, attitude_mode, look_at_target_fn, forward_axis, pos, quat):
        return _telemetry.publish_look_at_markers(
            self, attitude_mode, look_at_target_fn, forward_axis, pos, quat
        )

    def _publish_backup_trajectory_marker(self, tracker, pos=None) -> None:
        return _telemetry.publish_backup_trajectory_marker(self, tracker, pos=pos)

    def _log_gatekeeper_summary(self, metrics, *, transitioned: bool = False) -> None:
        return _telemetry.log_gatekeeper_summary(self, metrics, transitioned=transitioned)

    def _publish_speed_path_preview(self, traj, publisher=None):
        return _telemetry.publish_speed_path_preview(self, traj, publisher=publisher)

    def _publish_safe_setpoint(
        self,
        p,
        v,
        a,
        q,
        omega_des,
        alpha_des,
        *,
        fallback_pos: np.ndarray,
        fallback_quat: np.ndarray,
        stamp=None,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        """Publish setpoint only after verifying every element is finite.

        Returns ``(safe_pos, safe_quat, was_finite)``.
        """
        arrays = (p, v, a, q, omega_des, alpha_des)
        if all(np.all(np.isfinite(arr)) for arr in arrays):
            if stamp is not None:
                self._setpoint_pub.publish(
                    p, v, a, q, omega_des, alpha_des, stamp=stamp
                )
            else:
                self._setpoint_pub.publish(p, v, a, q, omega_des, alpha_des)
            return (
                np.asarray(p, dtype=float).copy(),
                np.asarray(q, dtype=float).copy(),
                True,
            )
        safe_pos = (
            np.asarray(fallback_pos, dtype=float).copy()
            if np.all(np.isfinite(fallback_pos))
            else np.zeros(3, dtype=float)
        )
        safe_quat = (
            np.asarray(fallback_quat, dtype=float).copy()
            if np.all(np.isfinite(fallback_quat))
            else np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
        )
        zeros = np.zeros(3, dtype=float)
        self._log.error(
            "[GuidanceExecutor] non-finite setpoint detected; publishing safe hold stop setpoint"
        )
        if stamp is not None:
            self._setpoint_pub.publish(
                safe_pos, zeros, zeros, safe_quat, zeros, zeros, stamp=stamp
            )
        else:
            self._setpoint_pub.publish(
                safe_pos, zeros, zeros, safe_quat, zeros, zeros
            )
        return safe_pos, safe_quat, False

    def _publish_stop_setpoint(
        self, hold_pos: np.ndarray, hold_quat: np.ndarray
    ) -> None:
        """Best-effort stop setpoint (zero vel/acc/omega/alpha) on cancel or exception."""
        try:
            safe_pos = (
                np.asarray(hold_pos, dtype=float).copy()
                if hold_pos is not None and np.all(np.isfinite(hold_pos))
                else np.zeros(3, dtype=float)
            )
            safe_quat = (
                np.asarray(hold_quat, dtype=float).copy()
                if hold_quat is not None and np.all(np.isfinite(hold_quat))
                else np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
            )
            zeros = np.zeros(3, dtype=float)
            self._setpoint_pub.publish(
                safe_pos, zeros, zeros, safe_quat, zeros, zeros
            )
        except Exception:  # noqa: BLE001 -- never mask original cancel/exception
            pass

    def _run_trajectory(
        self,
        tracker,
        p_target,
        feedback_cb,
        is_cancel_requested,
        *,
        attitude_mode=None,
        look_at_target_fn=None,
        forward_axis=None,
        close_tracker: bool = True,
    ):
        t_start = self._clock_seconds()
        # Set once, the tick the planned duration first elapses -- kept
        # independent of tracker.total_duration itself so the replanning
        # tracker's repeatedly-recomputed total_duration (docs/
        # guidance_realtime_replanning_design.md 6-1) can't push this
        # deadline back out; only the position-convergence check below reads
        # live TF.
        pos_timeout_deadline = None
        # Time [s, sim clock] the TF position error first entered
        # align_pos_tolerance_m on this unbroken streak; None while out of
        # tolerance or no TF pose available. Same settle-time reasoning as
        # AttitudeAligner.align_to's in_tolerance_since (a single
        # in-tolerance sample isn't enough evidence of settling).
        in_pos_tolerance_since = None
        # last_fallback_reason stays populated after the tick it trips on, so a tracker without
        # fallback_events is logged once; one with it gets each event logged (the experiments
        # count them, and a once-per-goal log hid every fallback after the first).
        fallback_logged = False
        fallbacks_logged = 0
        freeze_timeout_logged = False
        freeze_timeouts_logged = 0
        # Inspect class/instance dict once so @property path getters (which may
        # sample the full trajectory) are not invoked on every 50 Hz tick.
        has_path = (
            hasattr(type(tracker), "path")
            or "path" in getattr(tracker, "__dict__", {})
        )
        look_at_cleared = False
        self.last_gatekeeper_metrics = None
        gk_last_state = None
        gk_last_transitions = 0
        gk_last_log_t = None
        gk_log_period_s = 2.0
        target_arr = np.asarray(p_target, dtype=float)
        last_safe_pos = (
            target_arr.copy()
            if target_arr.shape == (3,) and np.all(np.isfinite(target_arr))
            else np.zeros(3, dtype=float)
        )
        last_safe_quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
        have_safe_sample = False
        last_elapsed = 0.0
        try:
            while True:
                if is_cancel_requested():
                    if not have_safe_sample:
                        try:
                            live_pose = self._tf.get_pose()
                        except Exception:
                            live_pose = None
                        if live_pose is not None:
                            lp, lq = np.asarray(live_pose[0], dtype=float), np.asarray(live_pose[1], dtype=float)
                            if np.all(np.isfinite(lp)):
                                last_safe_pos = lp.copy()
                            if np.all(np.isfinite(lq)):
                                last_safe_quat = lq.copy()
                    self._publish_stop_setpoint(last_safe_pos, last_safe_quat)
                    return STATUS_CANCELED
                raw_elapsed = self._clock_seconds() - t_start
                if raw_elapsed < last_elapsed:
                    # Sim clock rewound: hold elapsed monotonically at previous value.
                    elapsed = last_elapsed
                else:
                    elapsed = max(0.0, raw_elapsed)
                    last_elapsed = elapsed
                sample_t = min(elapsed, tracker.total_duration)
                p, v, a, q = tracker.sample(sample_t)
                gk_metrics = getattr(tracker, "gatekeeper_metrics", None)
                if isinstance(gk_metrics, dict):
                    self.last_gatekeeper_metrics = dict(gk_metrics)
                    gk_state = str(gk_metrics.get("state", "NOMINAL"))
                    gk_transitions = int(gk_metrics.get("transition_count", 0))
                    gk_transitioned = (
                        (gk_last_state is not None and gk_state != gk_last_state)
                        or gk_transitions > gk_last_transitions
                    )
                    should_log_gk = gk_transitioned or (
                        gk_state != "NOMINAL"
                        and (gk_last_log_t is None or (elapsed - gk_last_log_t) >= gk_log_period_s)
                    )
                    if should_log_gk:
                        self._log_gatekeeper_summary(gk_metrics, transitioned=gk_transitioned)
                        gk_last_log_t = elapsed
                    gk_last_state = gk_state
                    gk_last_transitions = gk_transitions
                self._publish_backup_trajectory_marker(tracker, pos=p)
                omega_des, alpha_des = tracker.last_body_angular
                if getattr(tracker, "supports_direct_force", False):
                    shared_stamp = (
                        self._stamp_fn()
                        if self._stamp_fn is not None
                        else _seconds_to_stamp(self._clock_seconds())
                    )
                    last_safe_pos, last_safe_quat, was_finite = self._publish_safe_setpoint(
                        p,
                        v,
                        a,
                        q,
                        omega_des,
                        alpha_des,
                        fallback_pos=last_safe_pos,
                        fallback_quat=last_safe_quat,
                        stamp=shared_stamp,
                    )
                    if was_finite:
                        have_safe_sample = True
                    f_world = getattr(tracker, "last_direct_force", None)
                    solve_age = getattr(tracker, "last_solve_age", None)
                    stale_limit = getattr(
                        tracker, "stale_timeout_s", self._direct_force_stale_timeout
                    )
                    if (
                        was_finite
                        and self._direct_force_pub is not None
                        and f_world is not None
                        and _is_nonzero_stamp(shared_stamp)
                        and (solve_age is None or float(solve_age) <= float(stale_limit))
                        and np.all(np.isfinite(f_world))
                    ):
                        self._direct_force_pub.publish(f_world, stamp=shared_stamp)
                else:
                    last_safe_pos, last_safe_quat, was_finite = self._publish_safe_setpoint(
                        p,
                        v,
                        a,
                        q,
                        omega_des,
                        alpha_des,
                        fallback_pos=last_safe_pos,
                        fallback_quat=last_safe_quat,
                    )
                    if was_finite:
                        have_safe_sample = True
                if getattr(tracker, "last_replan_occurred", False):
                    self.last_replan_lag_s = getattr(tracker, "last_replan_lag_seconds", None)
                    raw_wu = getattr(tracker, "last_replan_wrench_use", None)
                    wu_suffix = (
                        ", wrench_use=%.2f" % float(raw_wu)
                        if (raw_wu is not None and np.isfinite(float(raw_wu)))
                        else ""
                    )
                    self._log.info(
                        "[GuidanceExecutor] replanning: re-planned trajectory at "
                        "t=%.2fs (solve=%.3fs, lag=%.3fs, source=%s, collides=%s, jump=%.3fm%s)"
                        % (sample_t, getattr(tracker, "last_replan_solve_seconds", None)
                           or float("nan"),
                           getattr(tracker, "last_replan_lag_seconds", None) or 0.0,
                           getattr(tracker, "last_replan_source", None),
                           getattr(tracker, "last_replan_collides", None),
                           getattr(tracker, "last_replan_jump_m", None) or 0.0,
                           wu_suffix)
                    )
                    if self._event_logger.enabled:
                        self._event_logger.emit(
                            "replan",
                            goal_id=self._active_goal_id,
                            sim_t=float(sample_t),
                            t=float(sample_t),
                            solve_s=getattr(tracker, "last_replan_solve_seconds", None),
                            lag_s=float(getattr(tracker, "last_replan_lag_seconds", None) or 0.0),
                            source=getattr(tracker, "last_replan_source", None),
                            collides=bool(getattr(tracker, "last_replan_collides", False)),
                            jump_m=float(getattr(tracker, "last_replan_jump_m", None) or 0.0),
                            wrench_use=(
                                float(raw_wu)
                                if (raw_wu is not None and np.isfinite(float(raw_wu)))
                                else None
                            ),
                        )
                    if self._speed_path_pub is not None and getattr(tracker, "trajectory", None) is not None:
                        self._publish_speed_path_preview(tracker.trajectory)
                    self._publish_local_speed_path_preview(tracker)
                    self._publish_local_plan_path(tracker)
                    self._publish_sfc_markers(tracker)
                if self._tracking_point_pub is not None and has_path:
                    self._tracking_point_pub.publish(p)
                if attitude_mode == "look_at" and self._look_at_marker_pub is not None:
                    target_pos = look_at_target_fn() if look_at_target_fn is not None else None
                    if target_pos is None:
                        if not look_at_cleared:
                            self._look_at_marker_pub.clear()
                            look_at_cleared = True
                    else:
                        look_at_cleared = False
                        live_pose = self._tf.get_pose()
                        if live_pose is not None and self._tf_pose_fresh(live_pose[2]):
                            cur_p, cur_q = live_pose[0], live_pose[1]
                        else:
                            cur_p, cur_q = p, q
                        self._look_at_marker_pub.publish(
                            cur_p,
                            cur_q,
                            target_pos,
                            camera_forward_axis=(
                                forward_axis
                                if forward_axis is not None
                                else DEFAULT_CAMERA_FORWARD_AXIS["main"]
                            ),
                        )
                fallback_events = getattr(tracker, "fallback_events", None)
                if fallback_events is not None:
                    total_events = getattr(tracker, "fallback_event_count", None)
                    if total_events is not None:
                        delta = int(total_events) - fallbacks_logged
                        new_reasons = fallback_events[-delta:] if delta > 0 else []
                        fallbacks_logged = int(total_events)
                    else:
                        new_reasons = fallback_events[fallbacks_logged:]
                        fallbacks_logged = len(fallback_events)
                elif not fallback_logged and getattr(tracker, "last_fallback_reason", None) is not None:
                    fallback_logged = True
                    new_reasons = [tracker.last_fallback_reason]
                else:
                    new_reasons = []
                for event in new_reasons:
                    if isinstance(event, tuple) and len(event) == 2:
                        reason, detail = event
                    elif hasattr(event, "reason") and hasattr(event, "detail"):
                        reason, detail = event.reason, event.detail
                    else:
                        reason, detail = event, ""
                    reason_str = str(reason)
                    detail_str = (
                        str(detail).replace("\n", " ").replace("]", ")").strip()
                        if detail
                        else ""
                    )
                    detail_suffix = (" [%s]" % detail_str) if detail_str else ""
                    stopped_flag = bool(getattr(tracker, "replanning_stopped", True))
                    if stopped_flag:
                        fb_level = "WARN"
                        fb_msg = (
                            "[GuidanceExecutor] replanning: stopped re-planning for "
                            "the rest of this goal (reason=%s)%s at t=%.2fs"
                            % (reason_str, detail_suffix, sample_t)
                        )
                        self._log.warn(fb_msg)
                    else:
                        fb_msg = (
                            "[GuidanceExecutor] replanning: fallback (reason=%s)%s at "
                            "t=%.2fs, re-planning continues"
                            % (reason_str, detail_suffix, sample_t)
                        )
                        if "fail" in reason_str.lower():
                            fb_level = "WARN"
                            self._log.warn(fb_msg)
                        else:
                            fb_level = "INFO"
                            self._log.info(fb_msg)
                    if self._event_logger.enabled:
                        self._event_logger.emit(
                            "fallback",
                            goal_id=self._active_goal_id,
                            sim_t=float(sample_t),
                            t=float(sample_t),
                            level=fb_level,
                            reason=reason_str,
                            detail=detail_str or None,
                            stopped=stopped_flag,
                            msg=fb_msg,
                        )

                # replan_rrt_star: no timed trajectory; a failed plan ends the goal.
                if getattr(tracker, "failed", None) is not None:
                    if str(tracker.failed).startswith("gatekeeper_abort"):
                        abort_msg = "[GuidanceExecutor] %s, aborting" % tracker.failed
                        self._log.error(abort_msg)
                        if self._event_logger.enabled:
                            self._event_logger.emit(
                                "abort",
                                goal_id=self._active_goal_id,
                                sim_t=float(sample_t),
                                level="ERROR",
                                reason=str(tracker.failed),
                                detail=None,
                                msg=abort_msg,
                            )
                        return STATUS_ABORTED
                    abort_msg = (
                        "[GuidanceExecutor] planning failed mid-goal (%s), aborting"
                        % tracker.failed
                    )
                    self._log.error(abort_msg)
                    if self._event_logger.enabled:
                        self._event_logger.emit(
                            "abort",
                            goal_id=self._active_goal_id,
                            sim_t=float(sample_t),
                            level="ERROR",
                            reason=str(tracker.failed),
                            detail=None,
                            msg=abort_msg,
                        )
                    return STATUS_PLANNING_FAILED
                freeze_count = getattr(tracker, "freeze_timeout_count", None)
                if freeze_count is not None:
                    if int(freeze_count) > freeze_timeouts_logged:
                        freeze_timeouts_logged = int(freeze_count)
                        freeze_msg = getattr(tracker, "last_freeze_timeout_message", None)
                        self._log.warn(
                            "[GuidanceExecutor] %s at t=%.2fs"
                            % (freeze_msg or "Pillar 2 freeze timeout", sample_t)
                        )
                else:
                    freeze_triggered = bool(getattr(tracker, "freeze_timeout_triggered", False))
                    if freeze_triggered and not freeze_timeout_logged:
                        freeze_timeout_logged = True
                        freeze_msg = getattr(tracker, "last_freeze_timeout_message", None)
                        self._log.warn(
                            "[GuidanceExecutor] %s at t=%.2fs"
                            % (freeze_msg or "Pillar 2 freeze timeout", sample_t)
                        )
                    elif not freeze_triggered:
                        freeze_timeout_logged = False
                # replan_rrt_star's total_duration is inf until its tracking point reaches the
                # goal; the action's Duration feedback cannot carry inf, so report 0 (unknown).
                time_to_go = max(0.0, tracker.total_duration - elapsed)
                if not np.isfinite(time_to_go):
                    time_to_go = 0.0
                p_goal = _goal_position(tracker, p_target)
                p_to_go = (p_goal - np.asarray(p)).tolist()
                feedback_cb(time_to_go, p_to_go, q.tolist())

                if elapsed >= tracker.total_duration:
                    now = self._clock_seconds()
                    if pos_timeout_deadline is None:
                        pos_timeout_deadline = now + self._align_pos_timeout
                    pose = self._tf.get_pose()
                    if pose is not None and self._tf_pose_fresh(pose[2]):
                        cur_pos, _quat, _stamp = pose
                        pos_error = np.linalg.norm(p_goal - np.asarray(cur_pos, dtype=float))
                        if pos_error <= self._align_pos_tolerance_m:
                            if in_pos_tolerance_since is None:
                                in_pos_tolerance_since = now
                            elif now - in_pos_tolerance_since >= self._align_pos_settle_time:
                                return STATUS_SUCCESS
                        else:
                            in_pos_tolerance_since = None
                    if now >= pos_timeout_deadline:
                        self._log.warn(
                            "[GuidanceExecutor] position did not converge within "
                            "%.1fs of the planned duration elapsing -- "
                            "aborting" % self._align_pos_timeout
                        )
                        return STATUS_ABORTED
                self._spin(self._dt)
        except Exception:
            if not have_safe_sample:
                try:
                    live_pose = self._tf.get_pose()
                    if live_pose is not None:
                        lp = np.asarray(live_pose[0], dtype=float)
                        lq = np.asarray(live_pose[1], dtype=float)
                        if np.all(np.isfinite(lp)):
                            last_safe_pos = lp.copy()
                        if np.all(np.isfinite(lq)):
                            last_safe_quat = lq.copy()
                except Exception:  # noqa: BLE001 -- preserve original exception
                    pass
            self._publish_stop_setpoint(last_safe_pos, last_safe_quat)
            raise
        finally:
            if close_tracker:
                try:
                    close_fn = getattr(tracker, "close", None)
                    if callable(close_fn):
                        close_fn()
                except Exception:
                    pass
            try:
                if self._backup_trajectory_pub is not None:
                    self._backup_trajectory_pub.clear()
            except Exception:
                pass
            try:
                gk_final = getattr(tracker, "gatekeeper_metrics", None)
                if isinstance(gk_final, dict):
                    self._log_gatekeeper_summary(gk_final)
            except Exception:
                pass
