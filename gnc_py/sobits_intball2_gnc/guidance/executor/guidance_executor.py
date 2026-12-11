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

Like :class:`~sobits_intball2_gnc.control.utils.tracking_controller.JaxaTrackingController`,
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
import numpy as np

from sobits_intball2_gnc.guidance.align.attitude_aligner import AttitudeAligner
from sobits_intball2_gnc.guidance.search.reference_route import AStarPlanningError
from sobits_intball2_gnc.guidance.search.reference_route import (
    plan_reference_route,
    route_is_free,
)
from sobits_intball2_gnc.guidance.planners.minco.replan_minco_tracker import (
    DEFAULT_LOCAL_REPLAN_PERIOD_S,
    DEFAULT_PLANNING_HORIZON_M,
)
from sobits_intball2_gnc.guidance.executor.tracker_builder import (
    TrackerBuilder,
    TrajectoryBuildError,
)
from sobits_intball2_gnc.guidance.guidance_params import build_look_at_target_fn
from sobits_intball2_gnc.guidance.utils.attitude_reference import (
    compute_camera_relative_quat,
    compute_look_at_q_des,
    compute_q_des,
    resolve_attitude_mode,
)
from sobits_intball2_gnc.guidance.executor.cancel_brake import CancelBrake

STATUS_SUCCESS = "success"
STATUS_ABORTED = "aborted"
STATUS_CANCELED = "canceled"
STATUS_PLANNING_FAILED = "planning_failed"

# Depth frames integrated before the reference route is planned, and how long
# the sim clock waits for them (docs/minco_astar_reference_global.md 3.1).
REFERENCE_DEPTH_FRAMES = 6
REFERENCE_DEPTH_TIMEOUT_S = 3.0


class ReferenceRouteError(RuntimeError):
    """No usable pre-departure reference route; the goal ends planning_failed."""


class AlignmentAborted(RuntimeError):
    """A pre-alignment inside route planning returned a non-success status."""

    def __init__(self, status):
        super().__init__(status)
        self.status = status

# Below this, a goal is an in-place reorientation: TOPP-RA can't parameterize a
# zero-length path, and face_travel would chase sensor noise's direction.
IN_PLACE_TRANSLATION_M = 0.01

DEFAULT_CAMERA_FORWARD_AXIS = {
    "main": (1.0, 0.0, 0.0),
    "stereo": (0.0, 1.0, 0.0),
}



DEFAULT_DIRECT_FORCE_STALE_TIMEOUT_S = 0.30
DIRECT_FORCE_MODES = frozenset({"direct_dial_mpc", "direct_mppi", "direct_ipc"})
_NS_PER_SEC = 1_000_000_000


class _ClockStamp:
    """Lightweight ROS-free ``Time``-like stamp ``(sec, nanosec)`` fallback."""

    __slots__ = ("sec", "nanosec")

    def __init__(self, sec: int, nanosec: int) -> None:
        self.sec = int(sec)
        self.nanosec = int(nanosec)


def _is_nonzero_stamp(stamp) -> bool:
    if stamp is None:
        return False
    ns = int(getattr(stamp, "sec", 0)) * _NS_PER_SEC + int(getattr(stamp, "nanosec", 0))
    return ns > 0


def _seconds_to_stamp(seconds: float):
    ns = int(round(float(seconds) * _NS_PER_SEC))
    if ns <= 0:
        return None
    return _ClockStamp(ns // _NS_PER_SEC, ns % _NS_PER_SEC)


def _goal_position(tracker, p_target):
    """The tracker's own goal when it can move it (an obstacle over the requested one)."""
    goal = getattr(tracker, "goal_position", None)
    return np.asarray(p_target if goal is None else goal, dtype=float)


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
                 path_preview_points=20, max_accel=None,
                 align_pos_tolerance_m=0.05, align_pos_settle_time=0.5,
                 align_pos_timeout=10.0, tf_staleness_timeout=1.0,
                 velocity_fn=None, max_angular_rate=None,
                 align_angular_speed_deg=None, align_angular_accel_deg=None,
                 align_traj_publish_rate_hz=20.0,
                 wrench_envelope=None, mass=None, inertia=None,
                 angular_velocity_fn=None, allocator=None,
                 stopping_profile_kwargs=None, stopping_tolerance_pos=0.30,
                 stopping_tolerance_att=1.0, stopping_duration_goal=3.0,
                 stopping_wait_cancel=10.0, obstacle_map=None,
                 reference_route_callback=None,
                 direct_force_publisher=None,
                 stamp_fn=None,
                 direct_force_stale_timeout=DEFAULT_DIRECT_FORCE_STALE_TIMEOUT_S):
        self._tf = tf_client
        self._setpoint_pub = setpoint_publisher
        self._direct_force_pub = direct_force_publisher
        self._stamp_fn = stamp_fn
        self._direct_force_stale_timeout = float(direct_force_stale_timeout)
        self._checkpoint_pub = checkpoint_publisher
        self._clock_seconds = clock_seconds_fn
        self._spin = spin_fn
        self._obstacle_map = obstacle_map
        self._reference_route_callback = reference_route_callback
        self._log = logger
        # Latest adopted replan lag, read by the node for the RViz overlay.
        self.last_replan_lag_s = None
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
        self._path_preview_points = int(path_preview_points)
        # Real actuator-derived budget for the static/TOPP-RA path (docs/
        # 2026-08-28_constrained_trajectory_generation_research.md,
        # docs/archive/achieved/2026-08-28_toppra_static_path_attitude_overshoot_incident.md
        # "追記（2026-08-28 その2）") -- None (any of the three, or
        # max_angular_rate) makes static-mode goals abort.
        # wrench_envelope is a static (F, g) half-space pair from
        # wrench_envelope.wrench_envelope_halfspaces -- passed straight
        # through to ToppraTrajectory, not touched here.
        self._wrench_envelope = wrench_envelope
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
        if stamp != self._tf_last_stamp:
            # Either the stamp is genuinely advancing (the normal case), or
            # it went backwards (a simulator restart) -- either way, adopt
            # it as the new reference point rather than reporting a stall.
            self._tf_last_stamp = stamp
            self._tf_last_advance_t = t
            return True
        return (t - self._tf_last_advance_t) <= self._tf_staleness_timeout

    def execute(self, p_target, q_target, feedback_cb, is_cancel_requested,
                face_travel=True, attitude_mode=None, look_at_camera="main",
                align_at_arrival=True, pre_align=True, look_at_target_frame="",
                look_at_target_position=None, look_at_target_fn=None,
                align_at_arrival_camera="main", trajectory_tracking_mode="static_minco",
                via_waypoints=None, minco_via_half_width=0.0,
                minco_attitude_resample_spacing_m=None,
                minco_wrench_safety_margin=1.0, minco_freetime=False,
                minco_local_replan_period=DEFAULT_LOCAL_REPLAN_PERIOD_S,
                minco_planning_horizon_m=DEFAULT_PLANNING_HORIZON_M,
                minco_local_max_vel=None,
                minco_async_replan=False, minco_obstacle_avoidance=False,
                minco_local_piece_length_m=None, minco_obstacle_clearance_soft=0.2,
                minco_obstacle_clearance=None, minco_obstacle_lbfgs_delta=1e-3, minco_report_wrench_use=True,
                minco_envelope=True,
                minco_accel_limit=0.0563, minco_ang_accel_limit=0.602,
                global_planner="straight",
                min_snap_order=4, min_snap_optimize_segment_times=True,
                rrt_star_lookahead_m=0.11,
                rrt_star_ompl_solve_time_s=0.1, rrt_star_max_attempts=50,
                rrt_star_collision_check_period=0.05, rrt_star_goal_facing_hold_m=0.3,
                rrt_star_path_facing_ahead_m=0.5,
                rrt_star_path_facing_max_rate_deg=20.0,
                rrt_star_bounds=(9.6, -11.9, 3.6, 12.3, -2.4, 6.0),
                gcopter_local_max_vel=0.15, gcopter_replan_period=1.0,
                gcopter_goal_facing_hold_m=0.3, gcopter_path_facing_max_rate_deg=20.0,
                gusto_local_max_vel=0.15, gusto_replan_period=1.0,
                gusto_goal_facing_hold_m=0.3, gusto_path_facing_max_rate_deg=20.0,
                ct_scvx_local_max_vel=0.15, ct_scvx_replan_period=1.0,
                ct_scvx_goal_facing_hold_m=0.3, ct_scvx_path_facing_max_rate_deg=20.0,
                corridor_qp_local_max_vel=0.15, corridor_qp_replan_period=1.0,
                corridor_qp_goal_facing_hold_m=0.3, corridor_qp_path_facing_max_rate_deg=20.0,
                astrobee_qp_local_max_vel=0.15, astrobee_qp_replan_period=1.0,
                astrobee_qp_goal_facing_hold_m=0.3, astrobee_qp_path_facing_max_rate_deg=20.0,
                dynus_local_max_vel=0.15, dynus_replan_period=1.0,
                dynus_goal_facing_hold_m=0.3, dynus_path_facing_max_rate_deg=20.0,
                dial_mpc_local_max_vel=0.15, dial_mpc_control_dt=0.10,
                dial_mpc_horizon=25, dial_mpc_n_sample=256, dial_mpc_n_diffuse=3,
                dial_mpc_goal_facing_hold_m=0.30, dial_mpc_path_facing_max_rate_deg=18.0,
                dial_mpc_stale_timeout=DEFAULT_DIRECT_FORCE_STALE_TIMEOUT_S,
                mppi_local_max_vel=0.15, mppi_control_dt=0.10,
                mppi_horizon=25, mppi_n_sample=512,
                mppi_goal_facing_hold_m=0.30, mppi_path_facing_max_rate_deg=18.0,
                mppi_stale_timeout=DEFAULT_DIRECT_FORCE_STALE_TIMEOUT_S,
                ipc_local_max_vel=0.15, ipc_control_dt=0.10,
                ipc_horizon=20, ipc_mpc_dt=0.35,
                ipc_goal_facing_hold_m=0.30, ipc_path_facing_max_rate_deg=18.0,
                ipc_stale_timeout=DEFAULT_DIRECT_FORCE_STALE_TIMEOUT_S):
        """Run one move-to-target goal; returns a ``STATUS_*`` constant.

        ``rrt_star_*``: ``"replan_rrt_star"`` only (Nishishita et al., IAC 2022).
        ``gcopter_*`` / ``gusto_*`` / ``ct_scvx_*``: ``"replan_gcopter"`` /
        ``"replan_gusto"`` / ``"replan_ct_scvx"`` only.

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

        ``"static_toppra"`` is an optional single open-loop TOPP-RA trajectory
        (requires optional ``toppra`` via ``install_scripts/toppra.sh`` and
        ``wrench_envelope``/``mass``/``inertia``/``max_angular_rate``).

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
        via_waypoints = [] if via_waypoints is None else list(via_waypoints)

        translation = np.linalg.norm(np.asarray(p_target, dtype=float) - np.asarray(p0, dtype=float))
        if not via_waypoints and translation < IN_PLACE_TRANSLATION_M:
            self._log.info(
                "[GuidanceExecutor] translation %.1fmm < %.0fmm, reorienting in place"
                % (translation * 1e3, IN_PLACE_TRANSLATION_M * 1e3)
            )
            if not align_at_arrival:
                return STATUS_SUCCESS
            return self._align_at_arrival(
                p_target, q_target, align_at_arrival_camera, is_cancel_requested)

        try:
            mode = resolve_attitude_mode(attitude_mode, face_travel=face_travel)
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
                    target_frame=look_at_target_frame,
                    target_position=look_at_target_position,
                )
            except ValueError as exc:
                self._log.warn("[GuidanceExecutor] %s, aborting" % exc)
                return STATUS_ABORTED

        if effective_face_travel and pre_align:
            # Use the chord to the target, not a sampled trajectory
            # velocity: v(0) == 0 by construction (see
            # HermiteSplineTrajectoryGenerator), so an early-in-the-segment
            # velocity sample can land below attitude_speed_threshold and
            # get silently treated as "no direction change needed" by
            # compute_q_des's low-speed guard -- this previously made
            # pre_align skip entirely for a target straight behind the
            # vehicle (see
            # docs/archive/achieved/2026-08-21_pre_align_skipped_low_speed_bug.md).
            # This is exactly the direction v_early would have pointed
            # anyway (HermiteSplineTrajectoryGenerator interpolates a
            # 2-waypoint, at-rest-at-both-ends trajectory as a straight
            # line, so every non-zero v(t) already points p0 -> p_target).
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
        elif mode == "look_at" and pre_align:
            look_at_target = look_at_target_fn()
            if look_at_target is not None:
                status, p0, q0, _rotated = self._pre_align_look_at(
                    look_at_target, p0, q0, resolved_forward_axis, is_cancel_requested)
                if status != STATUS_SUCCESS:
                    return status

        reference_route = None
        if global_planner == "astar":
            try:
                reference_route, p0, q0 = self._plan_reference_route(
                    p0, q0, p_target, resolved_forward_axis,
                    can_align=bool(effective_face_travel and pre_align),
                    is_cancel_requested=is_cancel_requested)
            except ReferenceRouteError as exc:
                self._log.error("[GuidanceExecutor] %s, aborting" % exc)
                return STATUS_PLANNING_FAILED
            except AlignmentAborted as exc:
                return exc.status

        if trajectory_tracking_mode == "replan_minco":
            # What this goal actually uses (the experiments read it back as the proof of the condition).
            self._log.info(
                "[GuidanceExecutor] latched options: envelope=%s, local_max_vel=%s, accel_limit=%.4f, "
                "ang_accel_limit=%.4f" % (bool(minco_envelope), minco_local_max_vel,
                                          minco_accel_limit, minco_ang_accel_limit))
        try:
            tracker, traj = self._tracker_builder.build(
                p0, q0, p_target, via_waypoints, trajectory_tracking_mode,
                resolved_forward_axis, effective_face_travel,
                minco_via_half_width=minco_via_half_width,
                minco_attitude_resample_spacing_m=minco_attitude_resample_spacing_m,
                minco_wrench_safety_margin=minco_wrench_safety_margin,
                minco_freetime=minco_freetime,
                minco_local_replan_period=minco_local_replan_period,
                minco_planning_horizon_m=minco_planning_horizon_m,
                minco_local_max_vel=minco_local_max_vel,
                minco_async_replan=minco_async_replan,
                minco_obstacle_avoidance=minco_obstacle_avoidance,
                minco_local_piece_length_m=minco_local_piece_length_m,
                minco_obstacle_clearance_soft=minco_obstacle_clearance_soft,
                minco_obstacle_clearance=minco_obstacle_clearance,
                minco_obstacle_lbfgs_delta=minco_obstacle_lbfgs_delta,
                minco_report_wrench_use=minco_report_wrench_use,
                min_snap_order=min_snap_order,
                min_snap_optimize_segment_times=min_snap_optimize_segment_times,
                minco_scalar_limits=(None if minco_envelope else
                                     (minco_accel_limit, minco_ang_accel_limit)),
                reference_route=reference_route,
                attitude_mode=mode,
                look_at_target_fn=look_at_target_fn,
                rrt_star_options=dict(
                    lookahead_m=rrt_star_lookahead_m, ompl_solve_time_s=rrt_star_ompl_solve_time_s,
                    max_attempts=int(rrt_star_max_attempts),
                    collision_check_period=rrt_star_collision_check_period,
                    goal_facing_hold_m=rrt_star_goal_facing_hold_m, bounds=list(rrt_star_bounds),
                    path_facing_ahead_m=rrt_star_path_facing_ahead_m,
                    path_facing_max_rate_deg=rrt_star_path_facing_max_rate_deg),
                gcopter_options=dict(
                    local_max_vel=gcopter_local_max_vel, replan_period=gcopter_replan_period,
                    goal_facing_hold_m=gcopter_goal_facing_hold_m,
                    path_facing_max_rate_deg=gcopter_path_facing_max_rate_deg),
                gusto_options=dict(
                    local_max_vel=gusto_local_max_vel, replan_period=gusto_replan_period,
                    goal_facing_hold_m=gusto_goal_facing_hold_m,
                    path_facing_max_rate_deg=gusto_path_facing_max_rate_deg),
                ct_scvx_options=dict(
                    local_max_vel=ct_scvx_local_max_vel, replan_period=ct_scvx_replan_period,
                    goal_facing_hold_m=ct_scvx_goal_facing_hold_m,
                    path_facing_max_rate_deg=ct_scvx_path_facing_max_rate_deg),
                corridor_qp_options=dict(
                    local_max_vel=corridor_qp_local_max_vel, replan_period=corridor_qp_replan_period,
                    goal_facing_hold_m=corridor_qp_goal_facing_hold_m,
                    path_facing_max_rate_deg=corridor_qp_path_facing_max_rate_deg),
                astrobee_qp_options=dict(
                    local_max_vel=astrobee_qp_local_max_vel, replan_period=astrobee_qp_replan_period,
                    goal_facing_hold_m=astrobee_qp_goal_facing_hold_m,
                    path_facing_max_rate_deg=astrobee_qp_path_facing_max_rate_deg),
                dynus_options=dict(
                    local_max_vel=dynus_local_max_vel, replan_period=dynus_replan_period,
                    goal_facing_hold_m=dynus_goal_facing_hold_m,
                    path_facing_max_rate_deg=dynus_path_facing_max_rate_deg),
                dial_mpc_options=dict(
                    local_max_vel=dial_mpc_local_max_vel, control_dt=dial_mpc_control_dt,
                    horizon=int(dial_mpc_horizon), n_sample=int(dial_mpc_n_sample),
                    n_diffuse=int(dial_mpc_n_diffuse),
                    goal_facing_hold_m=dial_mpc_goal_facing_hold_m,
                    path_facing_max_rate_deg=dial_mpc_path_facing_max_rate_deg,
                    stale_timeout=dial_mpc_stale_timeout),
                mppi_options=dict(
                    local_max_vel=mppi_local_max_vel, control_dt=mppi_control_dt,
                    horizon=int(mppi_horizon), n_sample=int(mppi_n_sample),
                    goal_facing_hold_m=mppi_goal_facing_hold_m,
                    path_facing_max_rate_deg=mppi_path_facing_max_rate_deg,
                    stale_timeout=mppi_stale_timeout),
                ipc_options=dict(
                    local_max_vel=ipc_local_max_vel, control_dt=ipc_control_dt,
                    horizon=int(ipc_horizon), mpc_dt=ipc_mpc_dt,
                    goal_facing_hold_m=ipc_goal_facing_hold_m,
                    path_facing_max_rate_deg=ipc_path_facing_max_rate_deg,
                    stale_timeout=ipc_stale_timeout),
            )
        except TrajectoryBuildError as exc:
            self._log.error("[GuidanceExecutor] %s, aborting" % exc)
            return STATUS_PLANNING_FAILED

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
            )
            if status != STATUS_SUCCESS:
                return status
            p_arrival = _goal_position(tracker, p_target)
        finally:
            if self._look_at_marker_pub is not None:
                self._look_at_marker_pub.clear()
            close_fn = getattr(tracker, "close", None)
            if callable(close_fn):
                close_fn()

        if align_at_arrival:
            return self._align_at_arrival(
                p_arrival, q_target, align_at_arrival_camera, is_cancel_requested)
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
                              is_cancel_requested):
        """The pre-departure route both tracking methods share
        (docs/minco_astar_reference_global.md 2 and 3.1).

        Depth is integrated facing the goal, A* runs, the vehicle turns to the
        route's first leg and integrates again, and the route is re-checked
        against the grid that has grown meanwhile; a blocked route is replanned
        once. Returns ``(route, p0, q0)``, raising :class:`ReferenceRouteError`
        when no usable route comes out and :class:`AlignmentAborted` when the
        turn itself was cancelled or aborted.
        """
        if self._obstacle_map is None:
            raise ReferenceRouteError("global_planner='astar' needs an obstacle map")
        self._wait_for_depth()
        route = self._solve_route(p0, p_target)

        if can_align and len(route) > 1:
            status, p0, q0, rotated = self._pre_align_toward(
                route[1], p0, q0, forward_axis, is_cancel_requested)
            if status != STATUS_SUCCESS:
                raise AlignmentAborted(status)
            if rotated:
                self._wait_for_depth()
                route = self._solve_route(p0, p_target)

        # Depth keeps arriving while A* runs, so re-check against the grid as
        # it is now rather than waiting for more frames.
        grid, bounds = self._obstacle_snapshot()
        if not route_is_free(route, grid, bounds):
            self._log.warn(
                "[GuidanceExecutor] the reference route is blocked by newer depth "
                "-- replanning once")
            route = self._solve_route(p0, p_target)
            grid, bounds = self._obstacle_snapshot()
            if not route_is_free(route, grid, bounds):
                raise ReferenceRouteError("the replanned reference route is still blocked")
        self._log.info(
            "[GuidanceExecutor] reference route: %d vertices, %.2f m"
            % (len(route), sum(float(np.linalg.norm(b - a))
                               for a, b in zip(route[:-1], route[1:]))))
        if self._reference_route_callback is not None:
            self._reference_route_callback(route)
        return route, p0, q0

    def _obstacle_snapshot(self):
        grid = self._obstacle_map.grid
        grid = grid.snapshot() if hasattr(grid, "snapshot") else grid
        if self._obstacle_map.depth_bounds is None:
            raise ReferenceRouteError("the A* reference route needs a static map (obstacle_map_file)")
        return grid, self._obstacle_map.depth_bounds

    def _solve_route(self, p0, p_target):
        grid, bounds = self._obstacle_snapshot()
        try:
            return plan_reference_route(p0, p_target, grid, bounds)
        except AStarPlanningError as exc:
            raise ReferenceRouteError("the reference route could not be planned (%s)" % exc)

    def _wait_for_depth(self):
        """Block until ``REFERENCE_DEPTH_FRAMES`` depth frames arrive, on the sim
        clock. A timeout is not fatal on its own: the route is checked against
        whatever the grid holds, and a blocked one fails there."""
        if not self._obstacle_map.uses_depth:
            return
        seen = 0
        last = self._obstacle_map.last_depth_stamp
        deadline = self._clock_seconds() + REFERENCE_DEPTH_TIMEOUT_S
        while seen < REFERENCE_DEPTH_FRAMES and self._clock_seconds() < deadline:
            self._spin(self._dt)
            stamp = self._obstacle_map.last_depth_stamp
            if stamp is not None and stamp != last:
                last = stamp
                seen += 1
        if seen < REFERENCE_DEPTH_FRAMES:
            self._log.warn(
                "[GuidanceExecutor] only %d of %d depth frames arrived in %.1fs "
                "before planning the reference route"
                % (seen, REFERENCE_DEPTH_FRAMES, REFERENCE_DEPTH_TIMEOUT_S))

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
        return (
            getattr(tracker, "local_trajectory", None) is not None
            or getattr(tracker, "local_speed_samples", None) is not None
            or getattr(tracker, "predicted_positions", None) is not None
        )

    def _publish_local_speed_path_preview(self, tracker):
        if self._local_speed_path_pub is None:
            return
        local_traj = getattr(tracker, "local_trajectory", None)
        if local_traj is not None:
            self._publish_speed_path_preview(local_traj, self._local_speed_path_pub)
            return
        speed_samples = getattr(tracker, "local_speed_samples", None)
        if speed_samples is not None:
            if len(speed_samples) >= 2:
                self._local_speed_path_pub.publish(speed_samples)
            return
        pred_pos = getattr(tracker, "predicted_positions", None)
        if pred_pos is None:
            return
        pos_arr = np.asarray(pred_pos, dtype=float)
        if pos_arr.ndim != 2 or pos_arr.shape[1] != 3 or len(pos_arr) < 2:
            return
        pred_spd = getattr(tracker, "predicted_speeds", None)
        if pred_spd is not None:
            spd_arr = np.asarray(pred_spd, dtype=float).reshape(-1)
            if len(spd_arr) != len(pos_arr):
                spd_arr = np.zeros(len(pos_arr), dtype=float)
        else:
            spd_arr = np.zeros(len(pos_arr), dtype=float)
        self._local_speed_path_pub.publish(
            [(pos.tolist(), float(spd)) for pos, spd in zip(pos_arr, spd_arr)]
        )

    def _publish_local_plan_path(self, tracker):
        # Velocity-bearing local trajectories and MPC rollouts publish to
        # /gnc/trajectory_path_speed_local instead to avoid overlapping lines.
        if self._local_plan_path_pub is None or self._has_local_speed_visualization(tracker):
            return
        path = getattr(tracker, "path", None)
        if path is None:
            return
        self._local_plan_path_pub.publish([(point, (0.0, 0.0, 0.0, 1.0)) for point in path])

    def _publish_sfc_markers(self, tracker):
        if self._sfc_marker_pub is None:
            return
        has_sfc = (
            hasattr(type(tracker), "sfc_halfspaces")
            or "sfc_halfspaces" in getattr(tracker, "__dict__", {})
        )
        if not has_sfc:
            return
        sfc = getattr(tracker, "sfc_halfspaces", None)
        if not sfc:
            self._sfc_marker_pub.clear()
            return
        version = getattr(tracker, "sfc_version", None)
        self._sfc_marker_pub.publish(sfc, version=version)

    def _publish_look_at_markers(self, attitude_mode, look_at_target_fn, forward_axis, pos, quat):
        if self._look_at_marker_pub is None:
            return
        if attitude_mode != "look_at" or look_at_target_fn is None:
            self._look_at_marker_pub.clear()
            return
        target_pos = look_at_target_fn()
        if target_pos is None:
            self._look_at_marker_pub.clear()
            return
        self._look_at_marker_pub.publish(
            pos,
            quat,
            target_pos,
            camera_forward_axis=forward_axis,
        )

    def _publish_speed_path_preview(self, traj, publisher=None):
        """Publish ``traj``'s current shape to ``self._speed_path_pub``, for
        RViz-only visualization -- called once at goal start, and again on
        every re-plan (see ``_run_trajectory``).

        ``ToppraTrajectory``/``MincoTrajectory.sample()`` is a pure lookup
        (no per-call mutable state), so sampling ``traj`` out of order here
        is safe.
        """
        n = max(2, self._path_preview_points)
        duration = traj.global_total_duration
        samples = [traj.sample(duration * i / (n - 1)) for i in range(n)]
        (publisher or self._speed_path_pub).publish(
            [(p, np.linalg.norm(v)) for p, v, _a, _q in samples]
        )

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
        # Inspect class/instance dict once so @property path getters (which may
        # sample the full trajectory) are not invoked on every 50 Hz tick.
        has_path = (
            hasattr(type(tracker), "path")
            or "path" in getattr(tracker, "__dict__", {})
        )
        look_at_cleared = False
        while True:
            if is_cancel_requested():
                return STATUS_CANCELED
            elapsed = self._clock_seconds() - t_start
            sample_t = min(elapsed, tracker.total_duration)
            p, v, a, q = tracker.sample(sample_t)
            omega_des, alpha_des = tracker.last_body_angular
            if getattr(tracker, "supports_direct_force", False):
                shared_stamp = (
                    self._stamp_fn()
                    if self._stamp_fn is not None
                    else _seconds_to_stamp(self._clock_seconds())
                )
                self._setpoint_pub.publish(
                    p, v, a, q, omega_des, alpha_des, stamp=shared_stamp
                )
                f_world = getattr(tracker, "last_direct_force", None)
                solve_age = getattr(tracker, "last_solve_age", None)
                stale_limit = getattr(
                    tracker, "stale_timeout_s", self._direct_force_stale_timeout
                )
                if (
                    self._direct_force_pub is not None
                    and f_world is not None
                    and _is_nonzero_stamp(shared_stamp)
                    and (solve_age is None or float(solve_age) <= float(stale_limit))
                    and np.all(np.isfinite(f_world))
                ):
                    self._direct_force_pub.publish(f_world, stamp=shared_stamp)
            else:
                self._setpoint_pub.publish(p, v, a, q, omega_des, alpha_des)
            if getattr(tracker, "last_replan_occurred", False):
                self.last_replan_lag_s = getattr(tracker, "last_replan_lag_seconds", None)
                self._log.info(
                    "[GuidanceExecutor] replanning: re-planned trajectory at "
                    "t=%.2fs (solve=%.3fs, lag=%.3fs, source=%s, collides=%s, jump=%.3fm, wrench_use=%.2f)"
                    % (sample_t, getattr(tracker, "last_replan_solve_seconds", None)
                       or float("nan"),
                       getattr(tracker, "last_replan_lag_seconds", None) or 0.0,
                       getattr(tracker, "last_replan_source", None),
                       getattr(tracker, "last_replan_collides", None),
                       getattr(tracker, "last_replan_jump_m", None) or 0.0,
                       getattr(tracker, "last_replan_wrench_use", None) or float("nan"))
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
                new_reasons = fallback_events[fallbacks_logged:]
                fallbacks_logged = len(fallback_events)
            elif not fallback_logged and getattr(tracker, "last_fallback_reason", None) is not None:
                fallback_logged = True
                new_reasons = [tracker.last_fallback_reason]
            else:
                new_reasons = []
            for reason in new_reasons:
                if getattr(tracker, "replanning_stopped", True):
                    self._log.info(
                        "[GuidanceExecutor] replanning: stopped re-planning for "
                        "the rest of this goal (reason=%s) at t=%.2fs"
                        % (reason, sample_t)
                    )
                else:
                    self._log.info(
                        "[GuidanceExecutor] replanning: fallback (reason=%s) at "
                        "t=%.2fs, re-planning continues"
                        % (reason, sample_t)
                    )

            # replan_rrt_star: no timed trajectory; a failed plan ends the goal.
            if getattr(tracker, "failed", None) is not None:
                self._log.error("[GuidanceExecutor] planning failed mid-goal (%s), aborting"
                                % tracker.failed)
                return STATUS_PLANNING_FAILED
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
                        "proceeding anyway" % self._align_pos_timeout
                    )
                    return STATUS_SUCCESS
            self._spin(self._dt)
