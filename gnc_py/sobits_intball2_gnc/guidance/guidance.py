#!/usr/bin/env python3
"""Guidance orchestrator node for IntBall2 (the single guidance-system node).

The only ``rclpy`` node in the guidance system (1-file-1-node rule, matching
``control/control.py``). Wires the ROS I/O wrappers (``guidance/ros``,
``common/ros``) to :class:`~sobits_intball2_gnc.guidance.executor.guidance_executor.GuidanceExecutor`
via dependency injection, and serves it as the ``execute_fn`` behind
``CtlCommandActionServer`` (``docs/archive/achieved/2026-08-20_guidance_node_implementation_plan.md``).

Configuration comes from ``config/gnc_params.yaml`` (loaded by
``launch/guidance.launch.py``); a bare ``ros2 run`` uses in-code defaults.
"""
import os
import threading

import numpy as np
import rclpy
from rcl_interfaces.msg import ParameterDescriptor, SetParametersResult
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy
from visualization_msgs.msg import Marker
from ament_index_python.packages import get_package_share_directory

from sobits_intball2_gnc.common.ros.tf_client import TfClient
from sobits_intball2_gnc.control.ros.imu_subscriber import ImuSubscriber
from sobits_intball2_gnc.control.utils.singleton_lock import (
    SingletonLockError,
    acquire_singleton_lock,
)
from sobits_intball2_gnc.control.utils.thrust_allocator import ThrustAllocator
from sobits_intball2_gnc.common.dynamics.wrench_envelope import (
    wrench_envelope_halfspaces,
)
from sobits_intball2_gnc.guidance.guidance_params import (
    ATTITUDE_REFERENCE_MODES,
    CAMERA_NAMES,
    MOTION_PROFILES,
    MOTION_PROFILE_FIELDS,
    OBSTACLE_SOURCES,
    RELATIVE_GOAL_OVERRIDES,
    SFC_BACKEND_PARAM_KEYS,
    SFC_BACKEND_PARAMS,
    build_look_at_target_fn,
    declare_guidance_params,
    goal_motion_profile,
    goal_sfc_backends,
    validate_look_at_target_position,
    validate_sfc_backend,
)
from sobits_intball2_gnc.guidance.search.obstacle_map import ObstacleMap
from sobits_intball2_gnc.guidance.ros.checkpoint_publisher import CheckpointPublisher
from sobits_intball2_gnc.guidance.ros.ctl_command_action_server import (
    TERMINATE_ABORTED,
    TERMINATE_SUCCESS,
    CtlCommandActionServer,
)
from sobits_intball2_gnc.guidance.ros.direct_force_publisher import (
    DirectForcePublisher,
)
from sobits_intball2_gnc.guidance.ros.multi_dof_joint_trajectory_publisher import (
    MultiDOFJointTrajectoryPublisher,
)
from sobits_intball2_gnc.guidance.ros.marker_array_publisher import MarkerArrayPublisher
from sobits_intball2_gnc.guidance.ros.marker_array_subscriber import MarkerArraySubscriber
from sobits_intball2_gnc.guidance.ros.marker_publisher import MarkerPublisher
from sobits_intball2_gnc.guidance.ros.depth_image_subscriber import DepthImageSubscriber
from sobits_intball2_gnc.guidance.ros.look_at_marker_publisher import (
    LOOK_AT_MARKERS_TOPIC,
    LookAtMarkerPublisher,
)
from sobits_intball2_gnc.guidance.ros.path_publisher import PathPublisher
from sobits_intball2_gnc.guidance.ros.method_label_publisher import MethodLabelPublisher
from sobits_intball2_gnc.guidance.ros.point_marker_publisher import PointMarkerPublisher
from sobits_intball2_gnc.guidance.ros.sfc_marker_publisher import (
    SFC_MARKERS_TOPIC,
    SfcMarkerPublisher,
)
from sobits_intball2_gnc.guidance.ros.speed_path_publisher import SpeedPathPublisher
from sobits_intball2_gnc.guidance.planners.min_snap.min_snap_trajectory import MIN_SNAP_ORDERS
from sobits_intball2_gnc.guidance.executor.tracker_builder import (
    TRAJECTORY_TRACKING_MODES,
)
from sobits_intball2_gnc.guidance.executor.guidance_executor import (
    STATUS_CANCELED,
    STATUS_PLANNING_FAILED,
    STATUS_SUCCESS,
    GuidanceExecutor,
)
from sobits_intball2_gnc.guidance.estimation.velocity_estimator import VelocityEstimator
from sobits_intball2_gnc.guidance.utils.relative_target import compose_relative_target
from sobits_intball2_gnc.guidance.utils.timer_monitor import (
    CALLBACK_WARN_THRESHOLD_S,
    TimerJitterMonitor,
)

ACTION_NAME = "/gnc/move_to"
TRAJECTORY_SPEED_PATH_TOPIC = "/gnc/trajectory_path_speed"
LOCAL_TRAJECTORY_SPEED_PATH_TOPIC = "/gnc/trajectory_path_speed_local"
GLOBAL_ASTAR_PATH_TOPIC = "/gnc/global_corridor_astar"
LOCAL_PLAN_PATH_TOPIC = "/gnc/local_plan_path"
TRACKING_POINT_TOPIC = "/gnc/tracking_point"
METHOD_LABEL_TOPIC = "/gnc/guidance_method_label"
METHOD_LABEL_PERIOD_S = 0.2
CONTROL_STATUS_MARKER_TOPIC = "/gnc/control_status_marker"
CONTROL_MODE_STALE_S = 2.0
TF_STARTUP_TIMEOUT = 5.0
# Separate lock file from control_node's: a leftover process once survived
# kill as a child and answered /gnc/move_to alongside the new one,
# corrupting goal feedback.
GUIDANCE_LOCK_PATH = "/tmp/intball2_guidance_node.lock"
DEPTH_LOCK_WAIT_WARN_S = 0.2
DEPTH_TIMING_LOG_PERIOD_S = 10.0

class GuidanceNode(Node):
    """Single orchestrator node: wire wrappers to logic and serve the action."""

    def __init__(self) -> None:
        # Default use_sim_time=True since this node's whole timing model
        # (clock_seconds_fn/spin_fn below) assumes self.get_clock() is sim
        # time. guidance.launch.py also injects it, but this keeps a bare
        # `ros2 run` on sim time too. A parameter_override is a default, not a lock: an
        # explicit `--ros-args -p use_sim_time:=false` still wins over it.
        super().__init__(
            "guidance_node",
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )

        static_descriptor = ParameterDescriptor(read_only=True)
        dynamic_descriptor = ParameterDescriptor(dynamic_typing=True)
        declare_guidance_params(self, static_descriptor, dynamic_descriptor)
        g = lambda name: self.get_parameter("guidance." + name).value  # noqa: E731

        # Same frame names as control.py's tf_correction section (shared TF
        # tree, iss_body <- body) -- declared here too since this is a
        # separate node/parameter namespace.
        self.declare_parameter("tf_correction.reference_frame", "iss_body", static_descriptor)
        self.declare_parameter("tf_correction.target_frame", "body", static_descriptor)
        reference_frame = str(self.get_parameter("tf_correction.reference_frame").value)

        # Same values as control.py's trajectory_controller section (shared
        # with HoverController's TrajectoryController) -- declared here too,
        # read-only, so trajectory generation knows the same force/mass
        # budget the control side will actually track with
        # (docs/guidance_move_to_debug_2026-08-20.md).
        self.declare_parameter("trajectory_controller.max_force", [0.181, 0.0996, 0.122])
        self.declare_parameter("trajectory_controller.mass", 3.216, static_descriptor)
        # Only used by replan_minco's heuristic segment times (a
        # scalar 1-D model) -- the static/TOPP-RA path below uses the real
        # fan-derived wrench envelope instead (wrench_envelope below), see
        # docs/archive/achieved/2026-08-28_constrained_trajectory_generation_research.md and
        # docs/archive/achieved/2026-08-28_toppra_static_path_attitude_overshoot_incident.md
        # "追記（2026-08-28 その2）".
        trajectory_max_force = min(
            self.get_parameter("trajectory_controller.max_force").value
        )
        trajectory_mass = float(self.get_parameter("trajectory_controller.mass").value)
        # Physical constant for wrench-envelope constraints
        # (mass above, inertia here -- inv_dyn's M matrix).
        self.declare_parameter("trajectory_controller.inertia", 0.0136, static_descriptor)
        trajectory_inertia = float(
            self.get_parameter("trajectory_controller.inertia").value
        )
        # Same 8-fan geometry/fj_max control_node's ThrustAllocator uses
        # (shared /**: params file -- see gnc_params.yaml's thrust_allocator
        # section), declared here too since this is a separate node/
        # parameter namespace. wrench_envelope_halfspaces is static given
        # this geometry, so it's computed once here rather than per
        # move_to call (wrench-constrained planners consume the (F, g) pair).
        thrust_allocator = ThrustAllocator.from_node(self)
        wrench_envelope_safety_margin = float(
            self.get_parameter("guidance.wrench_envelope_safety_margin").value
        )
        wrench_envelope = wrench_envelope_halfspaces(
            thrust_allocator.A, thrust_allocator.fj_max,
            safety_margin=wrench_envelope_safety_margin,
        )
        # control_node's per-axis output clamp; the brake must stay under it.
        self.declare_parameter("hover_control.max_force", 0.1, static_descriptor)
        hover_max_force = float(self.get_parameter("hover_control.max_force").value)
        target_frame = str(self.get_parameter("tf_correction.target_frame").value)

        self._tf = TfClient(self, reference_frame, target_frame)
        if not self._tf.wait_for_frame(TF_STARTUP_TIMEOUT):
            self.get_logger().warn(
                "TF frames unavailable at startup; goals will abort until "
                "they appear"
            )

        self._setpoint_pub = MultiDOFJointTrajectoryPublisher(
            self, reference_frame=reference_frame
        )
        self._direct_force_pub = DirectForcePublisher(
            self, reference_frame=reference_frame
        )
        self._checkpoint_pub = CheckpointPublisher(
            self, reference_frame=reference_frame
        )
        self._speed_path_pub = SpeedPathPublisher(
            self, TRAJECTORY_SPEED_PATH_TOPIC, reference_frame=reference_frame,
            max_speed=float(g("target_speed")),
        )
        self._local_speed_path_pub = SpeedPathPublisher(
            self, LOCAL_TRAJECTORY_SPEED_PATH_TOPIC, reference_frame=reference_frame,
            max_speed=float(g("target_speed")), line_width=0.03,
            low_rgb=(0.0, 1.0, 0.0), high_rgb=(1.0, 1.0, 0.0),
        )
        self._astar_path_pub = PathPublisher(
            self, GLOBAL_ASTAR_PATH_TOPIC, reference_frame=reference_frame)
        self._local_plan_path_pub = PathPublisher(
            self, LOCAL_PLAN_PATH_TOPIC, reference_frame=reference_frame)
        self._tracking_point_pub = PointMarkerPublisher(
            self, TRACKING_POINT_TOPIC, reference_frame=reference_frame)
        self._method_label_pub = MethodLabelPublisher(self, METHOD_LABEL_TOPIC)
        # The control-mode text is the control node's marker; BEST_EFFORT matches
        # either reliability the publisher uses.
        status_group = MutuallyExclusiveCallbackGroup()
        self._control_mode_text = None
        self._control_mode_rx = 0.0
        self._control_mode_sub = self.create_subscription(
            Marker, CONTROL_STATUS_MARKER_TOPIC, self._on_control_status_marker,
            QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT),
            callback_group=status_group)
        sim_clock_fn = lambda: self.get_clock().now().nanoseconds * 1e-9  # noqa: E731
        self._method_label_monitor = TimerJitterMonitor(
            "method_label_timer",
            nominal_period_s=METHOD_LABEL_PERIOD_S,
            warn_threshold_s=CALLBACK_WARN_THRESHOLD_S,
            period_clock_fn=sim_clock_fn,
            logger=self.get_logger(),
        )
        self._method_label_timer = self.create_timer(
            METHOD_LABEL_PERIOD_S, self._publish_method_label,
            callback_group=status_group)
        self._sfc_marker_pub = SfcMarkerPublisher(
            self, SFC_MARKERS_TOPIC, reference_frame=reference_frame)
        self._look_at_marker_pub = LookAtMarkerPublisher(
            self, LOOK_AT_MARKERS_TOPIC, reference_frame=reference_frame)

        # Guidance-side TF velocity estimate (docs/
        # guidance_velocity_estimator_design.md): driven by its own low-rate
        # timer, deliberately slower than Control's 50Hz P+D loop (frequency
        # separation, docs/archive/achieved/2026-08-25_guidance_realtime_replanning_design.md 3-2 節).
        # max_dt reuses tf_staleness_timeout (Category A, forwarded in
        # _on_set_parameters below) rather than a new parameter, so a
        # stall-then-burst TF gap is treated the same "stale" way here as it
        # already is by GuidanceExecutor's own staleness check.
        self._vel_estimator = VelocityEstimator(
            alpha=float(g("velocity_estimate_alpha")),
            max_dt=float(g("tf_staleness_timeout")),
        )
        vel_group = MutuallyExclusiveCallbackGroup()
        vel_period_s = 1.0 / float(g("velocity_estimate_rate"))
        self._vel_timer_monitor = TimerJitterMonitor(
            "velocity_timer",
            nominal_period_s=vel_period_s,
            warn_threshold_s=CALLBACK_WARN_THRESHOLD_S,
            period_clock_fn=sim_clock_fn,
            logger=self.get_logger(),
        )
        self._vel_timer = self.create_timer(
            vel_period_s, self._on_velocity_timer, callback_group=vel_group)

        self._imu = ImuSubscriber(self)
        self._braking = False

        obstacle_source = str(g("obstacle_source"))
        if obstacle_source not in OBSTACLE_SOURCES:
            self.get_logger().error(
                "[GuidanceNode] unknown obstacle_source '%s' -- using 'boxes'" % obstacle_source)
            obstacle_source = "boxes"
        depth_params = None
        if obstacle_source == "depth":
            depth_params = {name: float(g("depth." + name)) for name in (
                "p_hit", "p_miss", "p_min", "p_max", "p_occ", "min_range", "max_range")}
            depth_params["skip_pixel"] = int(g("depth.skip_pixel"))
        self._obstacle_map = self._load_obstacle_map(
            str(g("obstacle_map_file")), float(g("obstacle_grid_resolution")),
            float(g("obstacle_grid_inflation")), depth_params)

        self._executor_logic = GuidanceExecutor(
            self._tf, self._setpoint_pub, self._checkpoint_pub,
            clock_seconds_fn=lambda: self.get_clock().now().nanoseconds * 1e-9,
            # Do NOT call rclpy.spin_once(self, ...) here: execute() runs
            # synchronously inside the action server's own execute_callback,
            # which is already being spun by main()'s MultiThreadedExecutor.
            # Spinning the same node from a second, ad-hoc executor while the
            # first is mid-spin corrupts callback-group bookkeeping shared
            # between the two and can silently starve other callbacks (e.g.
            # the next goal's goal_callback never fires) -- see
            # docs/guidance_move_to_debug_2026-08-20.md. self.get_clock() is
            # sim time (use_sim_time), so pace on it via Clock.sleep_for, not
            # time.sleep (wall clock) -- see CLAUDE.md. sleep_for blocks on
            # /clock updates without this thread spinning the node itself;
            # the ReentrantCallbackGroup lets the MultiThreadedExecutor's
            # other threads keep servicing TF/goal callbacks concurrently.
            spin_fn=lambda seconds: self.get_clock().sleep_for(
                Duration(seconds=seconds)
            ),
            logger=self.get_logger(),
            target_speed=float(g("target_speed")),
            attitude_speed_threshold=float(g("attitude_speed_threshold")),
            align_tolerance_deg=float(g("align_tolerance_deg")),
            align_timeout=float(g("align_timeout")),
            align_settle_time=float(g("align_settle_time")),
            align_pos_tolerance_m=float(g("align_pos_tolerance_m")),
            align_pos_settle_time=float(g("align_pos_settle_time")),
            align_pos_timeout=float(g("align_pos_timeout")),
            tf_staleness_timeout=float(g("tf_staleness_timeout")),
            rate=float(g("rate")),
            camera_forward_axis={
                "main": g("camera_forward_axis.main"),
                "stereo": g("camera_forward_axis.stereo"),
            },
            speed_path_publisher=self._speed_path_pub,
            local_speed_path_publisher=self._local_speed_path_pub,
            local_plan_path_publisher=self._local_plan_path_pub,
            tracking_point_publisher=self._tracking_point_pub,
            sfc_marker_publisher=self._sfc_marker_pub,
            look_at_marker_publisher=self._look_at_marker_pub,
            max_accel=trajectory_max_force / trajectory_mass,
            wrench_envelope=wrench_envelope,
            mass=trajectory_mass,
            inertia=trajectory_inertia,
            velocity_fn=self._vel_estimator.get,
            max_angular_rate=np.radians(float(g("max_angular_rate_deg"))),
            align_angular_speed_deg=float(g("align_angular_speed_deg")),
            align_angular_accel_deg=float(g("align_angular_accel_deg")),
            align_traj_publish_rate_hz=float(g("align_traj_publish_rate_hz")),
            angular_velocity_fn=lambda: self._imu.gyro,
            allocator=thrust_allocator,
            stopping_profile_kwargs={
                "eta": wrench_envelope_safety_margin,
                "f_max": float(g("stopping.f_max")),
                "t_max": float(g("stopping.t_max")),
                "x_threshold": float(g("stopping.x_threshold")),
                "theta_threshold": float(g("stopping.theta_threshold")),
                "max_axis_force": hover_max_force,
            },
            stopping_tolerance_pos=float(g("stopping.tolerance_pos")),
            stopping_tolerance_att=float(g("stopping.tolerance_att")),
            stopping_duration_goal=float(g("stopping.duration_goal")),
            stopping_wait_cancel=float(g("stopping.wait_cancel")),
            obstacle_map=self._obstacle_map,
            reference_route_callback=self._publish_reference_route,
            direct_force_publisher=self._direct_force_pub,
            stamp_fn=lambda: self.get_clock().now().to_msg(),
        )
        if self._obstacle_map is not None and self._obstacle_map.uses_depth:
            self._depth_timeout = float(g("depth.timeout"))
            self._depth_frames = 0
            self._depth_timing_max = (0.0, 0.0)
            self._obstacle_map.sensor_fresh_fn = self._depth_fresh
            depth_group = MutuallyExclusiveCallbackGroup()
            depth_marker_group = MutuallyExclusiveCallbackGroup()
            self._depth_timing_timer = self.create_timer(
                DEPTH_TIMING_LOG_PERIOD_S, self._log_depth_timing,
                callback_group=depth_marker_group)
            self._depth_cb_monitor = TimerJitterMonitor(
                "depth_callback",
                nominal_period_s=None,
                warn_threshold_s=CALLBACK_WARN_THRESHOLD_S,
                logger=self.get_logger(),
            )
            self._depth_sub = DepthImageSubscriber(
                self, self._tf, self._on_depth, depth_topic=str(g("depth.topic")),
                callback_group=depth_group)
            depth_marker_period = float(g("depth.marker_period"))
            self._depth_marker_monitor = TimerJitterMonitor(
                "depth_marker_timer",
                nominal_period_s=depth_marker_period,
                warn_threshold_s=CALLBACK_WARN_THRESHOLD_S,
                period_clock_fn=sim_clock_fn,
                logger=self.get_logger(),
            )
            self._depth_marker_pub = MarkerPublisher(
                self, float(g("obstacle_grid_resolution")), reference_frame=reference_frame)
            self._depth_marker_timer = self.create_timer(
                depth_marker_period,
                self._on_depth_marker_timer,
                callback_group=depth_marker_group)
            self.get_logger().info(
                "[GuidanceNode] obstacles from depth '%s' (layer %s..%s, timeout %.1fs); "
                "/guidance/virtual_obstacles is ignored"
                % (g("depth.topic"), np.round(self._obstacle_map.depth_bounds[0], 2),
                   np.round(self._obstacle_map.depth_bounds[1], 2), self._depth_timeout))
        elif self._obstacle_map is not None:
            self._active_obstacle_pub = MarkerArrayPublisher(self, reference_frame=reference_frame)
            self._obstacle_map.add_listener(
                lambda _grid: self._active_obstacle_pub.publish(self._obstacle_map.boxes()))
            self._active_obstacle_pub.publish(self._obstacle_map.boxes())
            self._virtual_obstacle_sub = MarkerArraySubscriber(
                self, self._on_virtual_obstacles, expected_frame=reference_frame,
                callback_group=ReentrantCallbackGroup())

        self._action_server = CtlCommandActionServer(
            self, ACTION_NAME, self._execute_fn,
            expected_frame=reference_frame,
            callback_group=ReentrantCallbackGroup(),
            busy_fn=lambda: self._braking,
            relative_frame=str(self.get_parameter("tf_correction.target_frame").value),
            max_relative_distance=float(g("relative_move_max_distance")),
        )
        # Effective use_sim_time, logged at startup (same reasoning as
        # control.py's equivalent log): this node's default-True
        # parameter_override can still be overridden by an explicit
        # --ros-args flag, and a mismatch with control_node's use_sim_time
        # silently desyncs their clocks -- see docs/archive/achieved/
        # 2026-08-25_guidance_attitude_saturation_investigation.md.
        self.get_logger().info(
            "GuidanceNode up: serving %s, use_sim_time=%s"
            % (ACTION_NAME, self.get_parameter("use_sim_time").value)
        )

        # Category-A dynamic parameter
        # (docs/archive/achieved/2026-08-21_dynamic_parameter_classification.md):
        # align_tolerance_deg/align_timeout/align_settle_time and their
        # position-error counterparts align_pos_tolerance_m/
        # align_pos_settle_time/align_pos_timeout, plus tf_staleness_timeout,
        # are plain threshold checks the align-wait/position-convergence/
        # TF-liveness logic re-reads every iteration, so they're safe to
        # change at runtime. Same for velocity_estimate_alpha (VelocityEstimator
        # re-reads it every update() call, docs/
        # guidance_velocity_estimator_design.md 5 節). target_speed/
        # attitude_speed_threshold are category B (only take effect via a
        # fresh trajectory generation) and are intentionally left unhandled
        # here; velocity_estimate_rate is a timer period, only read at node
        # construction, so it's read-only (declared with static_descriptor
        # above) rather than handled here.
        self._sfc_backends = goal_sfc_backends(self)
        self._executor_logic._tracker_builder.set_sfc_backends(**self._sfc_backends)
        self._motion_profile_overrides = frozenset()
        self.add_on_set_parameters_callback(self._on_set_parameters)

    def _on_virtual_obstacles(self, clear, set_boxes, remove) -> None:
        self._obstacle_map.apply(clear=clear, set_boxes=set_boxes, remove=remove)
        self.get_logger().info(
            "[GuidanceNode] %d virtual obstacle box(es) in the obstacle map"
            % len(self._obstacle_map.boxes()))

    def _publish_reference_route(self, route) -> None:
        """Render the shared pre-departure route; planner code remains ROS-free."""
        self._astar_path_pub.publish(
            ((point, (0.0, 0.0, 0.0, 1.0)) for point in route))

    def _on_depth_marker_timer(self) -> None:
        with self._depth_marker_monitor.track():
            # Fast-path before extracting occupied cells from C++ when no RViz
            # subscriber is attached (MarkerPublisher uses non-latched depth=1).
            if not self._depth_marker_pub.has_subscribers():
                return
            self._depth_marker_pub.publish(self._obstacle_map.depth_occupied_cells())

    def _on_depth(self, depth, fx, fy, cx, cy, rotation, origin, stamp) -> None:
        with self._depth_cb_monitor.track():
            points, cells_updated, _flipped = self._obstacle_map.integrate_depth(
                depth, fx, fy, cx, cy, rotation, origin, stamp)
            lock_wait, integrate = self._obstacle_map.grid.last_integration_timing()
            self._depth_timing_max = (max(self._depth_timing_max[0], lock_wait),
                                      max(self._depth_timing_max[1], integrate))
            if lock_wait > DEPTH_LOCK_WAIT_WARN_S:
                self.get_logger().warn(
                    "[GuidanceNode] depth frame stamp=%.3f waited %.3fs for the grid lock"
                    % (stamp, lock_wait))
            self._depth_frames += 1
            if self._depth_frames == 1:
                self.get_logger().info(
                    "[GuidanceNode] first depth frame integrated (%dx%d, %d points, %d cells updated)"
                    % (depth.shape[1], depth.shape[0], points, cells_updated))

    def _log_depth_timing(self) -> None:
        self.get_logger().info(
            "[GuidanceNode] last %.0fs: grid lock wait max %.3fs, integrate max %.3fs"
            % ((DEPTH_TIMING_LOG_PERIOD_S,) + self._depth_timing_max))
        self._depth_timing_max = (0.0, 0.0)

    def _depth_fresh(self) -> bool:
        pose = self._tf.get_pose()
        fresh = pose is not None and self._obstacle_map.depth_fresh(pose[2], self._depth_timeout)
        if not fresh:
            reason = "no vehicle pose from TF" if pose is None else "depth map stale"
            drop_summary = (
                self._depth_sub.drop_summary()
                if hasattr(self, "_depth_sub") and hasattr(self._depth_sub, "drop_summary")
                else ""
            )
            suffix = " (%s; %s)" % (reason, drop_summary) if drop_summary else " (%s)" % reason
            self.get_logger().warn(
                "[GuidanceNode] no depth frame within %.1fs -- holding%s"
                % (self._depth_timeout, suffix),
                throttle_duration_sec=2.0)
        return fresh

    def _load_obstacle_map(self, map_file, resolution, inflation, depth_params=None):
        if map_file and not os.path.isabs(map_file):
            map_file = os.path.join(
                get_package_share_directory("sobits_intball2_gnc"), "maps", map_file)
        try:
            obstacle_map = ObstacleMap(resolution, inflation, map_file or None, depth_params)
        except Exception as exc:  # noqa: BLE001 -- guidance must still serve goals without it
            self.get_logger().error(
                "[GuidanceNode] obstacle map '%s' failed to load (%r) -- obstacle "
                "avoidance unavailable" % (map_file, exc))
            return None
        self.get_logger().info(
            "[GuidanceNode] obstacle map: %d static points from '%s', resolution %.2fm, "
            "inflation %.2fm" % (obstacle_map.static_point_count, map_file, resolution, inflation))
        return obstacle_map

    def _on_velocity_timer(self) -> None:
        """Feed the latest TF pose into ``VelocityEstimator`` (docs/
        guidance_velocity_estimator_design.md). Runs on this node's
        MultiThreadedExecutor on whatever thread services this timer's
        callback group -- concurrently with ``execute()``'s own TF reads on
        the action server's ReentrantCallbackGroup thread. Safe: tf2's
        BufferCore is internally mutex-protected against concurrent lookups,
        and VelocityEstimator.update()/get() hand off state via a single
        atomic attribute reassignment (see that module's docstring).
        """
        with self._vel_timer_monitor.track():
            pose = self._tf.get_pose()
            if pose is None:
                return
            pos, _quat, stamp = pose
            self._vel_estimator.update(pos, stamp)

    def _on_control_status_marker(self, msg) -> None:
        self._control_mode_text = str(msg.text)
        self._control_mode_rx = self.get_clock().now().nanoseconds * 1e-9

    def _publish_method_label(self) -> None:
        """Show the effective method and speeds on the RViz overlay.

        The method applies from the next goal; the speed is the filtered TF estimate.
        """
        with self._method_label_monitor.track():
            try:
                profile, attitude, kwargs = goal_motion_profile(
                    self, self._motion_profile_overrides
                )
                mode = str(kwargs["trajectory_tracking_mode"])
            except ValueError:
                mode = str(self.get_parameter("guidance.trajectory_tracking_mode").value)
                profile = str(self.get_parameter("guidance.motion_profile").value)
                attitude = str(self.get_parameter("guidance.attitude_reference_mode").value)
                kwargs = {}
            key = mode.split("_", 1)[1] if mode.startswith(("replan_", "direct_")) else None
            cap_kw = "%s_local_max_vel" % key if key else None
            if cap_kw and cap_kw in kwargs and kwargs[cap_kw] is not None:
                cap = float(kwargs[cap_kw])
            else:
                cap_name = "guidance.%s" % cap_kw if cap_kw else "guidance.target_speed"
                if not self.has_parameter(cap_name):
                    cap_name = "guidance.target_speed"
                cap = float(self.get_parameter(cap_name).value)
            est = self._vel_estimator.get()
            speed = float(np.linalg.norm(est.vel)) if est is not None else float("nan")
            lag = self._executor_logic.last_replan_lag_s
            lag_text = "-" if lag is None else "%.3f s" % float(lag)
            age = self.get_clock().now().nanoseconds * 1e-9 - self._control_mode_rx
            control = (
                self._control_mode_text
                if self._control_mode_text is not None and age < CONTROL_MODE_STALE_S
                else "?"
            )
            rows = (
                (("control", control), (mode, "(%s)" % profile)),
                (("attitude", attitude), ("replan lag", lag_text)),
                (
                    ("est speed", "%.1f cm/s" % (speed * 100.0)),
                    ("speed cap", "%.1f cm/s" % (cap * 100.0)),
                ),
            )
            self._method_label_pub.publish(rows)

    def _on_set_parameters(self, params) -> SetParametersResult:
        """Route the align-loop's Category-A parameters to GuidanceExecutor.

        ``execute()`` runs inside the action server's execute_callback under
        a ``ReentrantCallbackGroup`` on ``main()``'s ``MultiThreadedExecutor``,
        so this callback can run concurrently with an in-progress align-wait
        on a different thread. Each affected attribute is a single float,
        reassigned atomically under the GIL, so no lock is needed here.
        """
        pending_sfc_backends = {}
        for p in params:
            if p.name == "guidance.align_tolerance_deg":
                self._executor_logic.set_gains(align_tolerance_deg=float(p.value))
            elif p.name == "guidance.align_timeout":
                self._executor_logic.set_gains(align_timeout=float(p.value))
            elif p.name == "guidance.align_settle_time":
                self._executor_logic.set_gains(align_settle_time=float(p.value))
            elif p.name == "guidance.align_pos_tolerance_m":
                self._executor_logic.set_gains(align_pos_tolerance_m=float(p.value))
            elif p.name == "guidance.align_pos_settle_time":
                self._executor_logic.set_gains(align_pos_settle_time=float(p.value))
            elif p.name == "guidance.align_pos_timeout":
                self._executor_logic.set_gains(align_pos_timeout=float(p.value))
            elif p.name == "guidance.tf_staleness_timeout":
                self._executor_logic.set_gains(tf_staleness_timeout=float(p.value))
                # Also VelocityEstimator's max_dt: this param doubles as its
                # stale-gap threshold too (docs/
                # guidance_velocity_estimator_design.md 5 節), so both
                # consumers must stay in sync.
                self._vel_estimator.set_gains(max_dt=float(p.value))
            elif p.name == "guidance.velocity_estimate_alpha":
                self._vel_estimator.set_gains(alpha=float(p.value))
            elif p.name == "guidance.target_speed":
                try:
                    val = float(p.value)
                except (TypeError, ValueError):
                    val = float("nan")
                if not np.isfinite(val) or val <= 0.0:
                    return SetParametersResult(
                        successful=False,
                        reason="guidance.target_speed must be > 0.0 (got %r)" % (p.value,),
                    )
            elif p.name == "guidance.motion_profile":
                if str(p.value) not in MOTION_PROFILES:
                    return SetParametersResult(
                        successful=False,
                        reason="guidance.motion_profile must be one of %s"
                        % sorted(MOTION_PROFILES),
                    )
            elif p.name == "guidance.attitude_reference_mode":
                if str(p.value) not in ATTITUDE_REFERENCE_MODES:
                    return SetParametersResult(
                        successful=False,
                        reason="guidance.attitude_reference_mode must be one "
                        "of %s" % sorted(ATTITUDE_REFERENCE_MODES),
                    )
            elif p.name in ("guidance.look_at_camera",
                             "guidance.align_at_arrival_camera"):
                if str(p.value) not in CAMERA_NAMES:
                    return SetParametersResult(
                        successful=False,
                        reason="%s must be one of %s"
                        % (p.name, sorted(CAMERA_NAMES)),
                    )
            elif p.name == "guidance.look_at_target_position":
                try:
                    validate_look_at_target_position(p.value)
                except ValueError as exc:
                    return SetParametersResult(
                        successful=False,
                        reason=str(exc),
                    )
            elif p.name == "guidance.trajectory_tracking_mode":
                if str(p.value) not in TRAJECTORY_TRACKING_MODES:
                    return SetParametersResult(
                        successful=False,
                        reason="guidance.trajectory_tracking_mode must be "
                        "one of %s" % sorted(TRAJECTORY_TRACKING_MODES),
                    )
            elif p.name == "guidance.min_snap_order":
                if p.value not in MIN_SNAP_ORDERS:
                    return SetParametersResult(
                        successful=False,
                        reason="guidance.min_snap_order must be one of %s"
                        % sorted(MIN_SNAP_ORDERS),
                    )
            elif p.name in SFC_BACKEND_PARAMS:
                try:
                    pending_sfc_backends[SFC_BACKEND_PARAM_KEYS[p.name]] = (
                        validate_sfc_backend(p.name, p.value)
                    )
                except ValueError as exc:
                    return SetParametersResult(
                        successful=False,
                        reason=str(exc),
                    )
            # Any other declared parameter is Category B/C (latched or
            # static) -- accepted but intentionally not applied at runtime.
        if pending_sfc_backends:
            if not hasattr(self, "_sfc_backends"):
                self._sfc_backends = {}
            self._sfc_backends.update(pending_sfc_backends)
        has_profile_change = any(p.name == "guidance.motion_profile" for p in params)
        overrides = frozenset() if has_profile_change else self._motion_profile_overrides
        new_fields = []
        for p in params:
            if p.name.startswith("guidance."):
                field = p.name.removeprefix("guidance.")
                if field in MOTION_PROFILE_FIELDS and field != "motion_profile":
                    new_fields.append(field)
        if has_profile_change or new_fields:
            self._motion_profile_overrides = overrides | frozenset(new_fields)
        return SetParametersResult(successful=True)

    def _execute_fn(self, p_target, q_target, feedback_cb, is_cancel_requested,
                    relative=False):
        """``CtlCommandActionServer``'s ``execute_fn``: run the goal, then clear
        its RViz path markers (the latched topics would otherwise keep the last
        path on screen until the next goal)."""
        try:
            return self._execute_goal(
                p_target, q_target, feedback_cb, is_cancel_requested, relative)
        finally:
            self._clear_goal_visualization()

    def _clear_goal_visualization(self) -> None:
        for pub in (self._speed_path_pub, self._local_speed_path_pub,
                    self._astar_path_pub, self._local_plan_path_pub,
                    self._tracking_point_pub, self._sfc_marker_pub,
                    self._look_at_marker_pub):
            pub.clear()

    def _execute_goal(self, p_target, q_target, feedback_cb, is_cancel_requested,
                      relative=False):
        """The body of ``_execute_fn`` (module docstring).

        All mode/option params are read from ``guidance.*`` here, at goal
        receipt, so each goal latches the values in effect at that moment
        (Category B,
        docs/archive/achieved/2026-08-21_dynamic_parameter_classification.md)
        rather than reacting to a change mid-trajectory.
        """
        try:
            profile, mode, execute_kwargs = goal_motion_profile(
                self, self._motion_profile_overrides
            )
            sfc_backends = goal_sfc_backends(self)
        except ValueError as exc:
            self.get_logger().error("[GuidanceNode] %s" % exc)
            return TERMINATE_ABORTED
        self._sfc_backends.update(sfc_backends)
        self._executor_logic._tracker_builder.set_sfc_backends(**sfc_backends)
        if profile == "avoidance" and not relative:
            if self._obstacle_map is None:
                self.get_logger().error(
                    "[GuidanceNode] avoidance profile requires an obstacle map"
                )
                return TERMINATE_ABORTED
            if self._obstacle_map.uses_depth and not self._depth_fresh():
                self.get_logger().error(
                    "[GuidanceNode] avoidance profile requires a fresh depth frame"
                )
                return TERMINATE_ABORTED
        self.get_logger().info("[GuidanceNode] motion profile: %s" % profile)
        look_at_target_fn = None
        if mode == "look_at" and not relative:
            try:
                look_at_target_fn = build_look_at_target_fn(
                    self._tf,
                    target_frame=execute_kwargs.get("look_at_target_frame", ""),
                    target_position=execute_kwargs.get("look_at_target_position", []),
                )
            except ValueError as exc:
                self.get_logger().warn("[GuidanceNode] %s; rejecting goal" % exc)
                return TERMINATE_ABORTED

        via_waypoint_names = [
            name for name in self.get_parameter("guidance.via_waypoints").value
            if name
        ]
        if relative:
            pose = self._tf.get_pose()
            if pose is None:
                self.get_logger().error(
                    "[GuidanceNode] no current pose for the relative goal, "
                    "aborting goal"
                )
                return TERMINATE_ABORTED
            p_now, q_now, _stamp = pose
            p_target, q_target = compose_relative_target(p_now, q_now, p_target, q_target)
            p_target, q_target = p_target.tolist(), q_target.tolist()
            self.get_logger().info(
                "[GuidanceNode] relative goal -> p=%s q=%s"
                % (np.round(p_target, 3), np.round(q_target, 4))
            )
            if via_waypoint_names:
                self.get_logger().warn(
                    "[GuidanceNode] ignoring guidance.via_waypoints %s for a "
                    "relative goal" % via_waypoint_names
                )
                via_waypoint_names = []
        via_waypoints = []
        for via_waypoint_name in via_waypoint_names:
            # Reuse self._tf's already-populated buffer instead of standing
            # up a fresh TfClient here: its /tf subscription has been
            # accumulating every published transform (not just
            # reference_frame<-target_frame) since node startup, so this is
            # a non-blocking lookup with no wait_for_frame() needed -- that
            # matters because wait_for_frame() calls rclpy.spin_once() on
            # this node, which would corrupt callback-group bookkeeping if
            # called from inside _execute_fn (already being spun by the
            # action server's own MultiThreadedExecutor, see
            # GuidanceExecutor's spin_fn comment above).
            t = self._tf.get_transform(
                target_frame=self._tf.reference_frame, source_frame=via_waypoint_name
            )
            if t is None:
                self.get_logger().error(
                    "[GuidanceNode] via_waypoints TF frame '%s' not "
                    "available, aborting goal" % via_waypoint_name
                )
                return TERMINATE_ABORTED
            tr = t.transform.translation
            via_waypoints.append([tr.x, tr.y, tr.z])

        if relative:
            execute_kwargs.update(RELATIVE_GOAL_OVERRIDES)
            mode = "fixed"
            look_at_target_fn = None
        status = self._executor_logic.execute(
            p_target, q_target, feedback_cb, is_cancel_requested,
            via_waypoints=via_waypoints,
            face_travel=(mode == "face_travel"),
            attitude_mode=mode,
            look_at_target_fn=look_at_target_fn,
            **execute_kwargs,
        )
        if status == STATUS_SUCCESS:
            return TERMINATE_SUCCESS
        if status in (STATUS_CANCELED, STATUS_PLANNING_FAILED):
            self._start_braking()
        return TERMINATE_ABORTED

    def _start_braking(self) -> None:
        """Brake after the cancel result is sent, like JAXA (setPreempted, then
        cancelTarget): rclpy only sends the result once execute returns."""
        self._braking = True
        threading.Thread(target=self._run_braking, daemon=True).start()

    def _run_braking(self) -> None:
        try:
            self._executor_logic.brake()
        except Exception as exc:  # noqa: BLE001 -- must clear _braking regardless
            self.get_logger().error("[GuidanceNode] brake failed: %r" % exc)
        finally:
            self._braking = False


def main(args=None) -> None:
    # Refuse to start a second guidance_node in this container: see
    # GUIDANCE_LOCK_PATH's comment above for the incident this prevents.
    import sys

    try:
        lock_file = acquire_singleton_lock(GUIDANCE_LOCK_PATH)  # noqa: F841
    except SingletonLockError as exc:
        print("guidance: %s" % exc, file=sys.stderr)
        sys.exit(1)

    rclpy.init(args=args)
    node = GuidanceNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
