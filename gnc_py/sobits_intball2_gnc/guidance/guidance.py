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
from typing import TYPE_CHECKING

import numpy as np
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup

if TYPE_CHECKING:
    from rcl_interfaces.msg import ParameterDescriptor, SetParametersResult
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_srvs.srv import Trigger
from visualization_msgs.msg import Marker
from ament_index_python.packages import get_package_share_directory

from sobits_intball2_gnc.common.ros.tf_client import TfClient
from sobits_intball2_gnc.control.ros.imu_subscriber import ImuSubscriber
from sobits_intball2_gnc.control.utils.singleton_lock import (
    SingletonLockError,
    acquire_singleton_lock,
)
from sobits_intball2_gnc.control.allocators.thrust_allocator import ThrustAllocator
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
    parse_extra_depth_sources,
    resolve_depth_source_defaults,
    resolve_depth_timeout,
    resolve_unknown_gap_tolerance_cells,
    validate_look_at_target_position,
    validate_sfc_backend,
)
from sobits_intball2_gnc.guidance.params import ExecutionRequest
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
from sobits_intball2_gnc.guidance.ros import depth_pipeline as _depth_pipeline
from sobits_intball2_gnc.guidance.ros import param_updates as _param_updates
from sobits_intball2_gnc.guidance.ros.depth_image_subscriber import DepthImageSubscriber
from sobits_intball2_gnc.guidance.ros.depth_pipeline import (
    DEPTH_LOCK_WAIT_WARN_S,
    DEPTH_TIMING_LOG_PERIOD_S,
)
from sobits_intball2_gnc.guidance.ros.param_updates import CONTROL_MODE_STALE_S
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
from sobits_intball2_gnc.guidance.ros.backup_trajectory_marker_publisher import (
    BACKUP_TRAJECTORY_TOPIC,
    BackupTrajectoryMarkerPublisher,
)
from sobits_intball2_gnc.guidance.ros.speed_path_publisher import SpeedPathPublisher
from sobits_intball2_gnc.guidance.planners.min_snap.min_snap_trajectory import MIN_SNAP_ORDERS
from sobits_intball2_gnc.guidance.executor.tracker_builder import (
    TRAJECTORY_TRACKING_MODES,
)
from sobits_intball2_gnc.guidance.executor.guidance_executor import (
    STATUS_ABORTED,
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
RESET_DEPTH_LAYER_SERVICE = "/gnc/reset_depth_layer"
TF_STARTUP_TIMEOUT = 5.0
# Separate lock file from control_node's: a leftover process once survived
# kill as a child and answered /gnc/move_to alongside the new one,
# corrupting goal feedback.
GUIDANCE_LOCK_PATH = "/tmp/intball2_guidance_node.lock"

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

        from rcl_interfaces.msg import ParameterDescriptor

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
        physical_wrench_envelope = wrench_envelope_halfspaces(
            thrust_allocator.A, thrust_allocator.fj_max,
            safety_margin=1.0,
        )
        wrench_envelope = (
            physical_wrench_envelope[0],
            physical_wrench_envelope[1] * wrench_envelope_safety_margin,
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
        self._sim_clock_fn = sim_clock_fn
        self._param_lock = threading.Lock()
        self._depth_timing_lock = threading.Lock()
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
        self._backup_trajectory_pub = BackupTrajectoryMarkerPublisher(
            self, BACKUP_TRAJECTORY_TOPIC, reference_frame=reference_frame)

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
        self._braking_lock = threading.Lock()
        self._braking = False

        obstacle_source = str(g("obstacle_source"))
        if obstacle_source not in OBSTACLE_SOURCES:
            self.get_logger().error(
                "[GuidanceNode] unknown obstacle_source '%s' -- using 'boxes'" % obstacle_source)
            obstacle_source = "boxes"
        depth_source = str(g("depth.source"))
        try:
            depth_src_defaults = resolve_depth_source_defaults(depth_source)
        except ValueError:
            self.get_logger().error(
                "[GuidanceNode] unknown depth.source '%s' -- using 'gt'" % depth_source)
            depth_src_defaults = resolve_depth_source_defaults("gt")
        depth_params = None
        if obstacle_source == "depth":
            depth_params = {name: float(g("depth." + name)) for name in (
                "p_hit", "p_miss", "p_min", "p_max", "p_occ", "min_range", "max_range")}
            depth_params["skip_pixel"] = int(g("depth.skip_pixel"))
            depth_ttl_s = float(g("depth.ttl_s"))
            if depth_ttl_s > 0.0:
                depth_params["depth_ttl_s"] = depth_ttl_s
            depth_params["depth_max_range_m"] = float(g("depth.max_range"))
            depth_params["near_out_of_fov_keep_radius_m"] = float(g("depth.near_out_of_fov_keep_radius_m"))
            depth_params["near_out_of_fov_max_ttl_s"] = float(g("depth.near_out_of_fov_max_ttl_s"))
            depth_params["init_unknown"] = bool(g("depth.init_unknown"))
            depth_params["depth_source"] = depth_src_defaults["profile"]
        eager_esdf = bool(g("esdf_startup_load"))
        separate_inflation = bool(g("obstacle_grid_separate_inflation"))
        static_inflation = (
            float(g("obstacle_grid_static_inflation")) if separate_inflation else None
        )
        depth_inflation = (
            float(g("obstacle_grid_depth_inflation")) if separate_inflation else None
        )
        wall_gate_config = None
        if obstacle_source == "depth" and bool(g("depth.wall_gate_enabled")):
            wall_gate_config = {
                "enabled": True,
                "tol_hard_m": float(g("depth.wall_gate_tol_hard")),
                "tol_soft_m": float(g("depth.wall_gate_tol_soft")),
                "keep_cell_m": float(g("depth.wall_gate_anchor_radius")),
            }
        sphere_inflation = bool(g("obstacle_grid_sphere_inflation"))
        self._obstacle_map = self._load_obstacle_map(
            str(g("obstacle_map_file")), float(g("obstacle_grid_resolution")),
            float(g("obstacle_grid_inflation")), depth_params,
            eager_esdf=eager_esdf,
            esdf_file=str(g("esdf_file")),
            static_inflation=static_inflation,
            depth_inflation=depth_inflation,
            wall_gate_config=wall_gate_config,
            sphere_inflation=sphere_inflation)
        extra_sources = []
        if obstacle_source == "depth":
            extra_sources = parse_extra_depth_sources(
                str(g("depth.extra_sources")),
                default_min_range=float(g("depth.min_range")),
                default_max_range=float(g("depth.max_range")),
            )
        if bool(g("safety_gatekeeper_enabled")):
            from sobits_intball2_gnc.guidance.safety import (
                SafetyGatekeeperConfig,
                validate_clearance_contract,
            )
            eff_static_infl = (
                static_inflation if static_inflation is not None
                else float(g("obstacle_grid_inflation"))
            )
            eff_depth_infl = (
                depth_inflation if depth_inflation is not None
                else float(g("obstacle_grid_inflation"))
            )
            validate_clearance_contract(
                SafetyGatekeeperConfig(
                    enabled=True,
                    robot_radius_m=float(g("safety_robot_radius_m")),
                    monitor_rate_hz=float(g("safety_monitor_rate_hz")),
                    lookahead_s=float(g("safety_lookahead_s")),
                    human_hard_floor_m=float(g("safety_human_hard_floor_m")),
                    safe_hold_resume_m=float(g("safety_safe_hold_resume_m")),
                    static_hard_floor_m=float(g("safety_static_hard_floor_m")),
                    static_resume_margin_m=float(g("safety_static_resume_margin_m")),
                    backup_stop_resume_s=float(g("safety_backup_stop_resume_s")),
                    stop_max_duration_s=float(g("safety_stop_max_duration_s")),
                    backup_require_known_free=bool(g("safety_backup_require_known_free")),
                    unknown_gap_tolerance_cells=resolve_unknown_gap_tolerance_cells(
                        int(g("safety_unknown_gap_tolerance_cells")),
                        depth_source,
                        extra_sources,
                    ),
                    max_safe_hold_entries=int(g("safety_max_safe_hold_entries")),
                    voxel_half_res_m=0.5 * float(g("obstacle_grid_resolution")),
                ),
                static_inflation_m=eff_static_infl,
                depth_inflation_m=eff_depth_infl,
            )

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
            backup_trajectory_publisher=self._backup_trajectory_pub,
            max_accel=trajectory_max_force / trajectory_mass,
            wrench_envelope=wrench_envelope,
            physical_wrench_envelope=physical_wrench_envelope,
            wrench_envelope_safety_margin=wrench_envelope_safety_margin,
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
            self._depth_timeout = resolve_depth_timeout(
                float(g("depth.timeout")), depth_src_defaults["profile"]
            )
            self._depth_frames = 0
            self._depth_timing_max = {}
            self._obstacle_map.sensor_fresh_fn = self._depth_fresh
            depth_group = MutuallyExclusiveCallbackGroup()
            depth_marker_group = MutuallyExclusiveCallbackGroup()
            self._depth_timing_timer = self.create_timer(
                DEPTH_TIMING_LOG_PERIOD_S, self._log_depth_timing,
                callback_group=depth_marker_group)
            self._depth_cb_monitor = TimerJitterMonitor(
                "depth_callback[primary]",
                nominal_period_s=None,
                warn_threshold_s=CALLBACK_WARN_THRESHOLD_S,
                period_clock_fn=sim_clock_fn,
                logger=self.get_logger(),
            )
            self._depth_cb_monitors = {"primary": self._depth_cb_monitor}
            self._depth_sub = DepthImageSubscriber(
                self, self._tf, self._on_depth, depth_topic=str(g("depth.topic")),
                callback_group=depth_group,
                source_name=depth_src_defaults["profile"],
                pose_wait_s=float(depth_src_defaults["pose_wait_s"]),
                max_pending=int(depth_src_defaults["max_pending"]))
            self._obstacle_map.register_depth_source(
                "primary",
                role="required",
                timeout=self._depth_timeout,
                profile=depth_src_defaults["profile"],
            )
            self._extra_depth_subs = []
            self._depth_source_names = ("primary",) + tuple(cfg.name for cfg in extra_sources)
            for cfg in extra_sources:
                self._obstacle_map.register_depth_source(
                    cfg.name,
                    role=cfg.role,
                    timeout=cfg.timeout,
                    profile=cfg.profile,
                )
                self._depth_cb_monitors[cfg.name] = TimerJitterMonitor(
                    f"depth_callback[{cfg.name}]",
                    nominal_period_s=None,
                    warn_threshold_s=CALLBACK_WARN_THRESHOLD_S,
                    period_clock_fn=sim_clock_fn,
                    logger=self.get_logger(),
                )
                extra_group = MutuallyExclusiveCallbackGroup()

                def _make_extra_cb(source_cfg):
                    return lambda depth, fx, fy, cx, cy, rotation, origin, stamp: self._on_depth(
                        depth, fx, fy, cx, cy, rotation, origin, stamp,
                        source_id=source_cfg.name,
                        allow_free_clear=source_cfg.allow_free_clear,
                        min_range=source_cfg.min_range,
                        max_range=source_cfg.max_range,
                        skip_pixel=source_cfg.skip_pixel,
                    )

                self._extra_depth_subs.append(
                    DepthImageSubscriber(
                        self, self._tf, _make_extra_cb(cfg),
                        depth_topic=cfg.topic,
                        callback_group=extra_group,
                        camera_info_topic=cfg.camera_info_topic,
                        source_name=cfg.name,
                        pose_wait_s=cfg.pose_wait_s,
                        max_pending=cfg.max_pending,
                    )
                )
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
            depth_expire_period = max(0.05, float(g("depth.expire_period")))
            depth_expire_group = MutuallyExclusiveCallbackGroup()
            self._depth_expire_timer = self.create_timer(
                depth_expire_period,
                self._expire_depth_tick,
                callback_group=depth_expire_group)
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
            busy_fn=self._is_braking,
            relative_frame=str(self.get_parameter("tf_correction.target_frame").value),
            max_relative_distance=float(g("relative_move_max_distance")),
        )
        self._reset_depth_service = self.create_service(
            Trigger,
            RESET_DEPTH_LAYER_SERVICE,
            self._on_reset_depth_layer,
            callback_group=ReentrantCallbackGroup(),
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
        self._executor_logic.set_sfc_backends(**self._sfc_backends)
        self._executor_logic.set_event_logger(str(g("events_jsonl_path") or ""))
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

    def _on_depth(
        self,
        depth,
        fx,
        fy,
        cx,
        cy,
        rotation,
        origin,
        stamp,
        *,
        source_id: str = "primary",
        allow_free_clear: bool = True,
        min_range=None,
        max_range=None,
        skip_pixel=None,
    ) -> None:
        return _depth_pipeline.on_depth(
            self, depth, fx, fy, cx, cy, rotation, origin, stamp,
            source_id=source_id,
            allow_free_clear=allow_free_clear,
            min_range=min_range,
            max_range=max_range,
            skip_pixel=skip_pixel,
        )

    def _log_depth_timing(self) -> None:
        return _depth_pipeline.log_depth_timing(self)

    def _depth_fresh(self) -> bool:
        return _depth_pipeline.depth_fresh(self)

    def _expire_depth_tick(self) -> None:
        return _depth_pipeline.expire_depth_tick(self)

    def _on_reset_depth_layer(self, _request, response):
        return _depth_pipeline.on_reset_depth_layer(self, _request, response)

    def _load_obstacle_map(
        self,
        map_file,
        resolution,
        inflation,
        depth_params=None,
        *,
        eager_esdf: bool = False,
        esdf_file=None,
        static_inflation=None,
        depth_inflation=None,
        wall_gate_config=None,
        sphere_inflation: bool = False,
    ):
        return _depth_pipeline.load_obstacle_map(
            self, map_file, resolution, inflation, depth_params,
            eager_esdf=eager_esdf,
            esdf_file=esdf_file,
            static_inflation=static_inflation,
            depth_inflation=depth_inflation,
            wall_gate_config=wall_gate_config,
            sphere_inflation=sphere_inflation,
        )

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
        return _param_updates.publish_method_label(self)

    def _on_set_parameters(self, params) -> "SetParametersResult":
        return _param_updates.on_set_parameters(self, params)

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
                    self._look_at_marker_pub, self._backup_trajectory_pub):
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
            with self._param_lock:
                overrides = self._motion_profile_overrides
            profile, mode, execute_kwargs = goal_motion_profile(self, overrides)
            sfc_backends = goal_sfc_backends(self)
        except ValueError as exc:
            self.get_logger().error("[GuidanceNode] %s" % exc)
            return TERMINATE_ABORTED
        with self._param_lock:
            self._sfc_backends.update(sfc_backends)
            merged_sfc = dict(self._sfc_backends)
        self._executor_logic.set_sfc_backends(**merged_sfc)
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
        execute_kwargs["face_travel"] = mode == "face_travel"
        execute_kwargs["attitude_mode"] = mode
        execute_kwargs["look_at_target_fn"] = look_at_target_fn
        execute_kwargs["via_waypoints"] = tuple(via_waypoints)
        request = ExecutionRequest.from_kwargs(**execute_kwargs)
        status = self._executor_logic.execute(
            p_target, q_target, feedback_cb, is_cancel_requested,
            request=request,
        )
        if status == STATUS_SUCCESS:
            return TERMINATE_SUCCESS
        if status in (STATUS_CANCELED, STATUS_PLANNING_FAILED, STATUS_ABORTED):
            self._start_braking()
        return TERMINATE_ABORTED

    def _is_braking(self) -> bool:
        with self._braking_lock:
            return self._braking

    def _start_braking(self) -> None:
        """Brake after the cancel result is sent, like JAXA (setPreempted, then
        cancelTarget): rclpy only sends the result once execute returns."""
        with self._braking_lock:
            if self._braking:
                return
            self._braking = True
        threading.Thread(target=self._run_braking, daemon=True).start()

    def _run_braking(self) -> None:
        try:
            self._executor_logic.brake()
        except Exception as exc:  # noqa: BLE001 -- must clear _braking regardless
            self.get_logger().error("[GuidanceNode] brake failed: %r" % exc)
        finally:
            with self._braking_lock:
                self._braking = False

    def destroy_node(self):
        executor_logic = getattr(self, "_executor_logic", None)
        if executor_logic is not None:
            close_fn = getattr(executor_logic, "close", None)
            if callable(close_fn):
                close_fn()
        return super().destroy_node()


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
