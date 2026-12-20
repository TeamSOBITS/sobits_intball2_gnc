#!/usr/bin/env python3
"""Unified IntBall2 control node driven by the ported JAXA C++ controllers.

Subscribes to TF pose, IMU, Guidance's ``/gnc/trajectory_setpoint`` and
``/gnc/checkpoints``, and optional ``/gnc/direct_force_cmd``, arbitrates modes
via ``ControlModeManager`` (``FREE_DRIFT > FAULT_STOP > DIRECT_FORCE >
TRAJECTORY > HOLD``), and publishes the body-frame wrench to JAXA's ``fsm`` on
``/ctl/wrench`` (plus ``/ctl/wrench_total`` for diagnostics).

Launch with ``control.launch.py``
(``gnc_params.yaml`` + ``jaxa_control.yaml``).
"""
import time

import numpy as np
import rclpy
from rcl_interfaces.msg import ParameterDescriptor, SetParametersResult
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Bool
from std_srvs.srv import SetBool

from sobits_intball2_gnc.common.dynamics.wrench_envelope import (
    wrench_envelope_halfspaces,
)
from sobits_intball2_gnc.common.ros.tf_client import TfClient
from sobits_intball2_gnc.control.ros.control_status_marker_publisher import (
    ControlStatusMarkerPublisher,
)
from sobits_intball2_gnc.control.ros.ctl_status_subscriber import CtlStatusSubscriber
from sobits_intball2_gnc.control.allocators.optimal_thrust_allocator import (
    DEFAULT_FORCE_WEIGHT,
    DEFAULT_REG_LAMBDA,
    DEFAULT_TORQUE_WEIGHT,
    OptimalThrustAllocator,
)
from sobits_intball2_gnc.control.ros.direct_force_subscriber import (
    DEFAULT_MAX_FORCE_NORM,
    DirectForceSubscriber,
)
from sobits_intball2_gnc.control.ros.fan_duty_publisher import (
    DUTY_TOPIC,
    FanDutyPublisher,
)
from sobits_intball2_gnc.control.ros.imu_subscriber import ImuSubscriber
from sobits_intball2_gnc.control.ros.multi_dof_joint_trajectory_subscriber import (
    MultiDOFJointTrajectorySubscriber,
)
from sobits_intball2_gnc.control.ros.pose_array_subscriber import PoseArraySubscriber
from sobits_intball2_gnc.control.ros.wrench_publisher import (
    JAXA_FSM_WRENCH_TOPIC,
    WRENCH_TOTAL_TOPIC,
    WrenchPublisher,
)
from sobits_intball2_gnc.control.controllers.control_mode_manager import (
    ControlMode,
    DEFAULT_DIRECT_FORCE_TIMEOUT,
    DEFAULT_STAMP_TOLERANCE,
)
from sobits_intball2_gnc.control.controllers.jaxa_control_params import (
    extract_thrust_allocator_params,
    make_attitude_controller,
    make_position_controller,
    unflatten,
)
from sobits_intball2_gnc.control.controllers.delay_predictor import (
    DEFAULT_DELAY_COMPENSATION_S,
    MAX_DELAY_COMPENSATION_S,
)
from sobits_intball2_gnc.control.controllers.so3_attitude_controller import (
    DEFAULT_SO3_ATTITUDE_ENABLED,
    DEFAULT_SO3_MAX_TORQUE,
    SO3AttitudeController,
)
from sobits_intball2_gnc.control.controllers.tracking_controller import (
    DEFAULT_HOLD_LATCH_SPEED,
    DEFAULT_OPTIMAL_THRUST_ALLOCATION_ENABLED,
    DEFAULT_TRAJECTORY_ENVELOPE_ALLOCATOR_AWARE,
    DEFAULT_TRAJECTORY_ENVELOPE_PROJECTION,
    DEFAULT_TRAJECTORY_ENVELOPE_RHO,
    DEFAULT_TRAJECTORY_ENVELOPE_TORQUE_RHO,
    DEFAULT_VEL_FILTER_ALPHA,
    JaxaTrackingController,
)
from sobits_intball2_gnc.control.utils.singleton_lock import (
    SingletonLockError,
    acquire_singleton_lock,
)
from sobits_intball2_gnc.control.allocators.thrust_allocator import ThrustAllocator

# Polls TF faster than it arrives (~42 Hz) only to cut latency; the control law
# itself runs once per new TF pose.
POLL_RATE_HZ = 200.0
STATUS_LOG_PERIOD_S = 2.0
STATUS_MARKER_PERIOD_S = 0.1
# /ctl/wrench crosses the ROS1 bridge (CPU-bound under load), so it is sent only
# when a new command is computed, plus this keep-alive.
WRENCH_KEEPALIVE_S = 0.5
TF_STARTUP_TIMEOUT = 5.0
# /ctl/status is 10 Hz but the bridge can drop it 5-15x.
JAXA_CTL_STATUS_TIMEOUT = 3.0

TRAJ_ENVELOPE_PROJ_PARAM = "trajectory_controller.trajectory_envelope_projection"
TRAJ_ENVELOPE_RHO_PARAM = "trajectory_controller.trajectory_envelope_rho"
TRAJ_ENVELOPE_TORQUE_RHO_PARAM = (
    "trajectory_controller.trajectory_envelope_torque_rho"
)
TRAJ_ENVELOPE_ALLOC_AWARE_PARAM = (
    "trajectory_controller.trajectory_envelope_allocator_aware"
)
OPTIMAL_ALLOC_ENABLED_PARAM = "control.optimal_thrust_allocation_enabled"
OPTIMAL_ALLOC_FORCE_WEIGHT_PARAM = "control.optimal_thrust_force_weight"
OPTIMAL_ALLOC_TORQUE_WEIGHT_PARAM = "control.optimal_thrust_torque_weight"
OPTIMAL_ALLOC_REG_LAMBDA_PARAM = "control.optimal_thrust_reg_lambda"
DIRECT_FAN_DUTY_TOPIC_PARAM = "control.direct_fan_duty_topic"
SO3_ATTITUDE_ENABLED_PARAM = "trajectory_controller.so3_attitude_enabled"
SO3_MAX_TORQUE_PARAM = "trajectory_controller.so3_max_torque"
DELAY_COMPENSATION_S_PARAM = "trajectory_controller.delay_compensation_s"


class JaxaControlNode(Node):
    def __init__(self) -> None:
        super().__init__(
            "jaxa_control_node",
            automatically_declare_parameters_from_overrides=True,
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        cfg = unflatten(
            {k: p.value for k, p in self.get_parameters_by_prefix("jaxa_control").items()}
        )
        if not cfg:
            raise RuntimeError(
                "jaxa_control.* parameters missing: launch with control.launch.py"
            )

        def param(name, default):
            return self.get_parameter(name).value if self.has_parameter(name) else default

        def declare_if_missing(name, default, descriptor=None):
            if not self.has_parameter(name):
                if descriptor is not None:
                    self.declare_parameter(name, default, descriptor)
                else:
                    self.declare_parameter(name, default)
            return self.get_parameter(name).value

        reference_frame = str(param("tf_correction.reference_frame", "iss_body"))
        target_frame = str(param("tf_correction.target_frame", "body"))
        direct_force_max_norm = float(
            param("direct_force.max_force_norm", DEFAULT_MAX_FORCE_NORM)
        )
        direct_force_timeout = float(
            param("direct_force.timeout", DEFAULT_DIRECT_FORCE_TIMEOUT)
        )
        stamp_tolerance = float(
            param("direct_force.stamp_tolerance", DEFAULT_STAMP_TOLERANCE)
        )
        hold_latch_speed = float(
            param("direct_force.hold_latch_speed", DEFAULT_HOLD_LATCH_SPEED)
        )
        traj_env_proj = bool(
            declare_if_missing(
                TRAJ_ENVELOPE_PROJ_PARAM, DEFAULT_TRAJECTORY_ENVELOPE_PROJECTION
            )
        )
        traj_env_rho = float(
            declare_if_missing(TRAJ_ENVELOPE_RHO_PARAM, DEFAULT_TRAJECTORY_ENVELOPE_RHO)
        )
        traj_env_torque_rho = float(
            declare_if_missing(
                TRAJ_ENVELOPE_TORQUE_RHO_PARAM, DEFAULT_TRAJECTORY_ENVELOPE_TORQUE_RHO
            )
        )
        traj_env_alloc_aware = bool(
            declare_if_missing(
                TRAJ_ENVELOPE_ALLOC_AWARE_PARAM,
                DEFAULT_TRAJECTORY_ENVELOPE_ALLOCATOR_AWARE,
            )
        )

        read_only_descriptor = ParameterDescriptor(read_only=True)
        optimal_alloc_enabled = bool(
            declare_if_missing(
                OPTIMAL_ALLOC_ENABLED_PARAM,
                DEFAULT_OPTIMAL_THRUST_ALLOCATION_ENABLED,
                read_only_descriptor,
            )
        )
        optimal_force_weight = float(
            declare_if_missing(OPTIMAL_ALLOC_FORCE_WEIGHT_PARAM, DEFAULT_FORCE_WEIGHT)
        )
        optimal_torque_weight = float(
            declare_if_missing(OPTIMAL_ALLOC_TORQUE_WEIGHT_PARAM, DEFAULT_TORQUE_WEIGHT)
        )
        optimal_reg_lambda = float(
            declare_if_missing(OPTIMAL_ALLOC_REG_LAMBDA_PARAM, DEFAULT_REG_LAMBDA)
        )
        direct_fan_duty_topic = str(
            declare_if_missing(
                DIRECT_FAN_DUTY_TOPIC_PARAM, DUTY_TOPIC, read_only_descriptor
            )
        )
        so3_attitude_enabled = bool(
            declare_if_missing(
                SO3_ATTITUDE_ENABLED_PARAM, DEFAULT_SO3_ATTITUDE_ENABLED
            )
        )
        so3_max_torque = float(
            declare_if_missing(SO3_MAX_TORQUE_PARAM, DEFAULT_SO3_MAX_TORQUE)
        )
        delay_compensation_s = float(
            declare_if_missing(
                DELAY_COMPENSATION_S_PARAM, DEFAULT_DELAY_COMPENSATION_S
            )
        )

        alloc = ThrustAllocator.from_node(self)
        envelope = wrench_envelope_halfspaces(alloc.A, alloc.fj_max)
        try:
            allocator_params = (
                extract_thrust_allocator_params(cfg) if "fan" in cfg else None
            )
        except (KeyError, ValueError):
            if traj_env_alloc_aware:
                raise
            allocator_params = None
        if traj_env_alloc_aware and allocator_params is None:
            raise ValueError(
                "trajectory_envelope_allocator_aware=True requires valid jaxa_control.fan parameters"
            )

        # IDEA-C4: When optimal_thrust_allocation_enabled=True, JAXA's fixed Wp/Wm
        # allocator is bypassed in favor of the WLS-QP OptimalThrustAllocator, so
        # Wp/Wm shrinkage (trajectory_envelope_allocator_aware=True) is unnecessary
        # and true 24-facet physical envelope projection is aligned with the allocator.
        # Explicit parameter values still take precedence; warn if both are enabled.
        if optimal_alloc_enabled and traj_env_alloc_aware:
            self.get_logger().warn(
                "control.optimal_thrust_allocation_enabled=True with "
                "trajectory_controller.trajectory_envelope_allocator_aware=True: "
                "honoring explicit parameter, though Wp/Wm shrinkage is unnecessary "
                "when the WLS-QP optimal thrust allocator is active"
            )

        optimal_allocator = None
        if optimal_alloc_enabled:
            fj0 = allocator_params["fj0"] if allocator_params is not None else 0.0
            pwm_max = (
                allocator_params["pwm_max"] if allocator_params is not None else 1.0
            )
            optimal_allocator = OptimalThrustAllocator.from_thrust_allocator(
                alloc,
                fj0=fj0,
                pwm_max=pwm_max,
                force_weight=optimal_force_weight,
                torque_weight=optimal_torque_weight,
                reg_lambda=optimal_reg_lambda,
            )

        self._optimal_alloc_enabled = optimal_alloc_enabled
        self._optimal_allocator = optimal_allocator
        self._optimal_force_weight = optimal_force_weight
        self._optimal_torque_weight = optimal_torque_weight
        self._optimal_reg_lambda = optimal_reg_lambda
        self._direct_fan_duty_topic = direct_fan_duty_topic

        self._jaxa_att_ctl = make_attitude_controller(cfg)
        self._so3_att_ctl = SO3AttitudeController.from_jaxa_config(
            cfg, max_torque_norm=so3_max_torque
        )
        self._so3_attitude_enabled = so3_attitude_enabled
        self._so3_max_torque = so3_max_torque
        self._jaxa_cfg = cfg
        self._thrust_alloc = alloc
        self._allocator_params = allocator_params
        active_att_ctl = (
            self._so3_att_ctl if so3_attitude_enabled else self._jaxa_att_ctl
        )
        self._ctrl = JaxaTrackingController(
            make_position_controller(cfg),
            active_att_ctl,
            vel_filter_alpha=float(
                param("trajectory_controller.vel_filter_alpha", DEFAULT_VEL_FILTER_ALPHA)
            ),
            trajectory_timeout=float(param("trajectory_controller.timeout", 0.2)),
            tf_timeout=float(param("tf_correction.timeout", 1.0)),
            imu_timeout=float(param("tf_correction.timeout", 1.0)),
            direct_force_timeout=direct_force_timeout,
            stamp_tolerance=stamp_tolerance,
            max_force_norm=direct_force_max_norm,
            hold_latch_speed=hold_latch_speed,
            wrench_envelope=envelope,
            trajectory_envelope_projection=traj_env_proj,
            trajectory_envelope_rho=traj_env_rho,
            trajectory_envelope_torque_rho=traj_env_torque_rho,
            trajectory_envelope_allocator_aware=traj_env_alloc_aware,
            allocator_params=allocator_params,
            optimal_thrust_allocation_enabled=optimal_alloc_enabled,
            optimal_thrust_allocator=optimal_allocator,
            mass=float(cfg["ctl_body"]["mass"]),
            delay_compensation_s=delay_compensation_s,
        )
        self.add_on_set_parameters_callback(self._on_set_parameters)

        self._tf = TfClient(self, reference_frame, target_frame)
        if not self._tf.wait_for_frame(TF_STARTUP_TIMEOUT):
            self.get_logger().warn(
                "TF frames unavailable at startup; zero wrench until they appear"
            )
        self._imu = ImuSubscriber(self)
        self._trajectory = MultiDOFJointTrajectorySubscriber(
            self, expected_frame=reference_frame
        )
        self._direct_force = DirectForceSubscriber(
            self,
            expected_frame=reference_frame,
            max_force_norm=direct_force_max_norm,
        )
        self._checkpoints = PoseArraySubscriber(
            self, on_path=self._ctrl.set_checkpoints, expected_frame=reference_frame
        )
        self._ctl_status = CtlStatusSubscriber(self)
        # When optimal allocation is ON, do not advertise unused /ctl/wrench;
        # when OFF, keep the ROS graph and /ctl/wrench -> JAXA fsm path untouched.
        self._fsm_pub = (
            None
            if optimal_alloc_enabled
            else WrenchPublisher(self, topic=JAXA_FSM_WRENCH_TOPIC)
        )
        self._total_pub = WrenchPublisher(self, topic=WRENCH_TOTAL_TOPIC)
        self._duty_pub = (
            FanDutyPublisher(self, active=True, topic=direct_fan_duty_topic)
            if optimal_alloc_enabled
            else None
        )
        if optimal_alloc_enabled:
            pub_count = self.count_publishers(self._direct_fan_duty_topic)
            if pub_count > 1:
                self.get_logger().warn(
                    "Multiple publishers detected on %s (count=%d): another node "
                    "(e.g. JAXA fsm) may conflict with direct optimal thrust allocation"
                    % (self._direct_fan_duty_topic, pub_count)
                )
        self._status_marker_pub = ControlStatusMarkerPublisher(
            self, reference_frame=reference_frame
        )
        self._last_status_marker_t = None
        self._last_status_marker_mode = None
        self._last_robot_pos = None
        self._sent = self._held = 0
        self._ctrl_step_ms_sum = 0.0
        self._ctrl_step_ms_max = 0.0
        self._ctrl_step_count = 0
        # Free drift: fans are cut (zero wrench) until released; nothing resumes control on its own.
        self._free_drift = False
        self.create_service(SetBool, "~/free_drift", self._on_free_drift)
        self._free_drift_pub = self.create_publisher(
            Bool,
            "~/free_drift_active",
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        self._free_drift_pub.publish(Bool(data=False))
        self._last_sent_t = None
        self._timer = self.create_timer(1.0 / POLL_RATE_HZ, self._on_timer)
        self._status_timer = self.create_timer(STATUS_LOG_PERIOD_S, self._on_status_log)
        p = cfg["pos_ctl"]
        out_topic = (
            direct_fan_duty_topic if optimal_alloc_enabled else JAXA_FSM_WRENCH_TOPIC
        )
        self.get_logger().info(
            "JaxaControlNode up: pos kp=%.4f ki=%.4f kd=%.4f, att kp=%.4f kd=%.4f, "
            "frames %s <- %s, publishing %s, optimal_alloc=%s, traj_env_proj=%s (rho=%.2f, torque_rho=%.2f, alloc_aware=%s), use_sim_time=%s"
            % (
                p["kp"],
                p["ki"],
                p["kd"],
                cfg["att_ctl"]["kp"],
                cfg["att_ctl"]["kd"],
                reference_frame,
                target_frame,
                out_topic,
                optimal_alloc_enabled,
                traj_env_proj,
                traj_env_rho,
                traj_env_torque_rho,
                traj_env_alloc_aware,
                self.get_parameter("use_sim_time").value,
            )
        )

    def _on_set_parameters(self, params) -> SetParametersResult:
        """Dynamically update trajectory envelope projection and optimal allocator weights."""
        new_proj = self._ctrl.trajectory_envelope_projection
        new_rho = self._ctrl.trajectory_envelope_rho
        new_torque_rho = self._ctrl.trajectory_envelope_torque_rho
        new_alloc_aware = self._ctrl.trajectory_envelope_allocator_aware
        opt_alloc = getattr(self, "_optimal_allocator", None)
        new_w_f = (
            opt_alloc.force_weight
            if opt_alloc is not None
            else getattr(self, "_optimal_force_weight", 1.0)
        )
        new_w_tau = (
            opt_alloc.torque_weight
            if opt_alloc is not None
            else getattr(self, "_optimal_torque_weight", 25.0)
        )
        new_reg_lambda = (
            opt_alloc.reg_lambda
            if opt_alloc is not None
            else getattr(self, "_optimal_reg_lambda", 1e-6)
        )
        new_so3_enabled = getattr(self, "_so3_attitude_enabled", DEFAULT_SO3_ATTITUDE_ENABLED)
        new_so3_max_torque = getattr(self, "_so3_max_torque", DEFAULT_SO3_MAX_TORQUE)
        new_delay_s = self._ctrl.delay_compensation_s
        changed = False
        alloc_aware_updated = False
        alloc_weights_changed = False
        so3_changed = False
        delay_changed = False

        def _parse_float(value) -> float:
            if isinstance(value, bool):
                return float("nan")
            try:
                return float(value)
            except (TypeError, ValueError):
                return float("nan")

        for p in params:
            if p.name in (OPTIMAL_ALLOC_ENABLED_PARAM, DIRECT_FAN_DUTY_TOPIC_PARAM):
                return SetParametersResult(
                    successful=False,
                    reason="%s is read-only and cannot be changed dynamically" % p.name,
                )
            if p.name == TRAJ_ENVELOPE_PROJ_PARAM:
                if not isinstance(p.value, bool):
                    return SetParametersResult(
                        successful=False,
                        reason="%s must be a bool (got %r)" % (p.name, p.value),
                    )
                new_proj = bool(p.value)
                changed = True
            elif p.name == TRAJ_ENVELOPE_RHO_PARAM:
                val = _parse_float(p.value)
                if not np.isfinite(val) or not (0.0 < val <= 1.0):
                    return SetParametersResult(
                        successful=False,
                        reason="%s must be finite and in (0, 1] (got %r)"
                        % (p.name, p.value),
                    )
                new_rho = val
                changed = True
            elif p.name == TRAJ_ENVELOPE_TORQUE_RHO_PARAM:
                val = _parse_float(p.value)
                if not np.isfinite(val) or not (0.0 <= val <= 1.0):
                    return SetParametersResult(
                        successful=False,
                        reason="%s must be finite and in [0, 1] (got %r)"
                        % (p.name, p.value),
                    )
                new_torque_rho = val
                changed = True
            elif p.name == TRAJ_ENVELOPE_ALLOC_AWARE_PARAM:
                if not isinstance(p.value, bool):
                    return SetParametersResult(
                        successful=False,
                        reason="%s must be a bool (got %r)" % (p.name, p.value),
                    )
                new_alloc_aware = bool(p.value)
                changed = True
                alloc_aware_updated = True
            elif p.name == OPTIMAL_ALLOC_FORCE_WEIGHT_PARAM:
                val = _parse_float(p.value)
                if not np.isfinite(val) or val <= 0.0:
                    return SetParametersResult(
                        successful=False,
                        reason="%s must be finite and > 0 (got %r)"
                        % (p.name, p.value),
                    )
                new_w_f = val
                alloc_weights_changed = True
            elif p.name == OPTIMAL_ALLOC_TORQUE_WEIGHT_PARAM:
                val = _parse_float(p.value)
                if not np.isfinite(val) or val <= 0.0:
                    return SetParametersResult(
                        successful=False,
                        reason="%s must be finite and > 0 (got %r)"
                        % (p.name, p.value),
                    )
                new_w_tau = val
                alloc_weights_changed = True
            elif p.name == OPTIMAL_ALLOC_REG_LAMBDA_PARAM:
                val = _parse_float(p.value)
                if not np.isfinite(val) or val < 0.0:
                    return SetParametersResult(
                        successful=False,
                        reason="%s must be finite and >= 0 (got %r)"
                        % (p.name, p.value),
                    )
                new_reg_lambda = val
                alloc_weights_changed = True
            elif p.name == SO3_ATTITUDE_ENABLED_PARAM:
                if not isinstance(p.value, bool):
                    return SetParametersResult(
                        successful=False,
                        reason="%s must be a bool (got %r)" % (p.name, p.value),
                    )
                new_so3_enabled = bool(p.value)
                so3_changed = True
            elif p.name == SO3_MAX_TORQUE_PARAM:
                val = _parse_float(p.value)
                if not np.isfinite(val) or val < 0.0:
                    return SetParametersResult(
                        successful=False,
                        reason="%s must be finite and >= 0 (got %r)"
                        % (p.name, p.value),
                    )
                new_so3_max_torque = val
                so3_changed = True
            elif p.name == DELAY_COMPENSATION_S_PARAM:
                val = _parse_float(p.value)
                if not np.isfinite(val) or not (0.0 <= val <= MAX_DELAY_COMPENSATION_S):
                    return SetParametersResult(
                        successful=False,
                        reason="%s must be finite and in [0.0, %.2f] (got %r)"
                        % (p.name, MAX_DELAY_COMPENSATION_S, p.value),
                    )
                new_delay_s = val
                delay_changed = True

        if changed:
            if new_torque_rho > 0.0 and new_torque_rho > new_rho:
                return SetParametersResult(
                    successful=False,
                    reason="%s (%.4f) must be <= %s (%.4f)"
                    % (
                        TRAJ_ENVELOPE_TORQUE_RHO_PARAM,
                        new_torque_rho,
                        TRAJ_ENVELOPE_RHO_PARAM,
                        new_rho,
                    ),
                )
        if alloc_weights_changed and opt_alloc is not None:
            try:
                opt_alloc.set_weights(
                    force_weight=new_w_f,
                    torque_weight=new_w_tau,
                    reg_lambda=new_reg_lambda,
                )
            except ValueError as exc:
                return SetParametersResult(successful=False, reason=str(exc))
        if alloc_weights_changed:
            self._optimal_force_weight = new_w_f
            self._optimal_torque_weight = new_w_tau
            self._optimal_reg_lambda = new_reg_lambda
            self.get_logger().info(
                "JaxaControlNode updated %s=%.4f, %s=%.4f, %s=%.6g"
                % (
                    OPTIMAL_ALLOC_FORCE_WEIGHT_PARAM,
                    new_w_f,
                    OPTIMAL_ALLOC_TORQUE_WEIGHT_PARAM,
                    new_w_tau,
                    OPTIMAL_ALLOC_REG_LAMBDA_PARAM,
                    new_reg_lambda,
                )
            )
        if changed:
            try:
                self._ctrl.set_trajectory_envelope_projection(
                    new_proj,
                    new_rho,
                    torque_rho=new_torque_rho,
                    allocator_aware=new_alloc_aware,
                )
            except ValueError as exc:
                return SetParametersResult(successful=False, reason=str(exc))
            if getattr(self, "_optimal_alloc_enabled", False) and alloc_aware_updated and new_alloc_aware:
                self.get_logger().warn(
                    "control.optimal_thrust_allocation_enabled=True with "
                    "trajectory_controller.trajectory_envelope_allocator_aware=True: "
                    "honoring explicit parameter, though Wp/Wm shrinkage is unnecessary "
                    "when the WLS-QP optimal thrust allocator is active"
                )
            self.get_logger().info(
                "JaxaControlNode updated %s=%s, %s=%.3f, %s=%.3f, %s=%s"
                % (
                    TRAJ_ENVELOPE_PROJ_PARAM,
                    new_proj,
                    TRAJ_ENVELOPE_RHO_PARAM,
                    new_rho,
                    TRAJ_ENVELOPE_TORQUE_RHO_PARAM,
                    new_torque_rho,
                    TRAJ_ENVELOPE_ALLOC_AWARE_PARAM,
                    new_alloc_aware,
                )
            )
        if so3_changed:
            so3_ctl = getattr(self, "_so3_att_ctl", None)
            jaxa_ctl = getattr(self, "_jaxa_att_ctl", None)
            if so3_ctl is not None:
                try:
                    so3_ctl.set_max_torque_norm(new_so3_max_torque)
                except ValueError as exc:
                    return SetParametersResult(successful=False, reason=str(exc))
                if new_so3_enabled:
                    self._ctrl.set_attitude_controller(so3_ctl)
                elif jaxa_ctl is not None:
                    self._ctrl.set_attitude_controller(jaxa_ctl)
            self._so3_attitude_enabled = new_so3_enabled
            self._so3_max_torque = new_so3_max_torque
            self.get_logger().info(
                "JaxaControlNode updated %s=%s, %s=%.5f"
                % (
                    SO3_ATTITUDE_ENABLED_PARAM,
                    new_so3_enabled,
                    SO3_MAX_TORQUE_PARAM,
                    new_so3_max_torque,
                )
            )
        if delay_changed:
            try:
                self._ctrl.set_delay_compensation(new_delay_s)
            except ValueError as exc:
                return SetParametersResult(successful=False, reason=str(exc))
            self.get_logger().info(
                "JaxaControlNode updated %s=%.4f"
                % (DELAY_COMPENSATION_S_PARAM, new_delay_s)
            )
        return SetParametersResult(successful=True)

    def _setpoint(self):
        sub = self._trajectory
        if not sub.ready:
            return None, None, None, None
        return (
            {
                "p_des": sub.p_des,
                "v_des": sub.v_des,
                "a_des": sub.a_des,
                "q_des": sub.q_des,
                "omega_des": sub.omega_des,
            },
            sub.last_received_t,
            sub.last_stamp,
            sub.last_stamp_ns,
        )

    def _on_free_drift(self, request, response):
        if request.data == self._free_drift:
            response.success, response.message = True, "unchanged"
            return response
        self._free_drift = request.data
        if self._free_drift:
            self._publish_zero_wrench()
            self.get_logger().warn("free drift ON: fans cut until released")
        else:
            self._ctrl.release()
            self._last_sent_t = None
            self.get_logger().info(
                "free drift OFF: control resumed, holding the current pose"
            )
        self._free_drift_pub.publish(Bool(data=self._free_drift))
        response.success = True
        response.message = "free drift %s" % ("on" if self._free_drift else "off")
        return response

    def _publish_zero_wrench(self) -> None:
        now = self.get_clock().now().nanoseconds * 1e-9
        self._total_pub.publish([0.0] * 3, [0.0] * 3)
        if self._ctl_status.jaxa_ctl_idle(now, JAXA_CTL_STATUS_TIMEOUT):
            if self._optimal_alloc_enabled and self._duty_pub is not None:
                self._duty_pub.set_duty_array([0.0] * self._duty_pub.fan_count)
            elif self._fsm_pub is not None:
                self._fsm_pub.publish([0.0] * 3, [0.0] * 3)
        self._last_sent_t = now

    def _publish_status_marker(self, now: float, mode: ControlMode, pose) -> None:
        if pose is not None:
            self._last_robot_pos = pose[0]
        if self._last_robot_pos is None:
            return
        if (
            mode != self._last_status_marker_mode
            or self._last_status_marker_t is None
            or (now - self._last_status_marker_t) >= STATUS_MARKER_PERIOD_S
        ):
            self._status_marker_pub.publish(mode, self._last_robot_pos)
            self._last_status_marker_mode = mode
            self._last_status_marker_t = now

    def _on_timer(self) -> None:
        now = self.get_clock().now().nanoseconds * 1e-9
        pose = self._tf.get_pose()
        if self._free_drift:
            self._publish_status_marker(now, ControlMode.FREE_DRIFT, pose)
            if self._last_sent_t is None or now - self._last_sent_t >= WRENCH_KEEPALIVE_S:
                self._publish_zero_wrench()
            return
        setpoint, setpoint_t, setpoint_stamp, setpoint_stamp_ns = self._setpoint()
        _t0 = time.perf_counter()
        force, torque = self._ctrl.step(
            now,
            pose,
            self._imu.gyro,
            setpoint,
            setpoint_t,
            setpoint_stamp=setpoint_stamp,
            setpoint_stamp_ns=setpoint_stamp_ns,
            direct_force=self._direct_force.force,
            direct_force_t=self._direct_force.last_received_t,
            direct_force_stamp=self._direct_force.last_stamp,
            direct_force_stamp_ns=self._direct_force.last_stamp_ns,
            free_drift=self._free_drift,
            imu_t=self._imu.last_received_t,
        )
        if self._ctrl.updated:
            _step_ms = (time.perf_counter() - _t0) * 1e3
            self._ctrl_step_ms_sum += _step_ms
            if _step_ms > self._ctrl_step_ms_max:
                self._ctrl_step_ms_max = _step_ms
            self._ctrl_step_count += 1
        self._publish_status_marker(now, self._ctrl.mode, pose)
        due = self._last_sent_t is None or now - self._last_sent_t >= WRENCH_KEEPALIVE_S
        if not (self._ctrl.updated or due):
            return
        self._total_pub.publish(force, torque)
        if self._ctl_status.jaxa_ctl_idle(now, JAXA_CTL_STATUS_TIMEOUT):
            if self._optimal_alloc_enabled and self._duty_pub is not None:
                alloc_res = self._ctrl.last_allocation
                duties = (
                    alloc_res.duty.tolist()
                    if alloc_res is not None
                    else [0.0] * self._duty_pub.fan_count
                )
                self._duty_pub.set_duty_array(duties)
            elif self._fsm_pub is not None:
                self._fsm_pub.publish(force, torque)
            self._last_sent_t = now
            self._sent += 1
        else:
            self._held += 1

    def _on_status_log(self) -> None:
        sent, held = self._sent, self._held
        self._sent = self._held = 0
        mode_name = "FREE_DRIFT" if self._free_drift else self._ctrl.mode.name
        status_text = "free_drift" if self._free_drift else self._ctrl.status
        proj_suffix = ""
        if self._ctrl.trajectory_envelope_projection:
            diag = self._ctrl.projection_diagnostics()
            proj_suffix = ", proj_rate=%.3f, env_p95=%.3f" % (
                diag["proj_rate"],
                diag["wrench_usage_p95"],
            )
        alloc_suffix = ""
        if self._optimal_alloc_enabled:
            adiag = self._ctrl.allocation_diagnostics()
            alloc_suffix = ", alloc_sat_rate=%.3f, alloc_power_l2=%.5f" % (
                adiag["alloc_sat_rate"],
                adiag["power_l2_mean"],
            )
        timing_suffix = ""
        c_cnt = self._ctrl_step_count
        c_sum, c_max = self._ctrl_step_ms_sum, self._ctrl_step_ms_max
        self._ctrl_step_ms_sum = self._ctrl_step_ms_max = 0.0
        self._ctrl_step_count = 0
        if c_cnt > 0:
            timing_suffix += ", ctrl_ms=%.2f/%.2f" % (c_sum / c_cnt, c_max)
        out_topic = (
            self._direct_fan_duty_topic
            if self._optimal_alloc_enabled
            else JAXA_FSM_WRENCH_TOPIC
        )
        msg = (
            "jaxa-control: mode=%s (%s), %s msgs=%d, held=%d, jaxa ctl status type=%s, "
            "imu=%s, v=[%s]%s%s%s"
            % (
                mode_name,
                status_text,
                out_topic,
                sent,
                held,
                self._ctl_status.type,
                "ok" if self._imu.ready else "WAITING",
                ", ".join("%.3f" % x for x in self._ctrl.velocity),
                proj_suffix,
                alloc_suffix,
                timing_suffix,
            )
        )
        if held:
            self.get_logger().warn(
                msg + "  <-- JAXA ctl_only not confirmed idle: not publishing"
            )
        else:
            self.get_logger().info(msg)

    def publish_zero(self) -> None:
        if self._optimal_alloc_enabled and self._duty_pub is not None:
            self._duty_pub.set_duty_array([0.0] * self._duty_pub.fan_count)
        elif self._fsm_pub is not None:
            self._fsm_pub.publish([0.0] * 3, [0.0] * 3)


def main(args=None) -> None:
    import sys

    try:
        lock_file = acquire_singleton_lock()  # noqa: F841
    except SingletonLockError as exc:
        print("jaxa_control: %s" % exc, file=sys.stderr)
        sys.exit(1)
    rclpy.init(args=args)
    node = JaxaControlNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        # fsm only reacts to new wrench messages, so stop the fans explicitly.
        if rclpy.ok():
            node.publish_zero()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
