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
import rclpy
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
from sobits_intball2_gnc.control.ros.direct_force_subscriber import (
    DEFAULT_MAX_FORCE_NORM,
    DirectForceSubscriber,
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
from sobits_intball2_gnc.control.utils.control_mode_manager import (
    ControlMode,
    DEFAULT_DIRECT_FORCE_TIMEOUT,
    DEFAULT_STAMP_TOLERANCE,
)
from sobits_intball2_gnc.control.utils.jaxa_control_params import (
    make_attitude_controller,
    make_position_controller,
    unflatten,
)
from sobits_intball2_gnc.control.utils.tracking_controller import (
    DEFAULT_HOLD_LATCH_SPEED,
    DEFAULT_VEL_FILTER_ALPHA,
    JaxaTrackingController,
)
from sobits_intball2_gnc.control.utils.singleton_lock import (
    SingletonLockError,
    acquire_singleton_lock,
)
from sobits_intball2_gnc.control.utils.thrust_allocator import ThrustAllocator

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

        alloc = ThrustAllocator.from_node(self)
        envelope = wrench_envelope_halfspaces(alloc.A, alloc.fj_max)

        self._ctrl = JaxaTrackingController(
            make_position_controller(cfg),
            make_attitude_controller(cfg),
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
        )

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
        self._fsm_pub = WrenchPublisher(self, topic=JAXA_FSM_WRENCH_TOPIC)
        self._total_pub = WrenchPublisher(self, topic=WRENCH_TOTAL_TOPIC)
        self._status_marker_pub = ControlStatusMarkerPublisher(
            self, reference_frame=reference_frame
        )
        self._last_status_marker_t = None
        self._last_status_marker_mode = None
        self._last_robot_pos = None
        self._sent = self._held = 0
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
        self.get_logger().info(
            "JaxaControlNode up: pos kp=%.4f ki=%.4f kd=%.4f, att kp=%.4f kd=%.4f, "
            "frames %s <- %s, publishing %s, use_sim_time=%s"
            % (
                p["kp"],
                p["ki"],
                p["kd"],
                cfg["att_ctl"]["kp"],
                cfg["att_ctl"]["kd"],
                reference_frame,
                target_frame,
                JAXA_FSM_WRENCH_TOPIC,
                self.get_parameter("use_sim_time").value,
            )
        )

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
        self._publish_status_marker(now, self._ctrl.mode, pose)
        due = self._last_sent_t is None or now - self._last_sent_t >= WRENCH_KEEPALIVE_S
        if not (self._ctrl.updated or due):
            return
        self._total_pub.publish(force, torque)
        if self._ctl_status.jaxa_ctl_idle(now, JAXA_CTL_STATUS_TIMEOUT):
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
        msg = (
            "jaxa-control: mode=%s (%s), %s msgs=%d, held=%d, jaxa ctl status type=%s, "
            "imu=%s, v=[%s]"
            % (
                mode_name,
                status_text,
                JAXA_FSM_WRENCH_TOPIC,
                sent,
                held,
                self._ctl_status.type,
                "ok" if self._imu.ready else "WAITING",
                ", ".join("%.3f" % x for x in self._ctrl.velocity),
            )
        )
        if held:
            self.get_logger().warn(
                msg + "  <-- JAXA ctl_only not confirmed idle: not publishing"
            )
        else:
            self.get_logger().info(msg)

    def publish_zero(self) -> None:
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
