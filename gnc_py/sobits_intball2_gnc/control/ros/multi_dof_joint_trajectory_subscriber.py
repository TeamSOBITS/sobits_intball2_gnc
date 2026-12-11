#!/usr/bin/env python3
"""MultiDOFJointTrajectory subscriber for IntBall2 (`/gnc/trajectory_setpoint`).

ROS I/O wrapper (does not subclass Node): receives a single-point moving
target (``trajectory_msgs/MultiDOFJointTrajectory``, ``points[0]`` only,
expressed in the TF reference frame) from the Guidance node, and exposes the
latest ``p_des``/``v_des``/``a_des``/``q_des``/``omega_des``/``alpha_des``,
the message ``header.stamp`` (``last_stamp`` / ``last_stamp_ns``), and the ROS
clock receive time (``last_received_t``).

The array's ``frame_id`` is validated against the expected reference frame,
same policy as ``PoseArraySubscriber``: a message in the wrong frame is
discarded wholesale rather than silently followed to the wrong place.
"""
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from trajectory_msgs.msg import MultiDOFJointTrajectory

from sobits_intball2_gnc.control.ros.direct_force_subscriber import stamp_to_ns

TRAJECTORY_TOPIC = "/gnc/trajectory_setpoint"

# Default QoS for this package's streaming state topics: best-effort, small
# buffer of the latest samples.
DEFAULT_QOS = QoSProfile(
    depth=5,
    durability=DurabilityPolicy.VOLATILE,
    history=HistoryPolicy.KEEP_LAST,
    reliability=ReliabilityPolicy.BEST_EFFORT,
)


def frame_accepted(frame: str, expected_frame: str) -> bool:
    """True when a message's ``frame_id`` may be used.

    Pure predicate extracted out of the ROS callback so it is testable
    without starting rclpy. An empty ``expected_frame`` accepts anything;
    an empty incoming ``frame`` is also accepted. Any other mismatch is
    rejected -- same policy as ``PoseArraySubscriber``.
    """
    return not expected_frame or not frame or frame == expected_frame


class MultiDOFJointTrajectorySubscriber:
    """Subscribe to a single-point ``MultiDOFJointTrajectory`` setpoint.

    Args:
        node: The rclpy Node that owns this subscriber.
        topic: Trajectory setpoint topic name.
        expected_frame: Reference frame the setpoint must be expressed in. An
            empty ``frame_id`` is accepted as "unspecified"; any other
            mismatch rejects the whole message.
        qos_profile: QoS for the subscription (default: best-effort, see
            ``DEFAULT_QOS``).
    """

    def __init__(self, node: Node, topic: str = TRAJECTORY_TOPIC,
                 expected_frame: str = "",
                 qos_profile: QoSProfile = DEFAULT_QOS) -> None:
        self._node = node
        self._expected_frame = expected_frame
        self._p_des = None
        self._v_des = None
        self._a_des = None
        self._q_des = None
        self._omega_des = None
        self._alpha_des = None
        self._last_stamp = None       # msg.header.stamp [s], set on accept (None if unset/<=0)
        self._last_stamp_ns = None    # msg.header.stamp [ns], set on accept (None if unset/<=0)
        self._last_received_t = None  # node ROS clock [s], set on accept
        self._sub = node.create_subscription(
            MultiDOFJointTrajectory, topic, self._callback, qos_profile
        )
        node.get_logger().info(
            "[MultiDOFJointTrajectorySubscriber] subscribing %s (frame: %s)"
            % (topic, expected_frame or "<any>")
        )

    def _callback(self, msg: MultiDOFJointTrajectory) -> None:
        frame = msg.header.frame_id
        if not frame_accepted(frame, self._expected_frame):
            self._node.get_logger().warn(
                "[MultiDOFJointTrajectorySubscriber] discarding setpoint in "
                "frame '%s': expected '%s'" % (frame, self._expected_frame)
            )
            return
        if not msg.points:
            self._node.get_logger().warn(
                "[MultiDOFJointTrajectorySubscriber] discarding setpoint with "
                "no points"
            )
            return

        point = msg.points[0]
        transform = point.transforms[0]
        velocity = point.velocities[0]
        accel = point.accelerations[0]

        self._p_des = [transform.translation.x, transform.translation.y,
                        transform.translation.z]
        self._q_des = [transform.rotation.x, transform.rotation.y,
                        transform.rotation.z, transform.rotation.w]
        self._v_des = [velocity.linear.x, velocity.linear.y, velocity.linear.z]
        self._a_des = [accel.linear.x, accel.linear.y, accel.linear.z]
        self._omega_des = [velocity.angular.x, velocity.angular.y, velocity.angular.z]
        self._alpha_des = [accel.angular.x, accel.angular.y, accel.angular.z]
        stamp_ns = stamp_to_ns(msg.header.stamp)
        self._last_stamp_ns = stamp_ns
        self._last_stamp = None if stamp_ns is None else stamp_ns * 1e-9
        self._last_received_t = self._node.get_clock().now().nanoseconds * 1e-9

    @property
    def ready(self) -> bool:
        """True once at least one valid setpoint has been received."""
        return self._p_des is not None

    @property
    def p_des(self):
        """Latest desired position [x, y, z] (reference frame), or None."""
        return self._p_des

    @property
    def v_des(self):
        """Latest desired velocity [x, y, z] (reference frame), or None."""
        return self._v_des

    @property
    def a_des(self):
        """Latest desired acceleration [x, y, z] (reference frame), or None."""
        return self._a_des

    @property
    def q_des(self):
        """Latest desired orientation [x, y, z, w] (reference frame), or None."""
        return self._q_des

    @property
    def omega_des(self):
        """Latest desired angular velocity [x, y, z] in the ``q_des`` body
        frame, or None."""
        return self._omega_des

    @property
    def alpha_des(self):
        """Latest desired angular acceleration [x, y, z] in the ``q_des``
        body frame, or None."""
        return self._alpha_des

    @property
    def last_stamp(self):
        """``header.stamp`` [s] of the last accepted setpoint, or None if unset/non-positive."""
        return self._last_stamp

    @property
    def last_stamp_ns(self):
        """``header.stamp`` [ns] of the last accepted setpoint, or None if unset/non-positive."""
        return self._last_stamp_ns

    @property
    def last_received_t(self):
        """This node's ROS clock time of the last accepted setpoint, or None."""
        return self._last_received_t


def main(args=None) -> None:
    """Standalone manual test: report received trajectory setpoints.

    Run with ``ros2 run sobits_intball2_gnc multi_dof_joint_trajectory_subscriber [options]``.
    """
    import argparse
    import sys
    from rclpy.utilities import remove_ros_args

    argv = sys.argv if args is None else args
    parser = argparse.ArgumentParser(
        prog="multi_dof_joint_trajectory_subscriber",
        description="Manual test for MultiDOFJointTrajectorySubscriber: log "
                    "setpoints received on the trajectory topic.",
    )
    parser.add_argument("--topic", default=TRAJECTORY_TOPIC,
                        help="trajectory setpoint topic (default: %(default)s)")
    ns = parser.parse_args(remove_ros_args(args=argv)[1:])

    rclpy.init(args=argv)
    node = Node("multi_dof_joint_trajectory_subscriber_test")
    sub = MultiDOFJointTrajectorySubscriber(node, ns.topic)
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.5)
            if sub.ready:
                node.get_logger().info(
                    f"[MultiDOFJointTrajectorySubscriber] p_des={sub.p_des} "
                    f"v_des={sub.v_des} a_des={sub.a_des} q_des={sub.q_des}"
                )
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
