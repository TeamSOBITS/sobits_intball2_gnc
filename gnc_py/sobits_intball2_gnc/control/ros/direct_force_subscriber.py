#!/usr/bin/env python3
"""DirectForce subscriber for IntBall2 (`/gnc/direct_force_cmd`, ``geometry_msgs/WrenchStamped``).

ROS I/O wrapper (does not subclass Node): receives translational force commands
expressed in ``iss_body`` for direct-force control mode (BEST_EFFORT, KEEP_LAST(1)).

Validation policy:
- ``header.frame_id`` must match ``expected_frame`` (default ``"iss_body"``).
- All 3 force components must be finite (no NaN/Inf).
- Force norm ``||f||`` must not exceed ``max_force_norm`` (default ``0.25`` N).

Invalid messages are discarded wholesale WITHOUT overwriting the previously
accepted ``force``, ``last_stamp``, ``last_stamp_ns``, or ``last_received_t`` so a
single transient outlier does not immediately force a mode transition; if no valid
sample arrives before the watchdog timeout (0.15 s), the control mode manager times
out cleanly.
"""
import math

import rclpy
from geometry_msgs.msg import WrenchStamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

DIRECT_FORCE_TOPIC = "/gnc/direct_force_cmd"
DEFAULT_EXPECTED_FRAME = "iss_body"
DEFAULT_MAX_FORCE_NORM = 0.25
_NS_PER_SEC = 1_000_000_000

DEFAULT_QOS = QoSProfile(
    depth=1,
    durability=DurabilityPolicy.VOLATILE,
    history=HistoryPolicy.KEEP_LAST,
    reliability=ReliabilityPolicy.BEST_EFFORT,
)


def stamp_to_ns(stamp):
    """Convert a ROS 2 ``builtin_interfaces/Time``-like object to positive integer nanoseconds.

    Unset (``sec == 0, nanosec == 0``) or negative timestamps return ``None``.
    """
    if stamp is None:
        return None
    ns = int(stamp.sec) * _NS_PER_SEC + int(stamp.nanosec)
    return ns if ns > 0 else None


def stamp_to_sec(stamp):
    """Convert a ROS 2 ``builtin_interfaces/Time``-like object to float seconds, or ``None`` if unset/non-positive."""
    ns = stamp_to_ns(stamp)
    return None if ns is None else ns * 1e-9


def validate_direct_force(
    frame_id: str,
    expected_frame: str,
    force_xyz,
    max_force_norm: float = DEFAULT_MAX_FORCE_NORM,
):
    """Pure validation predicate for a ``/gnc/direct_force_cmd`` sample.

    Returns ``(ok, reason)`` where ``reason`` is ``""`` when valid.
    """
    if expected_frame and frame_id != expected_frame:
        return False, "frame mismatch: got '%s', expected '%s'" % (frame_id, expected_frame)
    try:
        fx, fy, fz = float(force_xyz[0]), float(force_xyz[1]), float(force_xyz[2])
    except (TypeError, ValueError, IndexError):
        return False, "force must be a 3-element sequence"
    if not (math.isfinite(fx) and math.isfinite(fy) and math.isfinite(fz)):
        return False, "non-finite force component"
    norm = math.sqrt(fx * fx + fy * fy + fz * fz)
    if norm > float(max_force_norm):
        return False, "force norm %.4f N exceeds %.4f N" % (norm, float(max_force_norm))
    return True, ""


class DirectForceSubscriber:
    """Subscribe to ``/gnc/direct_force_cmd`` (``geometry_msgs/WrenchStamped``).

    Args:
        node: The rclpy Node that owns this subscriber.
        topic: Direct-force command topic name.
        expected_frame: Required ``header.frame_id`` (default ``"iss_body"``).
        max_force_norm: Maximum allowed Euclidean force norm [N] (default ``0.25``).
        qos_profile: QoS for the subscription (default: BEST_EFFORT / KEEP_LAST(1)).
    """

    def __init__(
        self,
        node: Node,
        topic: str = DIRECT_FORCE_TOPIC,
        expected_frame: str = DEFAULT_EXPECTED_FRAME,
        max_force_norm: float = DEFAULT_MAX_FORCE_NORM,
        qos_profile: QoSProfile = DEFAULT_QOS,
    ) -> None:
        self._node = node
        self._expected_frame = str(expected_frame)
        self._max_force_norm = float(max_force_norm)
        self._force = None
        self._last_stamp = None
        self._last_stamp_ns = None
        self._last_received_t = None
        self._invalid_count = 0
        self._sub = node.create_subscription(
            WrenchStamped, topic, self._callback, qos_profile
        )
        node.get_logger().info(
            "[DirectForceSubscriber] subscribing %s (frame: %s, max_norm: %.3f N)"
            % (topic, self._expected_frame or "<any>", self._max_force_norm)
        )

    def _callback(self, msg: WrenchStamped) -> None:
        f = [
            float(msg.wrench.force.x),
            float(msg.wrench.force.y),
            float(msg.wrench.force.z),
        ]
        ok, reason = validate_direct_force(
            msg.header.frame_id,
            self._expected_frame,
            f,
            max_force_norm=self._max_force_norm,
        )
        if not ok:
            self._invalid_count += 1
            self._node.get_logger().warn(
                "[DirectForceSubscriber] discarding invalid direct_force_cmd (%s)"
                % reason
            )
            return
        self._force = f
        stamp_ns = stamp_to_ns(msg.header.stamp)
        self._last_stamp_ns = stamp_ns
        self._last_stamp = None if stamp_ns is None else stamp_ns * 1e-9
        self._last_received_t = self._node.get_clock().now().nanoseconds * 1e-9

    @property
    def ready(self) -> bool:
        """True once at least one valid direct-force command has been received."""
        return self._force is not None

    @property
    def force(self):
        """Latest valid translational force [Fx, Fy, Fz] in ``iss_body`` [N], or None."""
        return self._force

    @property
    def last_stamp(self):
        """``header.stamp`` [s] of the last accepted command, or None if unset/non-positive."""
        return self._last_stamp

    @property
    def last_stamp_ns(self):
        """``header.stamp`` [ns] of the last accepted command, or None if unset/non-positive."""
        return self._last_stamp_ns

    @property
    def last_received_t(self):
        """This node's ROS clock time [s] when the last valid command arrived, or None."""
        return self._last_received_t

    @property
    def invalid_count(self) -> int:
        """Number of rejected invalid direct-force samples since startup."""
        return self._invalid_count


def main(args=None) -> None:
    """Standalone manual test: report received direct-force commands."""
    import argparse
    import sys
    from rclpy.utilities import remove_ros_args

    argv = sys.argv if args is None else args
    parser = argparse.ArgumentParser(
        prog="direct_force_subscriber",
        description="Manual test for DirectForceSubscriber.",
    )
    parser.add_argument("--topic", default=DIRECT_FORCE_TOPIC)
    ns = parser.parse_args(remove_ros_args(args=argv)[1:])

    rclpy.init(args=argv)
    node = Node("direct_force_subscriber_test")
    sub = DirectForceSubscriber(node, ns.topic)
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.5)
            if sub.ready:
                node.get_logger().info(
                    f"[DirectForceSubscriber] force={sub.force} "
                    f"stamp={sub.last_stamp} rx_t={sub.last_received_t}"
                )
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
