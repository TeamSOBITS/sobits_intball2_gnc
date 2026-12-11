#!/usr/bin/env python3
"""DirectForce publisher for IntBall2 (`/gnc/direct_force_cmd`).

ROS I/O wrapper (does not subclass Node): publishes a world-frame (``iss_body``)
translational force command (``geometry_msgs/WrenchStamped``) paired with
``/gnc/trajectory_setpoint`` for direct-force control mode.
"""
import math

from geometry_msgs.msg import WrenchStamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

DIRECT_FORCE_TOPIC = "/gnc/direct_force_cmd"
DEFAULT_REFERENCE_FRAME = "iss_body"

DEFAULT_QOS = QoSProfile(
    depth=1,
    durability=DurabilityPolicy.VOLATILE,
    history=HistoryPolicy.KEEP_LAST,
    reliability=ReliabilityPolicy.BEST_EFFORT,
)


class DirectForcePublisher:
    """Publish translational force commands on ``/gnc/direct_force_cmd``.

    Args:
        node: The rclpy Node that owns this publisher.
        topic: Direct-force command topic name (default ``/gnc/direct_force_cmd``).
        reference_frame: ``header.frame_id`` stamped on the message (default ``iss_body``).
        qos_profile: QoS for the publisher (default: ``BEST_EFFORT`` / ``KEEP_LAST(1)``).
    """

    def __init__(
        self,
        node: Node,
        topic: str = DIRECT_FORCE_TOPIC,
        reference_frame: str = DEFAULT_REFERENCE_FRAME,
        qos_profile: QoSProfile = DEFAULT_QOS,
    ) -> None:
        self._node = node
        self._reference_frame = str(reference_frame)
        self._pub = node.create_publisher(WrenchStamped, topic, qos_profile)
        node.get_logger().info(
            "[DirectForcePublisher] publishing to %s (frame: %s)"
            % (topic, self._reference_frame)
        )

    def publish(self, force_world, stamp=None) -> None:
        """Publish one translational force command ``[Fx, Fy, Fz]`` in ``reference_frame``.

        Args:
            force_world: 3-element translational force [N] in ``reference_frame``.
            stamp: Optional explicit ``builtin_interfaces/Time`` stamp so this message
                shares the exact same non-zero timestamp as ``/gnc/trajectory_setpoint``.
                When ``None``, uses ``node.get_clock().now().to_msg()``.
        """
        try:
            fx, fy, fz = float(force_world[0]), float(force_world[1]), float(force_world[2])
        except (TypeError, ValueError, IndexError):
            return
        if not (math.isfinite(fx) and math.isfinite(fy) and math.isfinite(fz)):
            return
        resolved_stamp = (
            self._node.get_clock().now().to_msg() if stamp is None else stamp
        )
        if getattr(resolved_stamp, "sec", 0) == 0 and getattr(resolved_stamp, "nanosec", 0) == 0:
            return

        msg = WrenchStamped()
        msg.header.frame_id = self._reference_frame
        msg.header.stamp = resolved_stamp
        msg.wrench.force.x = fx
        msg.wrench.force.y = fy
        msg.wrench.force.z = fz
        msg.wrench.torque.x = 0.0
        msg.wrench.torque.y = 0.0
        msg.wrench.torque.z = 0.0
        self._pub.publish(msg)
