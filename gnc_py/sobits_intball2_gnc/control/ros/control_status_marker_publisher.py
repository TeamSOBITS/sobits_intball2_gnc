#!/usr/bin/env python3
"""Control mode TEXT_VIEW_FACING RViz marker publisher for IntBall2.

Publishes a ``visualization_msgs/Marker`` on ``/gnc/control_status_marker``
``0.25 m`` above the robot position showing the active control mode
(``FREE_DRIFT``, ``FAULT_STOP``, ``DIRECT_FORCE``, ``TRAJECTORY``, ``HOLD``),
color-coded by mode.
"""
from __future__ import annotations

from typing import Dict, Sequence, Tuple, Union

import numpy as np

from sobits_intball2_gnc.control.controllers.control_mode_manager import ControlMode

CONTROL_STATUS_MARKER_TOPIC = "/gnc/control_status_marker"
CONTROL_STATUS_MARKER_NS = "control_status"
DEFAULT_REFERENCE_FRAME = "iss_body"
CONTROL_STATUS_Z_OFFSET_M = 0.25
DEFAULT_TEXT_HEIGHT_M = 0.12

CONTROL_MODE_COLORS: Dict[ControlMode, Tuple[float, float, float, float]] = {
    ControlMode.FREE_DRIFT: (0.65, 0.70, 0.78, 0.95),
    ControlMode.FAULT_STOP: (1.00, 0.15, 0.15, 1.00),
    ControlMode.DIRECT_FORCE: (1.00, 0.55, 0.00, 1.00),
    ControlMode.TRAJECTORY: (0.15, 0.90, 0.30, 1.00),
    ControlMode.HOLD: (0.20, 0.75, 1.00, 0.95),
}


def resolve_control_mode(mode: Union[ControlMode, str]) -> ControlMode:
    """Resolve a ``ControlMode`` enum or string name to ``ControlMode``."""
    if isinstance(mode, ControlMode):
        return mode
    key = str(mode).strip().upper()
    if key in ControlMode.__members__:
        return ControlMode[key]
    for member in ControlMode:
        if member.value.upper() == key:
            return member
    raise ValueError(f"Unknown control mode: {mode!r}")


def build_control_status_marker(
    mode: Union[ControlMode, str],
    robot_pos: Sequence[float],
    frame_id: str,
    stamp,
    *,
    z_offset_m: float = CONTROL_STATUS_Z_OFFSET_M,
    text_height_m: float = DEFAULT_TEXT_HEIGHT_M,
):
    """Build a color-coded ``TEXT_VIEW_FACING`` marker above ``robot_pos``."""
    from visualization_msgs.msg import Marker

    resolved = resolve_control_mode(mode)
    pos = np.asarray(robot_pos, dtype=float).reshape(3)
    if not np.all(np.isfinite(pos)):
        raise ValueError("robot_pos must contain finite coordinates")

    marker = Marker()
    marker.header.frame_id = frame_id
    marker.header.stamp = stamp
    marker.ns = CONTROL_STATUS_MARKER_NS
    marker.id = 0
    marker.type = Marker.TEXT_VIEW_FACING
    marker.action = Marker.ADD
    marker.text = resolved.name
    marker.pose.position.x = float(pos[0])
    marker.pose.position.y = float(pos[1])
    marker.pose.position.z = float(pos[2]) + float(z_offset_m)
    marker.pose.orientation.w = 1.0
    marker.scale.z = float(text_height_m)
    rgba = CONTROL_MODE_COLORS[resolved]
    marker.color.r = float(rgba[0])
    marker.color.g = float(rgba[1])
    marker.color.b = float(rgba[2])
    marker.color.a = float(rgba[3])
    return marker


class ControlStatusMarkerPublisher:
    """Publish the active control mode label above the robot on ``/gnc/control_status_marker``."""

    def __init__(
        self,
        node,
        topic: str = CONTROL_STATUS_MARKER_TOPIC,
        reference_frame: str = DEFAULT_REFERENCE_FRAME,
        *,
        z_offset_m: float = CONTROL_STATUS_Z_OFFSET_M,
        text_height_m: float = DEFAULT_TEXT_HEIGHT_M,
    ) -> None:
        from visualization_msgs.msg import Marker

        self._node = node
        self._frame = reference_frame
        self._z_offset_m = float(z_offset_m)
        self._text_height_m = float(text_height_m)
        self._pub = node.create_publisher(Marker, topic, 1)
        node.get_logger().info(
            "[ControlStatusMarkerPublisher] publishing to %s (frame: %s)"
            % (topic, reference_frame)
        )

    def publish(self, mode: Union[ControlMode, str], robot_pos: Sequence[float]) -> None:
        """Publish the ``TEXT_VIEW_FACING`` mode marker above ``robot_pos``."""
        pos = np.asarray(robot_pos, dtype=float).reshape(-1)
        if pos.size != 3 or not np.all(np.isfinite(pos)):
            return
        stamp = self._node.get_clock().now().to_msg()
        marker = build_control_status_marker(
            mode,
            pos,
            self._frame,
            stamp,
            z_offset_m=self._z_offset_m,
            text_height_m=self._text_height_m,
        )
        self._pub.publish(marker)

    def clear(self) -> None:
        """Delete the control status marker in RViz."""
        from visualization_msgs.msg import Marker

        marker = Marker()
        marker.header.frame_id = self._frame
        marker.header.stamp = self._node.get_clock().now().to_msg()
        marker.ns = CONTROL_STATUS_MARKER_NS
        marker.id = 0
        marker.action = Marker.DELETE
        self._pub.publish(marker)
