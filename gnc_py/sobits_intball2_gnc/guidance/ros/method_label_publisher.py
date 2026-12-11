#!/usr/bin/env python3
"""Screen-fixed text overlay (top-left of RViz) showing the guidance method and speed.

ROS I/O wrapper (does not subclass Node). Needs the optional
``rviz_2d_overlay_msgs`` package; without it ``publish`` does nothing.
"""
from rclpy.node import Node

try:
    from rviz_2d_overlay_msgs.msg import OverlayText
except ImportError:  # optional: apt install ros-humble-rviz-2d-overlay-plugins
    OverlayText = None


VALUE_COLOR = "rgb(0, 190, 255)"
LEFT_COLUMN_CHARS = 24
NBSP = "&nbsp;"


def format_rows(rows, left_chars: int = LEFT_COLUMN_CHARS) -> str:
    """Render rows of ``((label, value), (label, value))`` cells as rich text.

    The overlay draws rich text, so line breaks are ``<br>`` and padding is
    ``&nbsp;``; values get their own color, labels keep the overlay color.
    """

    def cell(label: str, value: str) -> str:
        return "%s %s" % (label, '<span style="color: %s">%s</span>' % (VALUE_COLOR, value))

    lines = []
    for left, right in rows:
        pad = max(1, left_chars - len(left[0]) - 1 - len(left[1]))
        lines.append(cell(*left) + NBSP * pad + cell(*right))
    return "<br>".join(lines)


class MethodLabelPublisher:
    """White labels with colored values on a translucent dark box, top-left of RViz."""

    def __init__(self, node: Node, topic: str, text_size: float = 14.0) -> None:
        self._text_size = float(text_size)
        self._pub = None
        if OverlayText is None:
            node.get_logger().info(
                "[MethodLabelPublisher] rviz_2d_overlay_msgs not installed; label disabled")
            return
        self._pub = node.create_publisher(OverlayText, topic, 1)

    def publish(self, rows) -> None:
        if self._pub is None:
            return
        m = OverlayText()
        m.action = OverlayText.ADD
        m.width = 760
        m.height = 100
        m.horizontal_distance = 10
        m.vertical_distance = 10
        m.horizontal_alignment = OverlayText.LEFT
        m.vertical_alignment = OverlayText.TOP
        m.bg_color.r, m.bg_color.g, m.bg_color.b, m.bg_color.a = 0.0, 0.0, 0.0, 0.55
        m.fg_color.r, m.fg_color.g, m.fg_color.b, m.fg_color.a = 1.0, 1.0, 1.0, 1.0
        m.line_width = 2
        m.text_size = self._text_size
        m.font = "DejaVu Sans Mono"
        m.text = format_rows(rows)
        self._pub.publish(m)
