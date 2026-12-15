#!/usr/bin/env python3
"""Marker publisher for IntBall2 (depth-seen occupied cells, `/guidance/depth_occupied`).

ROS I/O wrapper (does not subclass Node): publishes grid cell centres as one
``visualization_msgs/Marker`` ``CUBE_LIST``. Named after its message type, like
``marker_array_publisher.py``.

Performance & QoS notes (A1 / Pillar 3):
- Uses non-latched (volatile) QoS with ``depth=1``, so skipping publication when
  ``get_subscription_count() == 0`` is safe: any subscriber that connects later
  receives the next periodic update without missing latched state.
- Bounds the published cube count with deterministic stride downsampling
  (``max_points``) and batch-converts via NumPy ``tolist()`` so publishing even
  50k occupied cells stays well under 10 ms and cannot stall the Python GIL or
  starve the 50 Hz direct-force control loop.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

try:
    from geometry_msgs.msg import Point
    from std_msgs.msg import ColorRGBA
    from visualization_msgs.msg import Marker
except ImportError:  # pragma: no cover - allows pure-Python unit testing without ROS 2
    Point = None
    ColorRGBA = None
    Marker = None

DEPTH_OCCUPIED_TOPIC = "/guidance/depth_occupied"
DEFAULT_REFERENCE_FRAME = "iss_body"
DEFAULT_MAX_POINTS = 2000


def downsample_centers(
    centers,
    max_points: Optional[int] = DEFAULT_MAX_POINTS,
) -> np.ndarray:
    """Return an ``(M, 3)`` float64 array of cell centres bounded by ``max_points``.

    Uses a deterministic stride ``ceil(N / max_points)`` when ``N > max_points``
    so O(N) Python-object allocation is avoided on dense 30k-50k cell grids.
    """
    if max_points is not None and int(max_points) <= 0:
        raise ValueError("max_points must be positive or None")
    pts = np.asarray(centers, dtype=float)
    if pts.size == 0:
        return np.zeros((0, 3), dtype=float)
    pts = pts.reshape(-1, 3)
    if max_points is not None and len(pts) > int(max_points):
        stride = int(math.ceil(len(pts) / float(int(max_points))))
        pts = pts[::stride]
    return pts


class MarkerPublisher:
    """Publish cell centres ``(N, 3)`` as cubes of edge ``cell_size``.

    Args:
        node: The rclpy Node that owns this publisher.
        cell_size: Cube edge [m] (the grid resolution).
        topic: Marker topic name.
        reference_frame: ``frame_id`` stamped on the marker.
        rgba: Cube color.
        max_points: Maximum number of cubes published per Marker message via
            stride downsampling (``None`` disables downsampling).
    """

    def __init__(
        self,
        node,
        cell_size: float,
        topic: str = DEPTH_OCCUPIED_TOPIC,
        reference_frame: str = DEFAULT_REFERENCE_FRAME,
        rgba=(0.1, 0.6, 1.0, 0.6),
        max_points: Optional[int] = DEFAULT_MAX_POINTS,
    ) -> None:
        if max_points is not None and int(max_points) <= 0:
            raise ValueError("max_points must be positive or None")
        self._node = node
        self._cell_size = float(cell_size)
        self._reference_frame = reference_frame
        self._max_points = None if max_points is None else int(max_points)
        self._color = ColorRGBA(
            r=float(rgba[0]), g=float(rgba[1]), b=float(rgba[2]), a=float(rgba[3])
        )
        # Non-latched (volatile) QoS depth=1: skipping when subscription_count == 0
        # does not drop latched state for future subscribers.
        self._pub = node.create_publisher(Marker, topic, 1)

    def has_subscribers(self) -> bool:
        """Return True if at least one subscriber is listening on this topic."""
        count_fn = getattr(self._pub, "get_subscription_count", None)
        if callable(count_fn):
            return int(count_fn()) > 0
        return True

    def publish(self, centers) -> bool:
        """Publish ``centers`` as a ``CUBE_LIST`` Marker.

        Returns ``False`` without touching ``centers`` or constructing ROS
        messages when ``get_subscription_count() == 0``.
        """
        if not self.has_subscribers():
            return False
        pts = downsample_centers(centers, max_points=self._max_points)
        marker = Marker()
        marker.header.frame_id = self._reference_frame
        marker.header.stamp = self._node.get_clock().now().to_msg()
        marker.ns = "depth_occupied"
        marker.type = Marker.CUBE_LIST
        marker.action = Marker.ADD
        marker.pose.orientation.w = 1.0
        marker.scale.x = marker.scale.y = marker.scale.z = self._cell_size
        marker.color = self._color
        marker.points = [Point(x=x, y=y, z=z) for x, y, z in pts.tolist()]
        self._pub.publish(marker)
        return True
