#!/usr/bin/env python3
"""RViz Marker publisher for SafetyGatekeeper auxiliary trajectories (``pi_stop``).

Publishes a ``visualization_msgs/msg/Marker`` (``LINE_STRIP``) on
``/guidance/backup_trajectory`` color-coded by the active Gatekeeper FSM state:
- ``BACKUP_STOP``: red ``(1.0, 0.15, 0.15, 0.95)``

Publishes ``Marker.DELETEALL`` once when cleared (returning to ``NOMINAL`` or
at goal completion/cancellation), and tracks ``_cleared`` state to avoid
redundant publishes while already cleared or when Gatekeeper is disabled.
"""
from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np

BACKUP_TRAJECTORY_TOPIC = "/guidance/backup_trajectory"
BACKUP_TRAJECTORY_NS = "backup_trajectory"
DEFAULT_REFERENCE_FRAME = "iss_body"
DEFAULT_LINE_WIDTH = 0.03
DEFAULT_NUM_SAMPLES = 25
DEFAULT_MARKER_LIFETIME_S = 1.0
DEFAULT_EMERGENCY_SPHERE_DIAMETER = 0.24

BACKUP_STOP_RGBA: Tuple[float, float, float, float] = (1.0, 0.15, 0.15, 0.95)
EMERGENCY_BRAKE_RGBA: Tuple[float, float, float, float] = (1.0, 0.0, 1.0, 0.95)

STATE_COLORS: dict[str, Tuple[float, float, float, float]] = {
    "BACKUP_STOP": BACKUP_STOP_RGBA,
    "EMERGENCY_BRAKE": EMERGENCY_BRAKE_RGBA,
}


def _state_key(state: Any) -> str:
    if state is None:
        return ""
    return str(state.value if hasattr(state, "value") else state)


def sample_trajectory_positions(
    trajectory: Any,
    num_samples: int = DEFAULT_NUM_SAMPLES,
) -> Optional[np.ndarray]:
    """Sample ``(N, 3)`` positions along ``trajectory`` for RViz ``LINE_STRIP``."""
    if trajectory is None:
        return None
    n = max(2, int(num_samples))

    pts: Any = None
    sample_positions_fn = getattr(trajectory, "sample_positions", None)
    duration = getattr(trajectory, "duration", None)

    if duration is not None and np.isfinite(duration) and float(duration) > 0.0:
        times = np.linspace(0.0, float(duration), n)
        sample_many_fn = getattr(trajectory, "sample_many", None)
        if callable(sample_many_fn):
            sampled = sample_many_fn(times)
            pts = sampled[0] if isinstance(sampled, tuple) else sampled
        elif callable(getattr(trajectory, "sample", None)):
            pts = [trajectory.sample(float(t))[0] for t in times]
        elif callable(sample_positions_fn):
            pts = sample_positions_fn()
    elif callable(sample_positions_fn):
        pts = sample_positions_fn()

    if pts is None:
        return None
    arr = np.asarray(pts, dtype=float)
    if arr.size == 0:
        return None
    arr = arr.reshape(-1, 3)
    if arr.shape[0] < 2 or not np.all(np.isfinite(arr)):
        return None
    return arr


def build_backup_trajectory_delete_all_marker(frame_id: str, stamp):
    """Build a ``visualization_msgs/Marker`` with ``DELETEALL`` action."""
    from visualization_msgs.msg import Marker

    marker = Marker()
    marker.header.frame_id = frame_id
    marker.header.stamp = stamp
    marker.ns = BACKUP_TRAJECTORY_NS
    marker.id = 0
    marker.action = Marker.DELETEALL
    return marker


def build_backup_trajectory_marker(
    trajectory: Any,
    state: Any,
    frame_id: str,
    stamp,
    *,
    num_samples: int = DEFAULT_NUM_SAMPLES,
    line_width: float = DEFAULT_LINE_WIDTH,
    lifetime_s: float = DEFAULT_MARKER_LIFETIME_S,
):
    """Build a ``LINE_STRIP`` Marker for ``trajectory`` in ``state``, or ``None``."""
    from types import SimpleNamespace

    try:
        from builtin_interfaces.msg import Duration
    except ImportError:
        Duration = None
    from geometry_msgs.msg import Point
    from visualization_msgs.msg import Marker

    rgba = STATE_COLORS.get(_state_key(state))
    if rgba is None:
        return None
    pts = sample_trajectory_positions(trajectory, num_samples=num_samples)
    if pts is None:
        return None

    marker = Marker()
    marker.header.frame_id = frame_id
    marker.header.stamp = stamp
    marker.ns = BACKUP_TRAJECTORY_NS
    marker.id = 0
    marker.type = Marker.LINE_STRIP
    marker.action = Marker.ADD
    marker.pose.orientation.w = 1.0
    marker.scale.x = float(line_width)
    marker.color.r, marker.color.g, marker.color.b, marker.color.a = rgba
    marker.points = [Point(x=float(x), y=float(y), z=float(z)) for x, y, z in pts.tolist()]
    lt = max(0.0, float(lifetime_s))
    sec = int(lt)
    nanosec = int(round((lt - sec) * 1e9))
    if nanosec >= 1_000_000_000:
        sec += 1
        nanosec -= 1_000_000_000
    marker.lifetime = (
        Duration(sec=sec, nanosec=nanosec)
        if Duration is not None
        else SimpleNamespace(sec=sec, nanosec=nanosec)
    )
    return marker


def build_emergency_brake_marker(
    position: Any,
    frame_id: str,
    stamp,
    *,
    diameter: float = DEFAULT_EMERGENCY_SPHERE_DIAMETER,
    lifetime_s: float = DEFAULT_MARKER_LIFETIME_S,
):
    """Build a magenta ``SPHERE`` Marker at ``position`` for ``EMERGENCY_BRAKE``."""
    from types import SimpleNamespace

    try:
        from builtin_interfaces.msg import Duration
    except ImportError:
        Duration = None
    from visualization_msgs.msg import Marker

    if position is None:
        return None
    pos = np.asarray(position, dtype=float).reshape(-1)
    if pos.size != 3 or not np.all(np.isfinite(pos)):
        return None

    marker = Marker()
    marker.header.frame_id = frame_id
    marker.header.stamp = stamp
    marker.ns = BACKUP_TRAJECTORY_NS
    marker.id = 0
    marker.type = Marker.SPHERE
    marker.action = Marker.ADD
    marker.pose.position.x = float(pos[0])
    marker.pose.position.y = float(pos[1])
    marker.pose.position.z = float(pos[2])
    marker.pose.orientation.w = 1.0
    d = max(0.01, float(diameter))
    marker.scale.x = d
    marker.scale.y = d
    marker.scale.z = d
    marker.color.r, marker.color.g, marker.color.b, marker.color.a = EMERGENCY_BRAKE_RGBA
    lt = max(0.0, float(lifetime_s))
    sec = int(lt)
    nanosec = int(round((lt - sec) * 1e9))
    if nanosec >= 1_000_000_000:
        sec += 1
        nanosec -= 1_000_000_000
    marker.lifetime = (
        Duration(sec=sec, nanosec=nanosec)
        if Duration is not None
        else SimpleNamespace(sec=sec, nanosec=nanosec)
    )
    return marker


class BackupTrajectoryMarkerPublisher:
    """Publish Gatekeeper auxiliary trajectory on ``/guidance/backup_trajectory``."""

    def __init__(
        self,
        node,
        topic: str = BACKUP_TRAJECTORY_TOPIC,
        reference_frame: str = DEFAULT_REFERENCE_FRAME,
        *,
        num_samples: int = DEFAULT_NUM_SAMPLES,
        line_width: float = DEFAULT_LINE_WIDTH,
    ) -> None:
        from visualization_msgs.msg import Marker

        self._node = node
        self._frame = reference_frame
        self._num_samples = max(2, int(num_samples))
        self._line_width = float(line_width)
        self._pub = node.create_publisher(Marker, topic, 1)
        # Starts cleared so disabled Gatekeeper / NOMINAL runs emit zero messages.
        self._cleared = True

    def publish(self, trajectory: Any, state: Any, *, position: Optional[Any] = None) -> bool:
        """Publish auxiliary trajectory or ``EMERGENCY_BRAKE`` sphere marker, or clear once."""
        if _state_key(state) == "EMERGENCY_BRAKE":
            if position is None:
                return self.clear()
            stamp = self._node.get_clock().now().to_msg()
            marker = build_emergency_brake_marker(position, self._frame, stamp)
            if marker is None:
                return self.clear()
            self._pub.publish(marker)
            self._cleared = False
            return True
        if trajectory is None:
            return self.clear()
        stamp = self._node.get_clock().now().to_msg()
        marker = build_backup_trajectory_marker(
            trajectory,
            state,
            self._frame,
            stamp,
            num_samples=self._num_samples,
            line_width=self._line_width,
        )
        if marker is None:
            return self.clear()
        self._pub.publish(marker)
        self._cleared = False
        return True

    def clear(self) -> bool:
        """Publish ``DELETEALL`` once if a marker was previously published."""
        if self._cleared:
            return False
        stamp = self._node.get_clock().now().to_msg()
        self._pub.publish(build_backup_trajectory_delete_all_marker(self._frame, stamp))
        self._cleared = True
        return True
