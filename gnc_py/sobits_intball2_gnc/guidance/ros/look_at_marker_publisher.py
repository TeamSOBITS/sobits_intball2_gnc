#!/usr/bin/env python3
"""Look-at FOV frustum, target marker, and actual optical-axis RViz publisher.

Publishes a ``visualization_msgs/MarkerArray`` on ``/gnc/look_at_markers`` with:
- ``look_at_frustum``: camera FOV wireframe pyramid (``LINE_LIST``).
- ``look_at_target``: target sphere marker (``SPHERE``).
- ``look_at_los``: actual camera optical axis (``LINE_LIST``) extended to the
  target distance, so a gap between its tip and the target sphere is the pointing
  error. Color-coded by in-FOV / out-of-FOV / occluded status.

Publishes ``DELETEALL`` when ``look_at`` mode is inactive or a goal finishes.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from sobits_intball2_gnc.guidance.evaluation.look_at_metrics import (
    CAMERA_LINK_FORWARD_AXIS,
    DEFAULT_HALF_FOV_DEG,
    compute_pointing_error_deg,
)

LOOK_AT_MARKERS_TOPIC = "/gnc/look_at_markers"
LOOK_AT_FRUSTUM_NS = "look_at_frustum"
LOOK_AT_TARGET_NS = "look_at_target"
LOOK_AT_LOS_NS = "look_at_los"
DEFAULT_REFERENCE_FRAME = "iss_body"
DEFAULT_FRUSTUM_DEPTH_M = 0.8
DEFAULT_ASPECT_RATIO = 4.0 / 3.0

STATUS_IN_FOV = "in_fov"
STATUS_OUT_OF_FOV = "out_of_fov"
STATUS_OCCLUDED = "occluded"

STATUS_COLORS = {
    STATUS_IN_FOV: (0.10, 0.90, 0.25, 0.95),
    STATUS_OUT_OF_FOV: (1.00, 0.55, 0.00, 0.95),
    STATUS_OCCLUDED: (0.95, 0.15, 0.15, 0.95),
}
FRUSTUM_RGBA = (0.25, 0.80, 1.00, 0.75)


@dataclass(frozen=True)
class LookAtGeometry:
    """ROS-free geometry and status payload for look-at RViz visualization."""

    cam_pos: np.ndarray           # (3,)
    target_pos: np.ndarray        # (3,)
    axis_end: np.ndarray          # (3,) optical axis tip at the target distance
    frustum_segments: np.ndarray  # (8, 2, 3)
    pointing_error_deg: float
    in_fov: bool
    occluded: bool
    status: str
    los_rgba: Tuple[float, float, float, float]


def _orthonormal_camera_frame(forward_body: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return an orthonormal basis ``(fwd, right, up)`` in body frame."""
    fwd = np.asarray(forward_body, dtype=float).reshape(3)
    nrm = float(np.linalg.norm(fwd))
    if not np.isfinite(nrm) or nrm < 1e-9:
        fwd = np.array([1.0, 0.0, 0.0], dtype=float)
    else:
        fwd = fwd / nrm

    ref_up = np.array([0.0, 0.0, 1.0], dtype=float)
    if abs(float(np.dot(fwd, ref_up))) > 0.95:
        ref_up = np.array([0.0, 1.0, 0.0], dtype=float)
    right = np.cross(fwd, ref_up)
    right /= float(np.linalg.norm(right))
    up = np.cross(right, fwd)
    up /= float(np.linalg.norm(up))
    return fwd, right, up


def build_look_at_geometry(
    cam_pos: Sequence[float],
    cam_quat: Sequence[float],
    target_pos: Sequence[float],
    *,
    camera_forward_axis: Sequence[float] = CAMERA_LINK_FORWARD_AXIS,
    half_fov_deg: float = DEFAULT_HALF_FOV_DEG,
    frustum_depth_m: float = DEFAULT_FRUSTUM_DEPTH_M,
    aspect_ratio: float = DEFAULT_ASPECT_RATIO,
    occluded: Optional[bool] = None,
) -> Optional[LookAtGeometry]:
    """Compute camera frustum wireframe, pointing error, and LOS status."""
    p_cam = np.asarray(cam_pos, dtype=float).reshape(3)
    q_cam = np.asarray(cam_quat, dtype=float).reshape(4)
    p_tgt = np.asarray(target_pos, dtype=float).reshape(3)
    if not (
        np.all(np.isfinite(p_cam))
        and np.all(np.isfinite(q_cam))
        and np.all(np.isfinite(p_tgt))
    ):
        return None

    q_norm = float(np.linalg.norm(q_cam))
    if q_norm < 1e-12:
        return None
    q_unit = q_cam / q_norm
    rot = Rotation.from_quat(q_unit).as_matrix()

    fwd_b, right_b, up_b = _orthonormal_camera_frame(np.asarray(camera_forward_axis, dtype=float))
    fwd_w = rot @ fwd_b
    right_w = rot @ right_b
    up_w = rot @ up_b

    half_fov_rad = math.radians(max(1.0, min(85.0, float(half_fov_deg))))
    depth = max(0.05, float(frustum_depth_m))
    aspect = max(0.25, float(aspect_ratio))
    half_h = depth * math.tan(half_fov_rad)
    half_w = half_h * aspect

    far_center = p_cam + depth * fwd_w
    c_tl = far_center - half_w * right_w + half_h * up_w
    c_tr = far_center + half_w * right_w + half_h * up_w
    c_br = far_center + half_w * right_w - half_h * up_w
    c_bl = far_center - half_w * right_w - half_h * up_w

    frustum_segments = np.array(
        [
            [p_cam, c_tl],
            [p_cam, c_tr],
            [p_cam, c_br],
            [p_cam, c_bl],
            [c_tl, c_tr],
            [c_tr, c_br],
            [c_br, c_bl],
            [c_bl, c_tl],
        ],
        dtype=float,
    )

    err_deg = float(
        compute_pointing_error_deg(
            p_cam, q_unit, p_tgt, camera_forward_axis=camera_forward_axis
        )
    )
    in_fov = bool(math.isfinite(err_deg) and err_deg <= float(half_fov_deg))
    is_occluded = bool(occluded) if occluded is not None else False
    if is_occluded:
        status = STATUS_OCCLUDED
    elif in_fov:
        status = STATUS_IN_FOV
    else:
        status = STATUS_OUT_OF_FOV

    return LookAtGeometry(
        cam_pos=p_cam,
        target_pos=p_tgt,
        axis_end=p_cam + float(np.linalg.norm(p_tgt - p_cam)) * fwd_w,
        frustum_segments=frustum_segments,
        pointing_error_deg=err_deg,
        in_fov=in_fov,
        occluded=is_occluded,
        status=status,
        los_rgba=STATUS_COLORS[status],
    )


def build_look_at_delete_all_array(frame_id: str, stamp):
    """Build a ``MarkerArray`` containing a single ``DELETEALL`` marker."""
    from visualization_msgs.msg import Marker, MarkerArray

    array = MarkerArray()
    m = Marker()
    m.header.frame_id = frame_id
    m.header.stamp = stamp
    m.action = Marker.DELETEALL
    array.markers.append(m)
    return array


def build_look_at_marker_array(
    cam_pos: Sequence[float],
    cam_quat: Sequence[float],
    target_pos: Sequence[float],
    frame_id: str,
    stamp,
    *,
    camera_forward_axis: Sequence[float] = CAMERA_LINK_FORWARD_AXIS,
    half_fov_deg: float = DEFAULT_HALF_FOV_DEG,
    frustum_depth_m: float = DEFAULT_FRUSTUM_DEPTH_M,
    aspect_ratio: float = DEFAULT_ASPECT_RATIO,
    occluded: Optional[bool] = None,
    target_diameter: float = 0.10,
    line_width: float = 0.012,
):
    """Build a ``visualization_msgs/MarkerArray`` for frustum, target, and optical axis."""
    from geometry_msgs.msg import Point
    from visualization_msgs.msg import Marker, MarkerArray

    geom = build_look_at_geometry(
        cam_pos,
        cam_quat,
        target_pos,
        camera_forward_axis=camera_forward_axis,
        half_fov_deg=half_fov_deg,
        frustum_depth_m=frustum_depth_m,
        aspect_ratio=aspect_ratio,
        occluded=occluded,
    )
    if geom is None:
        return build_look_at_delete_all_array(frame_id, stamp)

    array = MarkerArray()

    # 1. Camera FOV frustum wireframe pyramid
    frustum = Marker()
    frustum.header.frame_id = frame_id
    frustum.header.stamp = stamp
    frustum.ns = LOOK_AT_FRUSTUM_NS
    frustum.id = 0
    frustum.type = Marker.LINE_LIST
    frustum.action = Marker.ADD
    frustum.scale.x = float(line_width)
    frustum.pose.orientation.w = 1.0
    frustum.color.r, frustum.color.g, frustum.color.b, frustum.color.a = FRUSTUM_RGBA
    for seg in geom.frustum_segments:
        for pt in seg:
            p = Point()
            p.x, p.y, p.z = float(pt[0]), float(pt[1]), float(pt[2])
            frustum.points.append(p)
    array.markers.append(frustum)

    # 2. Look-at target sphere
    target = Marker()
    target.header.frame_id = frame_id
    target.header.stamp = stamp
    target.ns = LOOK_AT_TARGET_NS
    target.id = 0
    target.type = Marker.SPHERE
    target.action = Marker.ADD
    target.scale.x = target.scale.y = target.scale.z = float(target_diameter)
    target.pose.position.x = float(geom.target_pos[0])
    target.pose.position.y = float(geom.target_pos[1])
    target.pose.position.z = float(geom.target_pos[2])
    target.pose.orientation.w = 1.0
    target.color.r, target.color.g, target.color.b, target.color.a = geom.los_rgba
    array.markers.append(target)

    # 3. Actual optical axis up to the target distance (color-coded by in-FOV / out-of-FOV / occluded)
    los = Marker()
    los.header.frame_id = frame_id
    los.header.stamp = stamp
    los.ns = LOOK_AT_LOS_NS
    los.id = 0
    los.type = Marker.LINE_LIST
    los.action = Marker.ADD
    los.scale.x = float(line_width) * 1.25
    los.pose.orientation.w = 1.0
    los.color.r, los.color.g, los.color.b, los.color.a = geom.los_rgba
    p0 = Point()
    p0.x, p0.y, p0.z = (
        float(geom.cam_pos[0]),
        float(geom.cam_pos[1]),
        float(geom.cam_pos[2]),
    )
    p1 = Point()
    p1.x, p1.y, p1.z = (
        float(geom.axis_end[0]),
        float(geom.axis_end[1]),
        float(geom.axis_end[2]),
    )
    los.points = [p0, p1]
    array.markers.append(los)

    return array


class LookAtMarkerPublisher:
    """Publish look-at frustum, target, and optical-axis markers on ``/gnc/look_at_markers``."""

    def __init__(
        self,
        node,
        topic: str = LOOK_AT_MARKERS_TOPIC,
        reference_frame: str = DEFAULT_REFERENCE_FRAME,
        *,
        half_fov_deg: float = DEFAULT_HALF_FOV_DEG,
        frustum_depth_m: float = DEFAULT_FRUSTUM_DEPTH_M,
        aspect_ratio: float = DEFAULT_ASPECT_RATIO,
    ) -> None:
        from visualization_msgs.msg import MarkerArray

        self._node = node
        self._frame = reference_frame
        self._half_fov_deg = float(half_fov_deg)
        self._frustum_depth_m = float(frustum_depth_m)
        self._aspect_ratio = float(aspect_ratio)
        self._pub = node.create_publisher(MarkerArray, topic, 1)
        node.get_logger().info(
            "[LookAtMarkerPublisher] publishing to %s (frame: %s)"
            % (topic, reference_frame)
        )

    def publish(
        self,
        cam_pos: Sequence[float],
        cam_quat: Sequence[float],
        target_pos: Optional[Sequence[float]],
        *,
        camera_forward_axis: Sequence[float] = CAMERA_LINK_FORWARD_AXIS,
        occluded: Optional[bool] = None,
    ) -> None:
        """Publish frustum, target, and optical-axis markers (or ``DELETEALL`` if target is None)."""
        stamp = self._node.get_clock().now().to_msg()
        if target_pos is None:
            self._pub.publish(build_look_at_delete_all_array(self._frame, stamp))
            return
        msg = build_look_at_marker_array(
            cam_pos,
            cam_quat,
            target_pos,
            self._frame,
            stamp,
            camera_forward_axis=camera_forward_axis,
            half_fov_deg=self._half_fov_deg,
            frustum_depth_m=self._frustum_depth_m,
            aspect_ratio=self._aspect_ratio,
            occluded=occluded,
        )
        self._pub.publish(msg)

    def clear(self) -> None:
        """Publish ``DELETEALL`` to clear look-at markers in RViz."""
        stamp = self._node.get_clock().now().to_msg()
        self._pub.publish(build_look_at_delete_all_array(self._frame, stamp))
