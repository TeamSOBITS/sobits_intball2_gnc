#!/usr/bin/env python3
"""Planner-agnostic Safe Flight Corridor (SFC) MarkerArray publisher for RViz.

Converts halfspace polyhedra ``{(A_k, b_k)}`` (``A_k @ x <= b_k``) into wireframe
edges (``LINE_LIST`` in namespace ``sfc_edges``) and translucent faces
(``TRIANGLE_LIST`` in namespace ``sfc_faces``) on ``/gnc/sfc_markers``.

Pure NumPy/SciPy geometry helpers (:func:`halfspaces_to_polyhedron_mesh`) are
kept separate from ROS message construction so they can be unit-tested directly
and never crash on degenerate, empty, or unbounded polyhedra.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, HalfspaceIntersection

SFC_MARKERS_TOPIC = "/gnc/sfc_markers"
DEFAULT_MIN_PERIOD_S = 1.0
SFC_EDGES_NS = "sfc_edges"
SFC_FACES_NS = "sfc_faces"
DEFAULT_REFERENCE_FRAME = "iss_body"
DEFAULT_EDGE_WIDTH = 0.015
DEFAULT_EDGE_RGBA = (0.0, 0.85, 0.75, 0.85)
DEFAULT_FACE_RGBA = (0.0, 0.85, 0.75, 0.15)

_NORM_EPS = 1e-9
_CHEBY_MIN_RADIUS = 1e-6
_CHEBY_MAX_RADIUS = 1e4
_COPLANAR_DOT_THRESH = 1.0 - 1e-3


@dataclass(frozen=True)
class PolyhedronMesh:
    """Extracted wireframe edges and triangulated faces of a bounded 3D polyhedron."""

    vertices: np.ndarray   # (V, 3) float64
    edges: np.ndarray      # (E, 2, 3) float64 endpoint pairs
    triangles: np.ndarray  # (T, 3, 3) float64 triangle vertex triples


def _find_chebyshev_center(A_norm: np.ndarray, b_norm: np.ndarray) -> Optional[np.ndarray]:
    """Find a strictly interior point of ``A_norm @ x <= b_norm`` via Chebyshev LP.

    Returns ``None`` if the polyhedron is empty, degenerate (zero volume), or unbounded.
    """
    m = A_norm.shape[0]
    # Variables: [x, y, z, r] minimizing -r subject to A_norm @ x + r <= b_norm.
    c = np.array([0.0, 0.0, 0.0, -1.0], dtype=float)
    A_ub = np.hstack([A_norm, np.ones((m, 1), dtype=float)])
    bounds = [
        (-_CHEBY_MAX_RADIUS, _CHEBY_MAX_RADIUS),
        (-_CHEBY_MAX_RADIUS, _CHEBY_MAX_RADIUS),
        (-_CHEBY_MAX_RADIUS, _CHEBY_MAX_RADIUS),
        (0.0, _CHEBY_MAX_RADIUS),
    ]
    try:
        res = linprog(c, A_ub=A_ub, b_ub=b_norm, bounds=bounds, method="highs")
    except Exception:  # noqa: BLE001
        return None
    if not res.success or res.x is None or not np.all(np.isfinite(res.x)):
        return None
    radius = float(res.x[3])
    if radius <= _CHEBY_MIN_RADIUS or radius >= 0.5 * _CHEBY_MAX_RADIUS:
        return None
    center = np.asarray(res.x[:3], dtype=float)
    # Double-check strict feasibility.
    if float(np.max(A_norm @ center - b_norm)) >= -1e-9:
        return None
    return center


def halfspaces_to_polyhedron_mesh(
    A: np.ndarray,
    b: np.ndarray,
    *,
    max_coord_abs: float = 1e4,
) -> Optional[PolyhedronMesh]:
    """Convert a 3D halfspace polyhedron ``A @ x <= b`` to edges and triangles.

    Safely returns ``None`` for invalid, empty, degenerate, or unbounded polyhedra.
    """
    try:
        A_arr = np.asarray(A, dtype=float)
        b_arr = np.asarray(b, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return None

    if A_arr.ndim != 2 or A_arr.shape[1] != 3 or A_arr.shape[0] != b_arr.shape[0]:
        return None
    if A_arr.shape[0] < 4:
        return None
    if not (np.all(np.isfinite(A_arr)) and np.all(np.isfinite(b_arr))):
        return None

    norms = np.linalg.norm(A_arr, axis=1)
    valid_rows = norms > _NORM_EPS
    if int(np.sum(valid_rows)) < 4:
        return None
    A_norm = A_arr[valid_rows] / norms[valid_rows, None]
    b_norm = b_arr[valid_rows] / norms[valid_rows]

    interior = _find_chebyshev_center(A_norm, b_norm)
    if interior is None:
        return None

    # scipy HalfspaceIntersection expects [A, c] representing A @ x + c <= 0, so c = -b.
    halfspaces = np.hstack([A_norm, -b_norm[:, None]])
    try:
        hs = HalfspaceIntersection(halfspaces, interior)
        raw_verts = np.asarray(hs.intersections, dtype=float)
    except Exception:  # noqa: BLE001
        return None

    if raw_verts.ndim != 2 or raw_verts.shape[1] != 3 or raw_verts.shape[0] < 4:
        return None
    if not np.all(np.isfinite(raw_verts)):
        return None
    if float(np.max(np.abs(raw_verts))) > float(max_coord_abs):
        return None

    # Deduplicate near-identical vertices to stabilize ConvexHull.
    rounded = np.round(raw_verts, decimals=6)
    _, unique_idx = np.unique(rounded, axis=0, return_index=True)
    verts = raw_verts[np.sort(unique_idx)]
    if verts.shape[0] < 4:
        return None

    try:
        hull = ConvexHull(verts)
    except Exception:  # noqa: BLE001
        return None

    simplices = np.asarray(hull.simplices, dtype=int)
    equations = np.asarray(hull.equations, dtype=float)
    if simplices.shape[0] < 4:
        return None

    # Orient triangle vertices consistently outward using hull.equations normals.
    triangles_list: List[np.ndarray] = []
    edge_faces: Dict[Tuple[int, int], List[int]] = {}
    for fi, tri in enumerate(simplices):
        v0, v1, v2 = verts[tri[0]], verts[tri[1]], verts[tri[2]]
        n_tri = np.cross(v1 - v0, v2 - v0)
        if float(np.dot(n_tri, equations[fi, :3])) < 0.0:
            triangles_list.append(np.array([v0, v2, v1], dtype=float))
        else:
            triangles_list.append(np.array([v0, v1, v2], dtype=float))
        for a_idx, b_idx in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            key = (a_idx, b_idx) if a_idx < b_idx else (b_idx, a_idx)
            edge_faces.setdefault(key, []).append(fi)

    # Keep only true polyhedron edges (skip coplanar diagonals on polygonal faces).
    edges_list: List[np.ndarray] = []
    for (u, v), face_ids in edge_faces.items():
        if len(face_ids) == 1:
            keep = True
        else:
            n0 = equations[face_ids[0], :3]
            keep = any(
                float(np.dot(n0, equations[fj, :3])) < _COPLANAR_DOT_THRESH
                for fj in face_ids[1:]
            )
        if keep:
            edges_list.append(np.array([verts[u], verts[v]], dtype=float))

    edges_arr = (
        np.asarray(edges_list, dtype=float)
        if edges_list
        else np.empty((0, 2, 3), dtype=float)
    )
    triangles_arr = np.asarray(triangles_list, dtype=float)
    return PolyhedronMesh(vertices=verts, edges=edges_arr, triangles=triangles_arr)


def build_sfc_marker_array(
    halfspaces_list: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]],
    frame_id: str,
    stamp,
    *,
    edge_width: float = DEFAULT_EDGE_WIDTH,
    edge_rgba: Tuple[float, float, float, float] = DEFAULT_EDGE_RGBA,
    face_rgba: Tuple[float, float, float, float] = DEFAULT_FACE_RGBA,
):
    """Build a ``visualization_msgs/MarkerArray`` for a list of ``(A, b)`` polyhedra."""
    from geometry_msgs.msg import Point
    from visualization_msgs.msg import Marker, MarkerArray

    array = MarkerArray()
    clear_marker = Marker()
    clear_marker.header.frame_id = frame_id
    clear_marker.header.stamp = stamp
    clear_marker.action = Marker.DELETEALL
    array.markers.append(clear_marker)

    if not halfspaces_list:
        return array

    edge_points: List[Point] = []
    tri_points: List[Point] = []
    for item in halfspaces_list:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            continue
        mesh = halfspaces_to_polyhedron_mesh(item[0], item[1])
        if mesh is None:
            continue
        for seg in mesh.edges:
            for pt in seg:
                p = Point()
                p.x, p.y, p.z = float(pt[0]), float(pt[1]), float(pt[2])
                edge_points.append(p)
        for tri in mesh.triangles:
            for pt in tri:
                p = Point()
                p.x, p.y, p.z = float(pt[0]), float(pt[1]), float(pt[2])
                tri_points.append(p)

    if edge_points:
        edges_marker = Marker()
        edges_marker.header.frame_id = frame_id
        edges_marker.header.stamp = stamp
        edges_marker.ns = SFC_EDGES_NS
        edges_marker.id = 0
        edges_marker.type = Marker.LINE_LIST
        edges_marker.action = Marker.ADD
        edges_marker.scale.x = float(edge_width)
        edges_marker.pose.orientation.w = 1.0
        edges_marker.color.r = float(edge_rgba[0])
        edges_marker.color.g = float(edge_rgba[1])
        edges_marker.color.b = float(edge_rgba[2])
        edges_marker.color.a = float(edge_rgba[3])
        edges_marker.points = edge_points
        array.markers.append(edges_marker)

    if tri_points:
        faces_marker = Marker()
        faces_marker.header.frame_id = frame_id
        faces_marker.header.stamp = stamp
        faces_marker.ns = SFC_FACES_NS
        faces_marker.id = 0
        faces_marker.type = Marker.TRIANGLE_LIST
        faces_marker.action = Marker.ADD
        faces_marker.scale.x = 1.0
        faces_marker.scale.y = 1.0
        faces_marker.scale.z = 1.0
        faces_marker.pose.orientation.w = 1.0
        faces_marker.color.r = float(face_rgba[0])
        faces_marker.color.g = float(face_rgba[1])
        faces_marker.color.b = float(face_rgba[2])
        faces_marker.color.a = float(face_rgba[3])
        faces_marker.points = tri_points
        array.markers.append(faces_marker)

    return array


class SfcMarkerPublisher:
    """Publish Safe Flight Corridor polyhedra on ``/gnc/sfc_markers``.

    Rebuild-gated and rate-limited: building the polyhedra costs 30-90 ms with
    a dozen corridors and runs on the guidance main loop, which also adopts the
    async replans. A planner that rebuilds its corridors on every depth frame
    (direct_ipc) would otherwise stall that loop; the display does not need
    more than ``min_period_s`` updates.
    """

    def __init__(
        self,
        node,
        topic: str = SFC_MARKERS_TOPIC,
        reference_frame: str = DEFAULT_REFERENCE_FRAME,
        *,
        edge_width: float = DEFAULT_EDGE_WIDTH,
        edge_rgba: Tuple[float, float, float, float] = DEFAULT_EDGE_RGBA,
        face_rgba: Tuple[float, float, float, float] = DEFAULT_FACE_RGBA,
        min_period_s: float = DEFAULT_MIN_PERIOD_S,
    ) -> None:
        from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
        from visualization_msgs.msg import MarkerArray

        qos = QoSProfile(
            depth=1,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            reliability=QoSReliabilityPolicy.RELIABLE,
        )
        self._node = node
        self._frame = reference_frame
        self._edge_width = float(edge_width)
        self._edge_rgba = tuple(float(x) for x in edge_rgba)
        self._face_rgba = tuple(float(x) for x in face_rgba)
        self._min_period_ns = int(max(0.0, float(min_period_s)) * 1e9)
        self._last_version = None
        self._last_pub_ns = None
        self._pub = node.create_publisher(MarkerArray, topic, qos)
        node.get_logger().info(
            "[SfcMarkerPublisher] publishing to %s (frame: %s)" % (topic, reference_frame)
        )

    def publish(
        self,
        halfspaces_list: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]],
        *,
        version=None,
    ) -> bool:
        """Publish SFC markers when ``version`` changes (or ``version is None``),
        at most once per ``min_period_s`` of node time.

        A change inside the period is not lost: the caller passes the latest
        version again on its next call. Returns ``True`` if a new
        ``MarkerArray`` was computed and published.
        """
        if version is not None and version == self._last_version:
            return False
        now = self._node.get_clock().now()
        if (self._last_pub_ns is not None
                and now.nanoseconds - self._last_pub_ns < self._min_period_ns):
            return False
        stamp = now.to_msg()
        msg = build_sfc_marker_array(
            halfspaces_list,
            self._frame,
            stamp,
            edge_width=self._edge_width,
            edge_rgba=self._edge_rgba,
            face_rgba=self._face_rgba,
        )
        self._pub.publish(msg)
        self._last_version = version
        self._last_pub_ns = now.nanoseconds
        return True

    def clear(self) -> None:
        """Delete all SFC markers from RViz and reset cached version."""
        stamp = self._node.get_clock().now().to_msg()
        msg = build_sfc_marker_array(None, self._frame, stamp)
        self._pub.publish(msg)
        self._last_version = None
        self._last_pub_ns = None
