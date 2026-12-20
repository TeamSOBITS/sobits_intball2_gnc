"""ROS-agnostic collision-checked and clearance-preserving polyline shortcutting.

Shared by ``LocalGuide``, ``reference_route.py``, and offline global-planner
tests. Occupancy shortcutting matches occupancy-mode RRT (every sample along an
edge stays inside the search box and free in the inflated map), while
clearance-preserving shortcutting guards both static-ESDF and dynamic margins.
"""
from typing import Any, Callable, Optional

import numpy as np
from scipy.spatial import cKDTree


def point_is_free(point, grid, search_bounds):
    """Return whether a world-coordinate point is in bounds and unoccupied."""
    point = np.asarray(point, dtype=float)
    lower, upper = (np.asarray(v, dtype=float) for v in search_bounds)
    return (point.shape == (3,) and np.all(point >= lower) and np.all(point <= upper)
            and not grid.inflated_occupied(list(point)))


def segment_is_free(start, end, grid, search_bounds, collision_step=None):
    """Check a segment at no more than half a voxel by default."""
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    if start.shape != (3,) or end.shape != (3,):
        return False
    step = 0.5 * float(grid.resolution) if collision_step is None else float(collision_step)
    if step <= 0.0:
        raise ValueError("collision_step must be positive")
    count = max(1, int(np.ceil(np.linalg.norm(end - start) / step)))
    return all(point_is_free(start + (end - start) * k / count, grid, search_bounds)
               for k in range(count + 1))


def shortcut_path(path, grid, search_bounds, collision_step=None):
    """Greedily replace each path prefix with its farthest collision-free edge."""
    points = [np.asarray(point, dtype=float) for point in path]
    if len(points) < 2:
        raise ValueError("path must contain at least start and goal")
    if not all(point_is_free(point, grid, search_bounds) for point in points):
        raise ValueError("path contains a point outside search_bounds or in inflated occupancy")

    result = [points[0]]
    current = 0
    while current < len(points) - 1:
        next_index = current + 1
        for candidate in range(len(points) - 1, current, -1):
            if segment_is_free(points[current], points[candidate], grid, search_bounds,
                               collision_step):
                next_index = candidate
                break
        result.append(points[next_index])
        current = next_index
    return result


DEFAULT_SHORTCUT_DYNAMIC_MARGIN_M = 0.40
DEFAULT_SHORTCUT_STATIC_MARGIN_M = 0.30
DEFAULT_SHORTCUT_CLEARANCE_TOL_M = 0.03


def sample_segment_points(a: np.ndarray, b: np.ndarray, resolution: float) -> np.ndarray:
    """Sample points along ``[a, b]`` at half-voxel spacing (at least endpoints)."""
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    step = max(0.5 * float(resolution), 1e-3)
    dist = float(np.linalg.norm(b_arr - a_arr))
    count = max(1, int(np.ceil(dist / step)))
    ts = np.linspace(0.0, 1.0, count + 1)[:, None]
    return a_arr[None, :] + ts * (b_arr - a_arr)[None, :]


def resolve_depth_tree(grid: Any, depth_points: Optional[np.ndarray] = None) -> Optional[cKDTree]:
    """Build a KD-tree of dynamic depth-occupied cell centers from points or ``grid``."""
    if depth_points is not None:
        arr = np.asarray(depth_points, dtype=float).reshape(-1, 3)
        return cKDTree(arr) if len(arr) else None
    if hasattr(grid, "depth_occupied_cells"):
        try:
            raw = grid.depth_occupied_cells()
            arr = np.asarray(raw, dtype=float).reshape(-1, 3)
            return cKDTree(arr) if len(arr) else None
        except Exception:
            return None
    return None


def segment_dynamic_clearance(
    a: np.ndarray, b: np.ndarray, depth_tree: Optional[cKDTree], resolution: float
) -> float:
    """Minimum surface clearance [m] from segment ``[a, b]`` to dynamic depth cells."""
    if depth_tree is None:
        return float("inf")
    pts = sample_segment_points(a, b, resolution)
    d, _ = depth_tree.query(pts)
    return float(np.min(d)) - 0.5 * float(resolution)


def segment_static_clearance(
    a: np.ndarray,
    b: np.ndarray,
    resolution: float,
    static_points=None,
    static_esdf: Optional[Any] = None,
    static_clearance_fn: Optional[Callable[[np.ndarray, Any], float]] = None,
    static_tree: Optional[cKDTree] = None,
) -> float:
    """Minimum surface clearance [m] from segment ``[a, b]`` to static obstacles."""
    pts = sample_segment_points(a, b, resolution)
    if static_esdf is not None:
        if hasattr(static_esdf, "query_trilinear"):
            return min(float(static_esdf.query_trilinear(p)) for p in pts)
        if hasattr(static_esdf, "distance"):
            return min(float(static_esdf.distance(p)) for p in pts)
    if static_tree is not None:
        d, _ = static_tree.query(pts)
        return float(np.min(d)) - 0.5 * float(resolution)
    if static_points is not None:
        walls = np.asarray(static_points, dtype=float).reshape(-1, 3)
        if len(walls):
            if static_clearance_fn is not None:
                return float(static_clearance_fn(pts, static_points))
            d, _ = cKDTree(walls).query(pts)
            return float(np.min(d)) - 0.5 * float(resolution)
    return float("inf")


def chord_preserves_clearance(
    a: np.ndarray,
    b: np.ndarray,
    orig_dyn_min: float,
    orig_static_min: float,
    depth_tree: Optional[cKDTree],
    resolution: float,
    *,
    static_points=None,
    static_esdf: Optional[Any] = None,
    static_clearance_fn: Optional[Callable[[np.ndarray, Any], float]] = None,
    static_tree: Optional[cKDTree] = None,
    dynamic_margin_m: float = DEFAULT_SHORTCUT_DYNAMIC_MARGIN_M,
    static_margin_m: float = DEFAULT_SHORTCUT_STATIC_MARGIN_M,
    clearance_tol_m: float = DEFAULT_SHORTCUT_CLEARANCE_TOL_M,
) -> bool:
    """Return True if chord ``[a, b]`` preserves dynamic and static clearances."""
    tol = float(clearance_tol_m)
    if depth_tree is not None:
        chord_dyn = segment_dynamic_clearance(a, b, depth_tree, resolution)
        req_dyn = min(float(dynamic_margin_m), orig_dyn_min - tol)
        if chord_dyn < req_dyn - 1e-9:
            return False
    has_static = (
        static_esdf is not None
        or static_tree is not None
        or (
            static_points is not None
            and len(np.asarray(static_points, dtype=float).reshape(-1, 3)) > 0
        )
    )
    if has_static:
        chord_static = segment_static_clearance(
            a, b, resolution,
            static_points=static_points, static_esdf=static_esdf,
            static_clearance_fn=static_clearance_fn, static_tree=static_tree,
        )
        req_static = min(float(static_margin_m), orig_static_min - tol)
        if chord_static < req_static - 1e-9:
            return False
    return True


def shortcut_path_clearance_preserving(
    path,
    grid,
    search_bounds,
    *,
    depth_points: Optional[np.ndarray] = None,
    static_points=None,
    static_esdf: Optional[Any] = None,
    dynamic_margin_m: float = DEFAULT_SHORTCUT_DYNAMIC_MARGIN_M,
    static_margin_m: float = DEFAULT_SHORTCUT_STATIC_MARGIN_M,
    clearance_tol_m: float = DEFAULT_SHORTCUT_CLEARANCE_TOL_M,
    static_clearance_fn: Optional[Callable[[np.ndarray, Any], float]] = None,
) -> list[np.ndarray]:
    """Greedy backward shortcutting that rejects chords degrading obstacle clearance."""
    points = [np.asarray(point, dtype=float) for point in path]
    if len(points) <= 2:
        return points

    res = float(getattr(grid, "resolution", 0.05))
    depth_tree = resolve_depth_tree(grid, depth_points)
    static_tree: Optional[cKDTree] = None
    if static_esdf is None and static_clearance_fn is None and static_points is not None:
        walls = np.asarray(static_points, dtype=float).reshape(-1, 3)
        if len(walls):
            static_tree = cKDTree(walls)

    edge_dyn = [
        segment_dynamic_clearance(points[k], points[k + 1], depth_tree, res)
        for k in range(len(points) - 1)
    ]
    edge_static = [
        segment_static_clearance(
            points[k], points[k + 1], res,
            static_points=static_points, static_esdf=static_esdf,
            static_clearance_fn=static_clearance_fn, static_tree=static_tree,
        )
        for k in range(len(points) - 1)
    ]

    out = [points[0]]
    i = 0
    while i < len(points) - 1:
        j = len(points) - 1
        while j > i + 1:
            if segment_is_free(points[i], points[j], grid, search_bounds):
                orig_dyn_min = min(edge_dyn[i:j])
                orig_static_min = min(edge_static[i:j])
                if chord_preserves_clearance(
                    points[i], points[j], orig_dyn_min, orig_static_min,
                    depth_tree, res,
                    static_points=static_points, static_esdf=static_esdf,
                    static_clearance_fn=static_clearance_fn, static_tree=static_tree,
                    dynamic_margin_m=dynamic_margin_m,
                    static_margin_m=static_margin_m,
                    clearance_tol_m=clearance_tol_m,
                ):
                    break
            j -= 1
        out.append(points[j])
        i = j
    return out
