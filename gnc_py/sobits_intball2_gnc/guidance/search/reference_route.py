"""Pre-departure route shared by both tracking methods.

A*6 over the inflated occupancy grid, shortcut to a polyline. Built once before
departure and not rebuilt in flight, so the two local methods differ only in how
they follow it (docs/minco_astar_reference_global.md 2). ROS-free: the callers
supply the grid snapshot and the bounds.
"""

import logging
import math
import numpy as np

from sobits_intball2_gnc.guidance.search.path_shortcut import (
    DEFAULT_SHORTCUT_CLEARANCE_TOL_M,
    DEFAULT_SHORTCUT_DYNAMIC_MARGIN_M,
    DEFAULT_SHORTCUT_STATIC_MARGIN_M,
    segment_is_free,
    shortcut_path,
    shortcut_path_clearance_preserving,
)


class AStarPlanningError(RuntimeError):
    """Base error for a failed occupancy-grid A* request."""


class StartOccupiedError(AStarPlanningError):
    """The current-position cell is inflated occupied."""


class GoalOccupiedError(AStarPlanningError):
    """The requested goal cell is inflated occupied."""


class SearchBoundsError(AStarPlanningError):
    """Start or goal is outside the explicitly permitted search box."""


ASTAR_CONNECTIVITY = 6
ASTAR_CLEARANCE_CONNECTIVITY = 26
# Try the endpoints' box grown by this margin before the whole one; 0 disables
# it. Off by default: measured over a JEM the narrow box saves nothing, because
# A* is goal-directed and barely leaves it anyway, while a route that does need
# the room pays for both passes (docs/minco_astar_reference_global.md 3.8).
ASTAR_NARROW_MARGIN_M = 0.0

# Asymmetric clearance-aware A* defaults (matching LocalGuideConfig).
DEFAULT_ASTAR_STATIC_WEIGHT = 1.0
DEFAULT_ASTAR_STATIC_RADIUS_M = 0.50
DEFAULT_ASTAR_DYNAMIC_WEIGHT = 4.0
DEFAULT_ASTAR_DYNAMIC_RADIUS_M = 0.80
DEFAULT_ASTAR_CLEARANCE_POWER = 2.0

# Uninflated start-escape clearance floors (M-2).
DEFAULT_ESCAPE_ROBOT_RADIUS_M = 0.10
DEFAULT_ESCAPE_DEPTH_CLEARANCE_M = 0.10

logger = logging.getLogger(__name__)
_warned_missing_static_raw_occupied = False


def plan_reference_route(
    start,
    goal,
    grid,
    bounds,
    *,
    clearance_aware_astar: bool = False,
    clearance_preserving_shortcut: bool = False,
    static_esdf=None,
    depth_points=None,
    static_points=None,
    static_weight: float = DEFAULT_ASTAR_STATIC_WEIGHT,
    static_radius_m: float = DEFAULT_ASTAR_STATIC_RADIUS_M,
    dynamic_weight: float = DEFAULT_ASTAR_DYNAMIC_WEIGHT,
    dynamic_radius_m: float = DEFAULT_ASTAR_DYNAMIC_RADIUS_M,
    clearance_power: float = DEFAULT_ASTAR_CLEARANCE_POWER,
    shortcut_static_margin_m: float = DEFAULT_SHORTCUT_STATIC_MARGIN_M,
    shortcut_dynamic_margin_m: float = DEFAULT_SHORTCUT_DYNAMIC_MARGIN_M,
    shortcut_clearance_tol_m: float = DEFAULT_SHORTCUT_CLEARANCE_TOL_M,
    allow_start_escape: bool = False,
    start_escape_max_m: float = 0.25,
    robot_radius_m: float = DEFAULT_ESCAPE_ROBOT_RADIUS_M,
    depth_min_clearance_m: float = DEFAULT_ESCAPE_DEPTH_CLEARANCE_M,
):
    """Shortcut A* polyline from ``start`` to ``goal``, ends included.

    When ``clearance_aware_astar`` and ``clearance_preserving_shortcut`` are
    both ``False`` (default), uses 6-connected ``GlobalAStar`` and binary
    ``shortcut_path`` for v1.0 bit-for-bit parity.

    When ``clearance_aware_astar`` is ``True``, uses 26-connected ``GlobalAStar``
    with asymmetric clearance cost (and ``static_esdf`` if available). When
    ``clearance_preserving_shortcut`` is ``True``, applies the shared
    clearance-preserving shortcutting helper.

    ``allow_start_escape`` defaults to ``False`` in this low-level API to
    preserve v1.0 parity and require explicit opt-in, whereas
    ``GuidanceExecutor`` / ``gnc_params.yaml`` enables it by default.

    Raises :class:`AStarPlanningError` when either end is occupied or outside
    ``bounds``, or when no path exists.
    """
    import sobits_intball2_gnc_cpp  # deferred, as obstacle_map.py does

    lower, upper = bounds
    connectivity = ASTAR_CLEARANCE_CONNECTIVITY if clearance_aware_astar else ASTAR_CONNECTIVITY
    search = sobits_intball2_gnc_cpp.GlobalAStar(
        grid, list(np.asarray(lower, dtype=float)), list(np.asarray(upper, dtype=float)),
        connectivity, 0, ASTAR_NARROW_MARGIN_M)
    if clearance_aware_astar:
        if hasattr(search, "set_clearance_config"):
            search.set_clearance_config(
                enabled=True,
                static_weight=float(static_weight),
                static_radius_m=float(static_radius_m),
                dynamic_weight=float(dynamic_weight),
                dynamic_radius_m=float(dynamic_radius_m),
                power=float(clearance_power),
            )
        if static_esdf is not None and hasattr(search, "set_esdf"):
            values = getattr(static_esdf, "values", getattr(static_esdf, "grid", None))
            origin = getattr(static_esdf, "origin", None)
            resolution = getattr(static_esdf, "resolution", getattr(static_esdf, "res", None))
            interior_mask = getattr(static_esdf, "interior_mask", None)
            if values is not None and origin is not None and resolution is not None:
                search.set_esdf(
                    values,
                    np.asarray(origin, dtype=float).tolist(),
                    float(resolution),
                    interior_mask,
                )

    start_arr = np.asarray(start, dtype=float)
    goal_arr = np.asarray(goal, dtype=float)
    codes = sobits_intball2_gnc_cpp.GlobalAStar.Result
    result, path = search.search(list(start_arr), list(goal_arr))
    effective_start = start_arr
    prepended_start = None
    if result == codes.StartOccupied and allow_start_escape:
        escaped = _find_uninflated_start_escape(
            start_arr,
            grid,
            bounds,
            max_distance_m=start_escape_max_m,
            static_esdf=static_esdf,
            robot_radius_m=robot_radius_m,
            depth_min_clearance_m=depth_min_clearance_m,
            depth_points=depth_points,
        )
        if escaped is not None:
            result, path = search.search(list(escaped), list(goal_arr))
            effective_start = escaped
            prepended_start = start_arr
    _raise_for(result, codes, search)
    # The search works in cell centres; the ends are what the caller asked for.
    path = [effective_start] + [np.asarray(p, dtype=float) for p in path[1:-1]] \
        + [goal_arr]
    if clearance_preserving_shortcut:
        short = shortcut_path_clearance_preserving(
            path,
            grid,
            bounds,
            depth_points=depth_points,
            static_points=static_points,
            static_esdf=static_esdf,
            dynamic_margin_m=float(shortcut_dynamic_margin_m),
            static_margin_m=float(shortcut_static_margin_m),
            clearance_tol_m=float(shortcut_clearance_tol_m),
        )
        route = [np.asarray(point, dtype=float) for point in short]
    else:
        route = [np.asarray(point, dtype=float) for point in shortcut_path(path, grid, bounds)]
    if prepended_start is not None:
        return [prepended_start] + route
    return route


def _raise_for(result, codes, search):
    if result == codes.Success:
        return
    if result == codes.StartOccupied:
        raise StartOccupiedError("the start is in the inflated grid")
    if result == codes.GoalOccupied:
        raise GoalOccupiedError("the goal is in the inflated grid")
    if result == codes.OutOfBounds:
        raise SearchBoundsError("the start or the goal is outside the search bounds")
    if result == codes.ExceededMaxExpansions:
        # The cap is the box's own cell count, which a search cannot reach, so
        # this means the cap was overridden or the box was mis-sized.
        raise AStarPlanningError(
            "A* exceeded max_expansions (%d)" % search.max_expansions)
    raise AStarPlanningError("A* found no path inside search_bounds")


def _point_in_bounds(point, bounds):
    point = np.asarray(point, dtype=float)
    lower, upper = (np.asarray(v, dtype=float) for v in bounds)
    return point.shape == (3,) and bool(np.all(point >= lower) and np.all(point <= upper))


def _query_static_esdf(static_esdf, point):
    if static_esdf is None:
        return None
    if hasattr(static_esdf, "query_trilinear"):
        return float(static_esdf.query_trilinear(point))
    if hasattr(static_esdf, "distance"):
        return float(static_esdf.distance(point))
    if hasattr(static_esdf, "query_nearest"):
        return float(static_esdf.query_nearest(point))
    return None


def _point_is_uninflated_free(
    point,
    grid,
    bounds,
    *,
    static_esdf=None,
    robot_radius_m=DEFAULT_ESCAPE_ROBOT_RADIUS_M,
    depth_min_clearance_m=DEFAULT_ESCAPE_DEPTH_CLEARANCE_M,
    depth_points=None,
):
    global _warned_missing_static_raw_occupied
    if not _point_in_bounds(point, bounds):
        return False
    pt_arr = np.asarray(point, dtype=float)
    pt_list = list(pt_arr)
    if static_esdf is not None:
        dist = _query_static_esdf(static_esdf, pt_arr)
        if dist is not None and (not math.isfinite(dist) or dist < float(robot_radius_m)):
            return False
    elif hasattr(grid, "static_raw_occupied"):
        if grid.static_raw_occupied(pt_list):
            return False
    else:
        if not _warned_missing_static_raw_occupied:
            logger.warning(
                "reference_route: grid lacks static_raw_occupied and static_esdf is None; "
                "falling back to static_occupied for uninflated start-escape check"
            )
            _warned_missing_static_raw_occupied = True
        if hasattr(grid, "static_occupied") and grid.static_occupied(pt_list):
            return False

    has_depth_occ = hasattr(grid, "depth_occupied")
    if has_depth_occ and grid.depth_occupied(pt_list):
        return False
    depth_req = float(depth_min_clearance_m)
    if depth_req > 0.0:
        pts = None
        if depth_points is not None:
            pts = np.asarray(depth_points, dtype=float).reshape(-1, 3)
        if pts is not None and pts.size > 0:
            if float(np.min(np.linalg.norm(pts - pt_arr, axis=1))) < depth_req:
                return False
        elif has_depth_occ:
            res = float(getattr(grid, "resolution", 0.05))
            step = res if res > 0.0 else 0.05
            n_steps = max(1, int(math.ceil(depth_req / step)))
            for ix in range(-n_steps, n_steps + 1):
                for iy in range(-n_steps, n_steps + 1):
                    for iz in range(-n_steps, n_steps + 1):
                        if ix == 0 and iy == 0 and iz == 0:
                            continue
                        offset = np.array([ix, iy, iz], dtype=float) * step
                        if float(np.linalg.norm(offset)) <= depth_req + 1e-9:
                            if grid.depth_occupied(list(pt_arr + offset)):
                                return False
    return True


def _segment_is_uninflated_free(
    start,
    end,
    grid,
    bounds,
    collision_step=None,
    *,
    static_esdf=None,
    robot_radius_m=DEFAULT_ESCAPE_ROBOT_RADIUS_M,
    depth_min_clearance_m=DEFAULT_ESCAPE_DEPTH_CLEARANCE_M,
    depth_points=None,
):
    start_arr = np.asarray(start, dtype=float)
    end_arr = np.asarray(end, dtype=float)
    if start_arr.shape != (3,) or end_arr.shape != (3,):
        return False
    step = 0.5 * float(grid.resolution) if collision_step is None else float(collision_step)
    if step <= 0.0:
        raise ValueError("collision_step must be positive")
    count = max(1, int(np.ceil(np.linalg.norm(end_arr - start_arr) / step)))
    return all(
        _point_is_uninflated_free(
            start_arr + (end_arr - start_arr) * k / count,
            grid,
            bounds,
            static_esdf=static_esdf,
            robot_radius_m=robot_radius_m,
            depth_min_clearance_m=depth_min_clearance_m,
            depth_points=depth_points,
        )
        for k in range(count + 1)
    )


def _find_uninflated_start_escape(
    start,
    grid,
    bounds,
    *,
    max_distance_m=0.25,
    static_esdf=None,
    robot_radius_m=DEFAULT_ESCAPE_ROBOT_RADIUS_M,
    depth_min_clearance_m=DEFAULT_ESCAPE_DEPTH_CLEARANCE_M,
    depth_points=None,
):
    """Find the nearest inflated-free grid-step offset from an uninflated-free ``start``."""
    from sobits_intball2_gnc.guidance.search.path_shortcut import point_is_free

    start_arr = np.asarray(start, dtype=float)
    if not _point_is_uninflated_free(
        start_arr,
        grid,
        bounds,
        static_esdf=static_esdf,
        robot_radius_m=robot_radius_m,
        depth_min_clearance_m=depth_min_clearance_m,
        depth_points=depth_points,
    ):
        return None
    res = float(getattr(grid, "resolution", 0.05))
    max_d = float(max_distance_m)
    if res <= 0.0 or max_d <= 0.0:
        return None
    max_steps = int(math.ceil(max_d / res))
    for shell in range(1, max_steps + 1):
        candidates = []
        for ix in range(-shell, shell + 1):
            for iy in range(-shell, shell + 1):
                for iz in range(-shell, shell + 1):
                    if max(abs(ix), abs(iy), abs(iz)) != shell:
                        continue
                    dist = res * math.sqrt(ix * ix + iy * iy + iz * iz)
                    if dist > max_d + 1e-9:
                        continue
                    p_shift = start_arr + np.array([ix, iy, iz], dtype=float) * res
                    esdf_c = _query_static_esdf(static_esdf, p_shift) if static_esdf is not None else 0.0
                    if esdf_c is None or not math.isfinite(esdf_c):
                        esdf_c = 0.0
                    candidates.append((dist, -float(esdf_c), abs(ix) + abs(iy) + abs(iz), p_shift))
        candidates.sort(key=lambda item: (item[0], item[1], item[2]))
        for _dist, _neg_c, _l1, p_shift in candidates:
            if point_is_free(p_shift, grid, bounds) and _segment_is_uninflated_free(
                start_arr,
                p_shift,
                grid,
                bounds,
                static_esdf=static_esdf,
                robot_radius_m=robot_radius_m,
                depth_min_clearance_m=depth_min_clearance_m,
                depth_points=depth_points,
            ):
                return p_shift
    return None


def route_is_free(route, grid, bounds):
    """Whether every segment of ``route`` clears the inflated grid.

    Checked at half a voxel, as :func:`segment_is_free` does by default, against
    a newer grid than the one the route was planned on.
    """
    return all(segment_is_free(a, b, grid, bounds)
               for a, b in zip(route[:-1], route[1:]))


def route_prefix_is_free(
    route,
    grid,
    bounds,
    max_distance_m=None,
    *,
    collision_step=None,
    allow_uninflated_start_escape=False,
    start_escape_max_m=0.25,
    static_esdf=None,
    depth_points=None,
    robot_radius_m=DEFAULT_ESCAPE_ROBOT_RADIUS_M,
    depth_min_clearance_m=DEFAULT_ESCAPE_DEPTH_CLEARANCE_M,
):
    """Whether the leading prefix of ``route`` up to ``max_distance_m`` is collision-free.

    If ``max_distance_m`` is ``None`` or ``<= 0.0``, checks the full route. When
    ``allow_uninflated_start_escape`` is ``True`` and ``route[0]`` is
    inflated-occupied yet uninflated-free, allows a short initial uninflated-free
    escape prefix up to ``start_escape_max_m`` before entering inflated-free space.
    """
    if not route:
        return False
    step = 0.5 * float(grid.resolution) if collision_step is None else float(collision_step)
    if step <= 0.0:
        raise ValueError("collision_step must be positive")

    prefix_points = [np.asarray(route[0], dtype=float)]
    if max_distance_m is None or float(max_distance_m) <= 0.0:
        prefix_points = [np.asarray(p, dtype=float) for p in route]
    else:
        limit = float(max_distance_m)
        accum = 0.0
        for a, b in zip(route[:-1], route[1:]):
            a_arr = np.asarray(a, dtype=float)
            b_arr = np.asarray(b, dtype=float)
            seg_len = float(np.linalg.norm(b_arr - a_arr))
            if seg_len <= 0.0:
                continue
            if accum + seg_len >= limit:
                frac = (limit - accum) / seg_len
                prefix_points.append(a_arr + frac * (b_arr - a_arr))
                break
            prefix_points.append(b_arr)
            accum += seg_len

    p0 = prefix_points[0]
    if not _point_in_bounds(p0, bounds):
        return False
    p0_inflated = bool(grid.inflated_occupied(list(p0)))
    if p0_inflated:
        if not allow_uninflated_start_escape or not _point_is_uninflated_free(
            p0,
            grid,
            bounds,
            static_esdf=static_esdf,
            robot_radius_m=robot_radius_m,
            depth_min_clearance_m=depth_min_clearance_m,
            depth_points=depth_points,
        ):
            return False
        escaping = True
    else:
        escaping = False

    if len(prefix_points) == 1:
        return not escaping

    escape_limit = float(start_escape_max_m)
    s_accum = 0.0
    for a, b in zip(prefix_points[:-1], prefix_points[1:]):
        seg_len = float(np.linalg.norm(b - a))
        count = max(1, int(np.ceil(seg_len / step)))
        for k in range(1, count + 1):
            frac = k / count
            pt = a + (b - a) * frac
            s_curr = s_accum + seg_len * frac
            if not _point_in_bounds(pt, bounds):
                return False
            if escaping:
                if not grid.inflated_occupied(list(pt)):
                    escaping = False
                else:
                    if s_curr > escape_limit + 1e-9:
                        return False
                    if not _point_is_uninflated_free(
                        pt,
                        grid,
                        bounds,
                        static_esdf=static_esdf,
                        robot_radius_m=robot_radius_m,
                        depth_min_clearance_m=depth_min_clearance_m,
                        depth_points=depth_points,
                    ):
                        return False
            else:
                if grid.inflated_occupied(list(pt)):
                    return False
        s_accum += seg_len

    return not escaping


def densify(route, spacing):
    """``route`` with each segment split into equal steps of at most ``spacing``.

    The polyline's own vertices are kept, so the shape is unchanged; the extra
    points hold a spline through them against rounding the corners.
    """
    spacing = float(spacing)
    if not spacing > 0.0:
        raise ValueError("spacing must be positive")
    points = [np.asarray(route[0], dtype=float)]
    for a, b in zip(route[:-1], route[1:]):
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        steps = max(1, int(np.ceil(np.linalg.norm(b - a) / spacing)))
        points += [a + (b - a) * k / steps for k in range(1, steps + 1)]
    return points
