#!/usr/bin/env python3
"""Shared route lookahead, local A* guiding, and tail-reuse logic for local planners."""

from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree

from sobits_intball2_gnc.guidance.planners.common.local_plan import (
    LocalPlan,
    LocalPlanError,
)
from sobits_intball2_gnc.guidance.search.path_shortcut import (
    chord_preserves_clearance,
    resolve_depth_tree,
    sample_segment_points,
    segment_dynamic_clearance,
    segment_is_free,
    segment_static_clearance,
    shortcut_path_clearance_preserving,
)


class PolylineRoute:
    """Arc-length parameterized global route polyline."""

    def __init__(self, points):
        pts = np.asarray(points, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 2 or not np.all(np.isfinite(pts)):
            raise ValueError("route must be a finite (K, 3) polyline with K >= 2")
        self.points = pts.copy()
        seg = np.linalg.norm(np.diff(self.points, axis=0), axis=1)
        self._s = np.concatenate(([0.0], np.cumsum(seg)))
        self.length_m = float(self._s[-1])

    def point_at(self, s: float) -> np.ndarray:
        """Interpolate a 3D point at arc-length ``s`` clipped to ``[0, length_m]``."""
        s_clip = float(np.clip(s, 0.0, self.length_m))
        return np.array([np.interp(s_clip, self._s, self.points[:, i]) for i in range(3)])

    def arclength_of_closest(self, pos: np.ndarray) -> float:
        """Return arc-length of the polyline point closest to ``pos``."""
        pos = np.asarray(pos, dtype=float)
        a = self.points[:-1]
        b = self.points[1:]
        ab = b - a
        seg_len2 = np.sum(ab ** 2, axis=1)
        ap = pos[None, :] - a
        t = np.where(
            seg_len2 > 0.0,
            np.sum(ap * ab, axis=1) / np.where(seg_len2 > 0.0, seg_len2, 1.0),
            0.0,
        )
        t = np.clip(t, 0.0, 1.0)
        closest = a + t[:, None] * ab
        d = np.linalg.norm(pos[None, :] - closest, axis=1)
        k = int(np.argmin(d))
        return float(self._s[k] + t[k] * np.sqrt(seg_len2[k]))

    def local_target(self, pos: np.ndarray, lookahead_m: float) -> tuple[np.ndarray, bool]:
        """Return ``(target_pos, is_final)`` ``lookahead_m`` ahead along the route."""
        s = self.arclength_of_closest(pos)
        if s + lookahead_m >= self.length_m:
            return self.points[-1].copy(), True
        return self.point_at(s + lookahead_m), False


@dataclass
class LocalGuideConfig:
    """Parameters shared by local-guide waypoint extraction and tail reuse."""

    lookahead_m: float = 4.0
    horizon_m: float = 2.5
    min_seg_len_m: float = 0.35
    max_segments: Optional[int] = None
    goal_walk_max_m: float = 3.0
    goal_walk_step_m: float = 0.05
    nearest_free_max_r_m: float = 0.30

    reuse_pos_tol_m: float = 0.15
    reuse_vel_tol_mps: float = 0.02
    reuse_min_remaining_s: float = 0.02
    tail_probe_dt_s: float = 0.50
    reuse_depth_clearance_m: float = 0.15
    reuse_static_clearance_m: float = 0.10
    regen_remaining_m: float = 1.2
    regen_remaining_s: float = 8.0

    # Phase 2B toggles (all default OFF for v1.0 bit-for-bit parity)
    clearance_aware_astar: bool = False
    astar_connectivity: int = 6
    astar_static_weight: float = 1.0
    astar_static_radius_m: float = 0.50
    astar_dynamic_weight: float = 4.0
    astar_dynamic_radius_m: float = 0.80
    clearance_preserving_shortcut: bool = False
    shortcut_dynamic_margin_m: float = 0.40
    shortcut_static_margin_m: float = 0.30
    shortcut_clearance_tol_m: float = 0.03
    truncate_fix_stub: bool = False
    truncate_min_stub_len_m: float = 0.10

    # P1 guide flip suppression (default OFF for v1.0 bit-for-bit parity)
    guide_hysteresis_enabled: bool = False
    guide_hysteresis_improve_ratio: float = 0.18
    guide_reverse_cos_threshold: float = 0.0
    guide_reverse_penalty_weight: float = 1.5
    guide_reverse_penalty_radius_m: float = 0.60
    guide_reverse_min_speed_mps: float = 0.03


class LocalGuide:
    """Shared local target selection, A* guiding, truncation, and tail reuse."""

    def __init__(
        self,
        route: PolylineRoute,
        grid,
        bounds: tuple[np.ndarray, np.ndarray],
        config: Optional[LocalGuideConfig] = None,
    ):
        self.route = route if isinstance(route, PolylineRoute) else PolylineRoute(route)
        self.grid = grid
        lower = np.asarray(bounds[0], dtype=float)
        upper = np.asarray(bounds[1], dtype=float)
        if lower.shape != (3,) or upper.shape != (3,) or not np.all(lower <= upper):
            raise ValueError("bounds must be (lower, upper) of shape (3,) with lower <= upper")
        self.bounds = (lower.copy(), upper.copy())
        self.config = LocalGuideConfig() if config is None else config

        self._static_tree: Optional[cKDTree] = None
        self._static_points_ref: Any = None
        self._static_tree_shape: Optional[tuple[int, ...]] = None

    def _snapshot_grid(self, grid: Any = None):
        if grid is not None:
            return grid
        snap_fn = getattr(self.grid, "snapshot", None)
        return snap_fn() if callable(snap_fn) else self.grid

    def walked_goal(self, p0: np.ndarray, *, grid: Any = None) -> tuple[np.ndarray, bool]:
        """Select a grid-free local goal along the route from ``p0``."""
        g = self.grid if grid is None else grid
        cfg = self.config
        target0, is_final = self.route.local_target(p0, cfg.lookahead_m)
        if is_final:
            return np.asarray(target0, dtype=float), True
        if not g.inflated_occupied([float(x) for x in target0]):
            return np.asarray(target0, dtype=float), False
        s0 = self.route.arclength_of_closest(target0)
        s = s0
        s_end = min(s0 + cfg.goal_walk_max_m, self.route.length_m)
        while s <= s_end:
            pt = self.route.point_at(s)
            if not g.inflated_occupied([float(x) for x in pt]):
                return pt, s >= self.route.length_m - 1e-9
            s += cfg.goal_walk_step_m
        goal = self.route.points[-1]
        if not g.inflated_occupied([float(x) for x in goal]):
            return np.asarray(goal, dtype=float), True
        raise LocalPlanError(f"no grid-free local goal within {cfg.goal_walk_max_m:.1f} m")

    def nearest_free(
        self,
        p: np.ndarray,
        max_r: Optional[float] = None,
        *,
        grid: Any = None,
        velocity: Optional[np.ndarray] = None,
    ) -> Optional[np.ndarray]:
        """Find the nearest in-bounds free point to ``p`` within ``max_r``."""
        g = self.grid if grid is None else grid
        step = float(g.resolution)
        limit = self.config.nearest_free_max_r_m if max_r is None else float(max_r)
        lower, upper = self.bounds
        p = np.asarray(p, dtype=float)

        v_hat = None
        if velocity is not None:
            v_arr = np.asarray(velocity, dtype=float).reshape(-1)
            if v_arr.shape == (3,) and np.all(np.isfinite(v_arr)):
                spd = float(np.linalg.norm(v_arr))
                if spd > float(self.config.guide_reverse_min_speed_mps):
                    v_hat = v_arr / spd

        def free(q: np.ndarray) -> bool:
            return bool(
                np.all(q >= lower)
                and np.all(q <= upper)
                and not g.inflated_occupied([float(x) for x in q])
            )

        if free(p):
            return p
        r = step
        while r <= limit + 1e-9:
            best_q = None
            best_score = -float("inf")
            for dx in (-r, 0.0, r):
                for dy in (-r, 0.0, r):
                    for dz in (-r, 0.0, r):
                        if dx == 0.0 and dy == 0.0 and dz == 0.0:
                            continue
                        q = p + np.array([dx, dy, dz])
                        if free(q):
                            if v_hat is None:
                                return q
                            dvec = q - p
                            dnorm = float(np.linalg.norm(dvec))
                            score = float(np.dot(dvec / dnorm, v_hat)) if dnorm > 1e-9 else 0.0
                            if score > best_score:
                                best_score = score
                                best_q = q
            if best_q is not None:
                return best_q
            r += step
        return None

    def _sample_segment(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Sample points along ``[a, b]`` at half-voxel spacing (at least endpoints)."""
        res = float(getattr(self.grid, "resolution", 0.05))
        return sample_segment_points(a, b, res)

    def _segment_dynamic_clearance(
        self, a: np.ndarray, b: np.ndarray, depth_tree: Optional[cKDTree], *, grid: Any = None
    ) -> float:
        g = self.grid if grid is None else grid
        res = float(getattr(g, "resolution", 0.05))
        return segment_dynamic_clearance(a, b, depth_tree, res)

    def _segment_static_clearance(
        self,
        a: np.ndarray,
        b: np.ndarray,
        static_points=None,
        static_esdf: Optional[Any] = None,
        *,
        grid: Any = None,
    ) -> float:
        g = self.grid if grid is None else grid
        res = float(getattr(g, "resolution", 0.05))
        return segment_static_clearance(
            a, b, res,
            static_points=static_points,
            static_esdf=static_esdf,
            static_clearance_fn=lambda probe, walls: self.static_clearance(probe, walls, grid=g),
        )

    def _resolve_depth_tree(
        self, depth_points: Optional[np.ndarray], *, grid: Any = None
    ) -> Optional[cKDTree]:
        g = self.grid if grid is None else grid
        return resolve_depth_tree(g, depth_points)

    def _chord_preserves_clearance(
        self,
        a: np.ndarray,
        b: np.ndarray,
        orig_dyn_min: float,
        orig_static_min: float,
        depth_tree: Optional[cKDTree],
        static_points=None,
        static_esdf: Optional[Any] = None,
        *,
        grid: Any = None,
    ) -> bool:
        cfg = self.config
        g = self.grid if grid is None else grid
        res = float(getattr(g, "resolution", 0.05))
        return chord_preserves_clearance(
            a, b, orig_dyn_min, orig_static_min, depth_tree, res,
            static_points=static_points,
            static_esdf=static_esdf,
            static_clearance_fn=lambda probe, walls: self.static_clearance(probe, walls, grid=g),
            dynamic_margin_m=float(cfg.shortcut_dynamic_margin_m),
            static_margin_m=float(cfg.shortcut_static_margin_m),
            clearance_tol_m=float(cfg.shortcut_clearance_tol_m),
        )

    def shortcut(
        self,
        points: list[np.ndarray],
        depth_points: Optional[np.ndarray] = None,
        static_points=None,
        static_esdf: Optional[Any] = None,
        *,
        grid: Any = None,
    ) -> list[np.ndarray]:
        """Greedy backward shortcutting along free (and optionally clearance-preserving) segments."""
        g = self.grid if grid is None else grid
        # Keep endpoints even if inside inflation; path_shortcut.shortcut_path rejects them.
        if not self.config.clearance_preserving_shortcut or len(points) <= 2:
            out = [points[0]]
            i = 0
            while i < len(points) - 1:
                j = len(points) - 1
                while j > i + 1 and not segment_is_free(points[i], points[j], g, self.bounds):
                    j -= 1
                out.append(points[j])
                i = j
            return out

        cfg = self.config
        return shortcut_path_clearance_preserving(
            points, g, self.bounds,
            depth_points=depth_points,
            static_points=static_points,
            static_esdf=static_esdf,
            dynamic_margin_m=float(cfg.shortcut_dynamic_margin_m),
            static_margin_m=float(cfg.shortcut_static_margin_m),
            clearance_tol_m=float(cfg.shortcut_clearance_tol_m),
            static_clearance_fn=lambda probe, walls: self.static_clearance(probe, walls, grid=g),
        )

    def _extract_prev_remaining(
        self, p0: np.ndarray, goal_pt: np.ndarray, prev_waypoints: Any, grid: Any
    ) -> Optional[np.ndarray]:
        pts = np.asarray(prev_waypoints, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 2 or not np.all(np.isfinite(pts)):
            return None
        prev_route = PolylineRoute(pts)
        if prev_route.length_m < 0.05:
            return None
        s0 = prev_route.arclength_of_closest(p0)
        if prev_route.length_m - s0 < 0.05:
            return None
        out = [np.asarray(p0, dtype=float)]
        for pt, s_pt in zip(prev_route.points, prev_route._s):
            if s_pt > s0 + 0.05 and float(np.linalg.norm(pt - out[-1])) > 1e-3:
                out.append(np.asarray(pt, dtype=float))
        if len(out) < 2:
            end_pt = np.asarray(prev_route.points[-1], dtype=float)
            if float(np.linalg.norm(end_pt - out[-1])) > 0.05:
                out.append(end_pt)
            else:
                return None
        goal_arr = np.asarray(goal_pt, dtype=float)
        if float(np.linalg.norm(goal_arr - out[-1])) > 0.05:
            if segment_is_free(out[-1], goal_arr, grid, self.bounds):
                out.append(goal_arr)
            else:
                return None
        return np.array(out, dtype=float)

    def _polyline_min_static_clearance(
        self, wps: np.ndarray, static_points, static_esdf: Optional[Any], grid: Any
    ) -> float:
        if static_points is None and static_esdf is None:
            return float("inf")
        min_c = float("inf")
        for a, b in zip(wps[:-1], wps[1:]):
            c = float(self._segment_static_clearance(a, b, static_points, static_esdf, grid=grid))
            if c < min_c:
                min_c = c
        return min_c

    def _polyline_is_safe(
        self, wps: np.ndarray, depth_tree: Optional[cKDTree], static_points, static_esdf: Optional[Any], grid: Any
    ) -> bool:
        cfg = self.config
        static_req = max(
            float(cfg.reuse_static_clearance_m),
            float(cfg.shortcut_static_margin_m) if cfg.clearance_preserving_shortcut else 0.0,
        )
        for a, b in zip(wps[:-1], wps[1:]):
            if not segment_is_free(a, b, grid, self.bounds):
                return False
            if depth_tree is not None and self._segment_dynamic_clearance(a, b, depth_tree, grid=grid) < cfg.reuse_depth_clearance_m:
                return False
            if (static_points is not None or static_esdf is not None) and self._segment_static_clearance(a, b, static_points, static_esdf, grid=grid) < static_req:
                return False
        return True

    def _apply_guide_hysteresis(
        self, p0: np.ndarray, goal_pt: np.ndarray, new_wps: np.ndarray, prev_waypoints: Any,
        velocity: Optional[np.ndarray], depth_tree: Optional[cKDTree], static_points, static_esdf: Optional[Any], grid: Any
    ) -> np.ndarray:
        cfg = self.config
        prev_cand = self._extract_prev_remaining(p0, goal_pt, prev_waypoints, grid)
        if prev_cand is None or len(new_wps) < 2:
            return new_wps
        if not self._polyline_is_safe(prev_cand, depth_tree, static_points, static_esdf, grid):
            return new_wps
        if static_points is not None or static_esdf is not None:
            prev_stat_min = self._polyline_min_static_clearance(prev_cand, static_points, static_esdf, grid)
            new_stat_min = self._polyline_min_static_clearance(new_wps, static_points, static_esdf, grid)
            if (
                np.isfinite(prev_stat_min)
                and np.isfinite(new_stat_min)
                and (new_stat_min - prev_stat_min) >= max(0.05, float(cfg.shortcut_clearance_tol_m))
            ):
                return new_wps
        d_prev = prev_cand[1] - prev_cand[0]
        d_new = new_wps[1] - new_wps[0]
        n_prev, n_new = float(np.linalg.norm(d_prev)), float(np.linalg.norm(d_new))
        if n_prev <= 1e-6 or n_new <= 1e-6:
            return new_wps
        u_prev, u_new = d_prev / n_prev, d_new / n_new
        goal_arr = np.asarray(goal_pt, dtype=float)
        prev_len = float(np.sum(np.linalg.norm(np.diff(prev_cand, axis=0), axis=1))) + float(np.linalg.norm(goal_arr - prev_cand[-1]))
        new_len = float(np.sum(np.linalg.norm(np.diff(new_wps, axis=0), axis=1)))
        if velocity is not None:
            v_arr = np.asarray(velocity, dtype=float).reshape(-1)
            if v_arr.shape == (3,) and np.all(np.isfinite(v_arr)):
                spd = float(np.linalg.norm(v_arr))
                if spd > float(cfg.guide_reverse_min_speed_mps):
                    v_hat = v_arr / spd
                    if float(np.dot(v_hat, u_new)) < float(cfg.guide_reverse_cos_threshold) and float(np.dot(v_hat, u_prev)) >= float(cfg.guide_reverse_cos_threshold):
                        if prev_len <= 1e-6 or new_len > prev_len * 0.5:
                            return prev_cand
                        return new_wps
        if float(np.dot(u_prev, u_new)) < 0.5:
            if new_len > prev_len * (1.0 - float(cfg.guide_hysteresis_improve_ratio)):
                return prev_cand
        return new_wps

    def escape_path_search(
        self,
        p0: np.ndarray,
        *,
        grid: Any = None,
        static_esdf: Optional[Any] = None,
        depth_points: Optional[np.ndarray] = None,
        gk_floor_static_m: float = 0.04,
        gk_floor_depth_m: float = 0.09,
        robot_radius_m: float = 0.10,
        max_expansions: int = 2048,
    ) -> Optional[List[np.ndarray]]:
        """SUPER-style Stage 1 escape search on uninflated/gk_floor grid.

        When ``p0`` lies inside ``plan_hard`` (``grid.inflated_occupied(p0)``)
        but outside ``gk_floor``, finds a short 26-connected path on the
        uninflated grid to the nearest ``not inflated_occupied`` cell so Stage 2
        ``GlobalAStar`` can plan from there.
        """
        import heapq

        g = self._snapshot_grid(grid)
        res = float(getattr(g, "resolution", 0.05) or 0.05)
        lower, upper = self.bounds
        lo = np.asarray(lower, dtype=float)
        hi = np.asarray(upper, dtype=float)
        start = np.asarray(p0, dtype=float).reshape(3)
        if not g.inflated_occupied([float(x) for x in start]):
            return [start]

        static_occ_fn = getattr(g, "static_occupied", None)
        depth_occ_fn = getattr(g, "depth_occupied", None)
        has_uninflated = callable(static_occ_fn) or callable(depth_occ_fn)
        if not has_uninflated:
            return None

        depth_tree = None
        if depth_points is not None:
            d_arr = np.asarray(depth_points, dtype=float).reshape(-1, 3)
            if len(d_arr) > 0:
                depth_tree = cKDTree(d_arr)
        esdf_fn = None
        if static_esdf is not None:
            esdf_fn = getattr(static_esdf, "query_trilinear", None) or getattr(
                static_esdf, "distance", None
            )

        def _gk_floor_ok(pt: np.ndarray) -> bool:
            if callable(esdf_fn):
                d_val = float(esdf_fn(pt.tolist()))
                if not np.isfinite(d_val) or (d_val - robot_radius_m) < gk_floor_static_m - 1e-6:
                    return False
            if depth_tree is not None:
                d_dyn, _ = depth_tree.query(pt)
                if float(d_dyn) - 0.5 * res - robot_radius_m < gk_floor_depth_m - 1e-6:
                    return False
            return True

        def _uninflated_free(pt: np.ndarray) -> bool:
            p_list = [float(x) for x in pt]
            if callable(static_occ_fn) and bool(static_occ_fn(p_list)):
                return False
            if callable(depth_occ_fn) and bool(depth_occ_fn(p_list)):
                return False
            return _gk_floor_ok(pt)

        if not _gk_floor_ok(start):
            return None

        neighbors = [
            (dx, dy, dz)
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dz in (-1, 0, 1)
            if not (dx == 0 and dy == 0 and dz == 0)
        ]
        heap: List[Tuple[float, Tuple[int, int, int]]] = [(0.0, (0, 0, 0))]
        g_cost: dict[Tuple[int, int, int], float] = {(0, 0, 0): 0.0}
        parent: dict[Tuple[int, int, int], Optional[Tuple[int, int, int]]] = {(0, 0, 0): None}
        expansions = 0

        while heap and expansions < int(max_expansions):
            cur_g, idx = heapq.heappop(heap)
            if cur_g > g_cost.get(idx, float("inf")) + 1e-9:
                continue
            pt = start + np.asarray(idx, dtype=float) * res
            if idx != (0, 0, 0) and not g.inflated_occupied([float(x) for x in pt]):
                chain: List[np.ndarray] = []
                cur: Optional[Tuple[int, int, int]] = idx
                while cur is not None:
                    chain.append(start + np.asarray(cur, dtype=float) * res)
                    cur = parent[cur]
                chain.reverse()
                if len(chain) >= 3:
                    short_chain: List[np.ndarray] = [chain[0]]
                    i = 0
                    step_len = max(0.5 * res, 1e-3)
                    while i < len(chain) - 1:
                        j = len(chain) - 1
                        while j > i + 1:
                            seg = chain[j] - chain[i]
                            dist = float(np.linalg.norm(seg))
                            n_steps = max(2, int(np.ceil(dist / step_len)) + 1)
                            ok = True
                            for k in range(1, n_steps):
                                probe = chain[i] + (k / float(n_steps)) * seg
                                if not _uninflated_free(probe):
                                    ok = False
                                    break
                            if ok:
                                break
                            j -= 1
                        short_chain.append(chain[j])
                        i = j
                    chain = short_chain
                return chain
            expansions += 1
            for dx, dy, dz in neighbors:
                n_idx = (idx[0] + dx, idx[1] + dy, idx[2] + dz)
                n_pt = start + np.asarray(n_idx, dtype=float) * res
                if np.any(n_pt < lo - 1e-9) or np.any(n_pt > hi + 1e-9):
                    continue
                if not _uninflated_free(n_pt):
                    continue
                step_cost = float(np.sqrt(dx * dx + dy * dy + dz * dz)) * res
                new_g = cur_g + step_cost
                if new_g + 1e-9 < g_cost.get(n_idx, float("inf")):
                    g_cost[n_idx] = new_g
                    parent[n_idx] = idx
                    heapq.heappush(heap, (new_g, n_idx))
        return None

    def guide_waypoints(
        self,
        p0: np.ndarray,
        goal_pt: np.ndarray,
        depth_points: Optional[np.ndarray] = None,
        static_points=None,
        static_esdf: Optional[Any] = None,
        *,
        grid: Any = None,
        velocity: Optional[np.ndarray] = None,
        prev_waypoints: Optional[Any] = None,
    ) -> np.ndarray:
        """Compute shortcutted and pruned local A* guide waypoints."""
        import sobits_intball2_gnc_cpp as _cpp

        # Snapshot the live OccupancyGrid so GlobalAStar's readLock never blocks
        # concurrent depth integration on the ROS callback thread.
        g = self._snapshot_grid(grid)

        lower, upper = self.bounds
        start = np.asarray(p0, dtype=float)
        goal = np.asarray(goal_pt, dtype=float)
        snap_vel = velocity if self.config.guide_hysteresis_enabled else None
        escape_prefix: Optional[List[np.ndarray]] = None
        if g.inflated_occupied([float(x) for x in start]):
            escape_prefix = self.escape_path_search(
                start,
                grid=g,
                static_esdf=static_esdf,
                depth_points=depth_points,
            )
            if escape_prefix is not None and len(escape_prefix) >= 1:
                start = np.asarray(escape_prefix[-1], dtype=float)
            else:
                snapped = self.nearest_free(start, grid=g, velocity=snap_vel)
                if snapped is None:
                    raise LocalPlanError("local A* failed: StartOccupied")
                start = snapped
        if g.inflated_occupied([float(x) for x in goal]):
            snapped = self.nearest_free(goal, grid=g)
            if snapped is None:
                raise LocalPlanError("local A* failed: GoalOccupied")
            goal = snapped

        cfg = self.config
        connectivity = (
            26
            if (cfg.clearance_aware_astar and int(cfg.astar_connectivity) == 6)
            else int(cfg.astar_connectivity)
        )
        search = _cpp.GlobalAStar(g, list(lower), list(upper), connectivity, 0, 0.0)
        if cfg.clearance_aware_astar:
            if hasattr(search, "set_clearance_config"):
                search.set_clearance_config(
                    enabled=True,
                    static_weight=float(cfg.astar_static_weight),
                    static_radius_m=float(cfg.astar_static_radius_m),
                    dynamic_weight=float(cfg.astar_dynamic_weight),
                    dynamic_radius_m=float(cfg.astar_dynamic_radius_m),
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

        if (
            cfg.guide_hysteresis_enabled
            and velocity is not None
            and hasattr(search, "set_start_heading_bias")
        ):
            v_arr = np.asarray(velocity, dtype=float).reshape(-1)
            if v_arr.shape == (3,) and np.all(np.isfinite(v_arr)):
                search.set_start_heading_bias(
                    [float(x) for x in v_arr],
                    weight=float(cfg.guide_reverse_penalty_weight),
                    radius_m=float(cfg.guide_reverse_penalty_radius_m),
                    min_speed_mps=float(cfg.guide_reverse_min_speed_mps),
                )

        result, path = search.search(list(start), list(goal))
        if result != _cpp.GlobalAStar.Result.Success:
            raise LocalPlanError(f"local A* failed: {result}")

        if escape_prefix is not None and len(escape_prefix) >= 2:
            main_points = [np.asarray(p, dtype=float) for p in path[:-1]] + [np.asarray(goal_pt, dtype=float)]
            if len(main_points) >= 2:
                main_wps = self.shortcut(
                    main_points,
                    depth_points=depth_points,
                    static_points=static_points,
                    static_esdf=static_esdf,
                    grid=g,
                )
            else:
                main_wps = np.asarray(main_points, dtype=float)
            wps = np.vstack([np.asarray(escape_prefix[:-1], dtype=float), main_wps])
        else:
            points = (
                [np.asarray(p0, dtype=float)]
                + [np.asarray(p, dtype=float) for p in path[1:-1]]
                + [np.asarray(goal_pt, dtype=float)]
            )
            if len(points) < 2:
                return np.array([np.asarray(p0, dtype=float), np.asarray(goal_pt, dtype=float)])

            wps = self.shortcut(
                points,
                depth_points=depth_points,
                static_points=static_points,
                static_esdf=static_esdf,
                grid=g,
            )
        deduped = [wps[0]]
        for wp in wps[1:]:
            if float(np.linalg.norm(wp - deduped[-1])) > 1e-6:
                deduped.append(wp)
        if len(deduped) < 2:
            deduped.append(np.asarray(goal_pt, dtype=float))

        depth_tree = (
            self._resolve_depth_tree(depth_points, grid=g)
            if cfg.clearance_preserving_shortcut
            else None
        )
        pruned = True
        while pruned and len(deduped) > 2:
            pruned = False
            for i in range(1, len(deduped) - 1):
                seg_in = float(np.linalg.norm(deduped[i] - deduped[i - 1]))
                seg_out = float(np.linalg.norm(deduped[i + 1] - deduped[i]))
                if (
                    min(seg_in, seg_out) < cfg.min_seg_len_m
                    and segment_is_free(deduped[i - 1], deduped[i + 1], g, self.bounds)
                ):
                    if cfg.clearance_preserving_shortcut:
                        orig_dyn = min(
                            self._segment_dynamic_clearance(
                                deduped[i - 1], deduped[i], depth_tree, grid=g
                            ),
                            self._segment_dynamic_clearance(
                                deduped[i], deduped[i + 1], depth_tree, grid=g
                            ),
                        )
                        orig_st = min(
                            self._segment_static_clearance(
                                deduped[i - 1], deduped[i], static_points, static_esdf, grid=g
                            ),
                            self._segment_static_clearance(
                                deduped[i], deduped[i + 1], static_points, static_esdf, grid=g
                            ),
                        )
                        if not self._chord_preserves_clearance(
                            deduped[i - 1],
                            deduped[i + 1],
                            orig_dyn,
                            orig_st,
                            depth_tree,
                            static_points=static_points,
                            static_esdf=static_esdf,
                            grid=g,
                        ):
                            continue
                    del deduped[i]
                    pruned = True
                    break
        new_wps = np.array(deduped)
        if cfg.guide_hysteresis_enabled and prev_waypoints is not None:
            hyst_depth_tree = (
                depth_tree
                if depth_tree is not None
                else self._resolve_depth_tree(depth_points, grid=g)
            )
            new_wps = self._apply_guide_hysteresis(
                np.asarray(p0, dtype=float),
                np.asarray(goal_pt, dtype=float),
                new_wps,
                prev_waypoints,
                velocity,
                hyst_depth_tree,
                static_points,
                static_esdf,
                g,
            )
        return new_wps

    def truncate_waypoints(self, wps: np.ndarray, *, grid: Any = None) -> tuple[np.ndarray, bool]:
        """Truncate waypoints at ``horizon_m`` (and ``max_segments`` if configured)."""
        cfg = self.config
        if len(wps) < 2:
            return np.asarray(wps, dtype=float), False
        out = [np.asarray(wps[0], dtype=float)]
        acc = 0.0
        truncated = False
        for a, b in zip(wps[:-1], wps[1:]):
            seg = float(np.linalg.norm(b - a))
            too_far = acc + seg > cfg.horizon_m
            too_many = cfg.max_segments is not None and len(out) - 1 >= cfg.max_segments
            if (too_far or too_many) and len(out) >= 2:
                truncated = True
                break
            out.append(np.asarray(b, dtype=float))
            acc += seg

        if cfg.truncate_fix_stub and len(out) >= 3:
            min_stub = float(cfg.truncate_min_stub_len_m)
            last_seg = float(np.linalg.norm(out[-1] - out[-2]))
            if last_seg < min_stub:
                if truncated:
                    # Drop the degenerate final stub before v_tail; truncated remains True.
                    out.pop()
                elif segment_is_free(out[-3], out[-1], (self.grid if grid is None else grid), self.bounds):
                    # Merge short final stub into preceding segment when reaching local goal.
                    out[-2] = out[-1]
                    out.pop()

        return np.array(out), truncated

    def static_clearance(self, probe: np.ndarray, static_points, *, grid: Any = None) -> float:
        """Minimum surface clearance [m] from ``probe`` points to ``static_points``."""
        walls = np.asarray(static_points, dtype=float).reshape(-1, 3)
        if not len(walls) or not len(probe):
            return float("inf")
        if (
            self._static_tree is None
            or static_points is not self._static_points_ref
            or walls.shape != self._static_tree_shape
        ):
            self._static_tree = cKDTree(walls)
            self._static_points_ref = static_points
            self._static_tree_shape = walls.shape
        g = self.grid if grid is None else grid
        d, _ = self._static_tree.query(probe)
        return float(np.min(d)) - 0.5 * float(g.resolution)

    def tail_clearance_ok(
        self, tail_traj, static_points, depth_points: np.ndarray, *, grid: Any = None
    ) -> bool:
        """Check depth and static clearance along a sliced tail trajectory."""
        g = self.grid if grid is None else grid
        step = self.config.tail_probe_dt_s
        dur = tail_traj.duration
        t_probe = np.arange(0.0, dur, step)
        if len(t_probe) == 0 or dur - t_probe[-1] > 1e-9:
            t_probe = np.append(t_probe, dur)
        probe, _, _ = tail_traj.sample_many(t_probe)
        if not len(probe):
            return True
        if len(depth_points):
            d, _ = cKDTree(depth_points).query(probe)
            if float(np.min(d)) - 0.5 * float(g.resolution) < self.config.reuse_depth_clearance_m:
                return False
        return self.static_clearance(probe, static_points, grid=g) >= self.config.reuse_static_clearance_m

    def reuse_tail(
        self,
        p0: np.ndarray,
        v0: np.ndarray,
        static_points,
        depth_points: np.ndarray,
        active: Optional[LocalPlan],
        t_active: float,
        ignore_ending: bool = False,
        *,
        grid: Any = None,
    ) -> tuple[Optional[Any], str]:
        """Check whether the active plan's remaining tail can be reused."""
        if active is None:
            return None, "no-active-plan"
        cfg = self.config
        if t_active < -1e-9:
            return None, "position-mismatch"
        t_clamped = float(np.clip(t_active, 0.0, active.trajectory.duration))
        p_act, v_act, _ = active.trajectory.sample(t_clamped)
        if float(np.linalg.norm(p_act - p0)) > cfg.reuse_pos_tol_m:
            return None, "position-mismatch"
        if float(np.linalg.norm(v_act - v0)) > cfg.reuse_vel_tol_mps:
            return None, "velocity-mismatch"
        rem_s = float(active.trajectory.duration - t_clamped)
        if rem_s < cfg.reuse_min_remaining_s:
            return None, "tail-exhausted"

        tail_traj = active.trajectory.slice_from(t_clamped)
        if not ignore_ending and not active.reaches_goal:
            end_pos, _, _ = active.trajectory.sample(active.trajectory.duration)
            rem_m = float(np.linalg.norm(end_pos - p0))
            regen_m = float(active.info.get("regen_remaining_m", cfg.regen_remaining_m))
            regen_s = float(active.info.get("regen_remaining_s", cfg.regen_remaining_s))
            if rem_m < regen_m or rem_s < regen_s:
                return None, "tail-ending"

        if not self.tail_clearance_ok(tail_traj, static_points, depth_points, grid=grid):
            return None, "tail-clearance"
        return tail_traj, "ok"
