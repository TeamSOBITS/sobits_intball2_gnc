#!/usr/bin/env python3
"""Shared route lookahead, local A* guiding, and tail-reuse logic for local planners."""

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from scipy.spatial import cKDTree

from sobits_intball2_gnc.guidance.planners.common.local_plan import (
    LocalPlan,
    LocalPlanError,
)
from sobits_intball2_gnc.guidance.search.path_shortcut import segment_is_free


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

    def walked_goal(self, p0: np.ndarray) -> tuple[np.ndarray, bool]:
        """Select a grid-free local goal along the route from ``p0``."""
        cfg = self.config
        target0, is_final = self.route.local_target(p0, cfg.lookahead_m)
        if is_final:
            return np.asarray(target0, dtype=float), True
        if not self.grid.inflated_occupied([float(x) for x in target0]):
            return np.asarray(target0, dtype=float), False
        s0 = self.route.arclength_of_closest(target0)
        s = s0
        s_end = min(s0 + cfg.goal_walk_max_m, self.route.length_m)
        while s <= s_end:
            pt = self.route.point_at(s)
            if not self.grid.inflated_occupied([float(x) for x in pt]):
                return pt, s >= self.route.length_m - 1e-9
            s += cfg.goal_walk_step_m
        goal = self.route.points[-1]
        if not self.grid.inflated_occupied([float(x) for x in goal]):
            return np.asarray(goal, dtype=float), True
        raise LocalPlanError(f"no grid-free local goal within {cfg.goal_walk_max_m:.1f} m")

    def nearest_free(self, p: np.ndarray, max_r: Optional[float] = None) -> Optional[np.ndarray]:
        """Find the nearest in-bounds free point to ``p`` within ``max_r``."""
        step = float(self.grid.resolution)
        limit = self.config.nearest_free_max_r_m if max_r is None else float(max_r)
        lower, upper = self.bounds
        p = np.asarray(p, dtype=float)

        def free(q: np.ndarray) -> bool:
            return bool(
                np.all(q >= lower)
                and np.all(q <= upper)
                and not self.grid.inflated_occupied([float(x) for x in q])
            )

        if free(p):
            return p
        r = step
        while r <= limit + 1e-9:
            for dx in (-r, 0.0, r):
                for dy in (-r, 0.0, r):
                    for dz in (-r, 0.0, r):
                        if dx == 0.0 and dy == 0.0 and dz == 0.0:
                            continue
                        q = p + np.array([dx, dy, dz])
                        if free(q):
                            return q
            r += step
        return None

    def shortcut(self, points: list[np.ndarray]) -> list[np.ndarray]:
        """Greedy backward shortcutting along free line segments."""
        # Keep endpoints even if inside inflation; path_shortcut.shortcut_path rejects them.
        out = [points[0]]
        i = 0
        while i < len(points) - 1:
            j = len(points) - 1
            while j > i + 1 and not segment_is_free(points[i], points[j], self.grid, self.bounds):
                j -= 1
            out.append(points[j])
            i = j
        return out

    def guide_waypoints(self, p0: np.ndarray, goal_pt: np.ndarray) -> np.ndarray:
        """Compute shortcutted and pruned local A* guide waypoints."""
        import sobits_intball2_gnc_cpp as _cpp

        lower, upper = self.bounds
        start = np.asarray(p0, dtype=float)
        goal = np.asarray(goal_pt, dtype=float)
        if self.grid.inflated_occupied([float(x) for x in start]):
            snapped = self.nearest_free(start)
            if snapped is None:
                raise LocalPlanError("local A* failed: StartOccupied")
            start = snapped
        if self.grid.inflated_occupied([float(x) for x in goal]):
            snapped = self.nearest_free(goal)
            if snapped is None:
                raise LocalPlanError("local A* failed: GoalOccupied")
            goal = snapped

        search = _cpp.GlobalAStar(self.grid, list(lower), list(upper), 6, 0, 0.0)
        result, path = search.search(list(start), list(goal))
        if result != _cpp.GlobalAStar.Result.Success:
            raise LocalPlanError(f"local A* failed: {result}")

        points = (
            [np.asarray(p0, dtype=float)]
            + [np.asarray(p, dtype=float) for p in path[1:-1]]
            + [np.asarray(goal_pt, dtype=float)]
        )
        if len(points) < 2:
            return np.array([np.asarray(p0, dtype=float), np.asarray(goal_pt, dtype=float)])

        wps = self.shortcut(points)
        deduped = [wps[0]]
        for wp in wps[1:]:
            if float(np.linalg.norm(wp - deduped[-1])) > 1e-6:
                deduped.append(wp)
        if len(deduped) < 2:
            deduped.append(np.asarray(goal_pt, dtype=float))

        pruned = True
        while pruned and len(deduped) > 2:
            pruned = False
            for i in range(1, len(deduped) - 1):
                seg_in = float(np.linalg.norm(deduped[i] - deduped[i - 1]))
                seg_out = float(np.linalg.norm(deduped[i + 1] - deduped[i]))
                if (
                    min(seg_in, seg_out) < self.config.min_seg_len_m
                    and segment_is_free(deduped[i - 1], deduped[i + 1], self.grid, self.bounds)
                ):
                    del deduped[i]
                    pruned = True
                    break
        return np.array(deduped)

    def truncate_waypoints(self, wps: np.ndarray) -> tuple[np.ndarray, bool]:
        """Truncate waypoints at ``horizon_m`` (and ``max_segments`` if configured)."""
        cfg = self.config
        if len(wps) < 2:
            return np.asarray(wps, dtype=float), False
        out = [np.asarray(wps[0], dtype=float)]
        acc = 0.0
        for a, b in zip(wps[:-1], wps[1:]):
            seg = float(np.linalg.norm(b - a))
            too_far = acc + seg > cfg.horizon_m
            too_many = cfg.max_segments is not None and len(out) - 1 >= cfg.max_segments
            if (too_far or too_many) and len(out) >= 2:
                return np.array(out), True
            out.append(np.asarray(b, dtype=float))
            acc += seg
        return np.array(out), False

    def static_clearance(self, probe: np.ndarray, static_points) -> float:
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
        d, _ = self._static_tree.query(probe)
        return float(np.min(d)) - 0.5 * float(self.grid.resolution)

    def tail_clearance_ok(self, tail_traj, static_points, depth_points: np.ndarray) -> bool:
        """Check depth and static clearance along a sliced tail trajectory."""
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
            if float(np.min(d)) - 0.5 * float(self.grid.resolution) < self.config.reuse_depth_clearance_m:
                return False
        return self.static_clearance(probe, static_points) >= self.config.reuse_static_clearance_m

    def reuse_tail(
        self,
        p0: np.ndarray,
        v0: np.ndarray,
        static_points,
        depth_points: np.ndarray,
        active: Optional[LocalPlan],
        t_active: float,
        ignore_ending: bool = False,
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

        if not self.tail_clearance_ok(tail_traj, static_points, depth_points):
            return None, "tail-clearance"
        return tail_traj, "ok"
