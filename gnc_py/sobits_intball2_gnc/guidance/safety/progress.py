#!/usr/bin/env python3
"""Progress stall detectors for SafetyGatekeeper (3D ProgressChecker & HardProgressTracker)."""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np

from sobits_intball2_gnc.guidance.safety.types import _quat_angle_deg


class ProgressChecker:
    """3D ProgressChecker: detects lack of net goal-distance, spatial, or attitude progress."""

    def __init__(
        self,
        window_s: float = 18.0,
        min_net_dist_m: float = 0.08,
        min_angle_deg: float = 15.0,
        spatial_progress_m: float = 0.25,
    ) -> None:
        self.window_s = float(window_s)
        self.min_net_dist_m = float(min_net_dist_m)
        self.min_angle_deg = float(min_angle_deg)
        self.spatial_progress_m = float(spatial_progress_m)
        self._best_goal_dist: Optional[float] = None
        self._anchor_pos: Optional[np.ndarray] = None
        self._ref_quat: Optional[np.ndarray] = None
        self._last_progress_t: Optional[float] = None
        self._paused_accum_s: float = 0.0
        self._last_paused_t: Optional[float] = None
        self.stalled: bool = False

    def reset(self) -> None:
        self._best_goal_dist = None
        self._anchor_pos = None
        self._ref_quat = None
        self._last_progress_t = None
        self._paused_accum_s = 0.0
        self._last_paused_t = None
        self.stalled = False

    def update(
        self,
        t_now: float,
        pos: np.ndarray,
        quat_xyzw: Optional[np.ndarray],
        goal_pos: Optional[np.ndarray],
        *,
        paused: bool = False,
        goal_reached: bool = False,
    ) -> bool:
        """Update progress state; returns True when stalled over ``window_s``."""
        if goal_pos is None or goal_reached:
            self.stalled = False
            return False
        g_arr = np.asarray(goal_pos, dtype=float).reshape(3)
        p_arr = np.asarray(pos, dtype=float).reshape(3)
        if not (np.all(np.isfinite(g_arr)) and np.all(np.isfinite(p_arr))):
            return self.stalled
        d_goal = float(np.linalg.norm(g_arr - p_arr))
        q_arr = None if quat_xyzw is None else np.asarray(quat_xyzw, dtype=float).reshape(4).copy()

        if self._best_goal_dist is None or self._last_progress_t is None or self._anchor_pos is None:
            self._best_goal_dist = d_goal
            self._anchor_pos = p_arr.copy()
            self._ref_quat = q_arr
            self._last_progress_t = float(t_now)
            self._last_paused_t = float(t_now) if paused else None
            self.stalled = False
            return False

        if paused:
            if self._last_paused_t is not None:
                self._paused_accum_s += max(0.0, float(t_now) - self._last_paused_t)
            self._last_paused_t = float(t_now)
            return self.stalled
        if self._last_paused_t is not None:
            self._paused_accum_s += max(0.0, float(t_now) - self._last_paused_t)
            self._last_paused_t = None

        dist_progressed = d_goal <= (self._best_goal_dist - self.min_net_dist_m)
        ang_progressed = _quat_angle_deg(q_arr, self._ref_quat) >= self.min_angle_deg
        spatial_progressed = float(np.linalg.norm(p_arr - self._anchor_pos)) >= self.spatial_progress_m
        if dist_progressed or ang_progressed or spatial_progressed:
            if d_goal < self._best_goal_dist:
                self._best_goal_dist = d_goal
            self._anchor_pos = p_arr.copy()
            self._ref_quat = q_arr
            self._last_progress_t = float(t_now)
            self._paused_accum_s = 0.0
            self.stalled = False
            return False

        active_elapsed = (float(t_now) - self._last_progress_t) - self._paused_accum_s
        self.stalled = active_elapsed >= self.window_s - 1e-9
        return self.stalled


class HardProgressTracker:
    """2nd-stage net-progress stall detector (goal distance or along-route progress)."""

    def __init__(
        self,
        window_s: float = 0.0,
        min_net_dist_m: float = 0.08,
        regrace_s: float = 15.0,
        route_lateral_m: float = 0.75,
        escape_dist_m: float = 0.25,
    ) -> None:
        self.window_s = float(window_s)
        self.min_net_dist_m = float(min_net_dist_m)
        self.regrace_s = float(regrace_s)
        self.route_lateral_m = float(route_lateral_m)
        self.escape_dist_m = float(escape_dist_m)
        self._route_pts: Optional[np.ndarray] = None
        self._route_cum_s: Optional[np.ndarray] = None
        self._best_d: Optional[float] = None
        self._best_s: Optional[float] = None
        self._last_t: Optional[float] = None
        self._stall_anchor_pos: Optional[np.ndarray] = None
        self._max_escape_dist_m: float = 0.0
        self.active_s: float = 0.0
        self.stalled: bool = False
        self.fired: bool = False
        self.fire_count: int = 0

    def set_route(self, pts: Any) -> None:
        """Precompute cumulative arc-length ``s`` along a 3D route polyline."""
        if pts is None:
            self._route_pts = None
            self._route_cum_s = None
            self._best_s = None
            return
        arr = np.asarray(pts, dtype=float)
        if arr.size == 0:
            self._route_pts = None
            self._route_cum_s = None
            self._best_s = None
            return
        arr = arr.reshape(-1, 3)
        if len(arr) < 2 or not np.all(np.isfinite(arr)):
            self._route_pts = None
            self._route_cum_s = None
            self._best_s = None
            return
        seg_lens = np.linalg.norm(np.diff(arr, axis=0), axis=1)
        cum_s = np.concatenate([[0.0], np.cumsum(seg_lens)])
        self._route_pts = arr.copy()
        self._route_cum_s = cum_s
        self._best_s = None

    def reset(self) -> None:
        self._best_d = None
        self._best_s = None
        self._last_t = None
        self._stall_anchor_pos = None
        self._max_escape_dist_m = 0.0
        self.active_s = 0.0
        self.stalled = False
        self.fired = False
        self.fire_count = 0

    def _project_onto_route(self, pos: np.ndarray) -> Tuple[bool, float, float]:
        if self._route_pts is None or self._route_cum_s is None or len(self._route_pts) < 2:
            return False, 0.0, float("inf")
        best_lat = float("inf")
        best_s = 0.0
        for i in range(len(self._route_pts) - 1):
            p0 = self._route_pts[i]
            d_vec = self._route_pts[i + 1] - p0
            seg_len2 = float(np.dot(d_vec, d_vec))
            if seg_len2 <= 1e-18:
                proj = p0
                u = 0.0
            else:
                u = float(np.clip(np.dot(pos - p0, d_vec) / seg_len2, 0.0, 1.0))
                proj = p0 + u * d_vec
            lat = float(np.linalg.norm(pos - proj))
            if lat < best_lat:
                best_lat = lat
                best_s = float(self._route_cum_s[i]) + u * float(np.sqrt(seg_len2))
        return True, best_s, best_lat

    def update(
        self,
        t: float,
        pos: np.ndarray,
        goal: Optional[np.ndarray],
        *,
        paused: bool = False,
    ) -> bool:
        """Update hard-progress timer; returns True when stalled over ``window_s``."""
        if self.window_s <= 0.0 or goal is None:
            self.stalled = False
            return False
        p_arr = np.asarray(pos, dtype=float).reshape(3)
        g_arr = np.asarray(goal, dtype=float).reshape(3)
        if not (np.all(np.isfinite(p_arr)) and np.all(np.isfinite(g_arr))):
            return self.stalled

        t_now = float(t)
        d_goal = float(np.linalg.norm(g_arr - p_arr))
        route_ok, s_now, lat_now = self._project_onto_route(p_arr)

        if self._last_t is None or self._best_d is None:
            self._last_t = t_now
            self._best_d = d_goal
            self._best_s = s_now if route_ok else None
            self.active_s = 0.0
            self.stalled = False
            return False

        dt = float(np.clip(t_now - self._last_t, 0.0, 1.0))
        self._last_t = t_now
        if not paused:
            self.active_s += dt

        if route_ok and self._best_s is None:
            self._best_s = s_now

        dist_improved = d_goal <= (self._best_d - self.min_net_dist_m)
        route_improved = (
            route_ok
            and self._best_s is not None
            and lat_now <= self.route_lateral_m
            and s_now >= (self._best_s + self.min_net_dist_m)
        )
        self._best_d = min(self._best_d, d_goal)
        if route_ok and lat_now <= self.route_lateral_m and self._best_s is not None:
            self._best_s = max(self._best_s, s_now)

        if dist_improved or route_improved:
            self.active_s = 0.0
            self.fired = False
            self.stalled = False
            self._stall_anchor_pos = None
            self._max_escape_dist_m = 0.0
            return False

        if not self.fired:
            self._stall_anchor_pos = None
            self._max_escape_dist_m = 0.0
        elif not paused:
            # Why: during post-stall re-grace, allow an active 3D detour around an
            # obstacle to extend grace only on strictly increasing radial distance
            # from the resume anchor, so static deadlocks and fixed-amplitude
            # oscillations still abort after regrace_s.
            if self._stall_anchor_pos is None:
                self._stall_anchor_pos = p_arr.copy()
                self._max_escape_dist_m = 0.0
            else:
                escape_disp = float(np.linalg.norm(p_arr - self._stall_anchor_pos))
                if escape_disp >= self._max_escape_dist_m + self.escape_dist_m - 1e-9:
                    self._max_escape_dist_m = escape_disp
                    self.active_s = max(0.0, self.window_s - self.regrace_s)
                    self.stalled = False
                    return False

        self.stalled = self.active_s >= self.window_s - 1e-9
        return self.stalled

