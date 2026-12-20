#!/usr/bin/env python3
"""Static wall-escape FSM subcontroller (ROS-agnostic).

Extracts the Trial 2 static wall-escape state machine (``IDLE``, ``LOOK``,
``PUSH``, ``SETTLE``, ``ABORT``) and its linear escape trajectory helper from
:class:`ReplanTrajectoryTracker`.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from sobits_intball2_gnc.guidance.safety.backup_generator import (
    _static_clearance_per_point,
)
from sobits_intball2_gnc.guidance.utils.static_escape import (
    SINGLE_STEREO_CAMERA_AXES,
    STEREO_DA3_CAMERA_AXES,
    is_camera_aligned,
    segment_known_free,
    select_escape_camera_axis,
    select_escape_direction,
)

_ZERO3 = np.zeros(3)
# Int-Ball2 camera mount offset (ib2.urdf: cameraF_joint/cameraL_joint = 0.14 m)
# and conservative forward FOV half-angle (virtual_camera.yaml 40 deg half-FOV
# minus 15 deg align tol and 2.5 cm stereo lateral offset margin).
STATIC_ESCAPE_CAMERA_OFFSET_M = 0.14
STATIC_ESCAPE_FOV_HALF_ANGLE_DEG = 20.0


class StaticEscapeTrajectory:
    """Linear constant-speed escape trajectory passed to SafetyGatekeeper during PUSH."""

    def __init__(self, p_start, direction, speed_mps, duration_s):
        self._p0 = np.asarray(p_start, dtype=float).reshape(3)
        self._u = np.asarray(direction, dtype=float).reshape(3)
        self._v = float(speed_mps) * self._u
        self.duration = max(1e-3, float(duration_s))

    def sample(self, t):
        tau = float(np.clip(t, 0.0, self.duration))
        pos = self._p0 + tau * self._v
        vel = self._v.copy() if tau < self.duration - 1e-9 else _ZERO3.copy()
        return pos, vel, _ZERO3.copy()


def has_new_depth_obs(prev_token, cur_token) -> bool:
    if prev_token is None or cur_token is None:
        return False
    return any(cur is not None and cur != prev for cur, prev in zip(cur_token, prev_token))


class StaticEscapeEngine:
    """Manages the ``IDLE -> LOOK -> PUSH -> SETTLE -> IDLE`` static wall-escape FSM."""

    def __init__(
        self,
        *,
        goal: np.ndarray,
        forward_axis: np.ndarray,
        obstacle_map,
        enabled: bool = False,
        speed_mps: float = 0.04,
        max_dist_m: float = 0.25,
        look_timeout_s: float = 6.0,
        push_timeout_s: float = 9.25,
        max_attempts: int = 2,
        align_tol_deg: float = 15.0,
        static_hard_floor_m: float = 0.04,
        static_resume_margin_m: float = 0.02,
        robot_radius_m: float = 0.10,
        plan_hard_static_m: float = 0.08,
    ) -> None:
        self._goal = np.asarray(goal, dtype=float)
        self._forward_axis = np.asarray(forward_axis, dtype=float)
        self._map = obstacle_map
        self.enabled = bool(enabled)
        self.speed_mps = max(1e-3, float(speed_mps))
        self.max_dist_m = max(1e-3, float(max_dist_m))
        self.look_timeout_s = max(0.1, float(look_timeout_s))
        self.push_timeout_s = max(0.1, float(push_timeout_s))
        self.max_attempts = max(0, int(max_attempts))
        self.align_tol_deg = max(1.0, float(align_tol_deg))
        self.static_hard_floor_m = max(0.0, float(static_hard_floor_m))
        self.static_resume_margin_m = max(0.0, float(static_resume_margin_m))
        self.robot_radius_m = max(0.0, float(robot_radius_m))
        self.plan_hard_static_m = max(0.0, float(plan_hard_static_m))
        self.trigger_m = self.static_hard_floor_m + self.static_resume_margin_m
        self.exit_m = max(
            self.plan_hard_static_m + 0.01,
            self.static_hard_floor_m + self.static_resume_margin_m + 0.02,
        )
        self.reset(reset_attempts=True)

    def reset(self, *, reset_attempts: bool = False) -> None:
        self.state = "IDLE"
        if reset_attempts:
            self.attempts = 0
            self.goal_start_checked = False
        self.p0 = None
        self.direction = None
        self.dist = 0.0
        self.look_start_t = None
        self.aligned_t = None
        self.aligned_obs_token = None
        self.push_start_t = None
        self.push_s = 0.0
        self.traj = None

    def clear_active(self) -> None:
        self.reset(reset_attempts=False)

    def make_clearance_fn(self):
        static_esdf = getattr(self._map, "static_esdf", None)
        static_pts = getattr(self._map, "static_points", None)
        grid = getattr(self._map, "grid", None)
        half_res = 0.5 * float(getattr(grid, "resolution", 0.0)) if grid is not None else 0.0
        r_robot = self.robot_radius_m
        if static_esdf is not None:
            query_one = getattr(static_esdf, "query_trilinear", None) or getattr(
                static_esdf, "distance", None
            )
            query_batch = getattr(static_esdf, "query_batch", None)
            if callable(query_one):
                def _fn(pt):
                    v = float(query_one(np.asarray(pt, dtype=float).reshape(3).tolist()))
                    return -float("inf") if not np.isfinite(v) else (v - r_robot)
                return _fn
            if callable(query_batch):
                def _fn(pt):
                    vals = np.asarray(
                        query_batch(np.asarray(pt, dtype=float).reshape(1, 3)), dtype=float
                    ).reshape(-1)
                    if vals.size == 0 or not np.all(np.isfinite(vals)):
                        return -float("inf")
                    return float(vals[0]) - r_robot
                return _fn
        if static_pts is not None:
            pts_arr = np.asarray(static_pts, dtype=float).reshape(-1, 3)
            if len(pts_arr) > 0:
                tree = cKDTree(pts_arr)
                def _fn(pt):
                    d, _ = tree.query(np.asarray(pt, dtype=float).reshape(3))
                    return float(d) - half_res - r_robot
                return _fn
        return lambda _pt: float("inf")

    def static_clearance_at(self, pos_arr: np.ndarray) -> float:
        static_esdf = getattr(self._map, "static_esdf", None)
        static_pts = getattr(self._map, "static_points", None)
        grid = getattr(self._map, "grid", None)
        half_res = 0.5 * float(getattr(grid, "resolution", 0.0)) if grid is not None else 0.0
        vals = _static_clearance_per_point(
            np.asarray(pos_arr, dtype=float).reshape(1, 3),
            static_points=static_pts,
            static_esdf=static_esdf,
            half_res=half_res,
            robot_radius_m=self.robot_radius_m,
        )
        return float(vals[0]) if vals.size > 0 else float("inf")

    def is_triggered(self, pos_arr: np.ndarray) -> bool:
        """Return True if ``pos_arr`` is inside static trigger clearance or static occupied grid."""
        p = np.asarray(pos_arr, dtype=float).reshape(3)
        d_stat = self.static_clearance_at(p)
        if np.isfinite(d_stat) and d_stat < self.trigger_m:
            return True
        grid = getattr(self._map, "grid", None)
        static_occ_fn = getattr(grid, "static_occupied", None) if grid is not None else None
        if callable(static_occ_fn):
            return bool(static_occ_fn(p.tolist()))
        return False

    def escape_camera_axes(self):
        depth_source = str(
            getattr(self._map, "depth_source", getattr(self._map, "_depth_source", "")) or ""
        ).lower()
        if depth_source == "stereo_da3":
            return STEREO_DA3_CAMERA_AXES
        if depth_source == "stereo":
            return SINGLE_STEREO_CAMERA_AXES
        profiles_fn = getattr(self._map, "depth_source_profiles", None)
        if callable(profiles_fn):
            try:
                profs = profiles_fn() or {}
                if "stereo" in profs and "da3" in profs:
                    return STEREO_DA3_CAMERA_AXES
            except Exception:
                pass
        return {"main": tuple(float(x) for x in self._forward_axis)}

    def enter_select(self, t: float, pos_now: np.ndarray) -> tuple[str | None, np.ndarray | None]:
        """Select escape direction and transition to ``PUSH``, ``LOOK``, or ``ABORT``.

        Returns ``(failed_msg, new_p_hold)``.
        """
        if self.attempts >= self.max_attempts:
            self.state = "ABORT"
            return "static_escape_infeasible", None
        self.attempts += 1
        clearance_fn = self.make_clearance_fn()
        sel = select_escape_direction(
            pos_now,
            clearance_fn,
            self._goal,
            max_dist_m=self.max_dist_m,
            target_clearance_m=self.exit_m,
        )
        if sel is None:
            self.state = "ABORT"
            return "static_escape_infeasible", None
        self.p0 = pos_now.copy()
        self.direction = np.asarray(sel.direction, dtype=float).reshape(3)
        self.dist = float(sel.escape_dist_m)
        new_p_hold = pos_now.copy()
        grid = getattr(self._map, "grid", None)
        if segment_known_free(
            grid,
            self.p0,
            self.direction,
            self.dist,
            robot_radius_m=self.robot_radius_m,
            now_s=float(t),
            fov_half_angle_deg=STATIC_ESCAPE_FOV_HALF_ANGLE_DEG,
            camera_offset_m=STATIC_ESCAPE_CAMERA_OFFSET_M,
        ):
            self.state = "PUSH"
            self.push_start_t = float(t)
            self.push_s = 0.0
            traj_dur = max(self.dist, self.max_dist_m) / self.speed_mps
            self.traj = StaticEscapeTrajectory(
                self.p0,
                self.direction,
                self.speed_mps,
                traj_dur,
            )
        else:
            self.state = "LOOK"
            self.look_start_t = float(t)
            self.aligned_t = None
            self.aligned_obs_token = None
        return None, new_p_hold

    def should_check_start(
        self,
        *,
        goal_reached: bool,
        gk_non_nominal: bool,
        awaiting_post_recovery_replan: bool,
    ) -> bool:
        return (
            self.enabled
            and not goal_reached
            and self.state == "IDLE"
            and not gk_non_nominal
            and ((not self.goal_start_checked) or awaiting_post_recovery_replan)
        )

    def check_look_alignment_and_transition(self, t: float, q_raw, sel, obs_token_fn) -> None:
        q_meas = (
            np.asarray(q_raw, dtype=float).ravel()
            if q_raw is not None
            else np.empty(0, dtype=float)
        )
        meas_aligned = (
            q_meas.size == 4
            and bool(np.all(np.isfinite(q_meas)))
            and float(np.linalg.norm(q_meas)) > 1e-12
            and is_camera_aligned(
                self.direction,
                q_meas,
                {sel.camera_name: sel.axis_body},
                max_angle_deg=self.align_tol_deg,
            )
        )
        if not meas_aligned:
            self.aligned_t = None
            self.aligned_obs_token = None
        elif self.aligned_t is None:
            self.aligned_t = float(t)
            self.aligned_obs_token = obs_token_fn()
        else:
            cur_tok = obs_token_fn()
            if has_new_depth_obs(self.aligned_obs_token, cur_tok):
                grid = getattr(self._map, "grid", None)
                if segment_known_free(
                    grid,
                    self.p0,
                    self.direction,
                    self.dist,
                    robot_radius_m=self.robot_radius_m,
                    now_s=float(t),
                    fov_half_angle_deg=STATIC_ESCAPE_FOV_HALF_ANGLE_DEG,
                    camera_offset_m=STATIC_ESCAPE_CAMERA_OFFSET_M,
                ):
                    self.state = "PUSH"
                    self.push_start_t = float(t)
                    self.push_s = 0.0
                    traj_dur = max(self.dist, self.max_dist_m) / self.speed_mps
                    self.traj = StaticEscapeTrajectory(
                        self.p0,
                        self.direction,
                        self.speed_mps,
                        traj_dur,
                    )
                else:
                    self.aligned_obs_token = cur_tok

    def select_look_camera(self, q_curr: np.ndarray):
        return select_escape_camera_axis(self.direction, q_curr, self.escape_camera_axes())
