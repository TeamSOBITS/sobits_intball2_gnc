#!/usr/bin/env python3
"""Camera FOV alignment and departure look-before-moving subcontroller.

Extracts the FOV-gating hysteresis, ``q_plan`` FOV override hysteresis, and
departure look-before-moving state machine from :class:`ReplanTrajectoryTracker`.
"""
from __future__ import annotations

import numpy as np

from sobits_intball2_gnc.guidance.utils.braking_cap import (
    DEFAULT_MAX_ANGLE_DEG,
    DEFAULT_MIN_SPEED_MPS,
    DEFAULT_RETREAT_MAX_SPEED_MPS,
    angle_between_vectors_deg,
    camera_axis_world,
    compute_visible_free_distance,
)


class FovAligner:
    """Manages camera FOV alignment hysteresis and departure look-before-moving."""

    def __init__(
        self,
        *,
        forward_axis: np.ndarray,
        fov_alignment_enabled: bool = False,
        fov_alignment_max_angle_deg: float = DEFAULT_MAX_ANGLE_DEG,
        fov_alignment_min_speed_mps: float = DEFAULT_MIN_SPEED_MPS,
        fov_alignment_retreat_max_speed_mps: float = DEFAULT_RETREAT_MAX_SPEED_MPS,
        fov_hysteresis_deg: float = 5.0,
        departure_look_enabled: bool = True,
        departure_look_commit_dist_m: float = 1.0,
        departure_look_align_tol_deg: float = 15.0,
        departure_look_frame_wait_s: float = 1.5,
        departure_look_timeout_s: float = 6.0,
        departure_look_max_wait_s: float = 10.0,
        unknown_gap_tolerance_cells: int = 0,
    ) -> None:
        self._forward_axis = np.asarray(forward_axis, dtype=float)
        self.enabled = bool(fov_alignment_enabled)
        self.max_angle_deg = float(fov_alignment_max_angle_deg)
        self.min_speed_mps = float(fov_alignment_min_speed_mps)
        self.retreat_max_speed_mps = float(fov_alignment_retreat_max_speed_mps)
        self.hysteresis_deg = max(0.0, float(fov_hysteresis_deg))
        self.exit_angle_deg = max(0.0, self.max_angle_deg - self.hysteresis_deg)
        self._unknown_gap_tolerance_cells = max(0, int(unknown_gap_tolerance_cells))

        self.qplan_override_active = False
        self.hold_active = False
        self.last_angle_deg = 0.0
        self.last_hold = False

        self.departure_look_enabled = bool(departure_look_enabled)
        self.departure_look_commit_dist_m = max(0.0, float(departure_look_commit_dist_m))
        self.departure_look_align_tol_deg = max(1.0, float(departure_look_align_tol_deg))
        self.departure_look_frame_wait_s = max(0.0, float(departure_look_frame_wait_s))
        self.departure_look_timeout_s = max(0.1, float(departure_look_timeout_s))
        self.departure_look_max_wait_s = max(
            self.departure_look_timeout_s, float(departure_look_max_wait_s)
        )
        self.departure_look_armed = bool(departure_look_enabled)
        self.departure_look_active = False
        self.departure_look_start_t = None
        self.departure_look_aligned_t = None
        self.departure_look_aligned_depth_stamp = None
        self.departure_look_aligned_frame_count = None
        self.departure_look_timeout_logged = False
        self.last_departure_look_active = False

    def reset_tick_flags(self) -> None:
        self.last_hold = False
        self.last_departure_look_active = False

    def clear_departure_look(self) -> None:
        self.departure_look_active = False
        self.departure_look_start_t = None
        self.departure_look_aligned_t = None
        self.departure_look_aligned_depth_stamp = None
        self.departure_look_aligned_frame_count = None
        self.departure_look_timeout_logged = False

    def arm_departure_look(self) -> None:
        self.departure_look_armed = bool(self.departure_look_enabled)

    def reset(self) -> None:
        self.clear_departure_look()
        self.departure_look_armed = bool(self.departure_look_enabled)
        self.qplan_override_active = False
        self.hold_active = False
        self.last_angle_deg = 0.0
        self.last_hold = False
        self.last_departure_look_active = False

    def update_qplan_override(self, q_plan, intended_dir) -> bool:
        """Update hysteresis state for overriding planned quaternion with travel-dir facing."""
        ang_plan = angle_between_vectors_deg(
            camera_axis_world(q_plan, self._forward_axis), intended_dir
        )
        if self.qplan_override_active:
            if ang_plan <= self.exit_angle_deg:
                self.qplan_override_active = False
        elif ang_plan > self.max_angle_deg:
            self.qplan_override_active = True
        return self.qplan_override_active

    def evaluate_fov_hold(self, q_curr, intended_dir, eligible: bool) -> bool:
        """Evaluate whether translational motion should pause for in-place FOV rotation."""
        if not (self.enabled and eligible and intended_dir is not None):
            self.hold_active = False
            return False
        ang_deg = angle_between_vectors_deg(
            camera_axis_world(q_curr, self._forward_axis), intended_dir
        )
        self.last_angle_deg = ang_deg
        if self.hold_active:
            if ang_deg <= self.exit_angle_deg:
                self.hold_active = False
        elif ang_deg > self.max_angle_deg:
            self.hold_active = True
        if self.hold_active:
            self.last_hold = True
            return True
        return False

    def check_leading_known_free(self, grid, pos_arr, traj, tau: float):
        if grid is None or self.departure_look_commit_dist_m <= 0.0 or traj is None:
            return True, None
        dur = float(getattr(traj, "duration", 0.0))
        if not np.isfinite(dur) or dur <= 1e-6:
            return True, None
        t0 = float(np.clip(tau, 0.0, dur))
        if dur - t0 <= 1e-6:
            return True, None
        n_s = max(2, min(40, int(np.ceil((dur - t0) / 0.1)) + 1))
        ts = np.linspace(t0, dur, n_s)
        pts = [np.asarray(pos_arr, dtype=float).reshape(3)]
        for ti in ts:
            p_i = np.asarray(traj.sample(float(ti))[0], dtype=float).reshape(3)
            if np.all(np.isfinite(p_i)):
                pts.append(p_i)
        if len(pts) < 2:
            return True, None
        look_dir = None
        cum_for_dir = 0.0
        for idx in range(len(pts) - 1):
            v_seg = pts[idx + 1] - pts[idx]
            ln = float(np.linalg.norm(v_seg))
            if ln > 1e-6:
                cum_for_dir += ln
                if look_dir is None or cum_for_dir <= 0.5:
                    disp = pts[idx + 1] - pts[0]
                    dn = float(np.linalg.norm(disp))
                    if dn > 1e-6:
                        look_dir = disp / dn
        remaining_commit = float(self.departure_look_commit_dist_m)
        for idx in range(len(pts) - 1):
            if remaining_commit <= 1e-6:
                break
            p_a = pts[idx]
            seg_vec = pts[idx + 1] - p_a
            seg_len = float(np.linalg.norm(seg_vec))
            if seg_len <= 1e-9:
                continue
            check_len = min(seg_len, remaining_commit)
            d_vis = compute_visible_free_distance(
                p_a,
                seg_vec / seg_len,
                check_len,
                grid,
                traversed_history=None,
                unknown_gap_tolerance_cells=self._unknown_gap_tolerance_cells,
            )
            if d_vis < check_len - 1e-3:
                return False, look_dir
            remaining_commit -= check_len
        return True, look_dir

    def step_departure_look(
        self,
        *,
        t: float,
        pos_now: np.ndarray,
        q_curr: np.ndarray,
        grid,
        traj,
        tau: float,
        obs_token,
        acquire_lease_fn,
        release_lease_fn,
        record_fallback_fn,
        rotate_fn,
    ):
        """Advance departure look-before-moving state machine.

        Returns ``(active, failed_msg, q_next, omega_des, p_hold_override)``.
        """
        known_free, look_dir = self.check_leading_known_free(grid, pos_now, traj, tau)
        p_hold_override = None
        if self.departure_look_armed and not self.departure_look_active:
            self.departure_look_armed = False
            if (not known_free) and look_dir is not None:
                self.departure_look_active = True
                self.departure_look_start_t = float(t)
                self.departure_look_aligned_t = None
                self.departure_look_aligned_depth_stamp = None
                self.departure_look_aligned_frame_count = None
                p_hold_override = pos_now.copy()
                acquire_lease_fn("departure_look")
        if not self.departure_look_active:
            return False, None, None, None, p_hold_override

        elapsed_look = (
            0.0
            if self.departure_look_start_t is None
            else max(0.0, float(t) - float(self.departure_look_start_t))
        )
        if look_dir is None:
            self.clear_departure_look()
            release_lease_fn("departure_look")
            return False, None, None, None, p_hold_override
        if known_free and elapsed_look >= self.departure_look_timeout_s - 1e-9:
            self.clear_departure_look()
            release_lease_fn("departure_look")
            return False, None, None, None, p_hold_override
        if elapsed_look >= self.departure_look_max_wait_s - 1e-9:
            if not self.departure_look_timeout_logged:
                record_fallback_fn("departure_look_timeout", f"elapsed={elapsed_look:.2f}s")
                self.departure_look_timeout_logged = True
            record_fallback_fn(
                "departure_look_max_wait_exceeded",
                f"elapsed={elapsed_look:.2f}s max_wait={self.departure_look_max_wait_s:.2f}s",
            )
            self.clear_departure_look()
            release_lease_fn("departure_look")
            return (
                True,
                f"departure_look_max_wait_exceeded: elapsed={elapsed_look:.2f}s",
                None,
                None,
                p_hold_override,
            )

        if elapsed_look >= self.departure_look_timeout_s - 1e-9:
            if not self.departure_look_timeout_logged:
                record_fallback_fn(
                    "departure_look_timeout",
                    (
                        f"elapsed={elapsed_look:.2f}s "
                        f"waiting_max={self.departure_look_max_wait_s:.2f}s"
                    ),
                )
                self.departure_look_timeout_logged = True

        ang_look = angle_between_vectors_deg(
            camera_axis_world(q_curr, self._forward_axis), look_dir
        )
        q_next = None
        omega_des = None
        if self.departure_look_aligned_t is None:
            if ang_look <= self.departure_look_align_tol_deg:
                self.departure_look_aligned_t = float(t)
                (
                    self.departure_look_aligned_depth_stamp,
                    self.departure_look_aligned_frame_count,
                ) = obs_token
                if known_free:
                    self.clear_departure_look()
                    release_lease_fn("departure_look")
            else:
                q_next, omega_des = rotate_fn(look_dir)
        else:
            cur_stamp, cur_fc = obs_token
            new_frame = (
                (cur_stamp is not None and cur_stamp != self.departure_look_aligned_depth_stamp)
                or (cur_fc is not None and cur_fc != self.departure_look_aligned_frame_count)
            )
            frame_waited = (
                float(t) - float(self.departure_look_aligned_t)
                >= self.departure_look_frame_wait_s - 1e-9
            )
            if (new_frame or frame_waited) and known_free:
                self.clear_departure_look()
                release_lease_fn("departure_look")

        if self.departure_look_active:
            self.last_departure_look_active = True
            return True, None, q_next, omega_des, p_hold_override
        return False, None, q_next, omega_des, p_hold_override
