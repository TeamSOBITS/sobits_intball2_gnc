#!/usr/bin/env python3
"""Visual braking speed limiter and Pillar 2 freeze-timeout subcontroller.

Extracts the braking-cap velocity scaling (both nominal and retreat paths),
braking-freeze early-replan timer, and Pillar 2 freeze timeout watchdog from
:class:`ReplanTrajectoryTracker`.
"""
from __future__ import annotations

import logging

import numpy as np

from sobits_intball2_gnc.guidance.utils.braking_cap import (
    DEFAULT_A_MAX_AXIS,
    DEFAULT_C_POLY,
    DEFAULT_MARGIN_M,
    DEFAULT_RHO_STOP,
    DEFAULT_TAU_GK_S,
    compute_braking_speed_cap,
    compute_visible_free_distance,
)

logger = logging.getLogger(__name__)
_ZERO3 = np.zeros(3)


class BrakingLimiter:
    """Applies visible-free-space braking caps and Pillar 2 freeze watchdogs."""

    def __init__(
        self,
        *,
        braking_cap_enabled: bool = False,
        braking_tau_gk_s: float = DEFAULT_TAU_GK_S,
        braking_c_poly: float = DEFAULT_C_POLY,
        braking_margin_m: float = DEFAULT_MARGIN_M,
        braking_rho_stop: float = DEFAULT_RHO_STOP,
        braking_a_max_axis=DEFAULT_A_MAX_AXIS,
        braking_max_visible_range_m: float = 2.5,
        unknown_gap_tolerance_cells: int = 0,
        freeze_timeout_s=5.0,
        path_facing_max_rate_deg: float = 20.0,
    ) -> None:
        self.enabled = bool(braking_cap_enabled)
        self.tau_gk_s = float(braking_tau_gk_s)
        self.c_poly = float(braking_c_poly)
        self.margin_m = float(braking_margin_m)
        self.rho_stop = float(braking_rho_stop)
        self.a_max_axis = tuple(float(x) for x in braking_a_max_axis)
        self.max_visible_range_m = float(braking_max_visible_range_m)
        self.unknown_gap_tolerance_cells = max(0, int(unknown_gap_tolerance_cells))
        self.freeze_timeout_s = None if freeze_timeout_s is None else float(freeze_timeout_s)
        self._path_facing_max_rate_deg = float(path_facing_max_rate_deg)

        self.freeze_elapsed_sec = 0.0
        self.fov_hold_total_elapsed_sec = 0.0
        self.fov_hold_best_ang_deg = None
        self.braking_freeze_elapsed_sec = 0.0
        self.freeze_replan_attempted = False
        self.force_replan_no_reuse = False

        self.freeze_timeout_triggered = False
        self.freeze_timeout_count = 0
        self.last_freeze_timeout_message = None

        self.last_braking_v_cap_mps = None
        self.last_d_visible_free_m = None
        self.last_retreat_capped = False

    def reset_tick_flags(self) -> None:
        self.last_retreat_capped = False
        self.last_braking_v_cap_mps = None
        self.last_d_visible_free_m = None

    def reset(self) -> None:
        self.freeze_elapsed_sec = 0.0
        self.fov_hold_total_elapsed_sec = 0.0
        self.fov_hold_best_ang_deg = None
        self.braking_freeze_elapsed_sec = 0.0
        self.freeze_replan_attempted = False
        self.force_replan_no_reuse = False

    def apply_retreat_cap(
        self,
        *,
        v_ref: np.ndarray,
        a_ref: np.ndarray,
        pos_query: np.ndarray,
        q_snapshot: np.ndarray,
        grid,
        history_snapshot: tuple,
        fov_alignment_enabled: bool,
        fov_retreat_max_speed_mps: float,
        played_out: bool,
    ):
        """Cap velocity/accel during ``preserve_heading`` retreat.

        Returns ``(v_retreat, a_retreat, alpha_eff)``.
        """
        v_retreat = np.asarray(v_ref, dtype=float)
        a_retreat = np.asarray(a_ref, dtype=float)
        alpha_eff = 1.0
        if fov_alignment_enabled and fov_retreat_max_speed_mps > 0.0:
            spd_r = float(np.linalg.norm(v_retreat))
            if spd_r > fov_retreat_max_speed_mps:
                alpha_r = fov_retreat_max_speed_mps / spd_r
                v_retreat = alpha_r * v_retreat
                a_retreat = (alpha_r * alpha_r) * a_retreat
                alpha_eff *= alpha_r
                self.last_retreat_capped = True
        if self.enabled and not played_out:
            spd_r2 = float(np.linalg.norm(v_retreat))
            if spd_r2 > 1e-6:
                d_vis = compute_visible_free_distance(
                    pos_query,
                    v_retreat,
                    self.max_visible_range_m,
                    grid,
                    traversed_history=history_snapshot,
                    unknown_gap_tolerance_cells=self.unknown_gap_tolerance_cells,
                )
                v_cap = compute_braking_speed_cap(
                    d_vis,
                    v_retreat,
                    q_snapshot,
                    a_max_axis=self.a_max_axis,
                    rho_stop=self.rho_stop,
                    tau_gk=self.tau_gk_s,
                    c_poly=self.c_poly,
                    d_m=self.margin_m,
                )
                self.last_d_visible_free_m = d_vis
                self.last_braking_v_cap_mps = v_cap
                if spd_r2 > v_cap:
                    if v_cap <= 1e-4:
                        alpha_eff = 0.0
                        v_retreat = _ZERO3.copy()
                        a_retreat = _ZERO3.copy()
                    else:
                        alpha_b = v_cap / spd_r2
                        alpha_eff *= alpha_b
                        v_retreat = alpha_b * v_retreat
                        a_retreat = (alpha_b * alpha_b) * a_retreat
        return v_retreat, a_retreat, alpha_eff

    def apply_nominal_cap(
        self,
        *,
        v_ref: np.ndarray,
        a_ref: np.ndarray,
        pos_query: np.ndarray,
        q_snapshot: np.ndarray,
        grid,
        history_snapshot: tuple,
        dt: float,
    ):
        """Apply braking speed cap on nominal travel.

        Returns ``(v_out, a_out, t_active_delta, braking_frozen)``.
        """
        speed_ref = float(np.linalg.norm(v_ref))
        if speed_ref <= 1e-6:
            return v_ref, a_ref, 0.0, False
        d_vis = compute_visible_free_distance(
            pos_query,
            v_ref,
            self.max_visible_range_m,
            grid,
            traversed_history=history_snapshot,
            unknown_gap_tolerance_cells=self.unknown_gap_tolerance_cells,
        )
        v_cap = compute_braking_speed_cap(
            d_vis,
            v_ref,
            q_snapshot,
            a_max_axis=self.a_max_axis,
            rho_stop=self.rho_stop,
            tau_gk=self.tau_gk_s,
            c_poly=self.c_poly,
            d_m=self.margin_m,
        )
        self.last_d_visible_free_m = d_vis
        self.last_braking_v_cap_mps = v_cap
        if speed_ref > v_cap:
            if v_cap <= 1e-4:
                return _ZERO3.copy(), _ZERO3.copy(), dt, True
            alpha = v_cap / speed_ref
            return (
                alpha * np.asarray(v_ref, dtype=float),
                (alpha * alpha) * np.asarray(a_ref, dtype=float),
                (1.0 - alpha) * dt,
                False,
            )
        return v_ref, a_ref, 0.0, False

    def update_freeze_watchdogs(
        self,
        *,
        dt: float,
        last_fov_hold: bool,
        last_fov_angle_deg: float,
        braking_frozen: bool,
    ) -> tuple[bool, bool]:
        """Update braking-freeze early-replan and Pillar 2 freeze-timeout watchdogs.

        Returns ``(trigger_early_replan, freeze_timed_out)``.
        """
        trigger_early_replan = False
        if braking_frozen:
            self.braking_freeze_elapsed_sec += dt
            early_replan_s = (
                1.0
                if self.freeze_timeout_s is None
                else min(1.0, 0.3 * self.freeze_timeout_s)
            )
            if (
                not self.freeze_replan_attempted
                and self.braking_freeze_elapsed_sec >= early_replan_s - 1e-9
            ):
                self.force_replan_no_reuse = True
                trigger_early_replan = True
        else:
            self.braking_freeze_elapsed_sec = 0.0
            self.freeze_replan_attempted = False
            self.force_replan_no_reuse = False

        freeze_timed_out = False
        if last_fov_hold or braking_frozen:
            fov_hold_rotating = last_fov_hold and not braking_frozen
            timeout_s = self.freeze_timeout_s
            if fov_hold_rotating:
                self.fov_hold_total_elapsed_sec += dt
                if (
                    self.fov_hold_best_ang_deg is not None
                    and last_fov_angle_deg < self.fov_hold_best_ang_deg - 1e-3
                ):
                    # Reset stall timer while in-place FOV rotation is actively reducing angular error.
                    self.fov_hold_best_ang_deg = last_fov_angle_deg
                    self.freeze_elapsed_sec = 0.0
                else:
                    if self.fov_hold_best_ang_deg is None:
                        self.fov_hold_best_ang_deg = last_fov_angle_deg
                    self.freeze_elapsed_sec += dt
            else:
                self.fov_hold_total_elapsed_sec = 0.0
                self.fov_hold_best_ang_deg = None
                self.freeze_elapsed_sec += dt

            stall_timed_out = timeout_s is not None and self.freeze_elapsed_sec >= timeout_s - 1e-9
            fov_hold_cap_s = (
                None
                if timeout_s is None
                else max(timeout_s, 180.0 / max(self._path_facing_max_rate_deg, 5.0) + 3.0)
            )
            cap_timed_out = (
                fov_hold_rotating
                and fov_hold_cap_s is not None
                and self.fov_hold_total_elapsed_sec >= fov_hold_cap_s - 1e-9
            )
            if stall_timed_out or cap_timed_out:
                elapsed_report = (
                    self.fov_hold_total_elapsed_sec
                    if cap_timed_out and not stall_timed_out
                    else self.freeze_elapsed_sec
                )
                limit_report = (
                    fov_hold_cap_s
                    if cap_timed_out and not stall_timed_out
                    else timeout_s
                )
                msg = (
                    "Pillar 2 freeze timeout (%.2fs >= %.2fs; fov_hold=%s, braking_freeze=%s): "
                    "triggering replan failsafe"
                    % (
                        elapsed_report,
                        limit_report,
                        last_fov_hold,
                        braking_frozen,
                    )
                )
                logger.debug("%s", msg)
                self.freeze_timeout_triggered = True
                self.freeze_timeout_count += 1
                self.last_freeze_timeout_message = msg
                self.freeze_elapsed_sec = 0.0
                self.fov_hold_total_elapsed_sec = 0.0
                self.fov_hold_best_ang_deg = None
                freeze_timed_out = True
        else:
            self.freeze_elapsed_sec = 0.0
            self.fov_hold_total_elapsed_sec = 0.0
            self.fov_hold_best_ang_deg = None
            self.freeze_timeout_triggered = False

        return trigger_early_replan, freeze_timed_out
