#!/usr/bin/env python3
"""Data types, constants, and pure validation helpers for SafetyGatekeeper."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Any, Optional, Tuple

import numpy as np

from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_trajectory import (
    GcopterTrajectory,
)

SOURCE_MASK_GT = 1 << 0
SOURCE_MASK_STEREO = 1 << 1
SOURCE_MASK_DA3 = 1 << 2


def source_from_mask(mask: Optional[int]) -> Optional[str]:
    """Select the highest-rate (minimum delay margin) source from a cell bitmask.

    Precedence: GT (0.13 m) < DA3 (0.22 m) < Stereo (0.31 m).
    Returns ``None`` when ``mask`` is ``None`` or ``0`` (caller falls back to
    ``active_depth_source``).
    """
    if mask is None:
        return None
    m = int(mask)
    if m <= 0:
        return None
    if m & SOURCE_MASK_GT:
        return "gt"
    if m & SOURCE_MASK_DA3:
        return "da3"
    if m & SOURCE_MASK_STEREO:
        return "stereo"
    return None


class GatekeeperState(str, Enum):
    """Lightweight Gatekeeper FSM states."""

    NOMINAL = "NOMINAL"
    BACKUP_STOP = "BACKUP_STOP"
    EMERGENCY_BRAKE = "EMERGENCY_BRAKE"
    SAFE_HOLD = "SAFE_HOLD"
    ABORT = "ABORT"


class EscalationLevel(IntEnum):
    """Finite recovery escalation levels (Pillar 3)."""

    NOMINAL = 0
    RETREAT = 2
    SAFE_HOLD = 3


@dataclass
class SafetyGatekeeperConfig:
    """Configuration for :class:`SafetyGatekeeper` (default OFF for v1.0 parity)."""

    enabled: bool = False
    monitor_rate_hz: float = 10.0
    lookahead_s: float = 2.0
    sample_dt_s: float = 0.05
    robot_radius_m: float = 0.10
    human_hard_floor_m: float = 0.09
    safe_hold_resume_m: float = 0.145
    static_hard_floor_m: float = 0.04
    static_resume_margin_m: float = 0.02
    backup_stop_resume_s: float = 0.5
    rho_stop: float = 0.88
    stop_min_duration_s: float = 0.5
    stop_max_duration_s: float = 12.0
    backup_require_known_free: bool = True
    unknown_gap_tolerance_cells: int = 0
    backup_allow_unknown_fallback: bool = True
    max_decel_mps2: float = 0.056
    min_decel_mps2: float = 0.015
    voxel_half_res_m: float = 0.0
    stop_speed_tol_mps: float = 0.02
    approach_rate_alpha: float = 0.4
    approach_rate_eps_mps: float = 0.01
    vision_backup_enabled: bool = True
    vision_backup_history_s: float = 10.0
    vision_backup_history_min_step_m: float = 0.015
    vision_backup_min_dist_m: float = 0.05
    vision_backup_max_dist_m: float = 0.08
    vision_backup_max_count: int = 2
    vision_backup_window_s: float = 30.0
    vision_backup_accel_mps2: float = 0.04
    # Pillar 3: finite escalation, moving-obstacle cluster tracking, 3D ProgressChecker, source delay
    active_depth_source: str = "gt"
    cluster_radius_m: float = 0.35
    cluster_reappear_window_s: float = 10.0
    cluster_move_range_m: float = 0.60
    retreat_min_dist_m: float = 0.05
    retreat_max_dist_m: float = 0.15
    retreat_max_speed_mps: float = 0.05
    max_retreat_attempts: int = 2
    cluster_ttl_s: float = 15.0
    delay_margin_cap_m: float = 0.05
    plan_target_m: Optional[float] = None
    max_stop_wait_s: float = 5.0
    safe_hold_max_duration_s: float = 10.0
    max_safe_hold_entries: int = 3
    safe_hold_commit_dist_m: float = 1.0
    progress_check_enabled: bool = True
    progress_window_s: float = 18.0
    progress_min_net_dist_m: float = 0.08
    progress_min_angle_deg: float = 15.0
    progress_spatial_dist_m: float = 0.25
    depth_delay_margin_gt_m: float = 0.13
    depth_delay_margin_stereo_m: float = 0.31
    depth_delay_margin_da3_m: float = 0.22
    depth_delay_ref_speed_mps: float = 0.24
    # T1-2: 2nd-stage hard net-progress stall detector (0.0 disables for v1.0 parity)
    progress_hard_window_s: float = 0.0
    progress_hard_min_net_dist_m: float = 0.08
    progress_hard_regrace_s: float = 15.0
    progress_route_lateral_m: float = 0.75
    # Blocker 2: wall-start extended static escape & active_trajectory=None hold
    static_escape_horizon_s: float = 5.0
    static_escape_disp_m: float = 0.05
    static_escape_max_speed_mps: float = 0.05
    static_escape_tol_m: float = 0.002
    static_escape_gain_m: float = 0.005
    static_escape_wait_s: float = 10.0
    # PR-8: hold-clearance delegation rate limit and settle replan guard
    hold_clearance_brake_cooldown_s: float = 1.0
    max_stop_settled_replans: int = 3

    def __post_init__(self) -> None:
        if not np.isfinite(self.monitor_rate_hz) or self.monitor_rate_hz <= 0.0:
            raise ValueError(f"monitor_rate_hz must be > 0, got {self.monitor_rate_hz!r}")
        if not np.isfinite(self.lookahead_s) or self.lookahead_s <= 0.0:
            raise ValueError(f"lookahead_s must be > 0, got {self.lookahead_s!r}")
        if not np.isfinite(self.sample_dt_s) or self.sample_dt_s <= 0.0:
            raise ValueError(f"sample_dt_s must be > 0, got {self.sample_dt_s!r}")
        if not np.isfinite(self.robot_radius_m) or self.robot_radius_m < 0.0:
            raise ValueError(f"robot_radius_m must be >= 0, got {self.robot_radius_m!r}")
        if not np.isfinite(self.human_hard_floor_m) or self.human_hard_floor_m < 0.0:
            raise ValueError(
                f"human_hard_floor_m must be >= 0, got {self.human_hard_floor_m!r}"
            )
        if not np.isfinite(self.safe_hold_resume_m) or self.safe_hold_resume_m <= self.human_hard_floor_m:
            raise ValueError(
                f"safe_hold_resume_m ({self.safe_hold_resume_m!r}) must be > human_hard_floor_m "
                f"({self.human_hard_floor_m!r})"
            )
        if not np.isfinite(self.static_hard_floor_m) or self.static_hard_floor_m < 0.0:
            raise ValueError(
                f"static_hard_floor_m must be >= 0, got {self.static_hard_floor_m!r}"
            )
        if not np.isfinite(self.backup_stop_resume_s) or self.backup_stop_resume_s < 0.0:
            raise ValueError(
                f"backup_stop_resume_s must be >= 0, got {self.backup_stop_resume_s!r}"
            )
        if not np.isfinite(self.rho_stop) or not (0.0 < float(self.rho_stop) <= 1.0):
            raise ValueError(f"rho_stop must be in (0, 1], got {self.rho_stop!r}")
        if not np.isfinite(self.hold_clearance_brake_cooldown_s) or self.hold_clearance_brake_cooldown_s < 0.0:
            raise ValueError(
                f"hold_clearance_brake_cooldown_s must be >= 0, got {self.hold_clearance_brake_cooldown_s!r}"
            )
        if int(self.max_stop_settled_replans) < 0:
            raise ValueError(
                f"max_stop_settled_replans must be >= 0, got {self.max_stop_settled_replans!r}"
            )
        if not np.isfinite(self.approach_rate_alpha) or not (0.0 <= float(self.approach_rate_alpha) <= 1.0):
            raise ValueError(f"approach_rate_alpha must be in [0, 1], got {self.approach_rate_alpha!r}")
        for _name in ("approach_rate_eps_mps",
                      "vision_backup_history_s", "vision_backup_history_min_step_m",
                      "vision_backup_min_dist_m", "vision_backup_window_s"):
            _val = getattr(self, _name)
            if not np.isfinite(_val) or float(_val) < 0.0:
                raise ValueError(f"{_name} must be >= 0, got {_val!r}")
        if not np.isfinite(self.vision_backup_max_dist_m) or self.vision_backup_max_dist_m < self.vision_backup_min_dist_m:
            raise ValueError(
                f"vision_backup_max_dist_m ({self.vision_backup_max_dist_m!r}) must be >= "
                f"vision_backup_min_dist_m ({self.vision_backup_min_dist_m!r})"
            )
        if self.vision_backup_max_count < 0:
            raise ValueError(f"vision_backup_max_count must be >= 0, got {self.vision_backup_max_count!r}")
        if self.unknown_gap_tolerance_cells < 0:
            raise ValueError(
                f"unknown_gap_tolerance_cells must be >= 0, got {self.unknown_gap_tolerance_cells!r}"
            )
        if not np.isfinite(self.vision_backup_accel_mps2) or self.vision_backup_accel_mps2 <= 0.0:
            raise ValueError(f"vision_backup_accel_mps2 must be > 0, got {self.vision_backup_accel_mps2!r}")
        if int(self.max_retreat_attempts) < 0:
            raise ValueError(f"max_retreat_attempts must be >= 0, got {self.max_retreat_attempts!r}")
        if int(self.max_safe_hold_entries) < 0:
            raise ValueError(f"max_safe_hold_entries must be >= 0, got {self.max_safe_hold_entries!r}")
        if not np.isfinite(self.safe_hold_commit_dist_m) or float(self.safe_hold_commit_dist_m) < 0.0:
            raise ValueError(f"safe_hold_commit_dist_m must be >= 0, got {self.safe_hold_commit_dist_m!r}")
        for _name in ("cluster_ttl_s", "delay_margin_cap_m", "max_stop_wait_s"):
            _val = getattr(self, _name)
            if not np.isfinite(_val) or float(_val) < 0.0:
                raise ValueError(f"{_name} must be >= 0, got {_val!r}")
        if self.plan_target_m is not None and (not np.isfinite(self.plan_target_m) or float(self.plan_target_m) <= 0.0):
            raise ValueError(f"plan_target_m must be > 0 or None, got {self.plan_target_m!r}")
        for _name in (
            "progress_hard_window_s",
            "progress_hard_min_net_dist_m",
            "progress_hard_regrace_s",
            "progress_route_lateral_m",
            "static_escape_horizon_s",
            "static_escape_disp_m",
            "static_escape_max_speed_mps",
            "static_escape_tol_m",
            "static_escape_gain_m",
            "static_escape_wait_s",
        ):
            _val = getattr(self, _name)
            if not np.isfinite(_val) or float(_val) < 0.0:
                raise ValueError(f"{_name} must be >= 0, got {_val!r}")


@dataclass
class GatekeeperDecision:
    """Result of one Gatekeeper evaluation cycle."""

    state: GatekeeperState
    trajectory: Optional[GcopterTrajectory] = None
    traj_start_t: float = 0.0
    min_dyn_clearance_m: float = float("inf")
    min_static_clearance_m: float = float("inf")
    reason: str = ""
    transitioned: bool = False
    monitor_ran: bool = False
    used_cpp_backend: bool = False
    preserve_heading: bool = False
    escalation_level: int = 0
    abort_requested: bool = False
    info: dict[str, Any] = field(default_factory=dict)


def validate_clearance_contract(
    cfg: SafetyGatekeeperConfig,
    *,
    static_inflation_m: Optional[float] = None,
    depth_inflation_m: Optional[float] = None,
    e_track_m: float = 0.030,
    e_esdf_interp_m: float = 0.005,
    post_tol_m: float = 0.001,
) -> None:
    """Enforce Pillar 1 strict monotonic clearance contract (Core Major 1 & 2)."""
    eps = 1e-9
    r = float(cfg.robot_radius_m)
    if not np.isfinite(r) or r <= 0.0:
        raise ValueError(f"clearance contract violated: robot_radius_m ({r}) must be > 0")
    if not (0.0 < cfg.human_hard_floor_m < cfg.safe_hold_resume_m):
        raise ValueError(
            f"clearance contract violated (depth): require 0 < human_hard_floor_m ({cfg.human_hard_floor_m:.4f}) "
            f"< safe_hold_resume_m ({cfg.safe_hold_resume_m:.4f})"
        )
    if depth_inflation_m is not None:
        plan_hard_depth = float(depth_inflation_m) - r
        if cfg.safe_hold_resume_m > plan_hard_depth + eps:
            raise ValueError(
                f"clearance contract violated (depth): safe_hold_resume_m ({cfg.safe_hold_resume_m:.4f}) "
                f"must be <= plan_hard_depth ({plan_hard_depth:.4f})"
            )
        min_gap_d = float(e_track_m) + float(cfg.voxel_half_res_m) + float(post_tol_m)
        if (plan_hard_depth - float(cfg.human_hard_floor_m)) < min_gap_d - eps:
            raise ValueError(
                f"clearance contract violated (depth): plan_hard_depth - human_hard_floor_m "
                f"({plan_hard_depth - cfg.human_hard_floor_m:.4f}) < {min_gap_d:.4f}"
            )
    if cfg.static_hard_floor_m <= 0.0:
        raise ValueError(f"clearance contract violated (static): static_hard_floor_m ({cfg.static_hard_floor_m:.4f}) must be > 0")
    if static_inflation_m is not None:
        plan_hard_static = float(static_inflation_m) - r
        if not (cfg.static_hard_floor_m < plan_hard_static):
            raise ValueError(
                f"clearance contract violated (static): static_hard_floor_m ({cfg.static_hard_floor_m:.4f}) "
                f"must be < plan_hard_static ({plan_hard_static:.4f})"
            )
        static_resume = float(cfg.static_hard_floor_m) + float(cfg.static_resume_margin_m)
        if static_resume > plan_hard_static + eps:
            raise ValueError(
                f"clearance contract violated (static): static_hard_floor_m + static_resume_margin_m "
                f"({static_resume:.4f}) must be <= plan_hard_static ({plan_hard_static:.4f})"
            )
        min_gap_s = float(e_track_m) + float(e_esdf_interp_m) + float(post_tol_m)
        if (plan_hard_static - float(cfg.static_hard_floor_m)) < min_gap_s - eps:
            raise ValueError(
                f"clearance contract violated (static): plan_hard_static - static_hard_floor_m "
                f"({plan_hard_static - cfg.static_hard_floor_m:.4f}) < {min_gap_s:.4f}"
            )


def select_conservative_velocity(
    v_meas: Optional[Any],
    v_eval: Any,
    v_meas_stale: bool = False,
) -> Tuple[np.ndarray, bool]:
    """Select conservative 3D velocity vector for GK stop evaluation (C5).

    Uses measured velocity ``v_meas`` by default. If ``||v_eval|| > ||v_meas||``
    and ``v_eval`` has a dominant same-direction component (``cos > 0.5``),
    conservatively selects ``v_eval``. When ``v_meas`` is stale or invalid,
    falls back to ``v_eval`` and returns ``stale=True``.
    """
    v_eval_arr = np.asarray(v_eval, dtype=float).reshape(3)
    if not np.all(np.isfinite(v_eval_arr)):
        v_eval_arr = np.zeros(3, dtype=float)
    if v_meas_stale or v_meas is None:
        return v_eval_arr.copy(), True
    v_meas_arr = np.asarray(v_meas, dtype=float).reshape(3)
    if not np.all(np.isfinite(v_meas_arr)):
        return v_eval_arr.copy(), True
    n_meas = float(np.linalg.norm(v_meas_arr))
    n_eval = float(np.linalg.norm(v_eval_arr))
    if n_eval > n_meas:
        if n_meas <= 1e-6:
            return v_eval_arr.copy(), False
        cos_th = float(np.dot(v_eval_arr, v_meas_arr)) / (n_eval * n_meas)
        if cos_th > 0.5:
            return v_eval_arr.copy(), False
    return v_meas_arr.copy(), False


def clip_eval_accel(a_eval: Any, v_sel: Any) -> np.ndarray:
    """Clip reference acceleration to avoid underestimating braking under saturation."""
    a_arr = np.asarray(a_eval, dtype=float).reshape(3)
    v_arr = np.asarray(v_sel, dtype=float).reshape(3)
    if not np.all(np.isfinite(a_arr)):
        return np.zeros(3, dtype=float)
    v_norm = float(np.linalg.norm(v_arr))
    if v_norm <= 1e-6:
        return np.zeros(3, dtype=float)
    v_hat = v_arr / v_norm
    a_along = float(np.dot(a_arr, v_hat))
    if a_along < 0.0:
        return a_arr - a_along * v_hat
    return a_arr.copy()


def _quat_angle_deg(q1: Optional[np.ndarray], q2: Optional[np.ndarray]) -> float:
    """Geodesic angle in degrees between two [x, y, z, w] quaternions."""
    if q1 is None or q2 is None:
        return 0.0
    a = np.asarray(q1, dtype=float).reshape(-1)
    b = np.asarray(q2, dtype=float).reshape(-1)
    if a.size != 4 or b.size != 4 or not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return 0.0
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    dot = abs(float(np.dot(a / na, b / nb)))
    dot = float(np.clip(dot, 0.0, 1.0))
    return float(np.degrees(2.0 * np.arccos(dot)))


@dataclass
class ObstacleCluster:
    """Tracked dynamic obstacle cluster for smooth dist_dot estimation."""

    cluster_id: int
    centroid: np.ndarray
    nearest_point: np.ndarray
    last_seen_t: float
    prev_dist: Optional[float] = None
    prev_t: Optional[float] = None
    dist_dot: Optional[float] = None

