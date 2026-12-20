#!/usr/bin/env python3
"""Active recovery supervisor coordinating StaticEscapeEngine, post-recovery hold,
reason codes, and 5-stage depth-TTL lease release (ROS-agnostic).

Enforces unidirectional dependency: RecoverySupervisor may invoke
SafetyGatekeeper via a caller-supplied callback, while SafetyGatekeeper never
imports or retains references to RecoverySupervisor or StaticEscapeEngine.
"""
from __future__ import annotations

from enum import Enum
from typing import Callable, Optional

import numpy as np

from sobits_intball2_gnc.guidance.safety.static_escape_engine import (
    StaticEscapeEngine,
)
from sobits_intball2_gnc.guidance.safety.types import GatekeeperState


class ReplanFailureReason(str, Enum):
    """Structured reason codes for replanning failures (distinct from freeze timeouts)."""

    NONE = "none"
    PLAN_ERROR = "plan_error"
    REPLAN_FAILURE = "replan_failure"
    SOLVE_OVERRUN = "solve_overrun"
    TS_WT_REGRESSION = "ts_wt_regression"
    STALE_RECOVERY_GEN = "stale_recovery_gen"
    POST_RECOVERY_HARD_FLOOR = "post_recovery_hard_floor"
    UNKNOWN = "unknown"


class FreezeTimeoutReason(str, Enum):
    """Structured reason codes for Pillar 2 freeze watchdogs (distinct from replan failures)."""

    NONE = "none"
    FOV_HOLD_TIMEOUT = "fov_hold_timeout"
    BRAKING_FREEZE_TIMEOUT = "braking_freeze_timeout"


class RecoverySupervisor:
    """Centralizes active recovery control and reason separation for a tracker goal.

    5-stage depth-TTL lease release sequence:
        1. ``sensor_stale`` detected -> acquire ``TtlLease("sensor_stale")`` + brake.
        2. Confirm ``||v_meas|| <= stop_tol_mps`` (vehicle stopped).
        3. After depth freshness recovers -> release ``sensor_stale`` lease (or ``clear_epoch++``).
        4. Confirm ``clear_epoch``-matched fresh observations arrived.
        5. Adopt forward replan (explicit ABORT on timeout/limit).
    """

    def __init__(
        self,
        *,
        static_escape: StaticEscapeEngine,
        replan_period_s: float = 1.0,
        max_consecutive_failures: Optional[int] = None,
        post_recovery_timeout_s: Optional[float] = None,
        post_recovery_max_failures: Optional[int] = None,
        post_recovery_hard_floor_wait_s: float = 5.0,
        post_recovery_hard_floor_ttl_grace_s: float = 1.0,
        post_recovery_reobserve_s: float = 5.5,
        stop_speed_tol_mps: float = 0.02,
    ) -> None:
        self.static_escape = static_escape
        self._replan_period_s = float(replan_period_s)
        self.post_recovery_timeout_s = (
            max(2.0 * self._replan_period_s, 3.0)
            if post_recovery_timeout_s is None
            else float(post_recovery_timeout_s)
        )
        self.post_recovery_max_failures = (
            (int(max_consecutive_failures) if max_consecutive_failures is not None else 3)
            if post_recovery_max_failures is None
            else int(post_recovery_max_failures)
        )
        self.post_recovery_hard_floor_wait_s = max(0.0, float(post_recovery_hard_floor_wait_s))
        self.post_recovery_hard_floor_ttl_grace_s = max(
            0.0, float(post_recovery_hard_floor_ttl_grace_s)
        )
        self.post_recovery_reobserve_s = max(0.0, float(post_recovery_reobserve_s))
        self.stop_speed_tol_mps = max(0.0, float(stop_speed_tol_mps))

        # Active recovery / post-recovery state.
        self.awaiting_post_recovery_replan: bool = False
        self.post_recovery_t: Optional[float] = None
        self.post_recovery_failures: int = 0
        self.post_recovery_hard_floor_wait: bool = False

        # Separated reason codes (replan failure vs. Pillar 2 freeze timeout).
        self.replan_failure_reason: ReplanFailureReason = ReplanFailureReason.NONE
        self.freeze_timeout_reason: FreezeTimeoutReason = FreezeTimeoutReason.NONE

        # 5-stage depth-TTL release tracking.
        self.sensor_stale_stage: int = 0
        self.sensor_stale_clear_epoch: Optional[int] = None
        self.sensor_stale_obs_seq: Optional[int] = None

    def reset(self) -> None:
        self.clear_post_recovery_hold()
        self.replan_failure_reason = ReplanFailureReason.NONE
        self.freeze_timeout_reason = FreezeTimeoutReason.NONE
        self.sensor_stale_stage = 0
        self.sensor_stale_clear_epoch = None
        self.sensor_stale_obs_seq = None
        self.static_escape.reset(reset_attempts=True)

    def clear_post_recovery_hold(self) -> None:
        self.awaiting_post_recovery_replan = False
        self.post_recovery_t = None
        self.post_recovery_failures = 0
        self.post_recovery_hard_floor_wait = False

    def record_replan_failure(self, reason: ReplanFailureReason) -> None:
        self.replan_failure_reason = reason

    def clear_replan_failure(self) -> None:
        self.replan_failure_reason = ReplanFailureReason.NONE

    def record_freeze_timeout(self, reason: FreezeTimeoutReason) -> None:
        self.freeze_timeout_reason = reason

    def clear_freeze_timeout(self) -> None:
        self.freeze_timeout_reason = FreezeTimeoutReason.NONE

    @staticmethod
    def is_non_nominal_protected(gatekeeper_state) -> bool:
        """Return True for all non-NOMINAL active Gatekeeper states (except terminal ABORT)."""
        return gatekeeper_state not in (GatekeeperState.NOMINAL, GatekeeperState.ABORT)

    def post_recovery_eff_timeout_s(self) -> float:
        if self.post_recovery_hard_floor_wait:
            reobserve_floor = (
                self.post_recovery_hard_floor_ttl_grace_s
                + self.post_recovery_reobserve_s
                + max(self._replan_period_s, 1.0)
            )
            return max(
                self.post_recovery_timeout_s,
                self.post_recovery_hard_floor_wait_s,
                reobserve_floor,
            )
        return self.post_recovery_timeout_s

    def begin_post_recovery_hold(self, t: float) -> None:
        self.awaiting_post_recovery_replan = True
        self.post_recovery_t = float(t)
        self.post_recovery_failures = 0
        self.post_recovery_hard_floor_wait = False

    def is_post_recovery_stuck(self, t: float) -> bool:
        if not self.awaiting_post_recovery_replan:
            return False
        hf_elapsed = None if self.post_recovery_t is None else float(t) - float(self.post_recovery_t)
        if self.post_recovery_hard_floor_wait:
            return (
                hf_elapsed is not None
                and hf_elapsed
                >= self.post_recovery_hard_floor_ttl_grace_s
                + self.post_recovery_reobserve_s
                - 1e-9
            )
        return self.post_recovery_failures >= 2

    def on_sensor_stale_tick(
        self,
        *,
        acquire_lease_fn: Callable[[str], None],
        v_meas_vec: Optional[np.ndarray],
        v_meas_stale: bool,
    ) -> None:
        """5-stage TTL sequence steps 1–2 while sensor is stale."""
        acquire_lease_fn("sensor_stale")
        if self.sensor_stale_stage < 1:
            self.sensor_stale_stage = 1
        if self.is_vehicle_stopped(v_meas_vec, v_meas_stale):
            self.sensor_stale_stage = max(self.sensor_stale_stage, 2)

    def on_sensor_recovered(
        self,
        *,
        release_lease_fn: Callable[[str], None],
        obstacle_map,
    ) -> None:
        """5-stage TTL sequence step 3: release stale lease once freshness recovers.

        Records both ``clear_epoch`` and ``depth_obs_seq`` at recovery time so step 4
        requires a post-recovery depth integration even when ``reset_depth_layer()``
        was not called, while still tolerating a reset occurring during stage 3.
        """
        release_lease_fn("sensor_stale")
        epoch = getattr(obstacle_map, "clear_epoch", None)
        obs_seq = getattr(obstacle_map, "depth_obs_seq", None)
        self.sensor_stale_clear_epoch = int(epoch) if epoch is not None else None
        self.sensor_stale_obs_seq = int(obs_seq) if obs_seq is not None else None
        self.sensor_stale_stage = max(self.sensor_stale_stage, 3)

    def check_epoch_reobserved(self, obstacle_map, min_obs_delta: int = 1) -> bool:
        """5-stage TTL sequence step 4: verify epoch-matched fresh observations arrived.

        Handles two real ``ObstacleMap`` cases:
        (a) Normal stale recovery (no ``reset_depth_layer()``): require
            ``depth_obs_seq - recorded_obs_seq >= min_obs_delta`` so pre-stale
            cumulative observations never satisfy step 4 on the same tick.
        (b) ``reset_depth_layer()`` called during stage 3: re-anchor to the latest
            ``clear_epoch`` and clear the pre-reset obs baseline so step 4 unlocks
            once fresh observations arrive after the reset (no permanent lock).
        """
        if self.sensor_stale_stage < 3 or self.sensor_stale_stage >= 4:
            return True
        if self.sensor_stale_clear_epoch is None:
            self.sensor_stale_stage = 4
            return True
        has_fresh_fn = getattr(obstacle_map, "has_fresh_observations_since", None)
        if not callable(has_fresh_fn):
            self.sensor_stale_stage = 4
            return True
        cur_epoch = getattr(obstacle_map, "clear_epoch", None)
        cur_obs_seq = getattr(obstacle_map, "depth_obs_seq", None)
        if cur_epoch is not None and int(cur_epoch) != self.sensor_stale_clear_epoch:
            self.sensor_stale_clear_epoch = int(cur_epoch)
            self.sensor_stale_obs_seq = None
        if not has_fresh_fn(self.sensor_stale_clear_epoch, min_obs_delta=min_obs_delta):
            return False
        req_delta = max(0, int(min_obs_delta))
        if (
            self.sensor_stale_obs_seq is not None
            and cur_obs_seq is not None
            and (int(cur_obs_seq) - self.sensor_stale_obs_seq) < req_delta
        ):
            return False
        self.sensor_stale_stage = 4
        return True

    def on_forward_replan_adopted(self) -> None:
        """5-stage TTL sequence step 5: forward replan adopted."""
        self.sensor_stale_stage = 0
        self.sensor_stale_clear_epoch = None
        self.sensor_stale_obs_seq = None

    def is_vehicle_stopped(
        self, v_meas_vec: Optional[np.ndarray], v_meas_stale: bool
    ) -> bool:
        if v_meas_stale or v_meas_vec is None:
            return False
        arr = np.asarray(v_meas_vec, dtype=float).reshape(-1)
        if arr.size != 3 or not np.all(np.isfinite(arr)):
            return False
        return float(np.linalg.norm(arr)) <= self.stop_speed_tol_mps
