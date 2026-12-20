#!/usr/bin/env python3
"""10 Hz safety monitor and lightweight Gatekeeper FSM (ROS-agnostic).

Phase 3B (v2.0 ``replan_space_gcopter``):
- States: ``NOMINAL``, ``BACKUP_STOP``, ``EMERGENCY_BRAKE``,
  ``SAFE_HOLD``, ``ABORT``.
- 10 Hz safety monitor checks lookahead points ``[t, t + lookahead_s]`` on the
  active trajectory against dynamic (human/depth) obstacles and static walls.
- Closed-form quintic Hermite generation (``pi_stop``) lives in
  :mod:`sobits_intball2_gnc.guidance.safety.backup_generator`.
- Risk signals live in :mod:`sobits_intball2_gnc.guidance.safety.risk_signals`,
  recovery candidate selection in :mod:`sobits_intball2_gnc.guidance.safety.recovery_actions`,
  and FSM state handlers in :mod:`sobits_intball2_gnc.guidance.safety.state_handlers`.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_trajectory import (
    GcopterTrajectory,
)
from sobits_intball2_gnc.guidance.safety.progress import (
    HardProgressTracker,
    ProgressChecker,
)
from sobits_intball2_gnc.guidance.safety.recovery_actions import (
    can_trigger_retreat as _can_trigger_retreat,
    can_trigger_vision_backup as _can_trigger_vision_backup,
    enter_backup_stop_or_brake as _enter_backup_stop_or_brake,
    enter_safe_hold as _enter_safe_hold,
    select_vision_backup_candidates as _select_vision_backup_candidates,
    should_preserve_heading as _should_preserve_heading,
    try_enter_retreat_along_history as _try_enter_retreat_along_history,
)
from sobits_intball2_gnc.guidance.safety.risk_signals import (
    build_eval_context as _build_eval_context,
    depth_delay_margin_for_source as _depth_delay_margin_for_source,
    record_pos_history as _record_pos_history,
    update_verified_safe_traj as _update_verified_safe_traj,
)
from sobits_intball2_gnc.guidance.safety.state_handlers import (
    dispatch_state_handler as _dispatch_state_handler,
    update_dwell_timers as _update_dwell_timers,
)
from sobits_intball2_gnc.guidance.safety.types import (
    EscalationLevel,
    GatekeeperDecision,
    GatekeeperState,
    ObstacleCluster,
    SafetyGatekeeperConfig,
)


class SafetyGatekeeper:
    """10 Hz safety monitor + lightweight Gatekeeper FSM."""

    def __init__(
        self,
        config: Optional[SafetyGatekeeperConfig] = None,
        *,
        mass: float = 3.216,
        wrench_envelope: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        physical_wrench_envelope: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        cpp_module: Any = None,
    ) -> None:
        self.config = SafetyGatekeeperConfig() if config is None else config
        self._mass = float(mass)
        self._wrench_envelope = wrench_envelope
        self._physical_wrench_envelope = physical_wrench_envelope
        self._cpp_module = cpp_module

        self._state: GatekeeperState = GatekeeperState.NOMINAL
        self._state_enter_t: float = 0.0
        self._clear_since_t: Optional[float] = None
        self._stopped_since_t: Optional[float] = None
        self._last_monitor_t: Optional[float] = None
        self._last_eval_t: Optional[float] = None
        self._aux_traj: Optional[GcopterTrajectory] = None
        self._aux_start_t: float = 0.0
        self._last_min_dyn: float = float("inf")
        self._last_min_static: float = float("inf")
        self._last_used_cpp: bool = False
        self._last_mask_mismatch_warn_t: float = -float("inf")

        self._prev_dyn_dist: Optional[float] = None
        self._prev_dyn_t: Optional[float] = None
        self._prev_dyn_point: Optional[np.ndarray] = None
        self._dyn_dist_dot: Optional[float] = None

        self._pos_history: deque[Tuple[float, np.ndarray]] = deque(maxlen=256)
        self._spatial_pos_history: deque[Tuple[float, np.ndarray]] = deque(maxlen=60)
        self._vision_backup_times: deque[float] = deque(maxlen=32)
        self._vision_backup_count: int = 0
        self._vision_backup_active: bool = False

        # Pillar 3: finite escalation, obstacle cluster tracking, 3D ProgressChecker, verified safe traj
        self._escalation_level: EscalationLevel = EscalationLevel.NOMINAL
        self._clusters: Dict[int, ObstacleCluster] = {}
        self._next_cluster_id: int = 1
        self._active_cluster_id: int = -1
        self._retreat_attempts: int = 0
        self._last_suppress_reason: str = "none"
        self._last_collides: bool = False
        self._last_v_meas_stale: bool = False
        self._last_depth_delay_margin_m: float = 0.0
        self._verified_safe_traj: Optional[GcopterTrajectory] = None
        self._verified_safe_traj_start_t: float = 0.0
        self._progress_checker = ProgressChecker(
            window_s=float(self.config.progress_window_s),
            min_net_dist_m=float(self.config.progress_min_net_dist_m),
            min_angle_deg=float(self.config.progress_min_angle_deg),
            spatial_progress_m=float(self.config.progress_spatial_dist_m),
        )
        self._hard_progress_tracker = HardProgressTracker(
            window_s=float(self.config.progress_hard_window_s),
            min_net_dist_m=float(self.config.progress_hard_min_net_dist_m),
            regrace_s=float(self.config.progress_hard_regrace_s),
            route_lateral_m=float(self.config.progress_route_lateral_m),
        )
        self._static_floor_hold_since_t: Optional[float] = None

        self._safe_hold_requires_progress: bool = False
        self._safe_hold_goal_pos: Optional[np.ndarray] = None
        self._safe_hold_pos: Optional[np.ndarray] = None
        self._safe_hold_entries: int = 0
        self._goal_best_dist_m: Optional[float] = None
        self._tracked_goal_pos: Optional[np.ndarray] = None
        self._last_hold_clearance_brake_t: float = -float("inf")
        self._stop_settled_replan_count: int = 0
        self.backup_stop_dwell_s: float = 0.0
        self.emergency_brake_dwell_s: float = 0.0
        self.safe_hold_dwell_s: float = 0.0
        self.transitions: List[Tuple[float, str, str, str]] = []
        self._reset_callbacks: List[Any] = []

    @property
    def state(self) -> GatekeeperState:
        return self._state

    @property
    def active_aux_trajectory(self) -> Optional[GcopterTrajectory]:
        return self._aux_traj

    @property
    def aux_start_t(self) -> float:
        return self._aux_start_t

    @property
    def escalation_level(self) -> int:
        return int(self._escalation_level)

    @property
    def verified_safe_trajectory(self) -> Optional[GcopterTrajectory]:
        return self._verified_safe_traj

    @property
    def metrics(self) -> dict[str, Any]:
        return {
            "state": self._state.value,
            "backup_stop_dwell_s": float(self.backup_stop_dwell_s),
            "emergency_brake_dwell_s": float(self.emergency_brake_dwell_s),
            "safe_hold_dwell_s": float(self.safe_hold_dwell_s),
            "transition_count": len(self.transitions),
            "min_dyn_clearance_m": self._last_min_dyn,
            "min_static_clearance_m": self._last_min_static,
            "last_transition_reason": self.transitions[-1][3] if self.transitions else "",
            "vision_backup_count": int(self._vision_backup_count),
            "escalation_level": int(self._escalation_level),
            "suppress_reason": str(self._last_suppress_reason or "none"),
            "active_cluster_id": int(self._active_cluster_id),
            "abort_triggered": bool(self._state == GatekeeperState.ABORT),
            "collides": bool(self._last_collides),
            "v_meas_stale": bool(self._last_v_meas_stale),
            "active_depth_source": str(self.config.active_depth_source or "gt"),
            "depth_delay_margin_m": float(self._last_depth_delay_margin_m),
            "progress_stalled": bool(self._progress_checker.stalled),
            "progress_hard_active_s": float(self._hard_progress_tracker.active_s),
            "progress_hard_stalled": bool(self._hard_progress_tracker.stalled),
            "progress_hard_fire_count": int(self._hard_progress_tracker.fire_count),
            "safe_hold_entries": int(self._safe_hold_entries),
        }

    def set_progress_route(self, pts: Any) -> None:
        """Forward planned 3D route points to :class:`HardProgressTracker`."""
        self._hard_progress_tracker.set_route(pts)

    def update_progress(
        self,
        t_now: float,
        pos: np.ndarray,
        quat_xyzw: Optional[np.ndarray],
        goal_pos: Optional[np.ndarray],
        *,
        goal_reached: bool = False,
    ) -> bool:
        """Run :class:`ProgressChecker` once externally and return ``progress_stalled``.

        Allows callers (e.g., ``ReplanTrajectoryTracker``) to own the single
        ``ProgressChecker.update()`` call per monitor cycle and pass the result
        into :meth:`evaluate` via ``progress_stalled``.
        """
        if not self.config.enabled or not self.config.progress_check_enabled:
            return False
        if goal_reached:
            self._progress_checker.stalled = False
            return False
        if goal_pos is None:
            return False
        pos_arr = np.asarray(pos, dtype=float).reshape(3)
        return self._progress_checker.update(
            float(t_now),
            pos_arr,
            quat_xyzw,
            goal_pos,
            paused=False,
            goal_reached=bool(goal_reached),
        )

    def trigger_sensor_stale_stop(
        self,
        t_now: float,
        pos_meas: Sequence[float],
        vel_meas: Sequence[float],
        acc_meas: Optional[Sequence[float]] = None,
        *,
        depth_points=None,
        static_points=None,
        static_esdf=None,
        quat_xyzw=None,
        grid=None,
        esdf_storage=None,
    ) -> Tuple[bool, str]:
        """Trigger pi_stop deceleration (or EMERGENCY_BRAKE) when depth is truly STALE."""
        if not self.config.enabled:
            return False, "gatekeeper_disabled"
        pos_arr = np.asarray(pos_meas, dtype=float).reshape(3)
        vel_arr = np.asarray(vel_meas, dtype=float).reshape(3)
        acc_arr = (
            np.zeros(3, dtype=float)
            if acc_meas is None
            else np.asarray(acc_meas, dtype=float).reshape(3)
        )
        if self._state in (GatekeeperState.BACKUP_STOP, GatekeeperState.EMERGENCY_BRAKE):
            return False, "already_braking_stale"
        transitioned, _used_cpp, reason = _enter_backup_stop_or_brake(self, 
            float(t_now),
            pos_arr,
            vel_arr,
            acc_arr,
            depth_points,
            static_points,
            static_esdf,
            "depth_sensor_stale",
            quat_xyzw=quat_xyzw,
            grid=grid,
            esdf_storage=esdf_storage,
        )
        return transitioned, reason

    def reset_escalation(self, *, full: bool = False) -> None:
        """Reset escalation state, cluster counters, and ProgressChecker.

        By default (``full=False``), preserves goal-scoped ``_safe_hold_entries``,
        ``_goal_best_dist_m``, and ``_tracked_goal_pos`` so repeated SAFE_HOLD cycles
        converge to ABORT instead of resetting indefinitely. Pass ``full=True`` on
        goal change, goal arrival, or full ``reset()``.
        """
        self._escalation_level = EscalationLevel.NOMINAL
        self._clusters.clear()
        self._next_cluster_id = 1
        self._active_cluster_id = -1
        self._retreat_attempts = 0
        self._stop_settled_replan_count = 0
        self._last_suppress_reason = "none"
        self._vision_backup_times.clear()
        self._vision_backup_count = 0
        self._vision_backup_active = False
        self._safe_hold_requires_progress = False
        self._safe_hold_goal_pos = None
        self._safe_hold_pos = None
        if full:
            self._safe_hold_entries = 0
            self._goal_best_dist_m = None
            self._tracked_goal_pos = None
            self._hard_progress_tracker.reset()
        self._static_floor_hold_since_t = None
        self._progress_checker.reset()
        if self._state in (GatekeeperState.SAFE_HOLD, GatekeeperState.ABORT):
            self._aux_traj = None
            self._state = GatekeeperState.NOMINAL
            self._clear_since_t = None
            self._stopped_since_t = None

    def reset(self) -> None:
        self._state = GatekeeperState.NOMINAL
        self._state_enter_t = 0.0
        self._clear_since_t = None
        self._stopped_since_t = None
        self._last_monitor_t = None
        self._last_eval_t = None
        self._aux_traj = None
        self._aux_start_t = 0.0
        self._last_min_dyn = float("inf")
        self._last_min_static = float("inf")
        self._last_used_cpp = False
        self._prev_dyn_dist = None
        self._prev_dyn_t = None
        self._prev_dyn_point = None
        self._dyn_dist_dot = None
        self._last_collides = False
        self._last_v_meas_stale = False
        self._last_depth_delay_margin_m = 0.0
        self._verified_safe_traj = None
        self._verified_safe_traj_start_t = 0.0
        self._pos_history.clear()
        self._spatial_pos_history.clear()
        self._last_hold_clearance_brake_t = -float("inf")
        self._stop_settled_replan_count = 0
        self.reset_escalation(full=True)
        self.backup_stop_dwell_s = 0.0
        self.emergency_brake_dwell_s = 0.0
        self.safe_hold_dwell_s = 0.0
        self.transitions.clear()
        for cb in list(self._reset_callbacks):
            try:
                cb()
            except Exception:
                pass

    def register_reset_callback(self, callback: Any) -> None:
        if callable(callback) and callback not in self._reset_callbacks:
            self._reset_callbacks.append(callback)

    def unregister_reset_callback(self, callback: Any) -> None:
        """Remove a previously registered reset callback (idempotent)."""
        try:
            self._reset_callbacks.remove(callback)
        except ValueError:
            pass

    def close(self) -> None:
        """Clear all registered reset callbacks safely (idempotent)."""
        self._reset_callbacks.clear()

    def _transition(self, t: float, new_state: GatekeeperState, reason: str) -> None:
        if new_state != self._state:
            if new_state != GatekeeperState.BACKUP_STOP:
                self._vision_backup_active = False
            self.transitions.append((float(t), self._state.value, new_state.value, str(reason)))
            self._state = new_state
            self._state_enter_t = float(t)
            self._clear_since_t = None
            self._stopped_since_t = None


    def is_monitor_due(
        self,
        t: float,
        *,
        replan_failed: bool = False,
        hold_clearance_violated: bool = False,
    ) -> bool:
        """Return True if the 10 Hz safety monitor is due at time ``t``."""
        if not self.config.enabled:
            return False
        t_now = float(t)
        monitor_period = 1.0 / float(self.config.monitor_rate_hz)
        return (
            self._last_monitor_t is None
            or (t_now - self._last_monitor_t) >= monitor_period - 1e-9
            or bool(replan_failed)
            or bool(hold_clearance_violated)
        )


    def can_trigger_vision_backup(self, t_now: float) -> bool:
        return _can_trigger_vision_backup(self, t_now)

    def can_trigger_retreat(self, t_now: float) -> bool:
        return _can_trigger_retreat(self, t_now)

    def depth_delay_margin_for_source(
        self,
        source: Optional[str] = None,
        v_close: float = 0.0,
        *,
        source_mask: Optional[int] = None,
    ) -> float:
        return _depth_delay_margin_for_source(self, source=source, v_close=v_close, source_mask=source_mask)

    def _record_pos_history(self, t_now: float, pos_arr: np.ndarray) -> None:
        _record_pos_history(self, t_now, pos_arr)

    def _select_vision_backup_candidates(self, t_now: float, pos_arr: np.ndarray) -> List[Tuple[float, np.ndarray]]:
        return _select_vision_backup_candidates(self, t_now, pos_arr)

    def _try_enter_retreat_along_history(self, *args: Any, **kwargs: Any) -> Tuple[bool, str]:
        return _try_enter_retreat_along_history(self, *args, **kwargs)

    def _enter_safe_hold(self, *args: Any, **kwargs: Any) -> Tuple[bool, str]:
        return _enter_safe_hold(self, *args, **kwargs)

    def _update_verified_safe_traj(self, *args: Any, **kwargs: Any) -> None:
        _update_verified_safe_traj(self, *args, **kwargs)


    def evaluate(
        self,
        t: float,
        pos: np.ndarray,
        vel: np.ndarray,
        acc: Optional[np.ndarray] = None,
        *,
        active_trajectory: Any = None,
        t_active: float = 0.0,
        depth_points: Optional[np.ndarray] = None,
        static_points: Optional[np.ndarray] = None,
        static_esdf: Any = None,
        replan_failed: bool = False,
        quat_xyzw: Optional[np.ndarray] = None,
        grid: Any = None,
        esdf_storage: Any = None,
        vel_meas: Optional[np.ndarray] = None,
        vel_meas_stale: bool = False,
        goal_pos: Optional[np.ndarray] = None,
        goal_reached: bool = False,
        depth_source_masks: Optional[np.ndarray] = None,
        progress_stalled: Optional[bool] = None,
        hold_clearance_violated: bool = False,
    ) -> GatekeeperDecision:
        """Evaluate 10 Hz safety monitor and update Gatekeeper FSM."""
        t_now = float(t)
        if not self.config.enabled:
            return GatekeeperDecision(
                state=GatekeeperState.NOMINAL,
                trajectory=None,
                traj_start_t=0.0,
                reason="disabled",
                monitor_ran=False,
            )

        if self._state == GatekeeperState.ABORT:
            return GatekeeperDecision(
                state=GatekeeperState.ABORT,
                trajectory=None,
                traj_start_t=self._aux_start_t,
                min_dyn_clearance_m=self._last_min_dyn,
                min_static_clearance_m=self._last_min_static,
                reason="abort",
                transitioned=False,
                monitor_ran=False,
                used_cpp_backend=self._last_used_cpp,
                escalation_level=int(self._escalation_level),
                abort_requested=True,
                info=self.metrics,
            )

        dt_step = 0.0 if self._last_eval_t is None else max(0.0, t_now - self._last_eval_t)
        self._last_eval_t = t_now
        _update_dwell_timers(self, dt_step)

        pos_arr = np.asarray(pos, dtype=float).reshape(3)
        _record_pos_history(self, t_now, pos_arr)
        self._last_v_meas_stale = bool(vel_meas_stale)

        if hold_clearance_violated:
            cooldown_s = float(self.config.hold_clearance_brake_cooldown_s)
            can_delegate = (
                self._state not in (
                    GatekeeperState.EMERGENCY_BRAKE,
                    GatekeeperState.SAFE_HOLD,
                    GatekeeperState.ABORT,
                )
                and (t_now - self._last_hold_clearance_brake_t) >= cooldown_s - 1e-9
            )
            if can_delegate:
                self._last_hold_clearance_brake_t = t_now
                self._last_monitor_t = t_now
                self._aux_traj = None
                self._aux_start_t = t_now
                self._vision_backup_active = False
                self._transition(t_now, GatekeeperState.EMERGENCY_BRAKE, "hold_clearance_violated")
                return GatekeeperDecision(
                    state=self._state,
                    trajectory=None,
                    traj_start_t=self._aux_start_t,
                    min_dyn_clearance_m=self._last_min_dyn,
                    min_static_clearance_m=self._last_min_static,
                    reason="hold_clearance_violated",
                    transitioned=True,
                    monitor_ran=True,
                    used_cpp_backend=self._last_used_cpp,
                    preserve_heading=_should_preserve_heading(self),
                    escalation_level=int(self._escalation_level),
                    abort_requested=False,
                    info=self.metrics,
                )

        due = self.is_monitor_due(
            t_now,
            replan_failed=bool(replan_failed),
            hold_clearance_violated=bool(hold_clearance_violated),
        )
        if not due:
            return GatekeeperDecision(
                state=self._state,
                trajectory=self._aux_traj,
                traj_start_t=self._aux_start_t,
                min_dyn_clearance_m=self._last_min_dyn,
                min_static_clearance_m=self._last_min_static,
                reason="cached",
                transitioned=False,
                monitor_ran=False,
                used_cpp_backend=self._last_used_cpp,
                preserve_heading=_should_preserve_heading(self),
                escalation_level=int(self._escalation_level),
                abort_requested=False,
                info=self.metrics,
            )

        self._last_monitor_t = t_now
        ctx = _build_eval_context(self, 
            t_now, pos_arr, vel, acc,
            active_trajectory=active_trajectory,
            t_active=t_active,
            depth_points=depth_points,
            static_points=static_points,
            static_esdf=static_esdf,
            replan_failed=replan_failed,
            quat_xyzw=quat_xyzw,
            grid=grid,
            esdf_storage=esdf_storage,
            vel_meas=vel_meas,
            vel_meas_stale=vel_meas_stale,
            goal_pos=goal_pos,
            goal_reached=goal_reached,
            depth_source_masks=depth_source_masks,
            external_progress_stalled=progress_stalled,
        )

        transitioned, used_cpp, reason = _dispatch_state_handler(self, ctx)

        return GatekeeperDecision(
            state=self._state,
            trajectory=self._aux_traj,
            traj_start_t=self._aux_start_t,
            min_dyn_clearance_m=ctx.min_dyn,
            min_static_clearance_m=ctx.min_stat,
            reason=reason,
            transitioned=transitioned,
            monitor_ran=True,
            used_cpp_backend=used_cpp,
            preserve_heading=_should_preserve_heading(self),
            escalation_level=int(self._escalation_level),
            abort_requested=(self._state == GatekeeperState.ABORT),
            info=self.metrics,
        )
