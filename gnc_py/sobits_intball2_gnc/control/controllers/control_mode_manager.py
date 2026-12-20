#!/usr/bin/env python3
"""Control mode arbiter for IntBall2 (ROS-agnostic).

Enforces strict priority ordering across control modes:

    FREE_DRIFT > FAULT_STOP > DIRECT_FORCE > TRAJECTORY > HOLD

Safety properties:
- ``direct_force_cmd`` watchdog timeout (default ``0.15 s``) and sim-time reset
  guard (negative ``age`` clears stale cached samples).
- Single-sample outlier resilience: an invalid ``direct_force_cmd`` sample
  (NaN/Inf or ``||f|| > 0.25 N``) does not trigger an immediate mode exit;
  the last valid sample and its receive timestamp are retained, and if no
  valid sample recovers within ``direct_force_timeout``, the watchdog exits
  ``DIRECT_FORCE`` safely.
- Timestamp synchronization: ``DIRECT_FORCE`` is only permitted when both
  ``/gnc/direct_force_cmd`` and ``/gnc/trajectory_setpoint`` are live, have
  positive timestamps (unset ``sec=0, nanosec=0`` or negative timestamps are
  treated as missing), and ``|df_stamp_ns - traj_stamp_ns| <= 50_000_000 ns``
  (50 ms); otherwise control falls back to ``TRAJECTORY`` (or ``HOLD`` if
  trajectory is also stale).
"""
from dataclasses import dataclass
from enum import Enum
import math
from typing import List, Optional

DEFAULT_DIRECT_FORCE_TIMEOUT = 0.15
DEFAULT_DIRECT_FORCE_REENTRY_DWELL_S = 0.08
DEFAULT_STAMP_TOLERANCE = 0.05
DEFAULT_MAX_FORCE_NORM = 0.25
_TIME_EPS = 1e-12
_NS_PER_SEC = 1_000_000_000


class ControlMode(Enum):
    """Active control mode in descending safety priority."""

    FREE_DRIFT = "free_drift"
    FAULT_STOP = "fault_stop"
    DIRECT_FORCE = "direct_force"
    TRAJECTORY = "trajectory"
    HOLD = "hold"


@dataclass(frozen=True)
class ModeDecision:
    """Result of one ``ControlModeManager.evaluate()`` tick."""

    mode: ControlMode
    prev_mode: ControlMode
    direct_force: Optional[List[float]] = None
    reason: str = ""
    needs_pos_reset: bool = False


def _is_valid_force(force_xyz, max_force_norm: float) -> bool:
    if force_xyz is None:
        return False
    try:
        fx, fy, fz = float(force_xyz[0]), float(force_xyz[1]), float(force_xyz[2])
    except (TypeError, ValueError, IndexError):
        return False
    if not (math.isfinite(fx) and math.isfinite(fy) and math.isfinite(fz)):
        return False
    return math.sqrt(fx * fx + fy * fy + fz * fz) <= float(max_force_norm) + _TIME_EPS


def _stamp_to_positive_ns(
    stamp_sec: Optional[float],
    stamp_ns: Optional[int] = None,
) -> Optional[int]:
    """Normalize a timestamp (exact integer ns or float seconds) to positive integer ns.

    Returns ``None`` if unset, zero, negative, or non-finite.
    """
    if stamp_ns is not None:
        try:
            ns = int(stamp_ns)
        except (TypeError, ValueError):
            return None
        return ns if ns > 0 else None
    if stamp_sec is None:
        return None
    try:
        val = float(stamp_sec)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val) or val <= 0.0:
        return None
    ns = int(round(val * _NS_PER_SEC))
    return ns if ns > 0 else None


class ControlModeManager:
    """Stateful arbiter implementing ``FREE_DRIFT > FAULT_STOP > DIRECT_FORCE > TRAJECTORY > HOLD``."""

    def __init__(
        self,
        direct_force_timeout: float = DEFAULT_DIRECT_FORCE_TIMEOUT,
        stamp_tolerance: float = DEFAULT_STAMP_TOLERANCE,
        max_force_norm: float = DEFAULT_MAX_FORCE_NORM,
        direct_force_reentry_dwell_s: float = DEFAULT_DIRECT_FORCE_REENTRY_DWELL_S,
        direct_force_reentry_timeout: Optional[float] = None,
    ) -> None:
        self._direct_force_timeout = float(direct_force_timeout)
        self._direct_force_reentry_dwell_s = max(0.0, float(direct_force_reentry_dwell_s))
        if direct_force_reentry_timeout is None:
            self._direct_force_reentry_timeout = min(
                self._direct_force_timeout, max(0.05, self._direct_force_timeout * 0.67)
            )
        else:
            self._direct_force_reentry_timeout = min(
                self._direct_force_timeout, max(0.0, float(direct_force_reentry_timeout))
            )
        self._stamp_tolerance = float(stamp_tolerance)
        self._stamp_tolerance_ns = int(round(self._stamp_tolerance * _NS_PER_SEC))
        self._max_force_norm = float(max_force_norm)
        self._mode = ControlMode.HOLD
        # Tuple of (force_list, received_t, stamp_ns) for the last valid direct_force sample.
        self._last_valid_df = None
        self._df_reentry_since: Optional[float] = None

    @property
    def mode(self) -> ControlMode:
        return self._mode

    @property
    def last_valid_direct_force(self) -> Optional[List[float]]:
        return None if self._last_valid_df is None else list(self._last_valid_df[0])

    @property
    def direct_force_timeout(self) -> float:
        return self._direct_force_timeout

    def reset(self) -> None:
        """Clear latched direct-force state and return to ``HOLD``."""
        self._last_valid_df = None
        self._df_reentry_since = None
        self._mode = ControlMode.HOLD

    def evaluate(
        self,
        t: float,
        *,
        free_drift: bool = False,
        tf_ok: bool = True,
        imu_ok: bool = True,
        traj_live: bool = False,
        traj_stamp: Optional[float] = None,
        traj_stamp_ns: Optional[int] = None,
        direct_force=None,
        direct_force_t: Optional[float] = None,
        direct_force_stamp: Optional[float] = None,
        direct_force_stamp_ns: Optional[int] = None,
    ) -> ModeDecision:
        """Select the next ``ControlMode`` at time ``t``."""
        prev_mode = self._mode

        # Update cached valid direct-force sample; ignore invalid samples so
        # one bad reading holds the previous valid value until watchdog expiry.
        if direct_force is not None and direct_force_t is not None:
            if _is_valid_force(direct_force, self._max_force_norm):
                f_list = [float(direct_force[0]), float(direct_force[1]), float(direct_force[2])]
                df_stamp_ns = _stamp_to_positive_ns(direct_force_stamp, direct_force_stamp_ns)
                self._last_valid_df = (f_list, float(direct_force_t), df_stamp_ns)

        # Priority 1: FREE_DRIFT
        if free_drift:
            self._mode = ControlMode.FREE_DRIFT
            return ModeDecision(
                mode=self._mode,
                prev_mode=prev_mode,
                reason="free_drift",
                needs_pos_reset=False,
            )

        # Priority 2: FAULT_STOP
        if not tf_ok or not imu_ok:
            self._mode = ControlMode.FAULT_STOP
            reason = "tf_fault" if not tf_ok else "imu_fault"
            return ModeDecision(
                mode=self._mode,
                prev_mode=prev_mode,
                reason=reason,
                needs_pos_reset=False,
            )

        # Check direct-force liveness and integer-nanosecond 50 ms stamp synchronization.
        traj_ns = _stamp_to_positive_ns(traj_stamp, traj_stamp_ns)
        df_live = False
        df_force = None
        df_reason = ""
        if self._last_valid_df is not None:
            cached_force, cached_t, cached_stamp_ns = self._last_valid_df
            age = float(t) - cached_t
            if not math.isfinite(age) or age < 0.0:
                self._last_valid_df = None
                df_reason = "direct_force_clock_reset"
            elif age <= self._direct_force_timeout + _TIME_EPS:
                if traj_live and cached_stamp_ns is not None and traj_ns is not None:
                    if abs(cached_stamp_ns - traj_ns) <= self._stamp_tolerance_ns:
                        df_live = True
                        df_force = list(cached_force)
                    else:
                        df_reason = "stamp_mismatch"
                elif not traj_live:
                    df_reason = "trajectory_stale"
                else:
                    df_reason = "stamp_missing"
            else:
                df_reason = "direct_force_timeout"

        # Hysteresis band for TRAJECTORY -> DIRECT_FORCE re-entry to prevent mode thrashing.
        if prev_mode == ControlMode.TRAJECTORY:
            if df_live:
                df_age = float(t) - self._last_valid_df[1]
                if df_age > self._direct_force_reentry_timeout + _TIME_EPS:
                    df_live = False
                    df_force = None
                    df_reason = "direct_force_reentry_hysteresis"
                    self._df_reentry_since = None
                elif self._direct_force_reentry_dwell_s > 0.0:
                    if self._df_reentry_since is None or float(t) < self._df_reentry_since:
                        self._df_reentry_since = float(t)
                    if (float(t) - self._df_reentry_since) + _TIME_EPS < self._direct_force_reentry_dwell_s:
                        df_live = False
                        df_force = None
                        df_reason = "direct_force_reentry_dwell"
            else:
                self._df_reentry_since = None
        else:
            self._df_reentry_since = None

        # Priority 3: DIRECT_FORCE
        if df_live:
            self._df_reentry_since = None
            self._mode = ControlMode.DIRECT_FORCE
            return ModeDecision(
                mode=self._mode,
                prev_mode=prev_mode,
                direct_force=df_force,
                reason="",
                needs_pos_reset=False,
            )

        # Priority 4: TRAJECTORY
        if traj_live:
            self._mode = ControlMode.TRAJECTORY
            # Bumpless transfer: reset position integrator when entering
            # TRAJECTORY from DIRECT_FORCE, HOLD, FAULT_STOP, or FREE_DRIFT.
            needs_reset = prev_mode != ControlMode.TRAJECTORY
            return ModeDecision(
                mode=self._mode,
                prev_mode=prev_mode,
                reason=df_reason,
                needs_pos_reset=needs_reset,
            )

        # Priority 5: HOLD
        self._mode = ControlMode.HOLD
        needs_reset = prev_mode in (
            ControlMode.DIRECT_FORCE,
            ControlMode.TRAJECTORY,
            ControlMode.FAULT_STOP,
            ControlMode.FREE_DRIFT,
        )
        return ModeDecision(
            mode=self._mode,
            prev_mode=prev_mode,
            reason=df_reason,
            needs_pos_reset=needs_reset,
        )
