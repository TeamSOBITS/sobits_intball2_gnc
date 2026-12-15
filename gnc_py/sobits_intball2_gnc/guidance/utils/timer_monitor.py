#!/usr/bin/env python3
"""Lightweight callback wall-time and timer-period jitter monitor (ROS-agnostic).

Tracks both callback execution duration (wall clock) and timer firing-period
jitter (``actual_dt - nominal_period_s``) so GIL stalls or executor contention
that delay timer start are detected even when the callback body itself is fast.
"""
from __future__ import annotations

from contextlib import contextmanager
import time
from typing import Any, Callable, Iterator, Optional

# 50% of control_node's direct_force.timeout (0.15 s).
CALLBACK_WARN_THRESHOLD_S = 0.075
DEFAULT_WARN_THROTTLE_S = 5.0


def _emit_warn(logger: Any, message: str) -> None:
    if logger is None:
        return
    if callable(logger):
        logger(message)
        return
    warn_fn = getattr(logger, "warn", None)
    if callable(warn_fn):
        warn_fn(message)
        return
    warning_fn = getattr(logger, "warning", None)
    if callable(warning_fn):
        warning_fn(message)


class TimerJitterMonitor:
    """Measure callback wall time and timer actual-period jitter.

    Args:
        name: Human-readable callback identifier included in warning logs.
        nominal_period_s: Expected timer period [s], or ``None`` for non-periodic
            (subscription-driven) callbacks where only wall time is monitored.
        warn_threshold_s: Warning threshold [s] applied to both callback wall time
            and ``|actual_dt - nominal_period_s|`` (default ``0.075 s``).
        warn_throttle_s: Minimum wall-clock interval [s] between emitted WARN log
            lines (default ``5.0 s``; ``0.0`` disables throttling). Exceedance
            counters (``warn_count``) and max jitter/wall metrics still update on
            every exceedance regardless of throttling.
        wall_clock_fn: Monotonic wall-clock callable returning seconds.
        period_clock_fn: Clock callable driving the timer (e.g. ROS node clock in
            seconds so ``use_sim_time`` with RTF < 1 does not trigger false jitter).
            Defaults to ``wall_clock_fn`` when omitted.
        logger: Optional ROS logger (``.warn``) or callable receiving warning strings.
    """

    def __init__(
        self,
        name: str,
        nominal_period_s: Optional[float] = None,
        warn_threshold_s: float = CALLBACK_WARN_THRESHOLD_S,
        wall_clock_fn: Callable[[], float] = time.perf_counter,
        period_clock_fn: Optional[Callable[[], float]] = None,
        logger: Any = None,
        warn_throttle_s: float = DEFAULT_WARN_THROTTLE_S,
    ) -> None:
        if nominal_period_s is not None and float(nominal_period_s) <= 0.0:
            raise ValueError("nominal_period_s must be positive when provided")
        if float(warn_threshold_s) <= 0.0:
            raise ValueError("warn_threshold_s must be positive")
        if float(warn_throttle_s) < 0.0:
            raise ValueError("warn_throttle_s must be non-negative")
        self.name = str(name)
        self.nominal_period_s = None if nominal_period_s is None else float(nominal_period_s)
        self.warn_threshold_s = float(warn_threshold_s)
        self.warn_throttle_s = float(warn_throttle_s)
        self._wall_clock_fn = wall_clock_fn
        self._period_clock_fn = period_clock_fn if period_clock_fn is not None else wall_clock_fn
        self._logger = logger

        self._last_period_start_s: Optional[float] = None
        self._last_warn_wall_s: Optional[float] = None
        self.call_count: int = 0
        self.warn_count: int = 0
        self.emitted_warn_count: int = 0
        self.last_wall_s: float = 0.0
        self.last_jitter_s: Optional[float] = None
        self.max_wall_s: float = 0.0
        self.max_abs_jitter_s: float = 0.0

    def record(
        self,
        wall_start_s: float,
        wall_end_s: float,
        period_start_s: Optional[float] = None,
    ) -> bool:
        """Record a completed callback invocation and warn if over threshold.

        Always increments ``warn_count`` and updates ``max_wall_s`` /
        ``max_abs_jitter_s`` on every exceedance. Emitted WARN log lines are
        rate-limited by ``warn_throttle_s``.

        Returns ``True`` if a warning log line was emitted.
        """
        wall_end = float(wall_end_s)
        wall_s = max(0.0, wall_end - float(wall_start_s))
        self.call_count += 1
        self.last_wall_s = wall_s
        if wall_s > self.max_wall_s:
            self.max_wall_s = wall_s

        jitter_s: Optional[float] = None
        if self.nominal_period_s is not None:
            p_start = float(wall_start_s if period_start_s is None else period_start_s)
            if self._last_period_start_s is not None:
                actual_dt = p_start - self._last_period_start_s
                if actual_dt > 0.0:
                    jitter_s = actual_dt - self.nominal_period_s
                    if abs(jitter_s) > self.max_abs_jitter_s:
                        self.max_abs_jitter_s = abs(jitter_s)
            self._last_period_start_s = p_start
        self.last_jitter_s = jitter_s

        wall_over = wall_s > self.warn_threshold_s
        jitter_over = jitter_s is not None and abs(jitter_s) > self.warn_threshold_s
        if wall_over or jitter_over:
            self.warn_count += 1
            should_emit = (
                self.warn_throttle_s <= 0.0
                or self._last_warn_wall_s is None
                or (wall_end - self._last_warn_wall_s) >= self.warn_throttle_s
                or wall_end < self._last_warn_wall_s
            )
            if not should_emit:
                return False
            self._last_warn_wall_s = wall_end
            self.emitted_warn_count += 1
            if jitter_s is not None:
                msg = (
                    "[GuidanceNode] callback '%s' exceeded %.0fms threshold: "
                    "wall=%.1fms, jitter=%+.1fms (nominal=%.1fms)"
                    % (
                        self.name,
                        self.warn_threshold_s * 1000.0,
                        wall_s * 1000.0,
                        jitter_s * 1000.0,
                        self.nominal_period_s * 1000.0,
                    )
                )
            else:
                msg = (
                    "[GuidanceNode] callback '%s' exceeded %.0fms threshold: wall=%.1fms"
                    % (self.name, self.warn_threshold_s * 1000.0, wall_s * 1000.0)
                )
            _emit_warn(self._logger, msg)
            return True
        return False

    @contextmanager
    def track(self) -> Iterator[None]:
        """Context manager measuring wall time and timer period jitter."""
        period_start_s = self._period_clock_fn() if self.nominal_period_s is not None else None
        wall_start_s = self._wall_clock_fn()
        try:
            yield
        finally:
            wall_end_s = self._wall_clock_fn()
            self.record(wall_start_s, wall_end_s, period_start_s=period_start_s)
