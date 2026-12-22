#!/usr/bin/env python3
"""Pluggable replan job scheduler abstraction (ROS-agnostic).

Strictly independent of ``rclpy`` and :mod:`replan_trajectory_tracker`.
Provides :class:`ThreadReplanScheduler` for real background execution and
:class:`SimulatedLatencyScheduler` for deterministic headless simulation.
"""
from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Any, Callable, Optional, Protocol


@dataclass(frozen=True)
class CompletedJob:
    """Result payload returned by :meth:`ReplanScheduler.poll`."""

    result: Any
    meta: Any
    lag_s: float


class ReplanScheduler(Protocol):
    """Protocol for single-in-flight asynchronous replan job execution."""

    @property
    def is_busy(self) -> bool: ...

    @property
    def is_async_like(self) -> bool: ...

    def submit(self, solve_callable: Callable[[], Any], meta: Any) -> bool: ...

    def poll(self, dt: float) -> Optional[CompletedJob]: ...

    def close(self, join_timeout_s: float = 0.5) -> None: ...


class ThreadReplanScheduler:
    """Single daemon-thread scheduler (``in-flight <= 1``)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._result: Any = None
        self._meta: Any = None
        self._lag_s: float = 0.0
        self._seq: int = 0
        self._closed: bool = False

    @property
    def is_busy(self) -> bool:
        with self._lock:
            return self._thread is not None

    @property
    def is_async_like(self) -> bool:
        return True

    @property
    def pending_thread(self) -> Optional[threading.Thread]:
        with self._lock:
            return self._thread

    def submit(self, solve_callable: Callable[[], Any], meta: Any) -> bool:
        with self._lock:
            if self._closed or self._thread is not None:
                return False
            self._seq += 1
            seq = self._seq
            self._result = None
            self._meta = meta
            self._lag_s = 0.0
            thread = threading.Thread(
                target=self._run,
                args=(solve_callable, seq),
                daemon=True,
            )
            self._thread = thread
        thread.start()
        return True

    def _run(self, solve_callable: Callable[[], Any], seq: int) -> None:
        try:
            result = solve_callable()
        except Exception as error:  # noqa: BLE001 - capture error as job result
            result = error
        with self._lock:
            if self._closed or seq != self._seq:
                return
            self._result = result

    def poll(self, dt: float) -> Optional[CompletedJob]:
        with self._lock:
            if self._thread is None:
                return None
            self._lag_s += float(dt)
            if self._thread.is_alive():
                return None
            self._thread = None
            result = self._result
            meta = self._meta
            lag_s = self._lag_s
            self._result = None
            self._meta = None
            self._lag_s = 0.0
        return CompletedJob(result=result, meta=meta, lag_s=lag_s)

    def close(self, join_timeout_s: float = 0.5) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._seq += 1
            thread = self._thread
            self._thread = None
            self._result = None
            self._meta = None
            self._lag_s = 0.0
        if (
            thread is not None
            and thread is not threading.current_thread()
            and thread.is_alive()
        ):
            thread.join(timeout=max(0.0, float(join_timeout_s)))


class SimulatedLatencyScheduler:
    """Deterministic single-in-flight scheduler with fixed simulated latency.

    Executes ``solve_callable()`` synchronously on :meth:`submit` (capturing
    any :class:`Exception` as ``result``) and surfaces the :class:`CompletedJob`
    on :meth:`poll` once simulated latency has elapsed.
    """

    def __init__(
        self,
        fixed_latency_s: float = 0.0,
        clock_seconds_fn: Optional[Callable[[], float]] = None,
    ) -> None:
        self._fixed_latency_s = max(0.0, float(fixed_latency_s))
        self._clock_seconds_fn = clock_seconds_fn
        self._pending: Optional[tuple[Any, Any, float]] = None
        self._lag_s: float = 0.0
        self._closed: bool = False

    @property
    def is_busy(self) -> bool:
        return self._pending is not None

    @property
    def is_async_like(self) -> bool:
        return True

    def submit(self, solve_callable: Callable[[], Any], meta: Any) -> bool:
        if self._closed or self._pending is not None:
            return False
        start_t = (
            float(self._clock_seconds_fn())
            if self._clock_seconds_fn is not None
            else 0.0
        )
        try:
            result = solve_callable()
        except Exception as error:  # noqa: BLE001 - capture error as job result
            result = error
        ready_at = start_t + self._fixed_latency_s
        self._pending = (result, meta, ready_at)
        self._lag_s = 0.0
        return True

    def poll(self, dt: float) -> Optional[CompletedJob]:
        if self._pending is None:
            return None
        result, meta, ready_at = self._pending
        if self._fixed_latency_s <= 0.0:
            self._pending = None
            self._lag_s = 0.0
            return CompletedJob(result=result, meta=meta, lag_s=0.0)
        self._lag_s += float(dt)
        if self._clock_seconds_fn is not None:
            ready = (
                float(self._clock_seconds_fn()) >= ready_at - 1e-9
                or self._lag_s >= self._fixed_latency_s - 1e-9
            )
        else:
            ready = self._lag_s >= self._fixed_latency_s - 1e-9
        if not ready:
            return None
        lag_s = self._lag_s
        self._pending = None
        self._lag_s = 0.0
        return CompletedJob(result=result, meta=meta, lag_s=lag_s)

    def close(self, join_timeout_s: float = 0.5) -> None:
        self._closed = True
        self._pending = None
        self._lag_s = 0.0
