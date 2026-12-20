#!/usr/bin/env python3
"""Lock-free, non-blocking structured JSONL telemetry writer for GNC guidance.

Designed to be safe on the 50 Hz control loop:
- Zero external / ``rclpy`` dependencies (pure Python stdlib).
- ``path=None`` (default) is a zero-cost no-op (no file, no thread).
- ``emit()`` only enqueues via ``queue.SimpleQueue.put_nowait()``.
- All disk I/O and flushing run on a dedicated daemon writer thread.
- Exceptions in both ``emit()`` and the writer thread are swallowed so the
  control loop is never interrupted.
"""

from __future__ import annotations

import json
import math
import os
import queue
import threading
import time
from typing import Any, Optional, Union

_SENTINEL = object()
_PathLike = Union[str, os.PathLike]


def _sanitize_value(value: Any) -> Any:
    """Convert non-finite floats and basic containers into strict JSON values."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _sanitize_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_value(v) for v in value]
    try:
        # Handle numpy scalars without importing numpy.
        item = value.item()
        return _sanitize_value(item)
    except Exception:
        return str(value)


def _sanitize_sim_t(sim_t: Optional[float]) -> Optional[float]:
    if sim_t is None:
        return None
    try:
        val = float(sim_t)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


class StructuredEventLogger:
    """Dual-write companion logger that appends JSON lines on a daemon thread.

    Parameters
    ----------
    path:
        Output path for ``events.jsonl``. When ``None`` or empty, the logger
        operates as a zero-cost no-op.
    default_goal_id:
        Optional default ``goal_id`` applied when ``emit()`` does not receive
        an explicit ``goal_id``.
    strict:
        When ``True``, missing/empty ``goal_id`` raises ``ValueError`` (useful
        in unit tests and schema validation). Defaults to ``False`` so the
        control loop never crashes.
    """

    def __init__(
        self,
        path: Optional[_PathLike] = None,
        *,
        default_goal_id: Optional[str] = None,
        strict: bool = False,
    ) -> None:
        self._path: Optional[str] = os.fspath(path) if path else None
        self._default_goal_id: Optional[str] = (
            str(default_goal_id) if default_goal_id else None
        )
        self._strict: bool = bool(strict)
        self._enabled: bool = bool(self._path)
        self._closed: bool = False
        self._close_lock = threading.Lock()
        self.dropped_count: int = 0
        self.written_count: int = 0
        self.write_error: Optional[str] = None
        self._queue: Optional[queue.SimpleQueue] = None
        self._thread: Optional[threading.Thread] = None

        if self._enabled:
            self._queue = queue.SimpleQueue()
            self._thread = threading.Thread(
                target=self._writer_loop,
                name="gnc_event_logger",
                daemon=True,
            )
            self._thread.start()

    @property
    def enabled(self) -> bool:
        return self._enabled and not self._closed

    @property
    def path(self) -> Optional[str]:
        return self._path

    def set_goal_id(self, goal_id: Optional[str]) -> None:
        self._default_goal_id = str(goal_id) if goal_id else None

    def emit(
        self,
        event: str,
        *,
        goal_id: Optional[str] = None,
        sim_t: Optional[float] = None,
        wall_t: Optional[float] = None,
        **fields: Any,
    ) -> bool:
        """Enqueue a structured event without blocking the caller.

        Returns ``True`` if enqueued, ``False`` if disabled, closed, or dropped.
        """
        if not self._enabled or self._closed or self._queue is None:
            return False

        resolved_goal_id = goal_id if goal_id is not None else self._default_goal_id
        if not resolved_goal_id or not str(resolved_goal_id).strip():
            if self._strict:
                raise ValueError("goal_id is required for structured events")
            self.dropped_count += 1
            return False

        try:
            resolved_wall_t = time.time() if wall_t is None else float(wall_t)
            if not math.isfinite(resolved_wall_t):
                resolved_wall_t = time.time()
            record: dict[str, Any] = {
                "goal_id": str(resolved_goal_id),
                "event": str(event),
                "sim_t": _sanitize_sim_t(sim_t),
                "wall_t": resolved_wall_t,
            }
            for key, value in fields.items():
                if key not in record:
                    record[key] = _sanitize_value(value)
            self._queue.put_nowait(record)
            return True
        except Exception:
            self.dropped_count += 1
            return False

    def _writer_loop(self) -> None:
        fh = None
        try:
            if self._path is None or self._queue is None:
                return
            parent = os.path.dirname(self._path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            fh = open(self._path, "a", encoding="utf-8")
        except Exception as exc:
            self.write_error = repr(exc)
            fh = None

        try:
            q = self._queue
            if q is None:
                return
            while True:
                item = q.get()
                if item is _SENTINEL:
                    break
                if fh is None:
                    self.dropped_count += 1
                    continue
                try:
                    line = json.dumps(item, ensure_ascii=False, allow_nan=False)
                    fh.write(line + "\n")
                    self.written_count += 1
                    # Flush when the queue is momentarily drained so records hit disk promptly.
                    if q.empty():
                        fh.flush()
                except Exception as exc:
                    self.write_error = repr(exc)
                    self.dropped_count += 1
        finally:
            if fh is not None:
                try:
                    fh.flush()
                except Exception:
                    pass
                try:
                    fh.close()
                except Exception:
                    pass

    def close(self, timeout: float = 2.0) -> None:
        """Idempotently drain queued events and join the daemon writer thread."""
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            q = self._queue
            thread = self._thread
        if q is not None:
            try:
                q.put_nowait(_SENTINEL)
            except Exception:
                pass
        if thread is not None and thread.is_alive():
            try:
                thread.join(timeout=max(0.0, float(timeout)))
            except Exception:
                pass

    def __enter__(self) -> "StructuredEventLogger":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()


NULL_EVENT_LOGGER = StructuredEventLogger(None)
