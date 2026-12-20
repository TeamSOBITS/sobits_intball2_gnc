"""Atomic file writes, JSON validation, archival, and graceful batch stop control."""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import signal
import tempfile
from typing import Any


def atomic_write_text(
    path: str | Path,
    text: str,
    *,
    encoding: str = "utf-8",
) -> Path:
    """Write ``text`` to ``path`` atomically via sibling temp file and ``os.replace``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding=encoding,
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = tmp.name
            tmp.write(text)
            tmp.flush()
            try:
                os.fsync(tmp.fileno())
            except OSError:
                pass
        os.replace(tmp_path, target)
        tmp_path = None
        return target
    except BaseException:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def atomic_write_json(
    path: str | Path,
    data: Any,
    **dump_kwargs: Any,
) -> Path:
    """Serialize ``data`` as JSON and write atomically to ``path``."""
    payload = json.dumps(data, **dump_kwargs)
    return atomic_write_text(path, payload, encoding="utf-8")


def load_json_dict(path: str | Path) -> tuple[dict[str, Any] | None, str | None]:
    """Load a JSON object from ``path``, returning ``(data, error_str)``."""
    target = Path(path)
    try:
        with target.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        return None, f"{type(exc).__name__}: {exc}"
    if not isinstance(data, dict):
        return None, f"expected JSON object (dict), got {type(data).__name__}"
    return data, None


def check_graceful_stop(
    stop_file: str | Path | None,
    signal_reason: str | None = None,
) -> str | None:
    """Return a stop reason if a signal or stop file requests graceful shutdown."""
    if signal_reason is not None:
        return signal_reason
    if stop_file and os.path.exists(str(stop_file)):
        return f"stop file exists: {stop_file}"
    return None


class GracefulStopController:
    """Context manager handling ``--stop-file`` and ``SIGUSR1`` graceful stop."""

    def __init__(self, stop_file: str | Path | None = None) -> None:
        self.stop_file: str | None = (
            os.path.expanduser(str(stop_file)) if stop_file else None
        )
        self._signal_reason: str | None = None
        self._stop_reason: str | None = None
        self.interrupted: bool = False
        self._has_sigusr1: bool = False
        self._prev_sigusr1: Any = None

    @property
    def stop_reason(self) -> str | None:
        return self._stop_reason or self._signal_reason

    def check(self) -> str | None:
        """Check signal state and stop file, caching the first detected reason."""
        if self._stop_reason is None:
            reason = check_graceful_stop(self.stop_file, self._signal_reason)
            if reason is not None:
                self._stop_reason = reason
        return self._stop_reason

    def _handle_sigusr1(self, _signum: int, _frame: Any) -> None:
        if self._signal_reason is None:
            self._signal_reason = "SIGUSR1 received"
        if self._stop_reason is None:
            self._stop_reason = self._signal_reason

    def __enter__(self) -> GracefulStopController:
        if hasattr(signal, "SIGUSR1"):
            try:
                self._prev_sigusr1 = signal.signal(signal.SIGUSR1, self._handle_sigusr1)
                self._has_sigusr1 = True
            except ValueError:
                self._has_sigusr1 = False
        return self

    def __exit__(self, exc_type: Any, _exc: Any, _tb: Any) -> bool:
        if exc_type is KeyboardInterrupt:
            self.interrupted = True
        if self._has_sigusr1 and self._prev_sigusr1 is not None:
            try:
                signal.signal(signal.SIGUSR1, self._prev_sigusr1)
            except ValueError:
                pass
            self._has_sigusr1 = False
            self._prev_sigusr1 = None
        return False


def archive_path(
    src: str | Path,
    archive_root: str | Path,
    suffix: str | None = None,
) -> Path:
    """Move a file or directory into ``archive_root`` with a unique timestamp suffix."""
    src_path = Path(src)
    arch_dir = Path(archive_root)
    arch_dir.mkdir(parents=True, exist_ok=True)
    ts = suffix if suffix is not None else datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = arch_dir / f"{src_path.name}.{ts}"
    counter = 1
    while dest.exists():
        dest = arch_dir / f"{src_path.name}.{ts}_{counter}"
        counter += 1
    shutil.move(str(src_path), str(dest))
    return dest
