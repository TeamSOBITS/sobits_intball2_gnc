"""Inspect and format optional C++ backend capabilities (OMPL, OSQP, IPC-MPC)."""

from __future__ import annotations

from typing import Any

CAPABILITY_KEYS: tuple[str, ...] = ("HAS_OMPL", "HAS_OSQP", "HAS_IPC_MPC")


def get_cpp_capabilities(cpp_module: Any | None = None) -> dict[str, bool]:
    """Return explicit boolean capability flags from ``sobits_intball2_gnc_cpp``.

    Inspects the feature flags exposed in ``gnc_cpp/python/bindings.cpp``:
    ``HAS_OMPL``, ``HAS_OSQP``, and ``HAS_IPC_MPC``.
    """
    mod = cpp_module
    if mod is None:
        try:
            import sobits_intball2_gnc_cpp as mod  # type: ignore[no-redef]
        except Exception:
            mod = None
    return {key: bool(getattr(mod, key, False)) if mod is not None else False for key in CAPABILITY_KEYS}


def format_capabilities_banner(capabilities: dict[str, bool] | None = None) -> str:
    """Format a single-line startup banner displaying C++ backend capabilities."""
    caps = get_cpp_capabilities() if capabilities is None else capabilities
    parts = [f"{key}={bool(caps.get(key, False))}" for key in CAPABILITY_KEYS]
    return "gnc_cpp capabilities: " + ", ".join(parts)
