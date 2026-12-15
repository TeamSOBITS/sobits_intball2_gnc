"""Pytest session hooks for optional C++ feature reporting and OSQP gating (Pillar 5)."""
from __future__ import annotations

import importlib.util
import os
import sys
import types
from typing import Any, Dict, Mapping, Optional

import pytest

CPP_FEATURE_FLAGS = ("HAS_OMPL", "HAS_OSQP", "HAS_IPC_MPC")


def _install_minimal_rcl_interfaces_stub_if_missing() -> None:
    """Allow pure-Python host test runs when ROS 2 (rcl_interfaces) is not installed.

    No-op whenever ``rcl_interfaces`` is already present in the environment.
    """
    if "rcl_interfaces" in sys.modules:
        return
    if importlib.util.find_spec("rcl_interfaces") is not None:
        return
    rcl_if = types.ModuleType("rcl_interfaces")
    rcl_if_msg = types.ModuleType("rcl_interfaces.msg")

    class ParameterDescriptor:  # pragma: no cover - host-only shim
        def __init__(self, **_kwargs: Any) -> None:
            pass

    rcl_if_msg.ParameterDescriptor = ParameterDescriptor
    rcl_if.msg = rcl_if_msg
    sys.modules["rcl_interfaces"] = rcl_if
    sys.modules["rcl_interfaces.msg"] = rcl_if_msg


def collect_cpp_feature_flags() -> Dict[str, Any]:
    """Inspect ``sobits_intball2_gnc_cpp`` optional feature flags."""
    try:
        import sobits_intball2_gnc_cpp as cpp
    except Exception as exc:  # noqa: BLE001
        return {
            "imported": False,
            "import_error": "%s: %s" % (type(exc).__name__, exc),
            "HAS_OMPL": False,
            "HAS_OSQP": False,
            "HAS_IPC_MPC": False,
        }
    return {
        "imported": True,
        "import_error": None,
        "HAS_OMPL": bool(getattr(cpp, "HAS_OMPL", False)),
        "HAS_OSQP": bool(getattr(cpp, "HAS_OSQP", False)),
        "HAS_IPC_MPC": bool(getattr(cpp, "HAS_IPC_MPC", False)),
    }


def enforce_osqp_requirement(
    flags: Mapping[str, Any],
    env: Optional[Mapping[str, str]] = None,
) -> None:
    """Fail the pytest session when ``GNC_REQUIRE_OSQP=1`` and OSQP is unavailable."""
    env_map = os.environ if env is None else env
    if str(env_map.get("GNC_REQUIRE_OSQP", "")).strip() != "1":
        return
    if not flags.get("imported", False):
        raise pytest.UsageError(
            "GNC_REQUIRE_OSQP=1 is set, but sobits_intball2_gnc_cpp failed to import "
            "(%s). Build/expose OSQP-enabled sobits_intball2_gnc_cpp or unset GNC_REQUIRE_OSQP."
            % flags.get("import_error", "unknown import error")
        )
    if not flags.get("HAS_OSQP", False):
        raise pytest.UsageError(
            "GNC_REQUIRE_OSQP=1 is set, but sobits_intball2_gnc_cpp reports HAS_OSQP=False "
            "(HAS_IPC_MPC=%s, HAS_OMPL=%s). Rebuild with OSQP enabled or unset GNC_REQUIRE_OSQP."
            % (
                flags.get("HAS_IPC_MPC", False),
                flags.get("HAS_OMPL", False),
            )
        )


def pytest_configure(config: pytest.Config) -> None:
    _install_minimal_rcl_interfaces_stub_if_missing()
    flags = collect_cpp_feature_flags()
    config._gnc_cpp_flags = flags  # type: ignore[attr-defined]
    enforce_osqp_requirement(flags)


def pytest_report_header(config: pytest.Config) -> str:
    flags = getattr(config, "_gnc_cpp_flags", None) or collect_cpp_feature_flags()
    req = os.environ.get("GNC_REQUIRE_OSQP", "0")
    base = (
        "gnc_cpp features: imported=%s HAS_OMPL=%s HAS_OSQP=%s HAS_IPC_MPC=%s "
        "(GNC_REQUIRE_OSQP=%s)"
        % (
            flags["imported"],
            flags["HAS_OMPL"],
            flags["HAS_OSQP"],
            flags["HAS_IPC_MPC"],
            req,
        )
    )
    if not flags["imported"] and flags.get("import_error"):
        base += " [%s]" % flags["import_error"]
    return base
