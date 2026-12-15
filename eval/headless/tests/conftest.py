"""Pytest bootstrap for host-Python eval.headless tests (no ROS 2 runtime required)."""

from __future__ import annotations

import os
import sys
import types

import pytest


def _install_ros_stubs() -> None:
    """Install minimal ROS message stubs when running outside a sourced ROS 2 workspace."""
    if "rcl_interfaces" not in sys.modules:
        try:
            import rcl_interfaces.msg  # noqa: F401
        except ImportError:
            rcl_if = types.ModuleType("rcl_interfaces")
            rcl_if_msg = types.ModuleType("rcl_interfaces.msg")

            class ParameterDescriptor:
                def __init__(self, **kwargs):
                    for k, v in kwargs.items():
                        setattr(self, k, v)

            rcl_if_msg.ParameterDescriptor = ParameterDescriptor  # type: ignore[attr-defined]
            rcl_if.msg = rcl_if_msg  # type: ignore[attr-defined]
            sys.modules["rcl_interfaces"] = rcl_if
            sys.modules["rcl_interfaces.msg"] = rcl_if_msg


_install_ros_stubs()


def pytest_configure(config):
    from eval.headless.core.capabilities import get_cpp_capabilities

    caps = get_cpp_capabilities()
    config._headless_eval_cpp_caps = caps  # type: ignore[attr-defined]
    if str(os.environ.get("GNC_REQUIRE_OSQP", "")).strip() == "1" and not caps["HAS_OSQP"]:
        raise pytest.UsageError(
            "GNC_REQUIRE_OSQP=1 set, but sobits_intball2_gnc_cpp has HAS_OSQP=False"
        )


def pytest_report_header(config):
    from eval.headless.core.capabilities import format_capabilities_banner, get_cpp_capabilities

    caps = getattr(config, "_headless_eval_cpp_caps", None) or get_cpp_capabilities()
    return format_capabilities_banner(caps)
