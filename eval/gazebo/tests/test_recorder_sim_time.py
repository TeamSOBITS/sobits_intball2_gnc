"""Unit tests for TrialRecorder sim-time resolution from /clock vs rosout stamp."""

from __future__ import annotations

import io
import sys
import types
from types import SimpleNamespace

import pytest


def _load_recorder_module(monkeypatch):
    """Import eval.gazebo.ros.recorder with minimal ROS stubs when ROS 2 is absent."""
    if "eval.gazebo.ros.recorder" in sys.modules:
        return sys.modules["eval.gazebo.ros.recorder"]

    def _ensure_mod(name: str, attrs: dict | None = None):
        if name in sys.modules:
            return sys.modules[name]
        try:
            __import__(name)
            return sys.modules[name]
        except ImportError:
            mod = types.ModuleType(name)
            if attrs:
                for k, v in attrs.items():
                    setattr(mod, k, v)
            monkeypatch.setitem(sys.modules, name, mod)
            return mod

    _ensure_mod("rclpy")
    _ensure_mod("rclpy.executors", {"SingleThreadedExecutor": object})
    _ensure_mod("rclpy.parameter", {"Parameter": SimpleNamespace(Type=SimpleNamespace(BOOL=1))})
    _ensure_mod(
        "rclpy.qos",
        {
            "DurabilityPolicy": SimpleNamespace(TRANSIENT_LOCAL=1),
            "ReliabilityPolicy": SimpleNamespace(RELIABLE=1),
            "QoSProfile": lambda **kwargs: kwargs,
            "qos_profile_sensor_data": object(),
        },
    )
    _ensure_mod("gazebo_msgs")
    _ensure_mod("gazebo_msgs.msg", {"ModelStates": object})
    _ensure_mod("geometry_msgs")
    _ensure_mod("geometry_msgs.msg", {"WrenchStamped": object})
    _ensure_mod("nav_msgs")
    _ensure_mod("nav_msgs.msg", {"Path": object})
    _ensure_mod("rosgraph_msgs")
    _ensure_mod("rosgraph_msgs.msg", {"Clock": object})
    _ensure_mod("std_msgs")
    _ensure_mod("std_msgs.msg", {"Float64MultiArray": object})
    _ensure_mod("trajectory_msgs")
    _ensure_mod("trajectory_msgs.msg", {"MultiDOFJointTrajectory": object})
    _ensure_mod("visualization_msgs")
    _ensure_mod("visualization_msgs.msg", {"Marker": object})

    rcl_if_msg = sys.modules.get("rcl_interfaces.msg")
    if rcl_if_msg is None or not hasattr(rcl_if_msg, "Log"):
        class _Log:
            WARN = b"\x1e"
            ERROR = b"\x28"
            FATAL = b"\x32"

        if rcl_if_msg is None:
            _ensure_mod("rcl_interfaces")
            _ensure_mod("rcl_interfaces.msg", {"Log": _Log})
        else:
            monkeypatch.setattr(rcl_if_msg, "Log", _Log, raising=False)

    _ensure_mod(
        "eval.gazebo.ros.tf_cache",
        {"StaticOffset": object, "compose_pose": lambda *a: a, "tf_client": lambda *a: None},
    )

    import eval.gazebo.ros.recorder as recorder

    return recorder


def _make_recorder(recorder_mod, clock_now_ns: int = 0):
    rec = recorder_mod.TrialRecorder.__new__(recorder_mod.TrialRecorder)
    rec._latest_sim_time_s = None
    rec._node = SimpleNamespace(
        get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=clock_now_ns))
    )
    rec._log = io.StringIO()
    rec._replan_log = io.StringIO()
    rec.reference_route = None
    return rec


def test_msg_sim_time_prefers_clock_over_wall_epoch_stamp(monkeypatch):
    recorder_mod = _load_recorder_module(monkeypatch)
    rec = _make_recorder(recorder_mod, clock_now_ns=int(99.5 * 1e9))
    wall_epoch_msg = SimpleNamespace(stamp=SimpleNamespace(sec=1797696585, nanosec=152_000_000))

    # Before /clock arrives, falls back to msg.stamp.
    assert rec._msg_sim_time_s(wall_epoch_msg) == pytest.approx(1797696585.152)

    # Once /clock is received, /clock takes precedence over wall-clock msg.stamp.
    rec._on_clock(SimpleNamespace(clock=SimpleNamespace(sec=42, nanosec=345_000_000)))
    assert rec._msg_sim_time_s(wall_epoch_msg) == pytest.approx(42.345)


def test_on_clock_ignores_invalid_values(monkeypatch):
    recorder_mod = _load_recorder_module(monkeypatch)
    rec = _make_recorder(recorder_mod)
    rec._on_clock(SimpleNamespace(clock=SimpleNamespace(sec=12, nanosec=500_000_000)))
    assert rec._latest_sim_time_s == pytest.approx(12.5)

    # Zero, negative, and missing clock fields must not overwrite a valid sim time.
    rec._on_clock(SimpleNamespace(clock=SimpleNamespace(sec=0, nanosec=0)))
    rec._on_clock(SimpleNamespace(clock=SimpleNamespace(sec=-1, nanosec=0)))
    rec._on_clock(SimpleNamespace())
    assert rec._latest_sim_time_s == pytest.approx(12.5)


def test_on_log_writes_clock_sim_time_prefix(monkeypatch):
    recorder_mod = _load_recorder_module(monkeypatch)
    rec = _make_recorder(recorder_mod)
    rec._on_clock(SimpleNamespace(clock=SimpleNamespace(sec=18, nanosec=250_000_000)))

    warn_level = next(iter(recorder_mod.LOG_LEVELS.keys()))
    msg = SimpleNamespace(
        stamp=SimpleNamespace(sec=1797696585, nanosec=152_000_000),
        name="guidance_node",
        level=warn_level,
        msg="replanning: test event",
    )
    rec._on_log(msg)

    assert rec._replan_log.getvalue() == "[sim=18.250] replanning: test event\n"
    assert rec._log.getvalue() == "[sim=18.250] [WARN] [guidance_node] replanning: test event\n"
