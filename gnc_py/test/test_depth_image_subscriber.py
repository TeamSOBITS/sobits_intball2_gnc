"""Regression tests for M-4 (DepthImageSubscriber drop reasons) and M-6 (callback group separation)."""
from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


class _FakeLogger:
    def __init__(self):
        self.infos = []
        self.warns = []

    def info(self, msg, **_kwargs):
        self.infos.append(msg)

    def warn(self, msg, **_kwargs):
        self.warns.append(msg)


class _FakeNode:
    def __init__(self):
        self.logger = _FakeLogger()
        self.subs = []
        self.timers = []

    def get_logger(self):
        return self.logger

    def create_subscription(self, msg_type, topic, cb, qos, callback_group=None):
        self.subs.append((topic, cb, callback_group))
        return SimpleNamespace(topic=topic)

    def create_timer(self, period, cb, callback_group=None):
        self.timers.append((period, cb, callback_group))
        return SimpleNamespace(period=period)


class _FakeTfClient:
    reference_frame = "iss_body"
    target_frame = "body"

    def __init__(self, latest_stamp=None, stamped=None):
        self.latest_stamp = latest_stamp
        self.stamped = stamped

    def get_transform(self, stamp=None):
        if stamp is None:
            return self.latest_stamp
        return self.stamped


def _stamp(sec: int, nanosec: int = 0):
    return SimpleNamespace(sec=sec, nanosec=nanosec)


def _img(sec: int, encoding: str = "32FC1", frame_id: str = "camera_optical"):
    arr = np.ones((2, 2), dtype=np.float32)
    return SimpleNamespace(
        encoding=encoding,
        header=SimpleNamespace(stamp=_stamp(sec), frame_id=frame_id),
        height=2,
        width=2,
        step=8,
        data=arr.tobytes(),
    )


def test_depth_subscriber_tracks_and_logs_drop_reasons(monkeypatch):
    pytest.importorskip("rclpy")
    from sobits_intball2_gnc.guidance.ros import depth_image_subscriber as dis

    node = _FakeNode()
    tf = _FakeTfClient(latest_stamp=SimpleNamespace(header=SimpleNamespace(stamp=_stamp(10))))
    calls = []
    sub = dis.DepthImageSubscriber(node, tf, lambda *args: calls.append(args))

    # 1. Bad encoding
    sub._on_depth(_img(1, encoding="16UC1"))
    # 2. Missing camera_info
    sub._on_depth(_img(2, encoding="32FC1"))
    # 3. Missing static mount
    sub._on_info(SimpleNamespace(k=[1.0, 0.0, 0.5, 0.0, 1.0, 0.5, 0.0, 0.0, 1.0]))
    monkeypatch.setattr(sub, "_camera_mount", lambda _frame: None)
    sub._on_depth(_img(3))
    # 4. Superseded (while pose is within POSE_WAIT_S) + no vehicle pose (once latest advances)
    monkeypatch.setattr(
        sub, "_camera_mount", lambda _frame: (np.eye(3), np.zeros(3))
    )
    tf.latest_stamp = SimpleNamespace(header=SimpleNamespace(stamp=_stamp(4)))
    sub._on_depth(_img(4))
    assert sub._pending is not None
    tf.latest_stamp = SimpleNamespace(header=SimpleNamespace(stamp=_stamp(10)))
    sub._on_depth(_img(5))  # supersedes frame 4, then frame 5 drops due to pose lag (> 0.5s behind latest=10s)

    assert calls == []
    assert "bad_encoding=1" in sub.drop_summary()
    assert "no_camera_info=1" in sub.drop_summary()
    assert "no_static_mount=1" in sub.drop_summary()
    assert "superseded=1" in sub.drop_summary()
    assert "no_vehicle_pose=1" in sub.drop_summary()

    sub._log_stats()
    assert len(node.logger.infos) == 1
    stats_msg = node.logger.infos[0]
    assert "0 frames integrated, 5 dropped" in stats_msg
    assert "no_vehicle_pose=1" in stats_msg
    assert "superseded=1" in stats_msg

    # Interval counters reset after _log_stats()
    sub._log_stats()
    assert "0 frames integrated, 0 dropped" in node.logger.infos[1]
    assert "(" not in node.logger.infos[1]


def test_guidance_callback_groups_are_separated():
    guidance_path = (
        Path(__file__).resolve().parent.parent
        / "sobits_intball2_gnc"
        / "guidance"
        / "guidance.py"
    )
    src = guidance_path.read_text(encoding="utf-8")
    tree = ast.parse(src)

    # Verify create_timer / create_subscription calls for the audited entities specify distinct groups.
    assert "callback_group=status_group" in src
    assert "callback_group=vel_group" in src
    assert "callback_group=depth_group" in src
    assert "callback_group=depth_marker_group" in src

    # Ensure _depth_marker_timer and _depth_sub do not share the same callback_group variable
    calls = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Attribute) and isinstance(node.value, ast.Call):
                for kw in node.value.keywords:
                    if kw.arg == "callback_group" and isinstance(kw.value, ast.Name):
                        calls[target.attr] = kw.value.id

    assert calls.get("_control_mode_sub") == "status_group"
    assert calls.get("_method_label_timer") == "status_group"
    assert calls.get("_vel_timer") == "vel_group"
    assert calls.get("_depth_sub") == "depth_group"
    assert calls.get("_depth_timing_timer") == "depth_marker_group"
    assert calls.get("_depth_marker_timer") == "depth_marker_group"
    assert len({calls["_vel_timer"], calls["_method_label_timer"], calls["_depth_sub"], calls["_depth_marker_timer"]}) == 4
