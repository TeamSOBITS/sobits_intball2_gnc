import ast
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from sobits_intball2_gnc.guidance.guidance import GuidanceNode
from sobits_intball2_gnc.guidance.utils.timer_monitor import TimerJitterMonitor


class _FakeLogger:
    def __init__(self):
        self.infos = []
        self.warns = []

    def info(self, msg, **_kwargs):
        self.infos.append(msg)

    def warn(self, msg, **_kwargs):
        self.warns.append(msg)


def test_depth_timing_and_cb_monitor_per_source():
    node = object.__new__(GuidanceNode)
    logger = _FakeLogger()
    node.get_logger = lambda: logger
    node._tf = SimpleNamespace(get_pose=lambda: (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), 10.0))

    timing_by_call = [
        ((0.002, 0.005), 0.001),
        ((0.004, 0.008), 0.003),
        ((0.001, 0.010), 0.002),
    ]
    idx = {"i": 0}

    class _FakeGrid:
        def last_integration_timing(self):
            return timing_by_call[idx["i"] - 1][0]

        def last_integration_prep_s(self):
            return timing_by_call[idx["i"] - 1][1]

    class _FakeObstacleMap:
        def __init__(self):
            self.grid = _FakeGrid()

        def integrate_depth(self, *args, **kwargs):
            idx["i"] += 1
            return (10, 4, 1)

    node._obstacle_map = _FakeObstacleMap()
    node._depth_frames = 0
    node._depth_timing_max = {}
    node._depth_timing_lock = threading.Lock()
    node._extra_depth_subs = []
    node._depth_cb_monitor = TimerJitterMonitor(
        "depth_callback[primary]",
        nominal_period_s=None,
        warn_threshold_s=0.1,
        logger=logger,
    )
    node._depth_cb_monitors = {
        "primary": node._depth_cb_monitor,
        "stereo": TimerJitterMonitor(
            "depth_callback[stereo]",
            nominal_period_s=None,
            warn_threshold_s=0.1,
            logger=logger,
        ),
    }

    depth = np.ones((8, 8), dtype=np.float32)
    rot = np.eye(3, dtype=np.float64)
    origin = np.zeros(3, dtype=np.float64)

    node._on_depth(depth, 10.0, 10.0, 4.0, 4.0, rot, origin, 10.0, source_id="primary")
    node._on_depth(depth, 10.0, 10.0, 4.0, 4.0, rot, origin, 10.1, source_id="stereo")
    node._on_depth(depth, 10.0, 10.0, 4.0, 4.0, rot, origin, 10.2, source_id="primary")

    assert set(node._depth_timing_max.keys()) == {"primary", "stereo"}
    assert node._depth_timing_max["primary"] == (0.002, 0.010, 0.002)
    assert node._depth_timing_max["stereo"] == (0.004, 0.008, 0.003)

    assert node._depth_cb_monitors["primary"].name == "depth_callback[primary]"
    assert node._depth_cb_monitors["stereo"].name == "depth_callback[stereo]"

    node._log_depth_timing()
    assert len(logger.infos) >= 2
    timing_msg = logger.infos[-1]
    assert "grid lock wait max 0.004s, integrate max 0.010s" in timing_msg
    assert " | per-source: " in timing_msg
    assert "primary=(wait=0.002s,int=0.010s,prep=0.002s)" in timing_msg
    assert "stereo=(wait=0.004s,int=0.008s,prep=0.003s)" in timing_msg
    assert node._depth_timing_max == {}


def test_depth_expire_timer_uses_dedicated_callback_group():
    guidance_path = (
        Path(__file__).resolve().parent.parent
        / "sobits_intball2_gnc"
        / "guidance"
        / "guidance.py"
    )
    src = guidance_path.read_text(encoding="utf-8")
    tree = ast.parse(src)

    calls = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Attribute) and isinstance(node.value, ast.Call):
                for kw in node.value.keywords:
                    if kw.arg == "callback_group" and isinstance(kw.value, ast.Name):
                        calls[target.attr] = kw.value.id

    assert calls.get("_depth_timing_timer") == "depth_marker_group"
    assert calls.get("_depth_marker_timer") == "depth_marker_group"
    assert "_depth_expire_timer" in calls
    assert calls["_depth_expire_timer"] != "depth_marker_group"
