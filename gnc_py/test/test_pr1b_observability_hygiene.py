"""Targeted unit tests for PR-1b observability and hygiene refactors."""
import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def test_cpp_and_obstacle_map_last_integration_stats_per_source():
    from sobits_intball2_gnc.guidance.search.obstacle_map import ObstacleMap

    obs = ObstacleMap(0.1, 0.1)
    obs._depth_params = {
        "min_range": 0.2,
        "max_range": 2.5,
        "skip_pixel": 2,
    }
    obs.grid.enable_depth_layer((-1.0, -1.0, -1.0), (3.0, 1.0, 1.0), skip_pixel=2, min_range=0.2, max_range=2.5)
    obs.set_depth_source_profile("primary", "gt")
    obs.set_depth_source_profile("stereo", "stereo")
    rot = np.eye(3, dtype=np.float64)
    origin = np.zeros(3, dtype=np.float64)

    depth_primary = np.full((8, 8), 1.5, dtype=np.float32)
    depth_stereo = np.full((12, 12), 1.8, dtype=np.float32)

    p_pts, p_upd, p_flip = obs.integrate_depth(
        depth_primary, 10.0, 10.0, 4.0, 4.0, rot, origin, 1.0, source_id="primary"
    )
    s_pts, s_upd, s_flip = obs.integrate_depth(
        depth_stereo, 10.0, 10.0, 6.0, 6.0, rot, origin, 1.1, source_id="stereo"
    )

    primary_stats = obs.last_integration_stats("primary")
    stereo_stats = obs.last_integration_stats("stereo")
    latest_stats = obs.last_integration_stats("")
    unknown_stats = obs.last_integration_stats("nonexistent")

    expected_keys = {
        "points",
        "cells_updated",
        "cells_flipped",
        "cells_expired",
        "lock_wait_s",
        "integrate_s",
        "prep_s",
        "wall_gate_total_rays",
        "wall_gate_blocked",
        "wall_gate_anchor_kept",
    }
    assert expected_keys.issubset(primary_stats.keys())
    assert expected_keys.issubset(stereo_stats.keys())

    assert primary_stats["points"] == p_pts
    assert primary_stats["cells_updated"] == p_upd
    assert primary_stats["cells_flipped"] == p_flip

    assert stereo_stats["points"] == s_pts
    assert stereo_stats["cells_updated"] == s_upd
    assert stereo_stats["cells_flipped"] == s_flip

    assert latest_stats["points"] == s_pts
    assert unknown_stats["points"] == 0
    assert unknown_stats["cells_updated"] == 0


def test_obstacle_map_last_integration_stats_legacy_fallback():
    from sobits_intball2_gnc.guidance.search.obstacle_map import ObstacleMap

    obs = object.__new__(ObstacleMap)
    obs.grid = SimpleNamespace(
        last_integration_timing=lambda: (0.002, 0.007),
        last_integration_prep_s=lambda: 0.003,
    )
    stats = obs.last_integration_stats("primary")
    assert stats["lock_wait_s"] == 0.002
    assert stats["integrate_s"] == 0.007
    assert stats["prep_s"] == 0.003
    assert stats["points"] == 0


def test_guidance_depth_fresh_includes_extra_depth_sub_drop_summary():
    from sobits_intball2_gnc.guidance.guidance import GuidanceNode

    warnings = []

    class _FakeLogger:
        def warn(self, msg, throttle_duration_sec=None):
            warnings.append(msg)

    node = object.__new__(GuidanceNode)
    node.get_logger = lambda: _FakeLogger()
    node._tf = SimpleNamespace(
        get_pose=lambda: (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), 5.0)
    )
    node._depth_timeout = 1.0
    node._depth_source_names = ("primary", "stereo_aux")
    node._depth_sub = SimpleNamespace(drop_summary=lambda: "dropped_no_pose=2")
    node._extra_depth_subs = [SimpleNamespace(drop_summary=lambda: "dropped_stale=4")]
    node._obstacle_map = SimpleNamespace(
        depth_fresh=lambda stamp, timeout: False,
        depth_source_status=lambda stamp, timeout, expected_sources=(): {
            "primary": {"role": "required", "fresh": False},
            "stereo_aux": {"role": "auxiliary", "fresh": False},
        },
    )

    assert node._depth_fresh() is False
    assert len(warnings) == 1
    assert "dropped_no_pose=2" in warnings[0]
    assert "stereo_aux: dropped_stale=4" in warnings[0]


def test_guidance_executor_set_sfc_backends_forwards():
    from sobits_intball2_gnc.guidance.executor.guidance_executor import GuidanceExecutor

    captured = {}
    exec_obj = object.__new__(GuidanceExecutor)
    exec_obj._tracker_builder = SimpleNamespace(
        set_sfc_backends=lambda **kwargs: captured.update(kwargs)
    )
    exec_obj.set_sfc_backends(foo="bar", n=3)
    assert captured == {"foo": "bar", "n": 3}


def test_no_top_level_rcl_interfaces_import():
    pkg_root = Path(__file__).resolve().parents[1] / "sobits_intball2_gnc"
    for rel in (
        "control/allocators/thrust_allocator.py",
        "guidance/guidance.py",
    ):
        tree = ast.parse((pkg_root / rel).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("rcl_interfaces"), (
                    f"top-level rcl_interfaces import found in {rel}"
                )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("rcl_interfaces"), (
                        f"top-level rcl_interfaces import found in {rel}"
                    )
