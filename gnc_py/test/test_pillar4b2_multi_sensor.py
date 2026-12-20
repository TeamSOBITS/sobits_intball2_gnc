"""Unit tests for Pillar 4b-2 simultaneous 2-sensor integration (DA3 + Stereo)."""
from __future__ import annotations

import ast
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sobits_intball2_gnc.guidance.guidance_params import (
    DepthSourceConfig,
    parse_extra_depth_sources,
    resolve_unknown_gap_tolerance_cells,
)
from sobits_intball2_gnc.guidance.safety import (
    SOURCE_MASK_DA3,
    SOURCE_MASK_GT,
    SOURCE_MASK_STEREO,
    SafetyGatekeeper,
    SafetyGatekeeperConfig,
    source_from_mask,
)
from sobits_intball2_gnc.guidance.search.obstacle_map import ObstacleMap
from sobits_intball2_gnc.guidance.search.obstacle_types import ObstacleSnapshot
from sobits_intball2_gnc.guidance.utils.braking_cap import compute_visible_free_distance


class _FakeGridForRaycast:
    """Pure-Python mock grid implementing depth_state/static_occupied for raycast tests."""

    def __init__(self, resolution: float = 0.1, states: dict[int, int] | None = None):
        self.resolution = float(resolution)
        self._states = dict(states or {})

    def depth_layer_enabled(self) -> bool:
        return True

    def static_occupied(self, p) -> bool:
        return False

    def depth_state(self, p) -> int:
        cell_x = int(np.floor(float(p[0]) / self.resolution))
        return int(self._states.get(cell_x, 1))


def test_visible_free_distance_unknown_gap_tolerance_python_fallback():
    # Cells along +X (res=0.1): 0=FREE, 1=FREE, 2=UNKNOWN, 3=FREE, 4=FREE, 5=UNKNOWN, 6=UNKNOWN, 7=FREE
    states = {0: 0, 1: 0, 2: 1, 3: 0, 4: 0, 5: 1, 6: 1, 7: 0}
    grid = _FakeGridForRaycast(resolution=0.1, states=states)

    # tol=0 stops at first UNKNOWN (cell 2, ~0.2m)
    d0 = compute_visible_free_distance([0.05, 0.05, 0.05], [1.0, 0.0, 0.0], 1.0, grid, unknown_gap_tolerance_cells=0)
    assert d0 == pytest.approx(0.2, abs=0.06)

    # tol=1 bridges cell 2 (1-cell gap) and stops at cell 5 (2-cell gap starts at ~0.5m)
    d1 = compute_visible_free_distance([0.05, 0.05, 0.05], [1.0, 0.0, 0.0], 1.0, grid, unknown_gap_tolerance_cells=1)
    assert 0.45 <= d1 <= 0.56

    # Starting directly in UNKNOWN returns 0.0 even with tol=1
    grid_lead_unk = _FakeGridForRaycast(resolution=0.1, states={0: 1, 1: 0, 2: 0})
    assert compute_visible_free_distance([0.05, 0.05, 0.05], [1.0, 0.0, 0.0], 1.0, grid_lead_unk, unknown_gap_tolerance_cells=1) == 0.0

    # Real OCCUPIED (2) is never skipped even with tol=1
    grid_occ = _FakeGridForRaycast(resolution=0.1, states={0: 0, 1: 2, 2: 0, 3: 0})
    d_occ = compute_visible_free_distance([0.05, 0.05, 0.05], [1.0, 0.0, 0.0], 1.0, grid_occ, unknown_gap_tolerance_cells=1)
    assert d_occ <= 0.16

    # Trailing UNKNOWN without subsequent KNOWN_FREE returns gap start
    grid_trail = _FakeGridForRaycast(resolution=0.1, states={0: 0, 1: 0, 2: 1})
    d_trail = compute_visible_free_distance([0.05, 0.05, 0.05], [1.0, 0.0, 0.0], 0.25, grid_trail, unknown_gap_tolerance_cells=1)
    assert d_trail <= 0.22


def test_cpp_visible_free_distance_gap_tolerance_if_built():
    gnc_cpp = pytest.importorskip("sobits_intball2_gnc_cpp")
    grid = gnc_cpp.OccupancyGrid(0.1, 0.0)
    try:
        # Check if 6-arg visible_free_distance is built
        grid.visible_free_distance([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 1.0, True, False, 1)
    except TypeError:
        pytest.skip("C++ extension not rebuilt yet with unknown_gap_tolerance_cells")

    grid.enable_depth_layer([-1.0, -1.0, -1.0], [2.0, 1.0, 1.0], init_unknown=True)
    # Leading UNKNOWN -> 0.0
    assert grid.visible_free_distance([0.05, 0.05, 0.05], [1.0, 0.0, 0.0], 1.0, True, False, 1) == 0.0
    grid.clear_sphere_known_free([0.05, 0.05, 0.05], 0.12, preserve_occupied=True)
    grid.clear_sphere_known_free([0.40, 0.05, 0.05], 0.08, preserve_occupied=True)
    # Cell 0,1 FREE; cell 2 UNKNOWN; cell 3,4 FREE; cell 5.. UNKNOWN
    d0 = grid.visible_free_distance([0.05, 0.05, 0.05], [1.0, 0.0, 0.0], 1.0, True, False, 0)
    d1 = grid.visible_free_distance([0.05, 0.05, 0.05], [1.0, 0.0, 0.0], 1.0, True, False, 1)
    assert d0 == pytest.approx(0.2, abs=0.05)
    assert d1 >= 0.4


def test_source_mask_selection_and_gk_delay_margin():
    assert source_from_mask(None) is None
    assert source_from_mask(0) is None
    assert source_from_mask(SOURCE_MASK_STEREO) == "stereo"
    assert source_from_mask(SOURCE_MASK_DA3) == "da3"
    assert source_from_mask(SOURCE_MASK_DA3 | SOURCE_MASK_STEREO) == "da3"
    assert source_from_mask(SOURCE_MASK_GT | SOURCE_MASK_DA3 | SOURCE_MASK_STEREO) == "gt"

    cfg = SafetyGatekeeperConfig(enabled=True, active_depth_source="stereo")
    gk = SafetyGatekeeper(cfg)
    ref_v = cfg.depth_delay_ref_speed_mps

    assert gk.depth_delay_margin_for_source(v_close=ref_v, source_mask=SOURCE_MASK_GT | SOURCE_MASK_DA3) == pytest.approx(0.13)
    assert gk.depth_delay_margin_for_source(v_close=ref_v, source_mask=SOURCE_MASK_DA3) == pytest.approx(0.22)
    assert gk.depth_delay_margin_for_source(v_close=ref_v, source_mask=SOURCE_MASK_DA3 | SOURCE_MASK_STEREO) == pytest.approx(0.22)
    assert gk.depth_delay_margin_for_source(v_close=ref_v, source_mask=SOURCE_MASK_STEREO) == pytest.approx(0.31)
    # Fallback to active_depth_source ("stereo") when mask is None or 0
    assert gk.depth_delay_margin_for_source(v_close=ref_v, source_mask=None) == pytest.approx(0.31)
    assert gk.depth_delay_margin_for_source(v_close=ref_v, source_mask=0) == pytest.approx(0.31)


def test_cpp_source_mask_lifecycle_if_built():
    gnc_cpp = pytest.importorskip("sobits_intball2_gnc_cpp")
    grid = gnc_cpp.OccupancyGrid(0.1, 0.0)
    if not hasattr(grid, "depth_occupied_cells_with_source_masks"):
        pytest.skip("C++ extension not rebuilt yet with source_mask API")

    grid.enable_depth_layer([-1.0, -1.0, -1.0], [3.0, 2.0, 2.0], p_hit=0.85, p_miss=0.35, p_occ=0.80, init_unknown=True, depth_ttl_s=1.0)
    grid.set_depth_source_profile("primary", "da3")
    grid.set_depth_source_profile("stereo", "stereo")

    rot = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=float)
    depth = np.full((10, 10), 1.5, dtype=np.float32)
    for _ in range(3):
        grid.integrate_depth(depth, 10.0, 10.0, 5.0, 5.0, rot, [0.0, 0.0, 0.0], stamp_s=1.0, source_id="primary")
        grid.integrate_depth(depth, 10.0, 10.0, 5.0, 5.0, rot, [0.0, 0.0, 0.0], stamp_s=1.0, source_id="stereo")

    pts, masks = grid.depth_occupied_cells_with_source_masks()
    assert len(pts) > 0
    assert masks.dtype == np.uint8
    assert np.any((masks & gnc_cpp.OccupancyGrid.SOURCE_MASK_DA3) != 0)
    assert np.any((masks & gnc_cpp.OccupancyGrid.SOURCE_MASK_STEREO) != 0)

    snap = grid.snapshot()
    s_pts, s_masks = snap.depth_occupied_cells_with_source_masks()
    assert np.array_equal(s_masks, masks)

    grid.clear_depth_layer()
    pts2, masks2 = grid.depth_occupied_cells_with_source_masks()
    assert len(pts2) == 0
    assert len(masks2) == 0


def test_role_based_freshness_and_auxiliary_invalidation():
    om = ObstacleMap.__new__(ObstacleMap)
    om._lock = __import__("threading").RLock()
    om._depth_source = "da3"
    om._depth_source_stamps = {"primary": 10.0, "stereo": 10.0}
    om._depth_source_frames = {"primary": 1, "stereo": 1}
    om._depth_source_configs = {}
    om._depth_source_profiles = {"primary": "da3"}
    om._auxiliary_invalidated = set()
    om.last_depth_stamp = 10.0
    invalidated: list[str] = []
    om.grid = SimpleNamespace(
        set_depth_source_profile=lambda sid, prof: None,
        set_depth_source_timeout_ms=lambda sid, ms: None,
        invalidate_depth_source_observation=lambda sid: invalidated.append(sid),
    )

    # 1. auxiliary stereo goes stale -> degraded continuation (True) + invalidation once
    om.register_depth_source("primary", role="required", timeout=1.0, profile="da3")
    om.register_depth_source("stereo", role="auxiliary", timeout=1.8, profile="stereo")
    assert om.depth_fresh(10.5, 1.0) is True
    assert invalidated == []

    om._depth_source_stamps["primary"] = 12.0
    assert om.depth_fresh(12.2, 1.0) is True
    assert invalidated == ["stereo"]
    # Repeated check does not spam invalidation
    assert om.depth_fresh(12.3, 1.0) is True
    assert invalidated == ["stereo"]

    # 2. required primary goes stale -> False
    assert om.depth_fresh(13.5, 1.0) is False

    # 3. required stereo goes stale -> False (AND condition)
    om.register_depth_source("stereo", role="required", timeout=1.8, profile="stereo")
    om._depth_source_stamps["primary"] = 15.0
    om._depth_source_stamps["stereo"] = 12.0
    assert om.depth_fresh(15.1, 1.0) is False


def test_extra_sources_parsing_and_auto_gap_tolerance():
    raw = json.dumps([
        {
            "name": "stereo_side",
            "topic": "/stereo/depth",
            "profile": "stereo",
            "role": "auxiliary",
        },
        {
            "name": "da3_front",
            "topic": "/da3/depth",
            "profile": "da3",
            "role": "required",
            "allow_free_clear": False,
            "timeout": 1.2,
            "pose_wait_s": 0.6,
            "max_pending": 4,
        },
    ])
    parsed = parse_extra_depth_sources(raw)
    assert parsed[0] == DepthSourceConfig(
        name="stereo_side",
        topic="/stereo/depth",
        camera_info_topic=None,
        profile="stereo",
        role="auxiliary",
        allow_free_clear=True,
        min_range=None,
        max_range=None,
        skip_pixel=None,
        timeout=1.8,
        pose_wait_s=0.8,
        max_pending=6,
    )
    assert parsed[1].role == "required"
    assert parsed[1].allow_free_clear is False
    assert parsed[1].timeout == 1.2
    assert parsed[1].pose_wait_s == 0.6
    assert parsed[1].max_pending == 4

    # Auto (-1) resolution: DA3 + Stereo -> 1; pure DA3 or GT -> 0
    assert resolve_unknown_gap_tolerance_cells(-1, "da3", [parsed[0]]) == 1
    assert resolve_unknown_gap_tolerance_cells(-1, "da3", [parsed[1]]) == 0
    assert resolve_unknown_gap_tolerance_cells(-1, "gt", []) == 0
    assert resolve_unknown_gap_tolerance_cells(-1, "stereo", []) == 1
    assert resolve_unknown_gap_tolerance_cells(2, "gt", []) == 2

    with pytest.raises(ValueError):
        parse_extra_depth_sources(json.dumps([{"topic": "/x", "role": "invalid"}]))
    with pytest.raises(ValueError):
        parse_extra_depth_sources(json.dumps([{"topic": "/x", "profile": "unknown_prof"}]))
    with pytest.raises(ValueError):
        parse_extra_depth_sources(json.dumps([{"topic": "/x", "timeout": 0.0}]))


def test_extra_sources_omitted_profile_inferred_with_single_warning(caplog):
    from sobits_intball2_gnc.guidance import guidance_params

    guidance_params._warned_omitted_profile_names.discard("stereo_legacy_test")
    raw = json.dumps([{"name": "stereo_legacy_test", "topic": "/stereo/depth"}])
    prev_propagate = guidance_params.logger.propagate
    guidance_params.logger.propagate = True
    try:
        with caplog.at_level(logging.WARNING, logger="sobits_intball2_gnc.guidance.guidance_params"):
            parsed1 = parse_extra_depth_sources(raw)
            parsed2 = parse_extra_depth_sources(raw)
    finally:
        guidance_params.logger.propagate = prev_propagate
    assert parsed1[0].profile == "stereo"
    assert parsed1[0].pose_wait_s == pytest.approx(0.8)
    assert parsed1[0].max_pending == 6
    assert parsed1[0].allow_free_clear is True
    assert parsed2[0].profile == "stereo"
    warn_msgs = [r for r in caplog.records if "stereo_legacy_test" in r.getMessage()]
    assert len(warn_msgs) == 1


def _make_bare_obstacle_map(invalidated_log: list[str]) -> ObstacleMap:
    om = ObstacleMap.__new__(ObstacleMap)
    om._depth_write_lock = __import__("threading").RLock()
    om._lock = __import__("threading").RLock()
    om._depth_source = "da3"
    om._depth_source_stamps = {}
    om._depth_source_frames = {}
    om._depth_source_configs = {}
    om._depth_source_profiles = {"primary": "da3"}
    om._auxiliary_invalidated = set()
    om._depth_params = None
    om._initial_unknown_sphere_cleared = False
    om._clear_epoch = 0
    om._snapshot_version = 0
    om._depth_obs_seq = 0
    om._valid_depth_obs_seq = 0
    om.last_depth_stamp = None
    om.last_valid_depth_stamp = None
    om.grid = SimpleNamespace(
        set_depth_source_profile=lambda sid, prof: None,
        set_depth_source_timeout_ms=lambda sid, ms: None,
        invalidate_depth_source_observation=lambda sid: invalidated_log.append(sid),
        integrate_depth=lambda *args, **kwargs: (1, 1),
    )
    return om


def test_auxiliary_recovery_and_re_invalidation():
    invalidated: list[str] = []
    om = _make_bare_obstacle_map(invalidated)
    om.register_depth_source("primary", role="required", timeout=1.0, profile="da3")
    om.register_depth_source("stereo", role="auxiliary", timeout=1.8, profile="stereo")
    om._depth_source_stamps = {"primary": 10.0, "stereo": 10.0}
    om.last_depth_stamp = 10.0

    # 1. auxiliary goes stale -> invalidated once
    om._depth_source_stamps["primary"] = 12.0
    assert om.depth_fresh(12.2, 1.0) is True
    assert invalidated == ["stereo"]

    # 2. auxiliary recovers via integrate_depth -> _auxiliary_invalidated cleared
    om.integrate_depth(
        np.ones((2, 2), dtype=np.float32),
        1.0, 1.0, 1.0, 1.0,
        np.eye(3), [0.0, 0.0, 0.0],
        stamp=13.0,
        source_id="stereo",
    )
    assert "stereo" not in om._auxiliary_invalidated

    # 3. auxiliary goes stale again -> re-invalidated
    om._depth_source_stamps["primary"] = 15.2
    assert om.depth_fresh(15.5, 1.0) is True
    assert invalidated == ["stereo", "stereo"]


def test_initial_missing_and_single_source_freshness():
    # Single-source mode before any depth frame -> False
    invalidated: list[str] = []
    om_single = _make_bare_obstacle_map(invalidated)
    om_single.register_depth_source("primary", role="required", timeout=1.0, profile="da3")
    assert om_single.depth_fresh(10.0, 1.0) is False

    # Single-source mode uses last_depth_stamp
    om_single.last_depth_stamp = 9.5
    assert om_single.depth_fresh(10.0, 1.0) is True
    assert om_single.depth_fresh(11.0, 1.0) is False

    # Multi-source mode: auxiliary never arrived, required primary is fresh -> True + invalidate aux once
    om_multi = _make_bare_obstacle_map(invalidated)
    om_multi.register_depth_source("primary", role="required", timeout=1.0, profile="da3")
    om_multi.register_depth_source("stereo", role="auxiliary", timeout=1.8, profile="stereo")
    om_multi._depth_source_stamps = {"primary": 10.0}
    assert om_multi.depth_fresh(10.2, 1.0) is True
    assert invalidated == ["stereo"]


def test_gk_mixed_cluster_nearest_cell_priority_and_mask_mismatch(caplog):
    cfg = SafetyGatekeeperConfig(
        enabled=True,
        active_depth_source="da3",
        cluster_radius_m=0.4,
        approach_rate_alpha=1.0,
        delay_margin_cap_m=0.5,
        plan_target_m=None,
    )
    ref_v = cfg.depth_delay_ref_speed_mps

    # Two points in the same cluster: nearest (x=0.80 -> 0.56) is Stereo-only, farther (+0.05m) is DA3-only.
    gk_stereo = SafetyGatekeeper(cfg)
    pts_1 = np.array([[0.80, 0.0, 0.0], [0.85, 0.0, 0.0]], dtype=float)
    pts_2 = np.array([[0.80 - ref_v * 0.5, 0.0, 0.0], [0.85 - ref_v * 0.5, 0.0, 0.0]], dtype=float)
    masks_nearest_stereo = np.array([SOURCE_MASK_STEREO, SOURCE_MASK_DA3], dtype=np.uint8)
    gk_stereo.evaluate(
        0.0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], active_trajectory=None, t_active=0.0, depth_points=pts_1, static_points=[],
        depth_source_masks=masks_nearest_stereo,
    )
    gk_stereo.evaluate(
        0.5, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], active_trajectory=None, t_active=0.0, depth_points=pts_2, static_points=[],
        depth_source_masks=masks_nearest_stereo,
    )
    assert gk_stereo._last_depth_delay_margin_m == pytest.approx(0.31)

    # Same cluster, but nearest cell itself has both DA3 and Stereo -> min margin (DA3: 0.22 m).
    gk_both = SafetyGatekeeper(cfg)
    masks_nearest_both = np.array([SOURCE_MASK_DA3 | SOURCE_MASK_STEREO, SOURCE_MASK_STEREO], dtype=np.uint8)
    gk_both.evaluate(
        0.0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], active_trajectory=None, t_active=0.0, depth_points=pts_1, static_points=[],
        depth_source_masks=masks_nearest_both,
    )
    gk_both.evaluate(
        0.5, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], active_trajectory=None, t_active=0.0, depth_points=pts_2, static_points=[],
        depth_source_masks=masks_nearest_both,
    )
    assert gk_both._last_depth_delay_margin_m == pytest.approx(0.22)

    # Length mismatch -> rate-limited WARN + fallback to active_depth_source ("da3": 0.22 m).
    gk_mismatch = SafetyGatekeeper(cfg)
    bad_masks = np.array([SOURCE_MASK_STEREO], dtype=np.uint8)
    rs_logger = logging.getLogger("sobits_intball2_gnc.guidance.safety.risk_signals")
    prev_propagate = rs_logger.propagate
    rs_logger.propagate = True
    try:
        with caplog.at_level(logging.WARNING, logger=rs_logger.name):
            gk_mismatch.evaluate(
                0.0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], active_trajectory=None, t_active=0.0, depth_points=pts_1, static_points=[],
                depth_source_masks=bad_masks,
            )
            gk_mismatch.evaluate(
                0.5, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], active_trajectory=None, t_active=0.0, depth_points=pts_2, static_points=[],
                depth_source_masks=bad_masks,
            )
    finally:
        rs_logger.propagate = prev_propagate
    assert gk_mismatch._last_depth_delay_margin_m == pytest.approx(0.22)
    mismatch_warns = [r for r in caplog.records if "depth_source_masks length" in r.getMessage()]
    assert len(mismatch_warns) == 1


def test_extra_depth_sources_callback_group_isolation():
    guidance_path = (
        Path(__file__).resolve().parent.parent
        / "sobits_intball2_gnc"
        / "guidance"
        / "guidance.py"
    )
    tree = ast.parse(guidance_path.read_text(encoding="utf-8"))

    extra_loop = None
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.For)
            and isinstance(node.iter, ast.Name)
            and node.iter.id == "extra_sources"
        ):
            extra_loop = node
            break
    assert extra_loop is not None

    assigned_groups = []
    passed_groups = []
    for sub in ast.walk(extra_loop):
        if (
            isinstance(sub, ast.Assign)
            and len(sub.targets) == 1
            and isinstance(sub.targets[0], ast.Name)
            and isinstance(sub.value, ast.Call)
            and isinstance(sub.value.func, ast.Name)
            and sub.value.func.id == "MutuallyExclusiveCallbackGroup"
        ):
            assigned_groups.append(sub.targets[0].id)
        if (
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Name)
            and sub.func.id == "DepthImageSubscriber"
        ):
            for kw in sub.keywords:
                if kw.arg == "callback_group" and isinstance(kw.value, ast.Name):
                    passed_groups.append(kw.value.id)

    assert assigned_groups == ["extra_group"]
    assert passed_groups == ["extra_group"]
    assert "depth_group" not in passed_groups
