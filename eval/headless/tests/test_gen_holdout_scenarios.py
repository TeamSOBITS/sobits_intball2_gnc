"""Unit tests for holdout scenario generation, physical validity checks, and pattern start/goal loading."""

from __future__ import annotations

from pathlib import Path
import sys
import types

import numpy as np
import pytest
import yaml

from eval.headless.core.defaults import load_defaults
from eval.headless.core.esdf import JemEsdf
from eval.headless.core.scenarios import (
    DEFAULT_PATTERNS_PATH,
    JAXA_PAPER_GOAL,
    JAXA_PAPER_START,
    build_scenario,
    load_pattern_definitions,
    load_patterns,
    resolve_pattern,
)
from eval.headless.executors.common import expand_trials
from eval.headless.core.human_mesh import HumanObstacle
from eval.headless.core.motion import MotionSpec, MotionTriggerSpec
from eval.headless.tools.gen_holdout_scenarios import (
    CoarseReachabilityGrid,
    DEFAULT_CONFIG_OUT,
    DEFAULT_HUMAN_MESH_RPY,
    DEFAULT_HUMAN_MESH_SCALE,
    DEFAULT_PATTERNS_OUT,
    DEFAULT_RECIPES,
    GeneratorConfig,
    PlacedHuman,
    _validate_candidate_human,
    check_3d_reachability,
    check_endpoint_clearance,
    check_human_separation,
    check_wall_clearance,
    densify_mesh_surface_points,
    generate_holdout_suite,
    load_mesh_library,
)


def _ensure_cpp_stub_for_expand_trials(monkeypatch: pytest.MonkeyPatch) -> None:
    """Allow TrialSpec/expand_trials unit tests to run on host Python without C++ extension."""
    try:
        import sobits_intball2_gnc_cpp  # noqa: F401
    except ImportError:
        stub = types.ModuleType("sobits_intball2_gnc_cpp")
        monkeypatch.setitem(sys.modules, "sobits_intball2_gnc_cpp", stub)


@pytest.fixture(scope="module")
def shared_esdf_and_grid():
    ssot = load_defaults()
    esdf = JemEsdf(ssot.maps_dir)
    coarse_grid = CoarseReachabilityGrid.from_esdf(esdf, clearance_m=0.25, grid_res_m=0.10)
    return ssot, esdf, coarse_grid


def test_determinism_same_seed_identical_output(shared_esdf_and_grid):
    _, esdf, _ = shared_esdf_and_grid
    # Use a compact 3-recipe subset (static + patrol + trigger) with capsule fallback for fast unit test
    subset = (DEFAULT_RECIPES[0], DEFAULT_RECIPES[8], DEFAULT_RECIPES[10])
    cfg = GeneratorConfig(seed=123, require_dae=False)

    pat1, bcfg1 = generate_holdout_suite(esdf, cfg=cfg, mesh_dir=Path("/nonexistent"), recipes=subset)
    pat2, bcfg2 = generate_holdout_suite(esdf, cfg=cfg, mesh_dir=Path("/nonexistent"), recipes=subset)

    assert pat1 == pat2
    assert bcfg1 == bcfg2
    assert set(pat1["patterns"].keys()) == {r.name for r in subset}
    for name, entry in pat1["patterns"].items():
        s = np.asarray(entry["start"], dtype=np.float64)
        g = np.asarray(entry["goal"], dtype=np.float64)
        assert float(np.linalg.norm(g - s)) >= cfg.min_route_dist_m
        assert len(entry["obstacles"]) >= 1


def test_require_dae_raises_without_meshes_and_allows_capsule_fallback(tmp_path: Path):
    empty_dir = tmp_path / "empty_meshes"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        load_mesh_library(mesh_dir=empty_dir, require_dae=True)

    fallback_lib = load_mesh_library(mesh_dir=empty_dir, require_dae=False)
    assert len(fallback_lib) > 0
    assert all(m.source_mode == "capsule" for m in fallback_lib)


def test_wall_clearance_positive_and_negative(shared_esdf_and_grid):
    _, esdf, _ = shared_esdf_and_grid

    # Positive: points centered in the JEM corridor well away from walls
    safe_pts = np.array(
        [
            [10.936, -6.0, 5.0],
            [10.95, -5.8, 5.05],
            [10.90, -6.2, 4.95],
        ],
        dtype=np.float64,
    )
    ok_pos, min_d_pos = check_wall_clearance(safe_pts, esdf, wall_margin_m=0.02)
    assert ok_pos is True
    assert min_d_pos >= 0.50

    # Negative 1: point on/inside static wall
    wall_pts = np.array([[9.775, -6.0, 5.0]], dtype=np.float64)
    ok_wall, min_d_wall = check_wall_clearance(wall_pts, esdf, wall_margin_m=0.02)
    assert ok_wall is False
    assert min_d_wall < 0.02

    # Negative 2: point outside JEM interior bounding box (open +Y hatch exterior)
    ext_pts = np.array([[10.936, -2.0, 5.0]], dtype=np.float64)
    ok_ext, _ = check_wall_clearance(ext_pts, esdf, wall_margin_m=0.02)
    assert ok_ext is False


def test_human_separation_positive_and_negative():
    pts_a = np.array([[10.8, -5.0, 5.0], [10.8, -5.0, 5.4]], dtype=np.float64)
    pts_far = np.array([[11.3, -5.0, 5.0], [11.3, -5.0, 5.4]], dtype=np.float64)
    pts_close = np.array([[10.95, -5.0, 5.0], [10.95, -5.0, 5.4]], dtype=np.float64)

    ok_pos, dist_pos = check_human_separation(pts_a, pts_far, min_sep_m=0.25)
    assert ok_pos is True
    assert dist_pos == pytest.approx(0.50, abs=1e-6)

    ok_neg, dist_neg = check_human_separation(pts_a, pts_close, min_sep_m=0.25)
    assert ok_neg is False
    assert dist_neg == pytest.approx(0.15, abs=1e-6)


def test_endpoint_clearance_positive_and_negative():
    start = np.array([10.9, -3.2, 5.0], dtype=np.float64)
    goal = np.array([10.9, -8.5, 5.0], dtype=np.float64)

    mid_pts = np.array([[10.9, -6.0, 5.0]], dtype=np.float64)
    ok_pos, dist_pos = check_endpoint_clearance(mid_pts, start, goal, min_clearance_m=0.60)
    assert ok_pos is True
    assert dist_pos >= 2.0

    near_start_pts = np.array([[10.9, -3.5, 5.0]], dtype=np.float64)
    ok_neg, dist_neg = check_endpoint_clearance(near_start_pts, start, goal, min_clearance_m=0.60)
    assert ok_neg is False
    assert dist_neg == pytest.approx(0.30, abs=1e-6)


def test_3d_reachability_positive_and_negative(shared_esdf_and_grid):
    _, esdf, coarse_grid = shared_esdf_and_grid
    start = np.array([10.936, -3.5, 5.0], dtype=np.float64)
    goal = np.array([10.936, -8.3, 5.0], dtype=np.float64)

    # Positive: small obstacle off-center leaves plenty of 3D corridor
    small_obs = np.array([[10.936, -6.0, 5.0]], dtype=np.float64)
    assert check_3d_reachability(
        esdf,
        [small_obs],
        start,
        goal,
        clearance_m=0.25,
        coarse_grid=coarse_grid,
    ) is True

    # Negative: dense barrier spanning the entire JEM cross-section at y = -6.0
    xs = np.linspace(9.8, 12.1, 24)
    zs = np.linspace(3.8, 6.1, 24)
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    barrier_pts = np.stack([gx.ravel(), np.full(gx.size, -6.0), gz.ravel()], axis=1)
    assert check_3d_reachability(
        esdf,
        [barrier_pts],
        start,
        goal,
        clearance_m=0.25,
        coarse_grid=coarse_grid,
    ) is False


def test_per_pattern_start_goal_and_backward_compatibility(
    tmp_path: Path, shared_esdf_and_grid, monkeypatch: pytest.MonkeyPatch
):
    _ensure_cpp_stub_for_expand_trials(monkeypatch)
    ssot, _, _ = shared_esdf_and_grid

    # 1. Existing default patterns.yaml remains 100% backward compatible
    default_pats = load_patterns(DEFAULT_PATTERNS_PATH)
    assert {"a", "b", "c", "h1", "h2", "slalom_3"}.issubset(default_pats.keys())
    canon, specs = resolve_pattern("a")
    assert canon == "a"
    assert len(specs) == 1
    default_defs = load_pattern_definitions(DEFAULT_PATTERNS_PATH)
    assert default_defs["a"].start is None
    assert default_defs["a"].goal is None

    # 2. Custom patterns file mixing legacy list format and new start/goal mapping format
    pat_yaml = tmp_path / "mixed_patterns.yaml"
    pat_yaml.write_text(
        yaml.safe_dump(
            {
                "patterns": {
                    "legacy_list": [
                        {
                            "slot": "h1",
                            "type": "mesh",
                            "mesh": "float_blue.dae",
                            "position": [10.9, -6.0, 5.0],
                            "rotation_rpy": [0.0, 0.0, 1.57],
                        }
                    ],
                    "custom_route": {
                        "start": [10.6, -3.5, 4.8],
                        "goal": [11.2, -8.2, 5.2],
                        "obstacles": [
                            {
                                "slot": "h1",
                                "type": "mesh",
                                "mesh": "float2_orange.dae",
                                "position": [10.9, -6.0, 5.0],
                                "rotation_rpy": [0.0, 0.0, 0.5],
                            }
                        ],
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    # load_patterns still returns dict[str, list[ObstacleSpec]] for both formats
    loaded_lists = load_patterns(pat_yaml)
    assert len(loaded_lists["legacy_list"]) == 1
    assert len(loaded_lists["custom_route"]) == 1

    # build_scenario uses pattern start/goal when explicit start/goal are omitted
    sc_custom = build_scenario(ssot, pattern="custom_route", level="nominal", pattern_file=pat_yaml)
    assert np.allclose(sc_custom.start, [10.6, -3.5, 4.8])
    assert np.allclose(sc_custom.goal, [11.2, -8.2, 5.2])

    # Explicit start/goal still override pattern start/goal when passed directly
    sc_override = build_scenario(
        ssot,
        pattern="custom_route",
        level="nominal",
        start=[10.9, -3.1, 5.0],
        goal=[10.9, -8.0, 5.0],
        pattern_file=pat_yaml,
    )
    assert np.allclose(sc_override.start, [10.9, -3.1, 5.0])
    assert np.allclose(sc_override.goal, [10.9, -8.0, 5.0])

    # Legacy list pattern falls back to JAXA_PAPER_START / JAXA_PAPER_GOAL
    sc_legacy = build_scenario(ssot, pattern="legacy_list", level="nominal", pattern_file=pat_yaml)
    assert np.allclose(sc_legacy.start, JAXA_PAPER_START)
    assert np.allclose(sc_legacy.goal, JAXA_PAPER_GOAL)

    # expand_trials supports `patterns_file` (relative to config_dir) and per-pattern start/goal
    # overriding config fallback start/goal
    cfg = {
        "patterns_file": "mixed_patterns.yaml",
        "start": [10.9, -3.2, 5.0],
        "goal": [10.9, -8.1, 5.0],
        "levels": ["realistic"],
        "patterns": ["legacy_list", "custom_route"],
        "seeds": [0],
        "methods": ["replan_gcopter"],
    }
    trials = expand_trials(cfg, config_dir=tmp_path)
    assert len(trials) == 2
    by_pat = {t.pattern: t for t in trials}
    assert by_pat["legacy_list"].start == pytest.approx((10.9, -3.2, 5.0))
    assert by_pat["legacy_list"].goal == pytest.approx((10.9, -8.1, 5.0))
    assert by_pat["custom_route"].start == pytest.approx((10.6, -3.5, 4.8))
    assert by_pat["custom_route"].goal == pytest.approx((11.2, -8.2, 5.2))
    assert Path(by_pat["custom_route"].pattern_file or "").resolve() == pat_yaml.resolve()


def test_generated_level4_generalization_config_expands_cleanly(monkeypatch: pytest.MonkeyPatch):
    _ensure_cpp_stub_for_expand_trials(monkeypatch)
    assert DEFAULT_PATTERNS_OUT.is_file()
    assert DEFAULT_CONFIG_OUT.is_file()

    with DEFAULT_CONFIG_OUT.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    assert cfg["levels"] == ["realistic"]
    assert cfg["seeds"] == [0]
    assert cfg["latency_override_ms"] == pytest.approx(50.0)
    assert cfg["max_time_s"] == pytest.approx(140.0)
    assert cfg["attitude_mode"] == "face_travel"
    assert cfg["methods"] == ["replan_gcopter", "replan_space_gcopter", "replan_space_gcopter_wls"]
    assert len(cfg["patterns"]) == 12

    trials = expand_trials(cfg, config_dir=DEFAULT_CONFIG_OUT.resolve().parent)
    assert len(trials) == 36  # 3 methods x 12 patterns x 1 level x 1 seed
    unique_routes = {(t.start, t.goal) for t in trials}
    assert len(unique_routes) == 12
    for t in trials:
        assert t.start is not None and t.goal is not None
        assert Path(t.pattern_file or "").resolve() == DEFAULT_PATTERNS_OUT.resolve()


def test_existing_dynamic_obstacle_swept_blockage_rejected_by_astar(shared_esdf_and_grid):
    _, esdf, coarse_grid = shared_esdf_and_grid
    start = np.array([10.936, -3.5, 5.0], dtype=np.float64)
    goal = np.array([10.936, -8.3, 5.0], dtype=np.float64)

    # Half-corridor vertical curtain in local frame (shifted in X).
    # At t=0 existing_dyn sits at y=-4.5 (leaving y=-6.0 open on the left half),
    # and sweeps to y=-6.0 where it meets cand_static on the right half to seal y=-6.0.
    zs = np.linspace(-1.05, 1.05, 22)
    xs_left = np.linspace(-0.55, 0.55, 12)
    gxl, gzl = np.meshgrid(xs_left, zs, indexing="ij")
    curtain_local = np.stack([gxl.ravel(), np.zeros(gxl.size), gzl.ravel()], axis=1)
    dummy_faces = np.zeros((0, 3), dtype=np.int64)

    dyn_base = (10.40, -4.50, 4.95)
    dyn_motion = MotionSpec(
        mode="kinematic",
        trigger=MotionTriggerSpec(type="immediate"),
        profile="waypoints",
        points=((10.40, -6.00, 4.95),),
        speed_mps=0.12,
        loop=False,
    )
    existing_dyn = PlacedHuman(
        slot="dyn_human_1",
        mesh="float_blue.dae",
        position=dyn_base,
        rotation_rpy=(0.0, 0.0, 0.0),
        obstacle=HumanObstacle(
            name="dyn_human_1",
            position=np.asarray(dyn_base, dtype=np.float64),
            base_vertices=curtain_local,
            faces=dummy_faces,
            drift_mps=np.zeros(3, dtype=np.float64),
            source_mode="capsule",
            motion=dyn_motion,
        ),
        surface_points_local=curtain_local,
        motion=dyn_motion,
    )

    cand_pos = (11.50, -6.00, 4.95)
    cand_static = PlacedHuman(
        slot="human_1",
        mesh="float_orange.dae",
        position=cand_pos,
        rotation_rpy=(0.0, 0.0, 0.0),
        obstacle=HumanObstacle(
            name="human_1",
            position=np.asarray(cand_pos, dtype=np.float64),
            base_vertices=curtain_local,
            faces=dummy_faces,
            drift_mps=np.zeros(3, dtype=np.float64),
            source_mode="capsule",
            motion=None,
        ),
        surface_points_local=curtain_local,
        motion=None,
    )

    # At t=0 alone, corridor is still reachable (curtains are staggered at y=-4.5 and y=-6.0)
    assert check_3d_reachability(
        esdf,
        [
            curtain_local + np.asarray(dyn_base, dtype=np.float64)[None, :],
            curtain_local + np.asarray(cand_pos, dtype=np.float64)[None, :],
        ],
        start,
        goal,
        clearance_m=0.25,
        coarse_grid=coarse_grid,
    ) is True

    # Full-sweep validation must reject cand_static because existing_dyn moves to y=-6.0 and seals it
    cfg = GeneratorConfig(
        wall_margin_m=-1.0,  # isolate 3D A* reachability check
        human_sep_m=0.0,
        endpoint_clearance_m=0.20,
        reachability_clearance_m=0.25,
    )
    assert _validate_candidate_human(
        cand_static, [existing_dyn], start, goal, esdf, coarse_grid, cfg
    ) is False


def test_explicit_pattern_file_load_error_is_not_swallowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _ensure_cpp_stub_for_expand_trials(monkeypatch)

    # 1. Missing explicitly specified pattern_file must raise FileNotFoundError
    missing_cfg = {
        "pattern_file": str(tmp_path / "missing_patterns.yaml"),
        "levels": ["realistic"],
        "patterns": ["a"],
        "seeds": [0],
        "methods": ["replan_space_gcopter"],
    }
    with pytest.raises(FileNotFoundError):
        expand_trials(missing_cfg, config_dir=tmp_path)

    # 2. Malformed explicitly specified pattern_file must raise ValueError / YAMLError
    bad_yaml = tmp_path / "bad_patterns.yaml"
    bad_yaml.write_text("patterns: [not_a_mapping]\n", encoding="utf-8")
    bad_cfg = {
        "patterns_file": str(bad_yaml),
        "levels": ["realistic"],
        "patterns": ["a"],
        "seeds": [0],
        "methods": ["replan_space_gcopter"],
    }
    with pytest.raises((ValueError, yaml.YAMLError)):
        expand_trials(bad_cfg, config_dir=tmp_path)


def test_wall_margin_and_ssot_mesh_defaults_match(shared_esdf_and_grid):
    ssot, _, _ = shared_esdf_and_grid
    cfg = GeneratorConfig()
    assert cfg.wall_margin_m >= 0.05
    assert DEFAULT_HUMAN_MESH_RPY == tuple(float(v) for v in ssot.human_mesh_rpy)
    assert DEFAULT_HUMAN_MESH_SCALE == pytest.approx(float(ssot.human_mesh_scale))
    assert cfg.base_mesh_rpy == tuple(float(v) for v in ssot.human_mesh_rpy)
    assert cfg.mesh_scale == pytest.approx(float(ssot.human_mesh_scale))

    # Long-edge triangle (> 0.06 m) gets densified with centroids and edge midpoints
    tri_verts = np.array([[0.0, 0.0, 0.0], [0.40, 0.0, 0.0], [0.0, 0.40, 0.0]], dtype=np.float64)
    tri_faces = np.array([[0, 1, 2]], dtype=np.int64)
    dense = densify_mesh_surface_points(tri_verts, tri_faces, max_edge_m=0.06, max_depth=2)
    assert dense.shape[0] > tri_verts.shape[0]


def test_replan_space_gcopter_wls_preset_flags_and_registry():
    from eval.headless.core.method_presets import get_method_preset, list_methods

    methods = list_methods()
    assert "replan_space_gcopter" in methods
    assert "replan_space_gcopter_wls" in methods
    assert "replan_space_gcopter_wls_so3" in methods

    # replan_space_gcopter stays on JAXA Wp/Wm allocator with allocator-aware envelope projection
    p_base = get_method_preset("replan_space_gcopter")
    assert p_base.trajectory_tracking_mode == "replan_space_gcopter"
    assert p_base.optimal_thrust_allocation is False
    assert p_base.control_envelope_allocator_aware is True
    assert p_base.control_envelope_projection is True

    # replan_space_gcopter_wls enables WLS-QP allocator on the full physical 24-facet envelope
    p_wls = get_method_preset("replan_space_gcopter_wls")
    assert p_wls.trajectory_tracking_mode == "replan_space_gcopter"
    assert p_wls.optimal_thrust_allocation is True
    assert p_wls.control_envelope_allocator_aware is False
    assert p_wls.control_envelope_projection is True
    assert p_wls.control_envelope_rho == pytest.approx(0.98)
    assert p_wls.control_envelope_torque_rho == pytest.approx(0.72)

    # replan_space_gcopter_wls_so3 adds SO(3) attitude control on top of WLS
    p_so3 = get_method_preset("replan_space_gcopter_wls_so3")
    assert p_so3.trajectory_tracking_mode == "replan_space_gcopter"
    assert p_so3.optimal_thrust_allocation is True
    assert p_so3.so3_attitude_enabled is True
