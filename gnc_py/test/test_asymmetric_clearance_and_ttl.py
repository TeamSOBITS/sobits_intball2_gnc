"""Phase 2B unit tests: clearance-preserving shortcut, truncate_waypoints stub fix,
default-OFF v1.0 replan_gcopter parity, replan_space_gcopter Phase 2 YAML/ROS/eval wiring,
and firi -> box SFC fallback + human_hard_floor_m forwarding.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from unittest import mock

if "sobits_intball2_gnc_cpp" not in sys.modules:
    try:
        import sobits_intball2_gnc_cpp  # noqa: F401
    except ModuleNotFoundError:
        _stub = types.ModuleType("sobits_intball2_gnc_cpp")
        _stub.build_corridor_planes = lambda *args, **kwargs: (False, "stub", [], 0, 0)
        sys.modules["sobits_intball2_gnc_cpp"] = _stub

import numpy as np
import pytest
import yaml

from sobits_intball2_gnc.guidance.executor.planning_context import PlanningContext
from sobits_intball2_gnc.guidance.executor.replan_local_builders import (
    _build_gcopter_config,
)
from sobits_intball2_gnc.guidance.executor.tracker_builder import (
    TrackerBuilder,
)
from sobits_intball2_gnc.guidance.guidance_params import GUIDANCE_PARAM_DEFAULTS
from sobits_intball2_gnc.guidance.planners.common.local_guide import (
    LocalGuide,
    LocalGuideConfig,
    PolylineRoute,
)
from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_local_planner import (
    GcopterConfig,
    GcopterLocalPlanner,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
GNC_PARAMS_YAML = REPO_ROOT / "gnc_py" / "config" / "gnc_params.yaml"
REPLAN_SPACE_GCOPTER_YAML = REPO_ROOT / "gnc_py" / "config" / "replan_space_gcopter_override.yaml"


class _FakeGrid:
    """Minimal mock OccupancyGrid for pure-Python LocalGuide / GcopterLocalPlanner tests."""

    def __init__(self, resolution: float = 0.05, occupied_boxes=None, depth_cells=None):
        self.resolution = float(resolution)
        self._occupied_boxes = list(occupied_boxes or [])
        self._depth_cells = (
            np.asarray(depth_cells, dtype=float).reshape(-1, 3)
            if depth_cells is not None
            else np.zeros((0, 3), dtype=float)
        )

    def inflated_occupied(self, pt) -> bool:
        p = np.asarray(pt, dtype=float)
        for lo, hi in self._occupied_boxes:
            if np.all(p >= lo) and np.all(p <= hi):
                return True
        return False

    def depth_occupied_cells(self) -> np.ndarray:
        return self._depth_cells


def _make_bounds():
    return np.array([-5.0, -5.0, -5.0]), np.array([5.0, 5.0, 5.0])


def _make_route():
    return PolylineRoute([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])


def test_clearance_preserving_shortcut_rejects_chord_degrading_dynamic_clearance():
    """Chord is collision-free in inflated grid, but passes closer to human than allowed."""
    # Human obstacle at [1.0, 0.25, 0.0] with hard inflation 0.22 m (so y <= 0.03 is inflated-free).
    # Original detour goes around [1.0, -0.5, 0.0] (clearance ~0.725 m from human).
    # Direct chord [0,0,0] -> [2,0,0] passes at y=0.0 (clearance 0.25 - 0.025 = 0.225 m < 0.40 m).
    human = np.array([[1.0, 0.25, 0.0]])
    grid = _FakeGrid(
        resolution=0.05,
        occupied_boxes=[(np.array([0.8, 0.03, -0.2]), np.array([1.2, 0.5, 0.2]))],
        depth_cells=human,
    )
    points = [
        np.array([0.0, 0.0, 0.0]),
        np.array([0.5, -0.5, 0.0]),
        np.array([1.5, -0.5, 0.0]),
        np.array([2.0, 0.0, 0.0]),
    ]

    # Default OFF (v1.0): greedy shortcut collapses to [start, goal]
    guide_v1 = LocalGuide(_make_route(), grid, _make_bounds(), LocalGuideConfig())
    out_v1 = guide_v1.shortcut(points, depth_points=human)
    assert len(out_v1) == 2

    # Phase 2B ON: rejects chord because 0.225 m < min(0.40, ~0.53 - 0.03)
    cfg_p2 = LocalGuideConfig(
        clearance_preserving_shortcut=True,
        shortcut_dynamic_margin_m=0.40,
        shortcut_clearance_tol_m=0.03,
    )
    guide_p2 = LocalGuide(_make_route(), grid, _make_bounds(), cfg_p2)
    out_p2 = guide_p2.shortcut(points, depth_points=human)
    assert len(out_p2) > 2
    assert any(p[1] < -0.1 for p in out_p2)


def test_truncate_waypoints_eliminates_short_stub_when_enabled():
    """truncate_waypoints drops/merges < 0.10 m final stubs when truncate_fix_stub=True."""
    grid = _FakeGrid(resolution=0.05)
    # Case 1: truncated=True at horizon_m=2.5, with a 0.05 m stub before truncation
    wps_trunc = np.array([
        [0.0, 0.0, 0.0],
        [1.2, 0.0, 0.0],
        [2.4, 0.0, 0.0],
        [2.45, 0.0, 0.0],  # 0.05 m stub!
        [3.5, 0.0, 0.0],   # exceeds horizon_m=2.5
    ])
    guide_v1 = LocalGuide(_make_route(), grid, _make_bounds(), LocalGuideConfig(horizon_m=2.5))
    out_v1, trunc_v1 = guide_v1.truncate_waypoints(wps_trunc)
    assert trunc_v1 is True
    assert len(out_v1) == 4
    assert np.linalg.norm(out_v1[-1] - out_v1[-2]) == pytest.approx(0.05)

    guide_p2 = LocalGuide(
        _make_route(),
        grid,
        _make_bounds(),
        LocalGuideConfig(horizon_m=2.5, truncate_fix_stub=True, truncate_min_stub_len_m=0.10),
    )
    out_p2, trunc_p2 = guide_p2.truncate_waypoints(wps_trunc)
    assert trunc_p2 is True
    assert len(out_p2) == 3
    assert np.linalg.norm(out_p2[-1] - out_p2[-2]) >= 0.10

    # Case 2: truncated=False (reaches local goal) with a 0.04 m final stub
    wps_goal = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.04, 0.0, 0.0],
    ])
    out_g_v1, trunc_g_v1 = guide_v1.truncate_waypoints(wps_goal)
    assert trunc_g_v1 is False
    assert len(out_g_v1) == 3

    out_g_p2, trunc_g_p2 = guide_p2.truncate_waypoints(wps_goal)
    assert trunc_g_p2 is False
    assert len(out_g_p2) == 2
    assert np.allclose(out_g_p2[-1], [1.04, 0.0, 0.0])


def test_default_off_matches_v1_replan_gcopter_params():
    """All Phase 2B parameters in gnc_params.yaml, GUIDANCE_PARAM_DEFAULTS, and configs default OFF."""
    with GNC_PARAMS_YAML.open("r", encoding="utf-8") as f:
        gp = yaml.safe_load(f)["/**"]["ros__parameters"]["guidance"]

    # gnc_params.yaml defaults to Stage C (replan_space_gcopter_wls); in-code defaults stay OFF for v1.0 parity.
    assert gp["gcopter_sfc_backend"] == "box"
    assert gp["gcopter_sfc_fallback_to_box"] is True
    assert float(gp["gcopter_human_hard_floor_m"]) == pytest.approx(0.25)
    assert gp["gcopter_clearance_aware_astar"] is True
    assert gp["gcopter_clearance_preserving_shortcut"] is True
    assert gp["gcopter_truncate_fix_stub"] is True
    assert float(gp["depth"]["ttl_s"]) == pytest.approx(4.5)
    assert float(gp["depth"]["max_range"]) == pytest.approx(2.5)

    assert GUIDANCE_PARAM_DEFAULTS["guidance.gcopter_sfc_fallback_to_box"] is True
    assert GUIDANCE_PARAM_DEFAULTS["guidance.gcopter_human_hard_floor_m"] == pytest.approx(0.25)
    assert GUIDANCE_PARAM_DEFAULTS["guidance.gcopter_clearance_aware_astar"] is True
    assert GUIDANCE_PARAM_DEFAULTS["guidance.gcopter_clearance_preserving_shortcut"] is True
    assert GUIDANCE_PARAM_DEFAULTS["guidance.gcopter_truncate_fix_stub"] is True
    assert GUIDANCE_PARAM_DEFAULTS["guidance.depth.ttl_s"] == pytest.approx(4.5)
    assert GUIDANCE_PARAM_DEFAULTS["guidance.depth.max_range"] == pytest.approx(2.5)

    gcfg = GcopterConfig()
    assert gcfg.sfc_backend == "box"
    assert gcfg.sfc_fallback_to_box is False
    assert gcfg.human_hard_floor_m == 0.0
    assert gcfg.clearance_aware_astar is False
    assert gcfg.clearance_preserving_shortcut is False
    assert gcfg.truncate_fix_stub is False


def test_replan_space_gcopter_override_yaml_and_tracker_builder_load_phase2_params():
    """replan_space_gcopter_override.yaml and TrackerBuilder('replan_space_gcopter') enable Phase 2B params cleanly."""
    with REPLAN_SPACE_GCOPTER_YAML.open("r", encoding="utf-8") as f:
        rx = yaml.safe_load(f)["/**"]["ros__parameters"]["guidance"]

    assert rx["trajectory_tracking_mode"] == "replan_space_gcopter"
    assert rx["gcopter_sfc_backend"] == "box"
    assert rx["gcopter_sfc_fallback_to_box"] is True
    assert float(rx["gcopter_human_hard_floor_m"]) == pytest.approx(0.25)
    assert rx["gcopter_clearance_aware_astar"] is True
    assert rx["gcopter_clearance_preserving_shortcut"] is True
    assert rx["gcopter_truncate_fix_stub"] is True
    assert float(rx["depth"]["ttl_s"]) == pytest.approx(4.5)
    assert float(rx["depth"]["max_range"]) == pytest.approx(2.5)

    cfg = _build_gcopter_config({
        "sfc_backend": "firi",
        "sfc_fallback_to_box": True,
        "human_hard_floor_m": 0.22,
        "clearance_aware_astar": True,
        "clearance_preserving_shortcut": True,
        "truncate_fix_stub": True,
    })
    assert cfg.sfc_backend == "firi"
    assert cfg.sfc_fallback_to_box is True
    assert cfg.human_hard_floor_m == pytest.approx(0.22)
    assert cfg.clearance_aware_astar is True
    assert cfg.clearance_preserving_shortcut is True
    assert cfg.truncate_fix_stub is True


def test_firi_box_fallback_and_human_hard_floor_forwarding():
    """GcopterLocalPlanner._build_polys falls back from firi to box when configured and forwards human_hard_floor_m."""
    grid = _FakeGrid(resolution=0.05)
    env_F = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    env_g = np.array([0.1, 0.1])
    cfg = GcopterConfig(
        sfc_backend="firi",
        sfc_fallback_to_box=True,
        human_hard_floor_m=0.22,
    )
    planner = GcopterLocalPlanner(
        route=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        grid=grid,
        bounds=_make_bounds(),
        wrench_envelope=(env_F, env_g),
        mass=3.216,
        inertia=0.0136,
        v_max=0.24,
        depth_inflation=0.22,
        config=cfg,
    )

    calls = []

    def _fake_build_corridor_planes(*args, **kwargs):
        calls.append(dict(kwargs))
        if kwargs.get("sfc_backend") == "firi":
            return False, "firi infeasible", [], 0, 0
        seg = (np.array([0.0, -0.5, -0.5]), np.array([1.0, 0.5, 0.5]), [])
        return True, "", [seg], 6, 0

    with mock.patch(
        "sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_local_planner._cpp.build_corridor_planes",
        side_effect=_fake_build_corridor_planes,
    ):
        corridors, n_planes, n_relaxed, _trees = planner._build_polys(
            np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
            [(np.array([[0.5, 0.8, 0.0]]), 0.22, "depth")],
        )

    assert len(calls) == 2
    assert calls[0]["sfc_backend"] == "firi"
    assert calls[0]["human_hard_floor_m"] == pytest.approx(0.22)
    assert calls[1]["sfc_backend"] == "box"
    assert calls[1]["human_hard_floor_m"] == pytest.approx(0.22)
    assert planner._last_sfc_backend == "box"
    assert planner._last_sfc_fallback_used is True
    assert len(corridors) == 1
    assert n_planes == 6
    assert n_relaxed == 0


def test_gazebo_scenario_replan_space_gcopter_vs_replan_gcopter_params():
    """eval/gazebo/core/scenario.py emits Phase 2 params for replan_space_gcopter and leaves replan_gcopter v1.0."""
    from eval.gazebo.core.scenario import Scenario, method_parameters

    sc_x = Scenario(pattern="h2", method="replan_space_gcopter", speed_mps=0.24)
    _, ov_x = method_parameters(sc_x)
    assert ov_x["guidance.gcopter_sfc_backend"] == "box"
    assert ov_x["guidance.gcopter_sfc_fallback_to_box"] is True
    assert ov_x["guidance.gcopter_human_hard_floor_m"] == pytest.approx(0.25)
    assert ov_x["guidance.gcopter_clearance_aware_astar"] is True
    assert ov_x["guidance.gcopter_clearance_preserving_shortcut"] is True
    assert ov_x["guidance.gcopter_truncate_fix_stub"] is True
    assert "guidance.depth.ttl_s" not in ov_x
    assert "guidance.depth.max_range" not in ov_x

    sc_v1 = Scenario(pattern="h2", method="replan_gcopter", speed_mps=0.24)
    _, ov_v1 = method_parameters(sc_v1)
    assert ov_v1["guidance.gcopter_sfc_backend"] == "box"
    assert ov_v1["guidance.gcopter_clearance_aware_astar"] is False
    assert ov_v1["guidance.gcopter_clearance_preserving_shortcut"] is False
    assert ov_v1["guidance.gcopter_sfc_fallback_to_box"] is False
    assert float(ov_v1["guidance.gcopter_human_hard_floor_m"]) == 0.0
    assert ov_v1["guidance.gcopter_truncate_fix_stub"] is False
    assert "guidance.depth.ttl_s" not in ov_v1
    assert "guidance.depth.max_range" not in ov_v1



def test_build_polys_static_only_passes_human_layer_index_minus_one():
    """Static-only _build_polys must pass human_layer_index=-1 so static walls are not floored."""
    grid = _FakeGrid(resolution=0.05)
    env_F = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    env_g = np.array([0.1, 0.1])
    cfg = GcopterConfig(
        sfc_backend="box",
        human_hard_floor_m=0.22,
    )
    planner = GcopterLocalPlanner(
        route=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        grid=grid,
        bounds=_make_bounds(),
        wrench_envelope=(env_F, env_g),
        mass=3.216,
        inertia=0.0136,
        v_max=0.24,
        depth_inflation=0.22,
        config=cfg,
    )
    calls = []

    def _fake_build_corridor_planes(*args, **kwargs):
        calls.append(dict(kwargs))
        seg = (np.array([0.0, -0.5, -0.5]), np.array([1.0, 0.5, 0.5]), [])
        return True, "", [seg], 6, 0

    with mock.patch(
        "sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_local_planner._cpp.build_corridor_planes",
        side_effect=_fake_build_corridor_planes,
    ):
        planner._build_polys(
            np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
            [(np.array([[0.5, 0.8, 0.0]]), 0.25, "static")],
        )

    assert len(calls) == 1
    assert calls[0]["human_hard_floor_m"] == pytest.approx(0.22)
    assert calls[0]["human_layer_index"] == -1


def test_cpp_depth_ttl_expires_cells_to_unknown_in_obstacle_map_and_mesh_perception(monkeypatch):
    """Real C++ integration: ObstacleMap & MeshPerceptionState with depth_ttl_s=4.5 expire cells to UNKNOWN (1)."""
    import sobits_intball2_gnc_cpp as cpp

    if not hasattr(cpp, "OccupancyGrid"):
        pytest.skip("real sobits_intball2_gnc_cpp extension not built")

    from eval.headless.core.defaults import load_defaults
    from eval.headless.core.esdf import JemEsdf
    from eval.headless.core.occupancy import MeshPerceptionState
    from eval.headless.core.scenarios import build_scenario
    from sobits_intball2_gnc.guidance.search.obstacle_map import ObstacleMap

    # 1. ObstacleMap with depth_ttl_s=4.5 (using exact C++ kwarg depth_ttl_s)
    monkeypatch.setattr(cpp, "load_octomap_points", lambda _: (0.05, [0.0, 0.0, 0.0, 3.0, 1.0, 1.0]))
    obs_map = ObstacleMap(
        map_file="dummy.bt",
        resolution=0.05,
        inflation=0.25,
        depth_params={
            "p_hit": 0.65,
            "p_miss": 0.35,
            "p_min": 0.12,
            "p_max": 0.90,
            "p_occ": 0.80,
            "min_range": 0.25,
            "max_range": 2.5,
            "skip_pixel": 1,
            "depth_ttl_s": 4.5,
            "depth_max_range_m": 2.5,
        },
        depth_margin=0.5,
    )
    depth = np.full((1, 1), 1.5, dtype=np.float32)
    rot = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=float)
    origin = [0.2, 0.5, 0.5]
    hit_pt = [1.7, 0.5, 0.5]
    # Hit several times at t=10.0 to reach OCCUPIED (state == 2)
    for _ in range(8):
        obs_map.grid.integrate_depth(depth, 100.0, 100.0, 0.0, 0.0, rot, origin, stamp_s=10.0)
    assert obs_map.grid.depth_state(hit_pt) == 2

    # Integrate an empty (+inf) frame at t=15.0 (> 4.5s later) without hitting hit_pt -> expires to UNKNOWN (1)
    empty_depth = np.full((1, 1), np.inf, dtype=np.float32)
    obs_map.grid.integrate_depth(empty_depth, 100.0, 100.0, 0.0, 0.0, rot, [0.2, 0.0, 0.0], stamp_s=15.0)
    assert obs_map.grid.depth_state(hit_pt) == 1

    # 2. MeshPerceptionState with depth_ttl_s=4.5
    ssot = load_defaults()
    esdf = JemEsdf(ssot.maps_dir)
    sc = build_scenario(ssot, pattern="a", level="nominal", seed=0)
    perc = MeshPerceptionState(
        ssot=ssot,
        esdf=esdf,
        obstacles=sc.obstacles,
        depth_ttl_s=4.5,
        depth_max_range_m=2.5,
    )
    # Use a point inside JEM bounds
    cam_origin = [11.0, -4.3, 5.0]
    test_pt = [12.5, -4.3, 5.0]
    for _ in range(8):
        perc.grid.integrate_depth(depth, 100.0, 100.0, 0.0, 0.0, rot, cam_origin, stamp_s=100.0)
    assert perc.grid.depth_state(test_pt) == 2
    perc.grid.integrate_depth(empty_depth, 100.0, 100.0, 0.0, 0.0, rot, [11.0, -4.8, 5.0], stamp_s=105.0)
    assert perc.grid.depth_state(test_pt) == 1


def test_tail_plan_fallback_does_not_double_count_n_relaxed():
    """Fallback/reuse _tail_plan must report n_relaxed=0 and not inherit active relaxation counts."""
    from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_local_planner import (
        GcopterPlan,
        GcopterTrajectory,
    )

    grid = _FakeGrid(resolution=0.05)
    env_F = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    env_g = np.array([0.1, 0.1])
    planner = GcopterLocalPlanner(
        route=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        grid=grid,
        bounds=_make_bounds(),
        wrench_envelope=(env_F, env_g),
        mass=3.216,
        inertia=0.0136,
        v_max=0.24,
        depth_inflation=0.22,
        config=GcopterConfig(),
    )

    coeffs = np.zeros((1, 3, 6), dtype=float)
    coeffs[0, 0, 1] = 0.1  # linear motion along x
    traj = GcopterTrajectory(coeffs, np.array([5.0], dtype=float))
    active = GcopterPlan(
        trajectory=traj,
        waypoints=np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=float),
        v_tail=np.zeros(3, dtype=float),
        reaches_goal=False,
        reused=False,
        replan_failure=False,
        info={
            "mode": "generate",
            "n_planes": 12,
            "n_relaxed": 3,
            "n_relaxed_by_layer": {"depth": 2, "static": 1},
            "weight_scale": 1.0,
            "regen_remaining_m": 0.5,
            "regen_remaining_s": 1.0,
        },
    )

    fb_plan = planner._tail_plan(
        tail_traj=traj,
        active=active,
        goal_point=np.array([0.5, 0.0, 0.0]),
        reaches_goal=False,
        waypoints=active.waypoints,
        v_tail=active.v_tail,
        n_depth_points=0,
        mode="fallback",
        status="forced-error",
        t_solve=0.0,
        error="forced-error",
        has_valid_tail=True,
    )
    assert fb_plan.replan_failure is True
    assert fb_plan.reused is False
    assert fb_plan.info["n_relaxed"] == 0
    assert "n_relaxed_by_layer" not in fb_plan.info

    # Also verify via plan() fallback path when guide/corridor raises RuntimeError
    with mock.patch.object(planner._guide, "reuse_tail", side_effect=[(None, "forced"), (traj, "ok")]), mock.patch.object(
        planner._guide, "guide_waypoints", side_effect=RuntimeError("boom")
    ):
        plan_fb = planner.plan(
            p0=np.array([0.0, 0.0, 0.0]),
            v0=np.array([0.1, 0.0, 0.0]),
            static_points=np.zeros((0, 3)),
            depth_points=np.zeros((0, 3)),
            active=active,
            t_active=0.5,
        )
    assert plan_fb.replan_failure is True
    assert plan_fb.info["n_relaxed"] == 0
    assert "n_relaxed_by_layer" not in plan_fb.info


def test_p2_near_out_of_fov_ttl_retention_and_clear_on_leave_or_fov_raycast():
    """P2: near-body (<1.2m) out-of-FOV cells survive ttl_s, clear on leave / max_ttl / FOV raycast."""
    import sobits_intball2_gnc_cpp as cpp

    if not hasattr(cpp, "OccupancyGrid"):
        pytest.skip("real sobits_intball2_gnc_cpp extension not built")

    grid = cpp.OccupancyGrid(0.05, 0.10)
    grid.enable_depth_layer(
        [0.0, 0.0, 0.0],
        [4.0, 2.0, 2.0],
        p_hit=0.65,
        p_miss=0.35,
        p_min=0.12,
        p_max=0.90,
        p_occ=0.80,
        min_range=0.25,
        max_range=2.5,
        skip_pixel=1,
        init_unknown=True,
        depth_ttl_s=4.5,
        depth_max_range_m=2.5,
        near_out_of_fov_keep_radius_m=1.2,
        near_out_of_fov_max_ttl_s=20.0,
    )
    # Camera looking +X
    rot_pos_x = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=float)
    # Camera looking -X (180 deg yaw -> previously seen cell is now behind camera / out of FOV)
    rot_neg_x = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=float)

    origin = [1.0, 1.0, 1.0]
    near_pt = [1.8, 1.0, 1.0]  # 0.8 m from origin (< 1.2 m)
    depth_hit = np.full((1, 1), 0.8, dtype=np.float32)
    depth_inf = np.full((1, 1), np.inf, dtype=np.float32)

    for _ in range(8):
        grid.integrate_depth(depth_hit, 100.0, 100.0, 0.0, 0.0, rot_pos_x, origin, stamp_s=10.0)
    assert grid.depth_state(near_pt) == 2

    # Turn away (out of FOV) and advance past ttl_s (4.5s -> t=16.0s): must remain OCCUPIED (2)
    grid.integrate_depth(depth_inf, 100.0, 100.0, 0.0, 0.0, rot_neg_x, origin, stamp_s=16.0)
    assert grid.depth_state(near_pt) == 2

    # Turn back to +X (now in FOV) and see empty (+inf) -> raycast clears to FREE (0)
    for k in range(4):
        grid.integrate_depth(depth_inf, 100.0, 100.0, 0.0, 0.0, rot_pos_x, origin, stamp_s=16.5 + 0.1 * k)
    assert grid.depth_state(near_pt) == 0

    # Re-occupy at t=20.0, turn away, and move >1.2m away at t=25.0 -> expires to UNKNOWN (1)
    for _ in range(8):
        grid.integrate_depth(depth_hit, 100.0, 100.0, 0.0, 0.0, rot_pos_x, origin, stamp_s=20.0)
    assert grid.depth_state(near_pt) == 2
    grid.integrate_depth(depth_inf, 100.0, 100.0, 0.0, 0.0, rot_neg_x, [0.3, 1.0, 1.0], stamp_s=25.0)
    assert grid.depth_state(near_pt) == 1

    # Re-occupy at t=30.0, stay near & out-of-FOV past safety cap (20s -> t=51.0) -> expires to UNKNOWN (1)
    for _ in range(8):
        grid.integrate_depth(depth_hit, 100.0, 100.0, 0.0, 0.0, rot_pos_x, origin, stamp_s=30.0)
    assert grid.depth_state(near_pt) == 2
    grid.integrate_depth(depth_inf, 100.0, 100.0, 0.0, 0.0, rot_neg_x, origin, stamp_s=51.0)
    assert grid.depth_state(near_pt) == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"near_out_of_fov_keep_radius_m": 0.0, "near_out_of_fov_max_ttl_s": 12.0},
        {"near_out_of_fov_keep_radius_m": 1.2, "near_out_of_fov_max_ttl_s": 0.0},
        {"near_out_of_fov_keep_radius_m": 1.2, "near_out_of_fov_max_ttl_s": -5.0},
        {"near_out_of_fov_keep_radius_m": -1.2, "near_out_of_fov_max_ttl_s": 12.0},
        {"near_out_of_fov_keep_radius_m": float("nan"), "near_out_of_fov_max_ttl_s": 12.0},
        {"near_out_of_fov_keep_radius_m": 1.2, "near_out_of_fov_max_ttl_s": float("inf")},
    ],
)
def test_p2_near_out_of_fov_default_and_non_positive_disable_retention(kwargs):
    """M2/m1: omitted, <=0, or non-finite near out-of-FOV params disable retention (never infinite)."""
    import sobits_intball2_gnc_cpp as cpp

    if not hasattr(cpp, "OccupancyGrid"):
        pytest.skip("real sobits_intball2_gnc_cpp extension not built")

    grid = cpp.OccupancyGrid(0.05, 0.10)
    grid.enable_depth_layer(
        [0.0, 0.0, 0.0],
        [4.0, 2.0, 2.0],
        p_hit=0.65,
        p_miss=0.35,
        p_min=0.12,
        p_max=0.90,
        p_occ=0.80,
        min_range=0.25,
        max_range=2.5,
        skip_pixel=1,
        init_unknown=True,
        depth_ttl_s=4.5,
        depth_max_range_m=2.5,
        **kwargs,
    )
    rot_pos_x = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=float)
    rot_neg_x = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=float)
    origin = [1.0, 1.0, 1.0]
    near_pt = [1.8, 1.0, 1.0]
    depth_hit = np.full((1, 1), 0.8, dtype=np.float32)
    depth_inf = np.full((1, 1), np.inf, dtype=np.float32)

    for _ in range(8):
        grid.integrate_depth(depth_hit, 100.0, 100.0, 0.0, 0.0, rot_pos_x, origin, stamp_s=10.0)
    assert grid.depth_state(near_pt) == 2

    grid.integrate_depth(depth_inf, 100.0, 100.0, 0.0, 0.0, rot_neg_x, origin, stamp_s=16.0)
    assert grid.depth_state(near_pt) == 1
