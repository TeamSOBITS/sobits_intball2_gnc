"""Regression tests for E2E parameter & wiring audit fixes (High 1-3, Med 4-6, Low 8-9)."""
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import pytest
import yaml

from sobits_intball2_gnc.guidance.executor import replan_local_builders as rlb
from sobits_intball2_gnc.guidance.executor import tracker_builder as tb
from sobits_intball2_gnc.guidance.executor.guidance_executor import (
    GuidanceExecutor,
    _resolve_reference_route_clearance_options,
)
from sobits_intball2_gnc.guidance.executor.planning_context import PlanningContext
from sobits_intball2_gnc.guidance.guidance_params import (
    GUIDANCE_PARAM_DEFAULTS,
    goal_motion_profile,
)
from sobits_intball2_gnc.guidance.search.static_esdf_map import StaticEsdfMap
from sobits_intball2_gnc.guidance.params import ExecutionRequest

REPO_ROOT = Path(__file__).resolve().parents[2]
GNC_PARAMS_YAML = REPO_ROOT / "gnc_py" / "config" / "gnc_params.yaml"


class _FakeNode:
    def __init__(self, values):
        self._values = values

    def get_parameter(self, name):
        return SimpleNamespace(value=self._values[name])


def _node(profile="custom", **overrides):
    values = dict(GUIDANCE_PARAM_DEFAULTS)
    values["guidance.motion_profile"] = profile
    values.update({"guidance." + k: v for k, v in overrides.items()})
    return _FakeNode(values)


def test_replan_space_gcopter_single_mode_enables_all_defaults_while_v1_unchanged(monkeypatch):
    _p, _m, kw = goal_motion_profile(_node("custom", trajectory_tracking_mode="replan_space_gcopter"))
    # PR-3a/3b: REPLAN_SPACE_GCOPTER_DEFAULT_FIELDS removed; values come explicitly from SSOT defaults/YAML.
    assert kw["gcopter_use_physical_stop_envelope"] is True
    assert kw["gcopter_rho_stop"] == pytest.approx(0.88)
    assert kw["gcopter_strict_hold_clearance"] is True
    assert kw["gcopter_sfc_fallback_to_box"] is True
    assert kw["gcopter_human_hard_floor_m"] == pytest.approx(0.25)
    assert kw["gcopter_clearance_aware_astar"] is True
    assert kw["gcopter_clearance_preserving_shortcut"] is True
    assert kw["gcopter_truncate_fix_stub"] is True
    assert kw["gcopter_low_speed_stretch_guard"] is True
    assert kw["gcopter_overextension_guard"] is True
    assert kw["smooth_low_speed_heading"] is True
    assert kw["safety_gatekeeper_enabled"] is True
    assert kw["safety_progress_hard_window_s"] == pytest.approx(60.0)
    assert kw["fov_alignment_enabled"] is True
    assert kw["braking_cap_enabled"] is True
    assert kw["static_escape_enabled"] is True

    assert _resolve_reference_route_clearance_options(
        "replan_space_gcopter",
        gcopter_clearance_aware_astar=kw["gcopter_clearance_aware_astar"],
        gcopter_clearance_preserving_shortcut=kw["gcopter_clearance_preserving_shortcut"],
    ) == (True, True)

    captured = {}

    def fake_build_replan_local(mode, ctx, opts, *args, **kwargs):
        captured["opts"] = dict(opts)
        return "tracker", None

    monkeypatch.setattr(rlb, "_build_replan_local", fake_build_replan_local)
    ctx = PlanningContext(p0=[0.0, 0.0, 0.0], q0=[0.0, 0.0, 0.0, 1.0], p_target=[1.0, 0.0, 0.0])
    rlb._build_replan_space_gcopter(
        ctx,
        {
            "use_physical_stop_envelope": kw["gcopter_use_physical_stop_envelope"],
            "rho_stop": kw["gcopter_rho_stop"],
            "strict_hold_clearance": kw["gcopter_strict_hold_clearance"],
            "sfc_backend": None,
            "sfc_fallback_to_box": kw["gcopter_sfc_fallback_to_box"],
            "human_hard_floor_m": kw["gcopter_human_hard_floor_m"],
            "clearance_aware_astar": kw["gcopter_clearance_aware_astar"],
            "clearance_preserving_shortcut": kw["gcopter_clearance_preserving_shortcut"],
            "truncate_fix_stub": kw["gcopter_truncate_fix_stub"],
            "low_speed_stretch_guard": kw["gcopter_low_speed_stretch_guard"],
            "overextension_guard": kw["gcopter_overextension_guard"],
            "smooth_low_speed_heading": kw["smooth_low_speed_heading"],
            "safety_gatekeeper_enabled": kw["safety_gatekeeper_enabled"],
        },
    )
    opts = captured["opts"]
    assert opts["use_physical_stop_envelope"] is True
    assert opts["rho_stop"] == pytest.approx(0.88)
    assert opts["strict_hold_clearance"] is True
    assert opts["sfc_backend"] == "box"
    assert opts["sfc_fallback_to_box"] is True
    assert opts["human_hard_floor_m"] == pytest.approx(0.25)
    assert opts["clearance_aware_astar"] is True
    assert opts["clearance_preserving_shortcut"] is True
    assert opts["truncate_fix_stub"] is True
    assert opts["low_speed_stretch_guard"] is True
    assert opts["overextension_guard"] is True
    assert opts["smooth_low_speed_heading"] is True
    assert opts["safety_gatekeeper_enabled"] is True

    _p, _m, kw_ovr = goal_motion_profile(
        _node("custom", trajectory_tracking_mode="replan_space_gcopter", safety_gatekeeper_enabled=False),
        overrides={"safety_gatekeeper_enabled"},
    )
    assert kw_ovr["safety_gatekeeper_enabled"] is False

    _p, _m, kw_v1 = goal_motion_profile(
        _node(
            "custom",
            trajectory_tracking_mode="replan_gcopter",
            gcopter_use_physical_stop_envelope=False,
            gcopter_human_hard_floor_m=0.0,
            safety_gatekeeper_enabled=False,
        )
    )
    assert kw_v1["gcopter_use_physical_stop_envelope"] is False
    assert kw_v1["gcopter_human_hard_floor_m"] == pytest.approx(0.0)
    assert kw_v1["safety_gatekeeper_enabled"] is False


def test_replan_space_gcopter_guards_zero_human_hard_floor(monkeypatch):
    captured = {}

    def fake_build_replan_local(mode, ctx, opts, *args, **kwargs):
        captured["opts"] = dict(opts)
        return "tracker", None

    monkeypatch.setattr(rlb, "_build_replan_local", fake_build_replan_local)
    ctx = PlanningContext(p0=[0.0, 0.0, 0.0], q0=[0.0, 0.0, 0.0, 1.0], p_target=[1.0, 0.0, 0.0])
    rlb._build_replan_space_gcopter(ctx, {"human_hard_floor_m": 0.0})
    assert captured["opts"]["human_hard_floor_m"] == pytest.approx(0.25)


def test_esdf_file_load_or_build(tmp_path):
    arr = np.full((3, 3, 3), 0.42, dtype=np.float32)
    np.save(tmp_path / "custom_esdf.npy", arr)
    meta = {
        "resolution_m": 0.05,
        "shape_xyz": [3, 3, 3],
        "origin_voxel0_center_xyz_m": [0.0, 0.0, 0.0],
    }
    (tmp_path / "custom_esdf.json").write_text(json.dumps(meta), encoding="utf-8")

    esdf = StaticEsdfMap.load_or_build(
        map_file=None,
        resolution=0.05,
        esdf_file=str(tmp_path / "custom_esdf.npy"),
    )
    assert esdf is not None
    assert esdf.source == "precomputed"
    assert float(esdf.values[0, 0, 0]) == pytest.approx(0.42)


def test_gusto_and_scvx_forward_gatekeeper_human_floor_and_rho_stop():
    captured = {}

    class _FakeBuilder:
        def build(self, *args, **kwargs):
            req = kwargs.get("request")
            captured["gusto_options"] = (
                req.to_tracker_options("replan_gusto") if req is not None else kwargs.get("gusto_options")
            )
            captured["scvx_options"] = (
                req.to_tracker_options("replan_scvx") if req is not None else kwargs.get("scvx_options")
            )
            raise RuntimeError("stop-after-capture")

    class _FakeTf:
        def get_pose(self):
            return (np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0, 1.0]), 1.0)

    class _FakeLog:
        def info(self, *_a): pass
        def warn(self, *_a): pass
        def error(self, *_a): pass

    ex = GuidanceExecutor(
        _FakeTf(), SimpleNamespace(), SimpleNamespace(),
        clock_seconds_fn=lambda: 1.0, spin_fn=lambda _s: None, logger=_FakeLog(),
    )
    ex._tracker_builder = _FakeBuilder()
    with pytest.raises(RuntimeError, match="stop-after-capture"):
        ex.execute(
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            lambda *_a: None,
            lambda: False,
            request=ExecutionRequest.from_kwargs(
                trajectory_tracking_mode="replan_gusto",
                global_planner="straight",
                gcopter_human_hard_floor_m=0.27,
                gcopter_rho_stop=0.81,
                safety_gatekeeper_enabled=True,
            ),
        )
    assert captured["gusto_options"]["human_hard_floor_m"] == pytest.approx(0.27)
    assert captured["gusto_options"]["rho_stop"] == pytest.approx(0.81)
    assert captured["scvx_options"]["human_hard_floor_m"] == pytest.approx(0.27)
    assert captured["scvx_options"]["rho_stop"] == pytest.approx(0.81)


def test_wall_inflation_m_wired_in_config_builders():
    cfg_gc = rlb._build_gcopter_config({"wall_inflation_m": 0.13})
    cfg_gu = rlb._build_gusto_config({"wall_inflation_m": 0.14})
    cfg_sc = rlb._build_scvx_config({"wall_inflation_m": 0.16})
    assert cfg_gc.wall_inflation_m == pytest.approx(0.13)
    assert cfg_gu.wall_inflation_m == pytest.approx(0.14)
    assert cfg_sc.wall_inflation_m == pytest.approx(0.16)


def test_gnc_params_yaml_unreferenced_cleanup():
    with GNC_PARAMS_YAML.open("r", encoding="utf-8") as f:
        params = yaml.safe_load(f)["/**"]["ros__parameters"]
    assert "thrust_allocation" not in params["control"]
    assert params["hover_control"]["control_rate"] == pytest.approx(50.0)
    assert params["trajectory_controller"]["max_torque"] == pytest.approx(0.32)


def test_wall_inflation_m_tracks_static_inflation_only_when_separate_inflation_enabled(monkeypatch):
    from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_local_planner import (
        GcopterConfig,
    )
    from sobits_intball2_gnc.guidance.trajectory_tracking import replan_trajectory_tracker

    captured_cfgs = []

    class _DummyPlanner:
        def __init__(self, *args, config=None, **kwargs):
            captured_cfgs.append(config)

    class _DummyTracker:
        def __init__(self, *args, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setattr(replan_trajectory_tracker, "ReplanTrajectoryTracker", _DummyTracker)

    for separate, expected in ((False, 0.18), (True, 0.20)):
        captured_cfgs.clear()
        obs_map = SimpleNamespace(
            uses_depth=True,
            grid=SimpleNamespace(resolution=0.05),
            depth_bounds=([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]),
            inflation=0.20,
            depth_inflation=0.20,
            static_inflation=0.20,
            separate_inflation=separate,
            static_esdf=None,
        )
        ctx = PlanningContext(
            p0=[0.0, 0.0, 0.0],
            q0=[0.0, 0.0, 0.0, 1.0],
            p_target=[1.0, 0.0, 0.0],
            attitude_mode="face_travel",
            reference_route=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
            obstacle_map=obs_map,
            wrench_envelope=object(),
            mass=3.0,
            inertia=np.eye(3),
            pose_fn=lambda: (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), 0.0),
            tf_fresh_fn=lambda: True,
        )
        rlb._build_replan_local(
            "replan_gcopter",
            ctx,
            {"sfc_backend": "box"},
            load_planner=lambda: _DummyPlanner,
            build_config=rlb._build_gcopter_config,
        )
        assert len(captured_cfgs) == 1
        cfg = captured_cfgs[0] if captured_cfgs[0] is not None else GcopterConfig()
        assert cfg.wall_inflation_m == pytest.approx(expected)


def test_rho_stop_validation_rejects_negative_and_above_one_while_zero_defaults(monkeypatch):
    from sobits_intball2_gnc.guidance.trajectory_tracking import replan_trajectory_tracker

    class _DummyPlanner:
        def __init__(self, *args, **kwargs):
            pass

    class _DummyTracker:
        def __init__(self, *args, **kwargs):
            self.safety_gatekeeper = kwargs.get("safety_gatekeeper")

    monkeypatch.setattr(replan_trajectory_tracker, "ReplanTrajectoryTracker", _DummyTracker)

    obs_map = SimpleNamespace(
        uses_depth=True,
        grid=SimpleNamespace(resolution=0.05),
        depth_bounds=([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]),
        inflation=0.25,
        depth_inflation=0.25,
        static_inflation=0.18,
        separate_inflation=True,
        static_esdf=None,
    )
    ctx = PlanningContext(
        p0=[0.0, 0.0, 0.0],
        q0=[0.0, 0.0, 0.0, 1.0],
        p_target=[1.0, 0.0, 0.0],
        attitude_mode="face_travel",
        reference_route=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        obstacle_map=obs_map,
        wrench_envelope=object(),
        mass=3.0,
        inertia=np.eye(3),
        pose_fn=lambda: (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), 0.0),
        tf_fresh_fn=lambda: True,
    )
    for unset_val in (None, 0.0):
        tracker, _ = rlb._build_replan_local(
            "replan_gusto",
            ctx,
            {"safety_gatekeeper_enabled": True, "rho_stop": unset_val},
            load_planner=lambda: _DummyPlanner,
            build_config=rlb._build_gusto_config,
        )
        assert tracker.safety_gatekeeper.config.rho_stop == pytest.approx(0.88)

    for invalid_val in (-0.1, 1.5):
        with pytest.raises(tb.TrajectoryBuildError, match="rho_stop"):
            rlb._build_replan_local(
                "replan_gusto",
                ctx,
                {"safety_gatekeeper_enabled": True, "rho_stop": invalid_val},
                load_planner=lambda: _DummyPlanner,
                build_config=rlb._build_gusto_config,
            )


def test_esdf_file_missing_logs_warning_on_fallback(tmp_path, caplog):
    import logging

    logger = logging.getLogger("sobits_intball2_gnc.guidance.search.static_esdf_map")
    records = []

    class _ListHandler(logging.Handler):
        def emit(self, record):
            records.append(record)

    handler = _ListHandler(level=logging.WARNING)
    logger.addHandler(handler)
    try:
        res = StaticEsdfMap.load_or_build(
            map_file=None,
            resolution=0.05,
            esdf_file=str(tmp_path / "does_not_exist.npy"),
        )
    finally:
        logger.removeHandler(handler)
    assert res is None
    assert any("does_not_exist.npy" in rec.getMessage() for rec in records)


def test_pillar4a_init_unknown_and_backup_require_known_free_wiring(monkeypatch):
    """Pillar 4a: depth.init_unknown -> ObstacleMap and safety_backup_require_known_free -> SafetyGatekeeperConfig."""
    from sobits_intball2_gnc.guidance.search.obstacle_map import ObstacleMap
    from sobits_intball2_gnc.guidance.trajectory_tracking import replan_trajectory_tracker

    class _DummyPlanner:
        def __init__(self, *args, **kwargs):
            pass

    class _DummyTracker:
        def __init__(self, *args, **kwargs):
            self.safety_gatekeeper = kwargs.get("safety_gatekeeper")

    monkeypatch.setattr(replan_trajectory_tracker, "ReplanTrajectoryTracker", _DummyTracker)

    dummy_obs_map = SimpleNamespace(
        uses_depth=True,
        grid=SimpleNamespace(resolution=0.05),
        depth_bounds=([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]),
        inflation=0.25,
        depth_inflation=0.25,
        static_inflation=0.18,
        separate_inflation=True,
        static_esdf=None,
    )
    ctx = PlanningContext(
        p0=[0.0, 0.0, 0.0],
        q0=[0.0, 0.0, 0.0, 1.0],
        p_target=[1.0, 0.0, 0.0],
        attitude_mode="face_travel",
        reference_route=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        obstacle_map=dummy_obs_map,
        mass=3.216,
        inertia=np.eye(3),
        wrench_envelope=(
            np.vstack([np.eye(6), -np.eye(6)]),
            np.array([0.20, 0.08, 0.08, 0.008, 0.008, 0.008] * 2, dtype=float),
        ),
        pose_fn=lambda: (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), 0.0),
        tf_fresh_fn=lambda: True,
    )

    _p, _m, kw_default = goal_motion_profile(_node("custom", trajectory_tracking_mode="replan_space_gcopter"))
    assert kw_default["safety_backup_require_known_free"] is True
    tracker_default, _ = rlb._build_replan_local(
        "replan_gusto",
        ctx,
        {
            "safety_gatekeeper_enabled": True,
            "safety_backup_require_known_free": kw_default["safety_backup_require_known_free"],
        },
        load_planner=lambda: _DummyPlanner,
        build_config=rlb._build_gusto_config,
    )
    assert tracker_default.safety_gatekeeper.config.backup_require_known_free is True

    _p, _m, kw_false = goal_motion_profile(
        _node("custom", trajectory_tracking_mode="replan_space_gcopter", safety_backup_require_known_free=False)
    )
    assert kw_false["safety_backup_require_known_free"] is False
    tracker_relaxed, _ = rlb._build_replan_local(
        "replan_gusto",
        ctx,
        {
            "safety_gatekeeper_enabled": True,
            "safety_backup_require_known_free": kw_false["safety_backup_require_known_free"],
        },
        load_planner=lambda: _DummyPlanner,
        build_config=rlb._build_gusto_config,
    )
    assert tracker_relaxed.safety_gatekeeper.config.backup_require_known_free is False

    # ObstacleMap with init_unknown=True initializes unobserved depth cells as UNKNOWN (1),
    # not OCCUPIED (2) and not inflated_occupied.
    import sobits_intball2_gnc_cpp

    monkeypatch.setattr(
        sobits_intball2_gnc_cpp,
        "load_octomap_points",
        lambda _: (0.05, [1.5, 1.5, 1.5, -1.5, -1.5, -1.5]),
    )
    obs_map = ObstacleMap(
        resolution=0.05,
        inflation=0.15,
        map_file="dummy.bt",
        depth_params={
            "p_hit": 0.65,
            "p_miss": 0.35,
            "p_min": 0.12,
            "p_max": 0.90,
            "p_occ": 0.80,
            "min_range": 0.25,
            "max_range": 2.5,
            "skip_pixel": 1,
            "init_unknown": True,
        },
    )
    assert obs_map.grid.depth_state([0.0, 0.0, 0.0]) == 1
    assert len(obs_map.depth_occupied_cells()) == 0
    assert obs_map.grid.inflated_occupied([0.0, 0.0, 0.0]) is False


def test_pillar2_fov_and_braking_cap_param_wiring():
    """Verify Pillar 2 flags across YAML presets, goal_motion_profile, and tracker_builder."""
    gnc_yaml = yaml.safe_load(GNC_PARAMS_YAML.read_text(encoding="utf-8"))["/**"]["ros__parameters"]["guidance"]
    v1_yaml = yaml.safe_load(
        (REPO_ROOT / "gnc_py" / "config" / "v1_baseline_override.yaml").read_text(encoding="utf-8")
    )["/**"]["ros__parameters"]["guidance"]
    rx_yaml = yaml.safe_load(
        (REPO_ROOT / "gnc_py" / "config" / "replan_space_gcopter_override.yaml").read_text(encoding="utf-8")
    )["/**"]["ros__parameters"]["guidance"]

    assert gnc_yaml["fov_alignment_enabled"] is True
    assert gnc_yaml["braking_cap_enabled"] is True
    assert v1_yaml["fov_alignment_enabled"] is False
    assert v1_yaml["braking_cap_enabled"] is False
    assert rx_yaml["fov_alignment_enabled"] is True
    assert rx_yaml["braking_cap_enabled"] is True

    _p, _m, kw_rx = goal_motion_profile(_node("custom", trajectory_tracking_mode="replan_space_gcopter"))
    assert kw_rx["fov_alignment_enabled"] is True
    assert kw_rx["braking_cap_enabled"] is True

    _p, _m, kw_v1 = goal_motion_profile(
        _node(
            "custom",
            trajectory_tracking_mode="replan_gcopter",
            fov_alignment_enabled=False,
            braking_cap_enabled=False,
        )
    )
    assert kw_v1["fov_alignment_enabled"] is False
    assert kw_v1["braking_cap_enabled"] is False


def test_pillar4b1_depth_source_wiring_expire_and_true_stale(monkeypatch):
    """Pillar 4b-1: depth_source wiring, expire_depth, 0-valid vs true STALE + pi_stop decel."""
    import sobits_intball2_gnc_cpp
    from sobits_intball2_gnc.guidance.executor import tracker_builder as tb
    from sobits_intball2_gnc.guidance.guidance_params import (
        resolve_depth_source_defaults,
        resolve_depth_timeout,
    )
    from sobits_intball2_gnc.guidance.safety import GatekeeperState
    from sobits_intball2_gnc.guidance.search.obstacle_map import ObstacleMap

    # Pillar 5 added post_align_depth_frames and post_align_depth_timeout_s per source.
    assert resolve_depth_source_defaults("virtual") == {
        "profile": "gt", "allow_free_clear": True, "unknown_gap_tolerance_cells": 0, "pose_wait_s": 0.5,
        "max_pending": 2, "depth_timeout_s": 1.0, "require_known_free": True,
        "post_align_depth_frames": 5, "post_align_depth_timeout_s": 0.8,
    }
    assert resolve_depth_source_defaults("stereo") == {
        "profile": "stereo", "allow_free_clear": True, "unknown_gap_tolerance_cells": 1, "pose_wait_s": 0.8,
        "max_pending": 6, "depth_timeout_s": 1.8, "require_known_free": True,
        "post_align_depth_frames": 4, "post_align_depth_timeout_s": 1.6,
    }
    assert resolve_depth_source_defaults("da3") == {
        "profile": "da3", "allow_free_clear": True, "unknown_gap_tolerance_cells": 0, "pose_wait_s": 0.8,
        "max_pending": 4, "depth_timeout_s": 2.5, "require_known_free": True,
        "post_align_depth_frames": 2, "post_align_depth_timeout_s": 2.5,
    }
    # Auto sentinel (<= 0) resolves to 1.8 s on stereo, 2.5 s on da3, and 1.0 s on gt; explicit > 0 overrides.
    assert resolve_depth_timeout(-1.0, "stereo") == pytest.approx(1.8)
    assert resolve_depth_timeout(-1.0, "gt") == pytest.approx(1.0)
    assert resolve_depth_timeout(-1.0, "da3") == pytest.approx(2.5)
    assert resolve_depth_timeout(0.0, "stereo") == pytest.approx(1.8)
    assert resolve_depth_timeout(1.0, "stereo") == pytest.approx(1.0)
    assert resolve_depth_timeout(2.5, "gt") == pytest.approx(2.5)
    # YAML and in-code defaults match the -1.0 auto sentinel.
    assert GUIDANCE_PARAM_DEFAULTS["guidance.depth.timeout"] == pytest.approx(-1.0)
    yaml_depth = yaml.safe_load(GNC_PARAMS_YAML.read_text(encoding="utf-8"))['/**']["ros__parameters"]["guidance"]["depth"]
    assert float(yaml_depth["timeout"]) == pytest.approx(-1.0)
    # GuidanceNode source wires resolve_depth_timeout and max_pending from depth_src_defaults.
    guidance_src = (REPO_ROOT / "gnc_py" / "sobits_intball2_gnc" / "guidance" / "guidance.py").read_text(encoding="utf-8")
    assert "resolve_depth_timeout(" in guidance_src
    assert 'max_pending=int(depth_src_defaults["max_pending"])' in guidance_src

    monkeypatch.setattr(
        sobits_intball2_gnc_cpp,
        "load_octomap_points",
        lambda _path: (0.05, [-1.0, -1.0, -1.0, 4.0, 2.0, 2.0]),
    )
    obs_stereo = ObstacleMap(
        0.05, 0.18, map_file="dummy.bt",
        depth_params={
            "p_hit": 0.65, "p_miss": 0.35, "p_min": 0.12, "p_max": 0.90, "p_occ": 0.80,
            "min_range": 0.25, "max_range": 2.5, "skip_pixel": 1, "init_unknown": True,
            "depth_ttl_s": 4.5, "depth_source": "stereo",
        },
        static_inflation=0.18, depth_inflation=0.25,
    )
    model = obs_stereo.grid.depth_source_model("primary")
    assert model["p_hit"] == pytest.approx(0.724)
    assert model["p_miss"] == pytest.approx(0.368)
    assert model["spatial_filter"] is True
    assert model["ratio_voting"] is True

    # 0-valid-integration frame (all NaN) updates last_depth_stamp -> depth_fresh=True (NOT STALE).
    nan_img = np.full((8, 8), np.nan, dtype=np.float32)
    rot_x = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=float)
    obs_stereo.integrate_depth(nan_img, 10.0, 10.0, 4.0, 4.0, rot_x, [0.5, 0.5, 0.5], stamp=10.0)
    assert obs_stereo.depth_fresh(10.5, timeout=1.0) is True
    assert obs_stereo.depth_fresh(11.5, timeout=1.0) is False  # true STALE (no frame received)

    # Occupy a cell, then expire_depth(now) independently of integrate_depth.
    hit_img = np.full((8, 8), 1.0, dtype=np.float32)
    for f in range(4):
        obs_stereo.integrate_depth(hit_img, 10.0, 10.0, 4.0, 4.0, rot_x, [0.5, 0.5, 0.5], stamp=20.0 + 0.1 * f)
    assert len(obs_stereo.depth_occupied_cells()) >= 1
    assert obs_stereo.expire_depth(25.0) >= 1
    assert len(obs_stereo.depth_occupied_cells()) == 0

    # Wire tracker_builder with stereo ObstacleMap -> unknown_gap_tolerance_cells == 1.
    class _DummyPlanner:
        def __init__(self, *_a, **_kw):
            pass

        def plan(self, p0, *_a, **_kw):
            p0 = np.asarray(p0, float)
            traj = SimpleNamespace(
                duration=10.0,
                sample=lambda t: (
                    p0 + np.array([0.1, 0.0, 0.0]) * float(np.clip(t, 0.0, 10.0)),
                    np.array([0.1, 0.0, 0.0]),
                    np.zeros(3),
                ),
            )
            return SimpleNamespace(
                trajectory=traj,
                reaches_goal=True,
                reused=False,
                replan_failure=False,
                info={"solve_s": 0.01},
            )

    t_now = [30.0]
    sensor_fresh = [True]
    obs_stereo.sensor_fresh_fn = lambda: sensor_fresh[0]
    vel_now = [np.array([0.12, 0.0, 0.0])]
    ctx = PlanningContext(
        p0=[0.5, 0.5, 0.5],
        q0=[0.0, 0.0, 0.0, 1.0],
        p_target=[1.5, 0.5, 0.5],
        attitude_mode="face_travel",
        reference_route=np.array([[0.5, 0.5, 0.5], [1.5, 0.5, 0.5]]),
        obstacle_map=obs_stereo,
        mass=3.216,
        inertia=np.eye(3),
        wrench_envelope=(
            np.vstack([np.eye(6), -np.eye(6)]),
            np.array([0.20, 0.08, 0.08, 0.008, 0.008, 0.008] * 2, dtype=float),
        ),
        pose_fn=lambda: (np.array([0.5, 0.5, 0.5]), np.array([0.0, 0.0, 0.0, 1.0]), t_now[0]),
        tf_fresh_fn=lambda _s: True,
        velocity_fn=lambda: SimpleNamespace(pos=np.array([0.5, 0.5, 0.5]), vel=vel_now[0], stamp=t_now[0]),
    )
    tracker, _ = rlb._build_replan_local(
        "replan_gusto",
        ctx,
        {"safety_gatekeeper_enabled": True, "safety_unknown_gap_tolerance_cells": -1},
        load_planner=lambda: _DummyPlanner,
        build_config=rlb._build_gusto_config,
    )
    assert tracker._gatekeeper.config.unknown_gap_tolerance_cells == 1
    assert tracker._gatekeeper.config.backup_require_known_free is True

    # Explicit 0 on stereo overrides auto-derivation (Major 2).
    tracker_stereo_zero, _ = rlb._build_replan_local(
        "replan_gusto",
        ctx,
        {"safety_gatekeeper_enabled": True, "safety_unknown_gap_tolerance_cells": 0},
        load_planner=lambda: _DummyPlanner,
        build_config=rlb._build_gusto_config,
    )
    assert tracker_stereo_zero._gatekeeper.config.unknown_gap_tolerance_cells == 0

    # GT profile preserves depth_max_range_m = 2.5 m (Major 1) and -1 derives gap_tol = 0 (Major 2).
    obs_gt = ObstacleMap(
        0.05, 0.18, map_file="dummy.bt",
        depth_params={
            "p_hit": 0.65, "p_miss": 0.35, "p_min": 0.12, "p_max": 0.90, "p_occ": 0.80,
            "min_range": 0.25, "max_range": 2.5, "depth_max_range_m": 2.5,
            "skip_pixel": 1, "init_unknown": True,
            "depth_ttl_s": 4.5, "depth_source": "gt",
        },
        static_inflation=0.18, depth_inflation=0.25,
    )
    assert obs_gt.grid.depth_source_model("primary")["max_range"] == pytest.approx(2.5)
    ctx_gt = PlanningContext(
        p0=[0.5, 0.5, 0.5],
        q0=[0.0, 0.0, 0.0, 1.0],
        p_target=[1.5, 0.5, 0.5],
        attitude_mode="face_travel",
        reference_route=np.array([[0.5, 0.5, 0.5], [1.5, 0.5, 0.5]]),
        obstacle_map=obs_gt,
        mass=3.216,
        inertia=np.eye(3),
        wrench_envelope=ctx.wrench_envelope,
        pose_fn=ctx.pose_fn,
        tf_fresh_fn=ctx.tf_fresh_fn,
        velocity_fn=ctx.velocity_fn,
    )
    tracker_gt, _ = rlb._build_replan_local(
        "replan_gusto",
        ctx_gt,
        {"safety_gatekeeper_enabled": True, "safety_unknown_gap_tolerance_cells": -1},
        load_planner=lambda: _DummyPlanner,
        build_config=rlb._build_gusto_config,
    )
    assert tracker_gt._gatekeeper.config.unknown_gap_tolerance_cells == 0

    # Hold TTL under gk_non_nominal, then trigger true STALE -> gk_non_nominal is released
    # while "sensor_stale" lease keeps depth_ttl_held True during blindness & pi_stop decel runs.
    obs_stereo.grid.clear_sphere_known_free([0.5, 0.5, 0.5], 1.5)
    tracker._acquire_gk_depth_ttl_hold()
    assert obs_stereo.grid.depth_ttl_held is True
    assert obs_stereo.active_depth_ttl_leases() == frozenset({"gk_non_nominal"})
    sensor_fresh[0] = False
    p_cmd, v_cmd, _a_cmd, _q_cmd = tracker.sample(t_now[0])
    assert obs_stereo.grid.depth_ttl_held is True
    assert obs_stereo.active_depth_ttl_leases() == frozenset({"sensor_stale"})
    assert tracker._gatekeeper.state == GatekeeperState.BACKUP_STOP
    assert np.linalg.norm(v_cmd) > 0.0  # smooth pi_stop decel, not abrupt v=0
    assert np.all(np.isfinite(p_cmd))
    # Stage 2: while still moving (0.12 m/s), depth freshness recovery keeps the "sensor_stale" lease.
    sensor_fresh[0] = True
    tracker.sample(t_now[0] + 0.1)
    assert "sensor_stale" in obs_stereo.active_depth_ttl_leases()
    # Once stopped, Stage 2 stop confirmation completes and releases the "sensor_stale" lease.
    vel_now[0] = np.zeros(3)
    tracker.sample(t_now[0] + 0.2)
    assert "sensor_stale" not in obs_stereo.active_depth_ttl_leases()
    tracker._gatekeeper.reset()
    assert obs_stereo.grid.depth_ttl_held is False
    assert obs_stereo.active_depth_ttl_leases() == frozenset()


def test_goal_execute_params_match_executor_signature_and_forward_pillar3(monkeypatch):
    """All keys in guidance_params._GOAL_EXECUTE_PARAMS must exist in
    GuidanceExecutor.execute()'s signature (no unexpected keyword argument
    TypeError), and Pillar 3 options must reach tracker_builder options and
    the built SafetyGatekeeperConfig / ReplanTrajectoryTracker.
    """
    import inspect
    from sobits_intball2_gnc.guidance import guidance_params
    from sobits_intball2_gnc.guidance.executor import tracker_builder as tb
    from sobits_intball2_gnc.guidance.executor.guidance_executor import GuidanceExecutor
    from sobits_intball2_gnc.guidance.executor.planning_context import PlanningContext
    from sobits_intball2_gnc.guidance.search.obstacle_map import ObstacleMap

    from sobits_intball2_gnc.guidance.params import ExecutionRequest

    sig = inspect.signature(GuidanceExecutor.execute)
    assert "request" in sig.parameters

    pillar3_overrides = {
        "replan_forward_dt": 0.75,
        "replan_solve_overrun_s": 4.25,
        "safety_cluster_radius_m": 0.42,
        "safety_cluster_reappear_window_s": 12.5,
        "safety_cluster_move_range_m": 0.72,
        "safety_retreat_min_dist_m": 0.06,
        "safety_retreat_max_dist_m": 0.19,
        "safety_retreat_max_speed_mps": 0.04,
        "safety_max_retreat_attempts": 5,
        "safety_safe_hold_max_duration_s": 14.0,
        "safety_progress_check_enabled": False,
        "safety_progress_window_s": 22.0,
        "safety_progress_min_net_dist_m": 0.11,
        "safety_progress_min_angle_deg": 19.0,
        "safety_depth_delay_margin_gt_m": 0.16,
        "safety_depth_delay_margin_stereo_m": 0.34,
        "safety_depth_delay_margin_da3_m": 0.25,
    }

    bound_kwargs = {}
    for key, (param_name, conv) in guidance_params._GOAL_EXECUTE_PARAMS.items():
        if key in pillar3_overrides:
            bound_kwargs[key] = pillar3_overrides[key]
        else:
            raw = guidance_params.GUIDANCE_PARAM_DEFAULTS[f"guidance.{param_name}"]
            bound_kwargs[key] = conv(raw)
    req = ExecutionRequest.from_kwargs(**bound_kwargs)
    sig.bind(object(), [1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], lambda *_a: None, lambda: False, request=req)

    class _DummyPlanner:
        def __init__(self, *_a, **_kw):
            pass

        def plan(self, p0, *_a, **_kw):
            p0 = np.asarray(p0, float)
            traj = SimpleNamespace(
                duration=10.0,
                sample=lambda t: (
                    p0 + np.array([0.1, 0.0, 0.0]) * float(np.clip(t, 0.0, 10.0)),
                    np.array([0.1, 0.0, 0.0]),
                    np.zeros(3),
                ),
            )
            return SimpleNamespace(trajectory=traj, duration=10.0, info={})

    import sobits_intball2_gnc_cpp
    monkeypatch.setattr(
        sobits_intball2_gnc_cpp,
        "load_octomap_points",
        lambda _path: (0.05, [-1.0, -1.0, -1.0, 4.0, 2.0, 2.0]),
    )
    obs = ObstacleMap(
        0.05, 0.18, map_file="dummy.bt",
        depth_params={
            "p_hit": 0.65, "p_miss": 0.35, "p_min": 0.12, "p_max": 0.90, "p_occ": 0.80,
            "min_range": 0.25, "max_range": 2.5, "depth_max_range_m": 2.5,
            "skip_pixel": 1, "init_unknown": True, "depth_ttl_s": 4.5, "depth_source": "gt",
        },
        static_inflation=0.18, depth_inflation=0.25,
    )
    ctx = PlanningContext(
        p0=[0.5, 0.5, 0.5], q0=[0.0, 0.0, 0.0, 1.0], p_target=[1.5, 0.5, 0.5],
        attitude_mode="face_travel",
        reference_route=np.array([[0.5, 0.5, 0.5], [1.5, 0.5, 0.5]]),
        obstacle_map=obs, mass=3.216, inertia=np.eye(3),
        wrench_envelope=(
            np.vstack([np.eye(6), -np.eye(6)]),
            np.array([0.20, 0.08, 0.08, 0.008, 0.008, 0.008] * 2, dtype=float),
        ),
        pose_fn=lambda: (np.array([0.5, 0.5, 0.5]), np.array([0.0, 0.0, 0.0, 1.0]), 1.0),
        tf_fresh_fn=lambda _s: True,
        velocity_fn=lambda: SimpleNamespace(vel=np.zeros(3), stamp=1.0),
    )
    tracker, _ = rlb._build_replan_local(
        "replan_gusto", ctx, {"safety_gatekeeper_enabled": True, **pillar3_overrides},
        load_planner=lambda: _DummyPlanner, build_config=rlb._build_gusto_config,
    )
    assert tracker._gatekeeper.config.max_retreat_attempts == 5
    assert tracker._replan_forward_dt == pytest.approx(0.75)
    assert tracker._replan_solve_overrun_s == pytest.approx(4.25)

    captured = {}

    class _FakeBuilder:
        def build(self, mode, *_args, **kwargs):
            req = kwargs.get("request")
            captured["gcopter_options"] = (
                req.to_tracker_options("replan_gcopter") if req is not None else kwargs["gcopter_options"]
            )
            captured["gusto_options"] = (
                req.to_tracker_options("replan_gusto") if req is not None else kwargs["gusto_options"]
            )
            captured["scvx_options"] = (
                req.to_tracker_options("replan_scvx") if req is not None else kwargs["scvx_options"]
            )
            raise RuntimeError("stop_after_capture")

    exe = GuidanceExecutor(
        tf_client=SimpleNamespace(get_pose=lambda: (np.array([0.5, 0.5, 0.5]), np.array([0.0, 0.0, 0.0, 1.0]), 1.0)),
        setpoint_publisher=SimpleNamespace(publish=lambda *_a, **_k: None),
        checkpoint_publisher=SimpleNamespace(publish=lambda *_a, **_k: None),
        clock_seconds_fn=lambda: 1.0,
        spin_fn=lambda: None,
        logger=SimpleNamespace(info=lambda *_a: None, warn=lambda *_a: None, error=lambda *_a: None),
        target_speed=0.1,
        max_accel=0.05,
        obstacle_map=obs,
    )
    exe._tracker_builder = _FakeBuilder()
    with pytest.raises(RuntimeError, match="stop_after_capture"):
        exe.execute(
            [1.5, 0.5, 0.5],
            [0.0, 0.0, 0.0, 1.0],
            lambda *_a: None,
            lambda: False,
            request=ExecutionRequest.from_kwargs(
                trajectory_tracking_mode="replan_gcopter",
                global_planner="straight",
                **pillar3_overrides,
            ),
        )

    for opt_name in ("gcopter_options", "gusto_options", "scvx_options"):
        for k, v in pillar3_overrides.items():
            assert captured[opt_name][k] == v, f"{opt_name}[{k!r}] != {v!r}"


def test_pillar5_yaml_guidance_params_executor_wiring(monkeypatch):
    """YAML -> GUIDANCE_PARAM_DEFAULTS -> GuidanceExecutor.execute() wiring for reference_route_* and post_align_*."""
    from types import SimpleNamespace
    import numpy as np
    import yaml

    from sobits_intball2_gnc.guidance.executor.guidance_executor import GuidanceExecutor
    from sobits_intball2_gnc.guidance.guidance_params import resolve_depth_source_defaults

    yaml_guidance = yaml.safe_load(GNC_PARAMS_YAML.read_text(encoding="utf-8"))["/**"]["ros__parameters"]["guidance"]
    assert float(yaml_guidance["reference_route_visible_free_prefix_m"]) == pytest.approx(
        float(GUIDANCE_PARAM_DEFAULTS["guidance.reference_route_visible_free_prefix_m"])
    )
    assert bool(yaml_guidance["reference_route_allow_start_escape"]) is bool(
        GUIDANCE_PARAM_DEFAULTS["guidance.reference_route_allow_start_escape"]
    )
    assert float(yaml_guidance["reference_route_start_escape_max_m"]) == pytest.approx(
        float(GUIDANCE_PARAM_DEFAULTS["guidance.reference_route_start_escape_max_m"])
    )

    assert resolve_depth_source_defaults("gt")["post_align_depth_frames"] == 5
    assert resolve_depth_source_defaults("gt")["post_align_depth_timeout_s"] == pytest.approx(0.8)
    assert resolve_depth_source_defaults("stereo")["post_align_depth_frames"] == 4
    assert resolve_depth_source_defaults("stereo")["post_align_depth_timeout_s"] == pytest.approx(1.6)
    assert resolve_depth_source_defaults("da3")["post_align_depth_frames"] == 2
    assert resolve_depth_source_defaults("da3")["post_align_depth_timeout_s"] == pytest.approx(2.5)

    captured_calls = []

    class _FakeObs:
        uses_depth = True
        depth_source = "stereo"
        depth_bounds = ([0.0, 0.0, 0.0], [3.0, 3.0, 3.0])
        last_depth_stamp = 1.0
        static_esdf = None
        grid = SimpleNamespace(inflated_occupied=lambda _p: False)

        def add_listener(self, _cb):
            pass

    exe = GuidanceExecutor(
        tf_client=SimpleNamespace(get_pose=lambda: (np.array([0.5, 0.5, 0.5]), np.array([0.0, 0.0, 0.0, 1.0]), 1.0)),
        setpoint_publisher=SimpleNamespace(publish=lambda *_a, **_k: None),
        checkpoint_publisher=SimpleNamespace(publish=lambda *_a, **_k: None),
        clock_seconds_fn=lambda: 1.0,
        spin_fn=lambda _dt=0.05: None,
        logger=SimpleNamespace(info=lambda *_a: None, warn=lambda *_a: None, error=lambda *_a: None),
        target_speed=0.1,
        max_accel=0.05,
        obstacle_map=_FakeObs(),
    )

    def _spy_plan_ref(p0, q0, p_target, forward_axis, **kwargs):
        captured_calls.append(kwargs)
        raise RuntimeError("stop_after_plan_ref")

    exe._plan_reference_route = _spy_plan_ref
    with pytest.raises(RuntimeError, match="stop_after_plan_ref"):
        exe.execute(
            [1.5, 0.5, 0.5],
            [0.0, 0.0, 0.0, 1.0],
            lambda *_a, **_k: None,
            lambda: False,
            request=ExecutionRequest.from_kwargs(
                global_planner="astar",
                trajectory_tracking_mode="replan_space_gcopter",
                reference_route_visible_free_prefix_m=float(yaml_guidance["reference_route_visible_free_prefix_m"]),
                reference_route_allow_start_escape=bool(yaml_guidance["reference_route_allow_start_escape"]),
                reference_route_start_escape_max_m=float(yaml_guidance["reference_route_start_escape_max_m"]),
            ),
        )
    assert len(captured_calls) == 1
    assert captured_calls[0]["visible_free_prefix_m"] == pytest.approx(1.5)
    assert captured_calls[0]["allow_start_escape"] is True
    assert captured_calls[0]["start_escape_max_m"] == pytest.approx(0.25)


def test_t1_1_t1_2_yaml_and_param_wiring(monkeypatch):
    """T1-1 & T1-2: YAML values, v1 overrides, SSOT defaults, and set_progress_route wiring."""
    from types import SimpleNamespace
    import numpy as np
    import yaml

    from sobits_intball2_gnc.guidance.executor import tracker_builder as tb
    from sobits_intball2_gnc.guidance.executor.planning_context import PlanningContext
    from sobits_intball2_gnc.guidance.search.obstacle_map import ObstacleMap

    gp = yaml.safe_load(GNC_PARAMS_YAML.read_text(encoding="utf-8"))["/**"]["ros__parameters"]["guidance"]
    rx = yaml.safe_load((REPO_ROOT / "gnc_py" / "config" / "replan_space_gcopter_override.yaml").read_text(encoding="utf-8"))["/**"]["ros__parameters"]["guidance"]
    v1 = yaml.safe_load((REPO_ROOT / "gnc_py" / "config" / "v1_baseline_override.yaml").read_text(encoding="utf-8"))["/**"]["ros__parameters"]["guidance"]

    assert float(gp["depth"]["near_out_of_fov_keep_radius_m"]) == pytest.approx(2.5)
    assert float(gp["depth"]["near_out_of_fov_max_ttl_s"]) == pytest.approx(30.0)
    assert float(v1["depth"]["near_out_of_fov_keep_radius_m"]) == pytest.approx(0.0)
    assert float(GUIDANCE_PARAM_DEFAULTS["guidance.depth.near_out_of_fov_keep_radius_m"]) == pytest.approx(2.5)

    assert float(gp["safety_progress_hard_window_s"]) == pytest.approx(60.0)
    assert float(rx["safety_progress_hard_window_s"]) == pytest.approx(60.0)
    assert float(v1["safety_progress_hard_window_s"]) == pytest.approx(0.0)
    assert float(GUIDANCE_PARAM_DEFAULTS["guidance.safety_progress_hard_window_s"]) == pytest.approx(60.0)

    import sobits_intball2_gnc_cpp
    monkeypatch.setattr(
        sobits_intball2_gnc_cpp,
        "load_octomap_points",
        lambda _path: (0.05, [-1.0, -1.0, -1.0, 4.0, 2.0, 2.0]),
    )
    obs = ObstacleMap(
        0.05, 0.18, map_file="dummy.bt",
        depth_params={
            "p_hit": 0.65, "p_miss": 0.35, "p_min": 0.12, "p_max": 0.90, "p_occ": 0.80,
            "min_range": 0.25, "max_range": 2.5, "depth_max_range_m": 2.5,
            "skip_pixel": 1, "init_unknown": True, "depth_ttl_s": 4.5, "depth_source": "gt",
        },
        static_inflation=0.18, depth_inflation=0.25,
    )

    class _DummyPlanner:
        def __init__(self, *_a, **_kw):
            pass

        def plan(self, p0, *_a, **_kw):
            p0 = np.asarray(p0, float)
            traj = SimpleNamespace(
                duration=10.0,
                sample=lambda t: (
                    p0 + np.array([0.1, 0.0, 0.0]) * float(np.clip(t, 0.0, 10.0)),
                    np.array([0.1, 0.0, 0.0]),
                    np.zeros(3),
                ),
            )
            return SimpleNamespace(trajectory=traj, duration=10.0, info={})

    monkeypatch.setattr(rlb, "_load_gcopter_planner", lambda: _DummyPlanner)
    ctx = PlanningContext(
        p0=[0.5, 0.5, 0.5], q0=[0.0, 0.0, 0.0, 1.0], p_target=[1.5, 0.5, 0.5],
        attitude_mode="face_travel",
        reference_route=np.array([[0.5, 0.5, 0.5], [1.0, 0.5, 0.5], [1.5, 0.5, 0.5]]),
        obstacle_map=obs, mass=3.216, inertia=0.02,
        wrench_envelope=(
            np.vstack([np.eye(6), -np.eye(6)]),
            np.array([0.20, 0.08, 0.08, 0.008, 0.008, 0.008] * 2, dtype=float),
        ),
        pose_fn=lambda: (np.array([0.5, 0.5, 0.5]), np.array([0.0, 0.0, 0.0, 1.0]), 1.0),
        tf_fresh_fn=lambda _s: True,
        velocity_fn=lambda: SimpleNamespace(vel=np.zeros(3), stamp=1.0),
    )
    tracker_rx, _ = rlb._build_replan_space_gcopter(
        ctx, {"safety_gatekeeper_enabled": None, "safety_progress_hard_window_s": None}
    )
    assert tracker_rx._gatekeeper.config.progress_hard_window_s == pytest.approx(60.0)
    assert tracker_rx._gatekeeper._hard_progress_tracker._route_pts is not None

    tracker_gc, _ = rlb._build_replan_local(
        "replan_gcopter",
        ctx,
        {"safety_gatekeeper_enabled": True, "safety_progress_hard_window_s": None},
        load_planner=lambda: _DummyPlanner,
        build_config=rlb._build_gcopter_config,
    )
    assert tracker_gc._gatekeeper.config.progress_hard_window_s == pytest.approx(0.0)
