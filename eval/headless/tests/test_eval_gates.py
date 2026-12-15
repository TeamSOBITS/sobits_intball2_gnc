"""Focused unit tests for Step 1 evaluation gates (A2 + Pillars 2 & 5)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import sobits_intball2_gnc_cpp as cpp

from eval.headless.adapters import create_adapter
from eval.headless.adapters.base import GAZEBO_ARCH_4V_ROUTE, build_global_route
from eval.headless.adapters.direct_force import DirectIpcAdapter, _DirectForceAdapter
import eval.headless.adapters.replan as replan_mod
from eval.headless.core.capabilities import (
    CAPABILITY_KEYS,
    format_capabilities_banner,
    get_cpp_capabilities,
)
from eval.headless.core.esdf import JemEsdf
from eval.headless.core.occupancy import MeshPerceptionState, OccupancySnapshot
from eval.headless.core.scenarios import JAXA_PAPER_GOAL, JAXA_PAPER_START, build_scenario
from eval.headless.core.defaults import load_defaults
from eval.headless.run_benchmark import build_summary_payload


def _make_snapshot(ssot, esdf, sc):
    perception = MeshPerceptionState(
        ssot=ssot,
        esdf=esdf,
        obstacles=sc.obstacles,
        perception_mode=sc.level_spec.perception_mode,
        depth_noise_std_m=0.0,
        seed=sc.seed,
    )
    q0 = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return perception.update(0.0, sc.start, q0)


def test_direct_ipc_adapter_fail_fast_when_grid_or_bounds_missing():
    ssot = load_defaults()
    esdf = JemEsdf(ssot.maps_dir)
    sc = build_scenario(ssot, pattern="none", level=1)
    adapter = DirectIpcAdapter(ssot, esdf, sc)
    adapter.global_route = np.vstack([sc.start, sc.goal])

    with pytest.raises(ValueError, match="snapshot.grid and snapshot.bounds"):
        adapter._make_planner(None)

    snap_no_grid = SimpleNamespace(grid=None, bounds=(np.zeros(3), np.ones(3)))
    with pytest.raises(ValueError, match="snapshot.grid and snapshot.bounds"):
        adapter._make_planner(snap_no_grid)  # type: ignore[arg-type]

    snap_no_bounds = SimpleNamespace(grid=np.zeros((2, 2, 2), dtype=np.uint8), bounds=None)
    with pytest.raises(ValueError, match="snapshot.grid and snapshot.bounds"):
        adapter._make_planner(snap_no_bounds)  # type: ignore[arg-type]


def test_direct_ipc_adapter_initializes_guide_and_updates_dynamic_grid():
    if not getattr(cpp, "HAS_IPC_MPC", False):
        pytest.skip("sobits_intball2_gnc_cpp built without IPC-MPC (HAS_IPC_MPC=False)")

    ssot = load_defaults()
    esdf = JemEsdf(ssot.maps_dir)
    sc = build_scenario(ssot, pattern="none", level=1)
    snap0 = _make_snapshot(ssot, esdf, sc)

    adapter = create_adapter("direct_ipc", ssot, esdf, sc)
    adapter.initialize(snap0)
    assert adapter._planner is not None
    assert adapter._planner._guide is not None

    # Verify set_obstacle_grid is invoked on dynamic updates in step()
    updated_grids = []
    orig_set_grid = adapter._planner.set_obstacle_grid

    def _spy_set_grid(grid):
        updated_grids.append(grid)
        return orig_set_grid(grid)

    adapter._planner.set_obstacle_grid = _spy_set_grid
    q0 = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    cmd = adapter.step(0.0, sc.start, np.zeros(3), q0, snap0)
    assert len(updated_grids) == 1
    assert updated_grids[0] is snap0.grid
    assert not cmd.replan_failed
    assert cmd.replanned
    assert cmd.direct_force_world is not None
    assert np.all(np.isfinite(cmd.direct_force_world))


def test_direct_force_adapter_boundary_guards_empty_seq_stale_tail_and_retry_throttle():
    ssot = load_defaults()
    esdf = JemEsdf(ssot.maps_dir)
    sc = build_scenario(ssot, pattern="none", level=1)

    class _FakePlan:
        def __init__(self, dt, a_seq, p_seq, v_seq):
            self.dt = dt
            self.a_seq = a_seq
            self.p_seq = p_seq
            self.v_seq = v_seq

    class _MockDirectPlanner:
        def __init__(self):
            self.calls = []
            self.mode = "empty"

        def solve(self, pos, vel, quat, a_prev, **kwargs):
            self.calls.append(kwargs.get("t_now"))
            if self.mode == "empty":
                return _FakePlan(0.1, np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3)))
            if self.mode == "fail":
                raise RuntimeError("osqp_infeasible")
            return _FakePlan(
                0.1,
                np.array([[0.05, 0.0, 0.0], [0.06, 0.0, 0.0]], dtype=np.float64),
                np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.2, 0.0, 0.0]], dtype=np.float64),
                np.array([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.05, 0.0, 0.0]], dtype=np.float64),
            )

    class _DummyAdapter(_DirectForceAdapter):
        def __init__(self):
            super().__init__("dummy_df", ssot, esdf, sc, solve_period_s=0.1, stale_timeout_s=0.30)
            self.mock_planner = _MockDirectPlanner()

        def _make_planner(self, snapshot=None):
            return self.mock_planner

    adapter = _DummyAdapter()
    adapter._planner = adapter._make_planner(None)
    pos = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    vel = np.zeros(3, dtype=np.float64)
    q0 = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    snap = SimpleNamespace(grid=None, bounds=None)

    # 1. Empty a_seq does not crash and marks replan_failed
    cmd0 = adapter.step(0.0, pos, vel, q0, snap)  # type: ignore[arg-type]
    assert cmd0.replan_failed is True
    assert cmd0.direct_force_world is None
    assert np.allclose(cmd0.pos_des, pos)
    assert len(adapter.mock_planner.calls) == 1

    # 2. Failed solve updates _last_solve_t so next 50 Hz tick (t=0.02) does NOT tight-loop retry
    adapter.mock_planner.mode = "fail"
    cmd_skip = adapter.step(0.02, pos, vel, q0, snap)  # type: ignore[arg-type]
    assert len(adapter.mock_planner.calls) == 1
    assert cmd_skip.replan_failed is False

    # Retry fires only after solve_period_s (0.10 s)
    cmd_retry = adapter.step(0.10, pos, vel, q0, snap)  # type: ignore[arg-type]
    assert len(adapter.mock_planner.calls) == 2
    assert cmd_retry.replan_failed is True

    # 3. Valid plan succeeds at t=0.20, then subsequent solves fail -> stale tail drops direct_force
    adapter.mock_planner.mode = "ok"
    cmd_ok = adapter.step(0.20, pos, vel, q0, snap)  # type: ignore[arg-type]
    assert cmd_ok.replanned is True
    assert cmd_ok.direct_force_world is not None
    assert np.allclose(cmd_ok.acc_des, [0.05, 0.0, 0.0])

    # Subsequent solves fail; at t=0.55 (elapsed=0.35 > stale_timeout_s=0.30 and past len(a_seq)=2),
    # adapter must NOT hold the final non-zero acceleration tail [0.06, 0, 0].
    adapter.mock_planner.mode = "fail"
    cmd_stale = adapter.step(0.55, pos, vel, q0, snap)  # type: ignore[arg-type]
    assert cmd_stale.replan_failed is True
    assert cmd_stale.direct_force_world is None
    assert np.allclose(cmd_stale.acc_des, np.zeros(3))
    assert np.allclose(cmd_stale.vel_des, np.zeros(3))


def test_runtime_faithful_profile_replan_period_shortcut_arch_and_v_ref(monkeypatch):
    from sobits_intball2_gnc.guidance.planners.common.local_plan import LocalPlan

    ssot = load_defaults()
    esdf = JemEsdf(ssot.maps_dir)
    sc = build_scenario(ssot, pattern="none", level=1)
    snap = _make_snapshot(ssot, esdf, sc)

    recorded_vels = []

    class _FakeTraj:
        duration = 5.0

        def sample(self, t_eval):
            return (
                np.array([10.9, -3.5, 5.0]),
                np.array([0.0, -0.12, 0.0]),  # distinct reference velocity v_ref
                np.zeros(3),
            )

    class _FakePlanner:
        def __init__(self, **kw):
            self.kw = kw

        def plan(self, pos, vel, static_points, depth_points, *, active=None, t_active=0.0, **extra):
            recorded_vels.append(np.asarray(vel, dtype=np.float64).copy())
            return LocalPlan(
                trajectory=_FakeTraj(),
                waypoints=np.vstack([pos, pos + np.array([0.0, -0.5, 0.0])]),
                v_tail=np.zeros(3),
                reaches_goal=False,
                reused=False,
                replan_failure=False,
                info={},
            )

    monkeypatch.setattr(replan_mod, "GcopterLocalPlanner", lambda **kw: _FakePlanner(**kw))

    # Default profile preserves existing 0.5 s period, A* route, and raw measured vel
    default_adapter = create_adapter("replan_gcopter", ssot, esdf, sc)
    assert default_adapter.replan_period_s == pytest.approx(0.5)
    assert default_adapter.route_mode == "astar"
    assert default_adapter.use_v_ref is False

    # Runtime-faithful profile enables 1.0 s period, 4-vertex shortcut arch route, and v_ref
    faithful_adapter = create_adapter(
        "replan_gcopter", ssot, esdf, sc, profile="runtime_faithful"
    )
    assert faithful_adapter.replan_period_s == pytest.approx(1.0)
    assert faithful_adapter.route_mode == "shortcut_arch"
    assert faithful_adapter.use_v_ref is True
    faithful_adapter.initialize(snap)
    assert faithful_adapter.global_route.shape == (4, 3)
    assert np.allclose(faithful_adapter.global_route, GAZEBO_ARCH_4V_ROUTE)

    q0 = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    # Initial plan at t=0.0 uses initial vel
    faithful_adapter.step(0.0, sc.start, np.array([0.0, -0.01, 0.0]), q0, snap)
    assert len(recorded_vels) == 1

    # At t=0.5 (before 1.0 s period), no replan occurs
    faithful_adapter.step(0.5, sc.start, np.array([0.5, 0.5, 0.5]), q0, snap)
    assert len(recorded_vels) == 1

    # At t=1.0, replan occurs and passes trajectory v_ref ([0, -0.12, 0]) instead of noisy measured vel
    noisy_vel = np.array([0.9, 0.8, 0.7], dtype=np.float64)
    faithful_adapter.step(1.0, sc.start, noisy_vel, q0, snap)
    assert len(recorded_vels) == 2
    assert np.allclose(recorded_vels[-1], [0.0, -0.12, 0.0])

    # Verify build_global_route shortcut_arch directly
    arch = build_global_route(JAXA_PAPER_START, JAXA_PAPER_GOAL, snap, route_mode="shortcut_arch")
    assert arch.shape == (4, 3)


def test_cpp_capabilities_helper_real_and_mocked():
    # Real loaded sobits_intball2_gnc_cpp module
    caps_real = get_cpp_capabilities()
    assert tuple(caps_real.keys()) == CAPABILITY_KEYS
    assert set(caps_real.keys()) == {"HAS_OMPL", "HAS_OSQP", "HAS_IPC_MPC"}
    assert caps_real["HAS_OSQP"] is bool(getattr(cpp, "HAS_OSQP", False))
    assert caps_real["HAS_IPC_MPC"] is bool(getattr(cpp, "HAS_IPC_MPC", False))
    assert caps_real["HAS_OMPL"] is bool(getattr(cpp, "HAS_OMPL", False))

    banner = format_capabilities_banner(caps_real)
    assert "HAS_OMPL=" in banner
    assert "HAS_OSQP=" in banner
    assert "HAS_IPC_MPC=" in banner

    # Mocked unavailable OSQP/IPC/OMPL
    fake_unavailable = SimpleNamespace(HAS_OMPL=False, HAS_OSQP=False, HAS_IPC_MPC=False)
    caps_unavail = get_cpp_capabilities(fake_unavailable)
    assert caps_unavail == {"HAS_OMPL": False, "HAS_OSQP": False, "HAS_IPC_MPC": False}

    # Mocked available OSQP/IPC/OMPL
    fake_avail = SimpleNamespace(HAS_OMPL=True, HAS_OSQP=True, HAS_IPC_MPC=True)
    caps_avail = get_cpp_capabilities(fake_avail)
    assert caps_avail == {"HAS_OMPL": True, "HAS_OSQP": True, "HAS_IPC_MPC": True}


def test_summary_payload_detects_method_mismatch_and_tracks_replan_failed():
    caps = {"HAS_OMPL": False, "HAS_OSQP": True, "HAS_IPC_MPC": True}

    # Missing 1 of 2 requested methods must NOT silently pass as 100%
    mismatch = build_summary_payload(
        [{"method": "replan_gcopter", "success": True, "replan_failed": 0}],
        requested_methods=["replan_gcopter", "direct_ipc"],
        requested_trial_count=2,
        capabilities=caps,
        profile="runtime_faithful",
    )
    meta = mismatch["metadata"]
    assert meta["capabilities"] == caps
    assert meta["profile"] == "runtime_faithful"
    assert meta["method_count_match"] is False
    assert meta["missing_methods"] == ["direct_ipc"]
    assert meta["success_rate"] == pytest.approx(0.5)
    assert meta["all_passed"] is False

    # All requested methods ran and succeeded, but replan_failed > 0 -> all_passed is False
    with_replan_fail = build_summary_payload(
        [
            {"method": "replan_gcopter", "success": True, "replan_failed": 0},
            {"method": "direct_ipc", "success": True, "replan_failed": 3},
        ],
        requested_methods=["replan_gcopter", "direct_ipc"],
        requested_trial_count=2,
        capabilities=caps,
    )
    assert with_replan_fail["metadata"]["method_count_match"] is True
    assert with_replan_fail["metadata"]["replan_failed_total"] == 3
    assert with_replan_fail["metadata"]["replan_failed_by_method"]["direct_ipc"] == 3
    assert with_replan_fail["metadata"]["all_passed"] is False

    # Clean 100% pass
    clean = build_summary_payload(
        [
            {"method": "replan_gcopter", "success": True, "replan_failed": 0},
            {"method": "direct_ipc", "success": True, "replan_failed": 0},
        ],
        requested_methods=["replan_gcopter", "direct_ipc"],
        requested_trial_count=2,
        capabilities=caps,
    )
    assert clean["metadata"]["method_count_match"] is True
    assert clean["metadata"]["all_passed"] is True
    assert clean["metadata"]["success_rate"] == pytest.approx(1.0)


def test_headless_eval_exception_policy_catches_local_plan_and_value_error_reraises_type_and_attr():
    from sobits_intball2_gnc.guidance.planners.common.local_plan import LocalPlanError

    ssot = load_defaults()
    esdf = JemEsdf(ssot.maps_dir)
    sc = build_scenario(ssot, pattern="none", level=1)
    snap = SimpleNamespace(grid=None, bounds=None, static_points=np.zeros((0, 3)), depth_points=np.zeros((0, 3)))
    pos = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    vel = np.zeros(3, dtype=np.float64)
    q0 = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)

    class _ExcDirectAdapter(_DirectForceAdapter):
        def __init__(self, exc_to_raise):
            super().__init__("exc_df", ssot, esdf, sc, solve_period_s=0.1)
            self._planner = SimpleNamespace(solve=lambda *a, **k: (_ for _ in ()).throw(exc_to_raise))

        def _make_planner(self, snapshot=None):
            return self._planner

    class _ExcReplanAdapter(replan_mod._LocalPlanReplanAdapter):
        def __init__(self, exc_to_raise):
            super().__init__("exc_rp", ssot, esdf, sc, replan_period_s=0.1)
            self._planner = SimpleNamespace(plan=lambda *a, **k: (_ for _ in ()).throw(exc_to_raise))

        def _make_planner(self, snapshot):
            return self._planner

    for adapter_cls in (_ExcDirectAdapter, _ExcReplanAdapter):
        # LocalPlanError and ValueError (pybind11 std::invalid_argument / std::domain_error)
        # must be caught as replan_failed=True.
        for handled_exc in (LocalPlanError("infeasible"), ValueError("cpp invalid_argument")):
            cmd = adapter_cls(handled_exc).step(0.0, pos, vel, q0, snap)  # type: ignore[arg-type]
            assert cmd.replan_failed is True

        # Genuine Python programming errors (TypeError, AttributeError) must still propagate.
        for bug_exc in (TypeError("wrong kwarg"), AttributeError("missing attr")):
            with pytest.raises(type(bug_exc)):
                adapter_cls(bug_exc).step(0.0, pos, vel, q0, snap)  # type: ignore[arg-type]


def test_direct_ipc_adapter_densifies_global_route_to_025m():
    if not getattr(cpp, "HAS_IPC_MPC", False):
        pytest.skip("sobits_intball2_gnc_cpp built without IPC-MPC (HAS_IPC_MPC=False)")

    ssot = load_defaults()
    esdf = JemEsdf(ssot.maps_dir)
    sc = build_scenario(ssot, pattern="none", level=1)
    snap = _make_snapshot(ssot, esdf, sc)

    adapter = create_adapter("direct_ipc", ssot, esdf, sc, profile="runtime_faithful")
    adapter.initialize(snap)
    assert adapter.global_route.shape == (4, 3)
    route_pts = adapter._planner._route_pts
    assert route_pts is not None
    assert len(route_pts) > len(adapter.global_route)
    seg_lens = np.linalg.norm(np.diff(route_pts, axis=0), axis=1)
    assert float(np.max(seg_lens)) <= 0.25 + 1e-6


def test_create_adapter_rejects_non_default_profile_when_factory_cannot_accept_it(monkeypatch):
    from eval.headless.adapters import base as adapters_base

    ssot = load_defaults()
    esdf = JemEsdf(ssot.maps_dir)
    sc = build_scenario(ssot, pattern="none", level=1)

    def _legacy_factory(s, e, scen):
        return SimpleNamespace(name="legacy", profile="default")

    monkeypatch.setitem(adapters_base.ADAPTER_REGISTRY, "_test_legacy_no_profile", _legacy_factory)

    # Default profile succeeds cleanly
    obj = create_adapter("_test_legacy_no_profile", ssot, esdf, sc, profile="default")
    assert obj.name == "legacy"

    # Non-default profile raises ValueError instead of silently dropping profile
    with pytest.raises(ValueError, match="does not accept eval profile"):
        create_adapter("_test_legacy_no_profile", ssot, esdf, sc, profile="runtime_faithful")
