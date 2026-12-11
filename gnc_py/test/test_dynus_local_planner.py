"""Unit tests for DynamicCloudTracker, DynusTrajectory, and DynusLocalPlanner."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import sobits_intball2_gnc_cpp as gnc_cpp
from sobits_intball2_gnc.guidance.executor.planning_context import PlanningContext
from sobits_intball2_gnc.guidance.executor.tracker_builder import (
    TrackerBuilder,
    TrajectoryBuildError,
)
from sobits_intball2_gnc.guidance.planners.dynus import (
    DynamicCloudTracker,
    DynusConfig,
    DynusLocalPlanner,
    DynusTrajectory,
    has_dynus,
)
from sobits_intball2_gnc.guidance.planners.dynus import dynus_local_planner as dlp_mod
from sobits_intball2_gnc.guidance.trajectory_tracking.replan_trajectory_tracker import (
    ReplanTrajectoryTracker,
)


def _box_wrench_envelope(f_max=(0.181, 0.0996, 0.122), safety=0.70):
    F = np.zeros((6, 6), dtype=float)
    g = np.zeros(6, dtype=float)
    for ax in range(3):
        F[2 * ax, ax] = 1.0
        g[2 * ax] = float(f_max[ax]) * float(safety)
        F[2 * ax + 1, ax] = -1.0
        g[2 * ax + 1] = float(f_max[ax]) * float(safety)
    return F, g


def _make_grid():
    grid = gnc_cpp.OccupancyGrid(0.05, 0.20)
    return grid, (np.array([-1.0, -1.0, -1.0]), np.array([4.0, 2.0, 2.0]))


def _make_cluster(center, offsets=((0.0, 0.0, 0.0), (0.04, 0.0, 0.0), (0.0, 0.04, 0.0), (0.0, 0.0, 0.04))):
    c = np.asarray(center, dtype=float)
    return np.array([c + np.asarray(o, dtype=float) for o in offsets], dtype=float)


def test_dynamic_cloud_tracker_clusters_velocity_and_sweep():
    tracker = DynamicCloudTracker(vel_ema_alpha=0.5, max_uncertainty_m=0.10)
    pts0 = _make_cluster([1.0, 0.0, 0.0])
    tracks0 = tracker.update(pts0, t_now=0.0)
    assert len(tracks0) == 1
    assert np.allclose(tracks0[0].vel, 0.0)
    # Stationary cluster produces no sweep points.
    sweep0, unc0 = tracker.predict_sweep_points(0.0, 2.0)
    assert sweep0.shape == (0, 3) and unc0 == 0.0

    # Duplicate timestamp must not decay/modify velocity.
    tracks_dup = tracker.update(pts0, t_now=0.0)
    assert len(tracks_dup) == 1 and tracks_dup[0].track_id == tracks0[0].track_id

    # Move cluster by +0.2 m along y in 1.0 s -> raw vel = 0.2 m/s, EMA = 0.1 m/s.
    pts1 = _make_cluster([1.0, 0.2, 0.0])
    tracks1 = tracker.update(pts1, t_now=1.0)
    assert len(tracks1) == 1
    assert tracks1[0].track_id == tracks0[0].track_id
    assert tracks1[0].vel[1] == pytest.approx(0.10, abs=1e-3)
    assert tracker.cluster_centers().shape == (1, 3)

    sweep1, unc1 = tracker.predict_sweep_points(0.0, 2.0, n_steps=3)
    assert sweep1.shape[0] >= 3 and sweep1.shape[1] == 3
    assert 0.0 < unc1 <= 0.10

    tracker.reset()
    assert tracker.tracks == []
    assert tracker.cluster_centers().shape == (0, 3)


def test_dynus_trajectory_sample_slice_and_quat():
    cps = np.array(
        [[[0.0, 0.0, 0.0], [1.0 / 3.0, 0.0, 0.0], [2.0 / 3.0, 0.0, 0.0], [1.0, 0.0, 0.0]]],
        dtype=float,
    )
    q0 = np.array([0.0, 0.0, 0.0, 1.0])
    q1 = Rotation.from_euler("z", np.pi / 2.0).as_quat()
    traj = DynusTrajectory(cps, [2.0], quat_times=np.array([0.0, 2.0]), quats=np.array([q0, q1]))
    assert traj.duration == pytest.approx(2.0)
    p_mid, v_mid, a_mid = traj.sample(1.0)
    assert np.allclose(p_mid, [0.5, 0.0, 0.0], atol=1e-9)
    assert np.allclose(v_mid, [0.5, 0.0, 0.0], atol=1e-9)
    assert np.allclose(a_mid, [0.0, 0.0, 0.0], atol=1e-9)

    q_mid = traj.sample_quat(1.0)
    q_expected = Rotation.from_euler("z", np.pi / 4.0).as_quat()
    assert abs(float(np.dot(q_mid, q_expected))) == pytest.approx(1.0, abs=1e-6)

    sliced = traj.slice_from(0.5)
    assert sliced.duration == pytest.approx(1.5)
    ps, vs, _ = sliced.sample(0.5)
    assert np.allclose(ps, p_mid, atol=1e-9)
    assert np.allclose(vs, v_mid, atol=1e-9)
    assert abs(float(np.dot(sliced.sample_quat(0.5), q_mid))) == pytest.approx(1.0, abs=1e-6)


def test_has_dynus_matches_cpp_flag():
    assert has_dynus() is bool(getattr(gnc_cpp, "HAS_DYNUS", False))


def test_dynus_graceful_handling_when_has_dynus_false(monkeypatch):
    monkeypatch.setattr(dlp_mod, "_cpp", SimpleNamespace(HAS_DYNUS=False))
    assert not dlp_mod.has_dynus()
    grid, bounds = _make_grid()
    route = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]], dtype=float)
    with pytest.raises(ImportError, match="without OSQP"):
        DynusLocalPlanner(route, grid, bounds, _box_wrench_envelope(), mass=3.216, inertia=0.0136)

    # TrackerBuilder also surfaces a clean TrajectoryBuildError when HAS_DYNUS is False.
    monkeypatch.setattr(gnc_cpp, "HAS_DYNUS", False, raising=False)
    builder = TrackerBuilder(None, None, None, 0.15, 0.05, 0.3, None, 3.216, 0.0136)
    ctx = PlanningContext(
        p0=np.zeros(3),
        q0=np.array([0.0, 0.0, 0.0, 1.0]),
        p_target=np.array([2.0, 0.0, 0.0]),
        reference_route=[np.zeros(3), np.array([2.0, 0.0, 0.0])],
        obstacle_map=SimpleNamespace(uses_depth=True, grid=grid, depth_bounds=bounds, inflation=0.20),
        wrench_envelope=_box_wrench_envelope(),
        mass=3.216,
        inertia=0.0136,
        attitude_mode="face_travel",
    )
    with pytest.raises(TrajectoryBuildError, match="C\\+\\+ bindings|without OSQP"):
        builder.build_from_context("replan_dynus", ctx, {})


@pytest.mark.skipif(not has_dynus(), reason="Built without OSQP")
def test_dynus_wrench_force_space_and_no_double_scaling():
    grid, bounds = _make_grid()
    route = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=float)
    mass = 3.216
    env_070 = _box_wrench_envelope(safety=0.70)
    planner = DynusLocalPlanner(route, grid, bounds, env_070, mass=mass, inertia=0.0136, v_max=0.15)
    H_force, h_env = planner._envelope_world_force(np.array([1.0, 0.0, 0.0]))
    # Force-space (NOT multiplied by mass) and NOT double-scaled by 0.70.
    assert np.allclose(H_force[0], [1.0, 0.0, 0.0], atol=1e-12)
    assert h_env[0] == pytest.approx(0.181 * 0.70, rel=1e-6)
    assert h_env[2] == pytest.approx(0.0996 * 0.70, rel=1e-6)

    # Passing an unscaled envelope with input_envelope_safety=1.0 scales it to 0.70.
    env_100 = _box_wrench_envelope(safety=1.0)
    planner_unscaled = DynusLocalPlanner(
        route,
        grid,
        bounds,
        env_100,
        mass=mass,
        inertia=0.0136,
        v_max=0.15,
        config=DynusConfig(envelope_safety=0.70, input_envelope_safety=1.0),
    )
    _, h_env2 = planner_unscaled._envelope_world_force(np.array([1.0, 0.0, 0.0]))
    assert np.allclose(h_env2, h_env, rtol=1e-6)


@pytest.mark.skipif(not has_dynus(), reason="Built without OSQP")
def test_dynus_plans_face_travel_reuses_tail_and_tracks_t_now():
    grid, bounds = _make_grid()
    route = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]], dtype=float)
    planner = DynusLocalPlanner(
        route, grid, bounds, _box_wrench_envelope(safety=0.70), mass=3.216, inertia=0.0136, v_max=0.15
    )
    static_pts = np.zeros((0, 3), dtype=float)
    depth0 = _make_cluster([1.2, 0.6, 0.0])

    plan = planner.plan(np.zeros(3), np.zeros(3), static_pts, depth0, t_now=0.0)
    assert not plan.reused
    assert not plan.replan_failure
    assert plan.reaches_goal
    assert callable(plan.sample_quat)
    assert plan.trajectory.duration > 0.5
    p0, v0, _ = plan.trajectory.sample(0.0)
    pf, vf, _ = plan.trajectory.sample(plan.trajectory.duration)
    assert np.allclose(p0, [0.0, 0.0, 0.0], atol=1e-2)
    assert np.allclose(pf, [1.5, 0.0, 0.0], atol=5e-2)
    assert np.linalg.norm(v0) < 1e-2
    assert np.linalg.norm(vf) < 3e-2
    q_mid = plan.sample_quat(0.5 * plan.trajectory.duration)
    assert q_mid.shape == (4,) and np.linalg.norm(q_mid) == pytest.approx(1.0, abs=1e-6)

    # Next cycle reuses the tail and updates DynamicCloudTracker with t_now=1.0.
    p1, v1, _ = plan.trajectory.sample(1.0)
    depth1 = _make_cluster([1.2, 0.75, 0.0])
    plan2 = planner.plan(p1, v1, static_pts, depth1, active=plan, t_active=1.0, t_now=1.0)
    assert plan2.reused
    assert not plan2.replan_failure
    assert callable(plan2.sample_quat)
    assert len(planner.tracker.tracks) == 1
    assert planner.tracker.tracks[0].vel[1] > 0.05


@pytest.mark.skipif(not has_dynus(), reason="Built without OSQP")
def test_dynus_look_at_mode_points_camera_toward_target_via_tracker():
    grid, bounds = _make_grid()
    route = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]], dtype=float)
    target_pt = np.array([1.0, 1.5, 0.0], dtype=float)
    planner = DynusLocalPlanner(
        route,
        grid,
        bounds,
        _box_wrench_envelope(safety=0.70),
        mass=3.216,
        inertia=0.0136,
        v_max=0.15,
        attitude_mode="look_at",
        look_at_target_fn=lambda: target_pt.copy(),
    )

    class _FakeMap:
        static_points = np.zeros((0, 3), dtype=float)
        sensor_fresh_fn = None

        @staticmethod
        def depth_occupied_cells():
            return []

    pose_pos = np.zeros(3)
    tracker = ReplanTrajectoryTracker(
        pose_pos,
        np.array([1.5, 0.0, 0.0]),
        pose_fn=lambda: (pose_pos, np.array([0.0, 0.0, 0.0, 1.0]), 0.0),
        tf_fresh_fn=lambda _stamp: True,
        q0=np.array([0.0, 0.0, 0.0, 1.0]),
        planner=planner,
        obstacle_map=_FakeMap(),
        replan_period=1.0,
        async_replan=False,
    )
    p, _v, _a, q = tracker.sample(0.5)
    body_x_world = Rotation.from_quat(q).as_matrix()[:, 0]
    los = target_pt - p
    los_unit = los / np.linalg.norm(los)
    # Body +x axis should point toward the look_at target (not strictly along +x travel).
    assert float(np.dot(body_x_world, los_unit)) > 0.90
def test_dynamic_cloud_tracker_ignores_non_finite_points():
    tracker = DynamicCloudTracker(cluster_cell_m=0.25, min_cluster_pts=3)
    valid = _make_cluster([1.0, 0.5, 0.0])
    bad = np.array([[np.nan, 0.0, 0.0], [np.inf, -np.inf, 1.0]], dtype=float)
    mixed = np.vstack([bad, valid])
    tracks = tracker.update(mixed, t_now=0.0)
    assert len(tracks) == 1
    assert np.all(np.isfinite(tracks[0].pos))
    # Pure non-finite input yields empty tracks cleanly.
    assert tracker.update(bad, t_now=1.0) == []


@pytest.mark.skipif(not has_dynus(), reason="Built without OSQP")
def test_dynus_plan_rejects_non_finite_state():
    grid, bounds = _make_grid()
    route = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]], dtype=float)
    planner = DynusLocalPlanner(
        route,
        grid,
        bounds,
        _box_wrench_envelope(safety=0.70),
        mass=3.216,
        inertia=0.0136,
        v_max=0.15,
    )
    empty = np.zeros((0, 3), dtype=float)
    with pytest.raises(ValueError, match="p0"):
        planner.plan([np.nan, 0.0, 0.0], [0.0, 0.0, 0.0], empty, empty)
    with pytest.raises(ValueError, match="v0"):
        planner.plan([0.0, 0.0, 0.0], [0.0, np.inf, 0.0], empty, empty)


@pytest.mark.skipif(not has_dynus(), reason="Built without OSQP")
@pytest.mark.parametrize("mode", ["look_at", "face_travel"])
def test_dynus_first_attitude_keeps_the_start_roll(mode):
    """From an inverted start (roll 179 deg) the first reference must not flip to roll ~0."""
    grid, bounds = _make_grid()
    route = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]], dtype=float)
    q_inverted = Rotation.from_euler("xyz", [179.0, 0.0, 0.0], degrees=True).as_quat()
    target_pt = np.array([1.0, 1.5, 0.0], dtype=float)
    planner = DynusLocalPlanner(
        route, grid, bounds, _box_wrench_envelope(safety=0.70), mass=3.216, inertia=0.0136,
        v_max=0.15, attitude_mode=mode,
        look_at_target_fn=(lambda: target_pt.copy()) if mode == "look_at" else None,
        initial_quat=q_inverted,
    )
    empty = np.zeros((0, 3), dtype=float)
    plan = planner.plan(np.zeros(3), np.zeros(3), empty, empty)
    q_first = plan.trajectory.sample_quat(0.0)
    # Relative rotation to the start attitude: a roll flip would be ~165 deg.
    rel = Rotation.from_quat(q_inverted).inv() * Rotation.from_quat(q_first)
    assert np.degrees(rel.magnitude()) < 60.0


@pytest.mark.skipif(not has_dynus(), reason="Built without OSQP")
def test_dynus_counts_corridor_fallbacks(monkeypatch):
    import sobits_intball2_gnc.guidance.planners.dynus.dynus_local_planner as mod

    grid, bounds = _make_grid()
    route = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]], dtype=float)
    planner = DynusLocalPlanner(
        route, grid, bounds, _box_wrench_envelope(safety=0.70), mass=3.216, inertia=0.0136,
        v_max=0.15,
    )
    empty = np.zeros((0, 3), dtype=float)
    plan = planner.plan(np.zeros(3), np.zeros(3), empty, empty)
    assert plan.info["corridor_fallbacks"] == 0
    assert planner.n_sfc_builds >= 1

    # Force build_corridor_planes to fail: every segment falls back and is reported.
    real = mod._cpp.build_corridor_planes
    monkeypatch.setattr(mod._cpp, "build_corridor_planes", lambda *a, **k: (False, "forced", [], 0, 0))
    planner2 = DynusLocalPlanner(
        route, grid, bounds, _box_wrench_envelope(safety=0.70), mass=3.216, inertia=0.0136,
        v_max=0.15,
    )
    warnings = []

    class _Logger:
        def warning(self, msg, *args):
            warnings.append(msg % args)

    monkeypatch.setattr(mod, "_LOG", _Logger())
    plan2 = planner2.plan(np.zeros(3), np.zeros(3), empty, empty)
    assert plan2.info["corridor_fallbacks"] >= 1
    assert plan2.info["corridor_fallbacks_total"] >= plan2.info["corridor_fallbacks"]
    assert len(warnings) == 1 and "corridor build failed" in warnings[0]  # rate limited
    monkeypatch.setattr(mod._cpp, "build_corridor_planes", real)


@pytest.mark.skipif(not has_dynus(), reason="Built without OSQP")
def test_dynus_records_why_the_primary_plan_failed(monkeypatch):
    import sobits_intball2_gnc.guidance.planners.dynus.dynus_local_planner as mod

    grid, bounds = _make_grid()
    route = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]], dtype=float)
    planner = DynusLocalPlanner(
        route, grid, bounds, _box_wrench_envelope(safety=0.70), mass=3.216, inertia=0.0136,
        v_max=0.15,
    )
    logged = []

    class _Logger:
        def warning(self, msg, *args):
            logged.append(msg % args)

    monkeypatch.setattr(mod, "_LOG", _Logger())
    monkeypatch.setattr(
        mod._cpp,
        "solve_dynus_traj",
        lambda *a, **k: (False, "primal infeasible", 1.0, None, None, None, None, None),
    )
    empty = np.zeros((0, 3), dtype=float)
    plan = planner.plan(np.zeros(3), np.zeros(3), empty, empty)
    assert plan.replan_failure
    assert "primal infeasible" in plan.info["primary_failure"]
    assert planner.n_primary_failures >= 1
    assert len(logged) == 1 and "primary plan failed" in logged[0]  # rate limited
