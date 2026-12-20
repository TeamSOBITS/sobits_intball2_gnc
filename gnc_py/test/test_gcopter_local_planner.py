"""Unit tests for GcopterTrajectory and GcopterLocalPlanner."""

import numpy as np
import pytest
from scipy.spatial import cKDTree

from sobits_intball2_gnc.control.allocators.thrust_allocator import ThrustAllocator
from sobits_intball2_gnc.common.dynamics.wrench_envelope import (
    wrench_envelope_halfspaces,
    wrench_usage,
)
from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_trajectory import GcopterTrajectory
from sobits_intball2_gnc.guidance.search.reference_route import densify


def _reference_sample_coeffs(coeffs, times, dt=0.02):
    duration = float(np.sum(times))
    t = np.arange(0.0, duration, dt)
    if len(t) == 0 or duration - t[-1] > 1e-9:
        t = np.append(t, duration)
    else:
        t[-1] = duration
    cum = np.concatenate(([0.0], np.cumsum(times)))
    idx = np.clip(np.searchsorted(cum, t, side="right") - 1, 0, len(times) - 1)
    tau = t - cum[idx]
    cf = coeffs[idx]
    pw = np.stack([np.ones_like(tau), tau, tau ** 2, tau ** 3, tau ** 4, tau ** 5], axis=1)
    pos = np.einsum("nk,njk->nj", pw, cf)
    vel = np.einsum(
        "nk,njk->nj",
        np.stack(
            [np.zeros_like(tau), np.ones_like(tau), 2 * tau, 3 * tau ** 2, 4 * tau ** 3, 5 * tau ** 4],
            axis=1,
        ),
        cf,
    )
    acc = np.einsum(
        "nk,njk->nj",
        np.stack(
            [np.zeros_like(tau), np.zeros_like(tau), 2 * np.ones_like(tau), 6 * tau, 12 * tau ** 2, 20 * tau ** 3],
            axis=1,
        ),
        cf,
    )
    return t, pos, vel, acc


def test_gcopter_trajectory_matches_reference_sample_coeffs():
    rng = np.random.default_rng(42)
    coeffs = rng.normal(scale=0.1, size=(2, 3, 6))
    durations = np.array([1.2, 0.8], dtype=float)
    traj = GcopterTrajectory(coeffs, durations)

    assert traj.duration == pytest.approx(2.0)

    t, ref_pos, ref_vel, ref_acc = _reference_sample_coeffs(coeffs, durations, dt=0.05)
    pos, vel, acc = traj.sample_many(t)
    np.testing.assert_allclose(pos, ref_pos, atol=1e-12)
    np.testing.assert_allclose(vel, ref_vel, atol=1e-12)
    np.testing.assert_allclose(acc, ref_acc, atol=1e-12)

    for k, ti in enumerate(t):
        p_k, v_k, a_k = traj.sample(float(ti))
        np.testing.assert_allclose(p_k, ref_pos[k], atol=1e-12)
        np.testing.assert_allclose(v_k, ref_vel[k], atol=1e-12)
        np.testing.assert_allclose(a_k, ref_acc[k], atol=1e-12)

    # Clamping outside [0, duration]
    p_lo, v_lo, a_lo = traj.sample(-0.5)
    p_0, v_0, a_0 = traj.sample(0.0)
    np.testing.assert_allclose(p_lo, p_0, atol=1e-12)
    np.testing.assert_allclose(v_lo, v_0, atol=1e-12)
    np.testing.assert_allclose(a_lo, a_0, atol=1e-12)

    p_hi, v_hi, a_hi = traj.sample(5.0)
    p_end, v_end, a_end = traj.sample(traj.duration)
    np.testing.assert_allclose(p_hi, p_end, atol=1e-12)
    np.testing.assert_allclose(v_hi, v_end, atol=1e-12)
    np.testing.assert_allclose(a_hi, a_end, atol=1e-12)

    # Jerk evaluation in segment 1 (tau = 0.35 at t = 1.55)
    tau = 0.35
    c1 = coeffs[1]
    want_jrk = 6.0 * c1[:, 3] + 24.0 * c1[:, 4] * tau + 60.0 * c1[:, 5] * (tau ** 2)
    np.testing.assert_allclose(traj.sample_jerk(1.55), want_jrk, atol=1e-12)
    np.testing.assert_allclose(traj.sample_jerk(-1.0), 6.0 * coeffs[0, :, 3], atol=1e-12)

    # Vectorized sample_jerk_many matches scalar sample_jerk at every timestamp
    jrk_many = traj.sample_jerk_many(t)
    assert jrk_many.shape == (len(t), 3)
    for k, ti in enumerate(t):
        np.testing.assert_allclose(jrk_many[k], traj.sample_jerk(float(ti)), atol=1e-12)


def _require_gcopter_cpp():
    cpp = pytest.importorskip("sobits_intball2_gnc_cpp")
    if not hasattr(cpp, "solve_gcopter_minco_stage") or not hasattr(cpp, "build_corridor_planes"):
        pytest.skip("gcopter_minco C++ bindings are not built yet")
    return cpp


def _make_wrench_envelope():
    alloc = ThrustAllocator()
    return wrench_envelope_halfspaces(alloc.A, alloc.fj_max, safety_margin=0.7)


def _make_planner(cpp, route_pts, bounds, grid, config=None):
    from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_local_planner import (
        GcopterLocalPlanner,
    )

    return GcopterLocalPlanner(
        route=densify(route_pts, 0.25),
        grid=grid,
        bounds=bounds,
        wrench_envelope=_make_wrench_envelope(),
        mass=3.216,
        inertia=0.0136,
        v_max=0.15,
        depth_inflation=0.2,
        config=config,
    )


def test_free_space_straight_route_succeeds_and_respects_boundary_and_vmax():
    cpp = _require_gcopter_cpp()
    bounds = ([-0.5, -1.5, -1.0], [2.5, 1.5, 1.0])
    grid = cpp.OccupancyGrid(0.05, 0.2)
    planner = _make_planner(cpp, [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], bounds, grid)

    p0 = np.array([0.0, 0.0, 0.0])
    v0 = np.array([0.05, 0.0, 0.0])
    empty = np.zeros((0, 3), dtype=float)

    plan = planner.plan(p0, v0, empty, empty)

    assert not plan.reused
    assert not plan.replan_failure
    assert plan.reaches_goal
    assert plan.info["sfc_backend"] == "box"

    p_start, v_start, _ = plan.trajectory.sample(0.0)
    np.testing.assert_allclose(p_start, p0, atol=1e-6)
    np.testing.assert_allclose(v_start, v0, atol=1e-6)

    t_grid = np.linspace(0.0, plan.trajectory.duration, 200)
    pos, vel, _ = plan.trajectory.sample_many(t_grid)
    assert float(np.linalg.norm(vel, axis=1).max()) <= 0.15 + 2e-3
    np.testing.assert_allclose(pos[-1], [2.0, 0.0, 0.0], atol=1e-3)


def test_static_box_obstacle_maintains_clearance():
    cpp = _require_gcopter_cpp()
    bounds = ([-0.5, -1.5, -1.0], [3.0, 1.5, 1.0])
    res = 0.05
    grid = cpp.OccupancyGrid(res, 0.2)
    box_center = np.array([1.25, 0.0, 0.0])
    box_half = np.array([0.2, 0.2, 0.5])
    grid.add_box(list(box_center), list(box_half))

    xs = np.arange(box_center[0] - box_half[0], box_center[0] + box_half[0] + 1e-9, res)
    ys = np.arange(box_center[1] - box_half[1], box_center[1] + box_half[1] + 1e-9, res)
    zs = np.arange(box_center[2] - box_half[2], box_center[2] + box_half[2] + 1e-9, res)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    static_points = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

    planner = _make_planner(cpp, [[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]], bounds, grid)
    empty_depth = np.zeros((0, 3), dtype=float)

    plan = planner.plan(np.zeros(3), np.zeros(3), static_points, empty_depth)

    assert not plan.replan_failure
    t_grid = np.linspace(0.0, plan.trajectory.duration, 200)
    pos, _, _ = plan.trajectory.sample_many(t_grid)
    dist, _ = cKDTree(static_points).query(pos)
    clearance = float(np.min(dist)) - 0.5 * res
    assert clearance >= planner.config.wall_inflation_m - 0.02 - 1e-6


@pytest.mark.parametrize("sfc_backend", ["firi", "emvp", "box"])
def test_gcopter_config_sfc_backend_default_and_selectable(sfc_backend: str):
    """GC-01: GcopterConfig defaults to 'box', validates backend, and supports box/emvp/firi."""
    cpp = _require_gcopter_cpp()
    from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_local_planner import (
        GcopterConfig,
    )

    assert GcopterConfig().sfc_backend == "box"
    with pytest.raises(ValueError, match="sfc_backend"):
        GcopterConfig(sfc_backend="unknown")

    bounds = ([-0.5, -1.5, -1.0], [2.5, 1.5, 1.0])
    grid = cpp.OccupancyGrid(0.05, 0.2)
    planner = _make_planner(
        cpp,
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        bounds,
        grid,
        config=GcopterConfig(sfc_backend=sfc_backend),
    )
    empty = np.zeros((0, 3), dtype=float)
    plan = planner.plan(np.zeros(3), np.zeros(3), empty, empty)
    assert not plan.replan_failure
    assert plan.info["sfc_backend"] == sfc_backend


def test_active_plan_reuses_tail_when_valid():
    cpp = _require_gcopter_cpp()
    bounds = ([-0.5, -1.5, -1.0], [2.5, 1.5, 1.0])
    grid = cpp.OccupancyGrid(0.05, 0.2)
    planner = _make_planner(cpp, [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], bounds, grid)
    empty = np.zeros((0, 3), dtype=float)

    plan1 = planner.plan(np.zeros(3), np.zeros(3), empty, empty)
    t_active = 0.5
    p1, v1, _ = plan1.trajectory.sample(t_active)

    plan2 = planner.plan(p1, v1, empty, empty, active=plan1, t_active=t_active)

    assert plan2.reused is True
    assert plan2.replan_failure is False
    assert plan2.info["mode"] == "reuse"
    assert plan2.trajectory.duration == pytest.approx(plan1.trajectory.duration - t_active)

    p2_0, v2_0, a2_0 = plan2.trajectory.sample(0.0)
    p1_t, v1_t, a1_t = plan1.trajectory.sample(t_active)
    np.testing.assert_allclose(p2_0, p1_t, atol=1e-12)
    np.testing.assert_allclose(v2_0, v1_t, atol=1e-12)
    np.testing.assert_allclose(a2_0, a1_t, atol=1e-12)


def _face_travel_wrench6_loop(mass, inertia, vel, acc, jrk, v_eps=0.05):
    """Per-sample reference, written like minco_utils.hpp computeFaceTravelWrench6."""
    w6 = np.zeros((len(vel), 6))
    for i in range(len(vel)):
        v, a, j = vel[i], acc[i], jrk[i]
        v2 = float(v @ v)
        vr2 = v2 + v_eps * v_eps
        ex = v / np.sqrt(v2) if v2 > 1e-12 else np.array([1.0, 0.0, 0.0])
        up = np.array([0.0, 0.0, 1.0]) if abs(ex[2]) <= 0.99 else np.array([0.0, 1.0, 0.0])
        ey = np.cross(up, ex)
        ey /= np.linalg.norm(ey)
        ez = np.cross(ex, ey)
        R = np.column_stack([ex, ey, ez])
        w6[i, :3] = mass * (R.T @ a)
        alpha_w = np.cross(v, j) / vr2 - (2.0 * float(v @ a) / vr2 ** 2) * np.cross(v, a)
        w6[i, 3:] = inertia * (R.T @ alpha_w)
    return w6


def test_face_travel_wrench6_matches_per_sample_reference():
    pytest.importorskip("sobits_intball2_gnc_cpp")
    from types import SimpleNamespace

    from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_local_planner import (
        GcopterLocalPlanner,
    )

    rng = np.random.default_rng(0)
    vel = rng.normal(size=(200, 3)) * 0.1
    vel[:5] = 0.0  # at rest: ex falls back to +x
    vel[5:10] = [0.0, 0.0, 0.2]  # vertical: up falls back to +y
    acc = rng.normal(size=(200, 3)) * 0.02
    jrk = rng.normal(size=(200, 3)) * 0.01
    owner = SimpleNamespace(mass=3.216, inertia=0.0136)
    np.testing.assert_allclose(
        GcopterLocalPlanner._face_travel_wrench6(owner, vel, acc, jrk),
        _face_travel_wrench6_loop(3.216, 0.0136, vel, acc, jrk), atol=1e-12)


def test_dense_check_aligns_vel_acc_and_jerk_timestamps(monkeypatch):
    """GC-M1: _dense_check must evaluate vel, acc, and jrk on the exact same timestamp grid."""
    cpp = _require_gcopter_cpp()
    from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_local_planner import (
        GcopterLocalPlanner,
        _sample_times,
    )

    bounds = ([-0.5, -1.5, -1.0], [2.5, 1.5, 1.0])
    grid = cpp.OccupancyGrid(0.05, 0.2)
    planner = _make_planner(cpp, [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], bounds, grid)

    rng = np.random.default_rng(7)
    # Non-multiples of dt=0.05 previously caused per-segment linspace length & timestamp drift.
    durations = np.array([1.03, 0.74, 1.19], dtype=float)
    coeffs = rng.normal(scale=0.02, size=(3, 3, 6))
    traj = GcopterTrajectory(coeffs, durations)
    t_expected = _sample_times(traj.duration, 0.05)

    jrk_static = GcopterLocalPlanner._sample_jerk(coeffs, durations, dt=0.05)
    assert jrk_static.shape == (len(t_expected), 3)
    for k, ti in enumerate(t_expected):
        np.testing.assert_allclose(jrk_static[k], traj.sample_jerk(float(ti)), atol=1e-12)

    captured = {}
    orig_w6 = planner._face_travel_wrench6

    def spy_w6(vel, acc, jrk, v_eps=0.05):
        captured["vel"] = vel.copy()
        captured["acc"] = acc.copy()
        captured["jrk"] = jrk.copy()
        return orig_w6(vel, acc, jrk, v_eps=v_eps)

    monkeypatch.setattr(planner, "_face_travel_wrench6", spy_w6)
    planner._dense_check(coeffs, durations, [], np.zeros(3, dtype=float))

    _, ref_vel, ref_acc = traj.sample_many(t_expected)
    ref_jrk = np.vstack([traj.sample_jerk(float(ti)) for ti in t_expected])
    assert captured["vel"].shape == captured["acc"].shape == captured["jrk"].shape == (len(t_expected) - 1, 3)
    np.testing.assert_allclose(captured["vel"], ref_vel[1:], atol=1e-12)
    np.testing.assert_allclose(captured["acc"], ref_acc[1:], atol=1e-12)
    np.testing.assert_allclose(captured["jrk"], ref_jrk[1:], atol=1e-12)


def test_sample_times_rejects_invalid_and_oversized_duration():
    _require_gcopter_cpp()
    from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_local_planner import (
        _MAX_SAMPLE_STEPS,
        GcopterPlanError,
        _sample_times,
    )

    np.testing.assert_allclose(_sample_times(1.0, 0.25), [0.0, 0.25, 0.5, 0.75, 1.0])
    # Exact step-count boundary is allowed; one step over is rejected before allocation.
    t_edge = _sample_times(float(_MAX_SAMPLE_STEPS), 1.0)
    assert len(t_edge) == _MAX_SAMPLE_STEPS + 1
    with pytest.raises(GcopterPlanError):
        _sample_times(float(_MAX_SAMPLE_STEPS + 1), 1.0)

    bad_cases = [
        (1e9, 0.05),
        (1e6, 0.02),
        (float("nan"), 0.05),
        (float("inf"), 0.05),
        (float("-inf"), 0.05),
        (0.0, 0.05),
        (-1.0, 0.05),
        (1.0, 0.0),
        (1.0, -0.05),
        (1.0, float("nan")),
        (1.0, float("inf")),
    ]
    for duration, dt in bad_cases:
        with pytest.raises(GcopterPlanError):
            _sample_times(duration, dt)


def test_time_stretch_aborts_on_worsening_violation(monkeypatch):
    cpp = _require_gcopter_cpp()
    from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_local_planner import (
        GcopterConfig,
        GcopterLocalPlanner,
        GcopterPlanError,
    )

    bounds = ([-0.5, -1.5, -1.0], [5.5, 1.5, 1.0])
    grid = cpp.OccupancyGrid(0.05, 0.2)
    planner = GcopterLocalPlanner(
        route=densify([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]], 0.25),
        grid=grid,
        bounds=bounds,
        wrench_envelope=_make_wrench_envelope(),
        mass=3.216,
        inertia=0.0136,
        v_max=0.15,
        depth_inflation=0.2,
        config=GcopterConfig(weight_scales=(10.0,)),
    )
    empty = np.zeros((0, 3), dtype=float)
    active = planner.plan(np.zeros(3), np.zeros(3), empty, empty)

    calls = {"n": 0}

    def fake_dense_check(_coeffs, _times, _trees, _v0):
        calls["n"] += 1
        # Call 1: weight_scale loop check; Call 2: stretch iter 0; Call 3: after stretch 1 (worsened)
        if calls["n"] <= 2:
            return True, False, 0.20, 1.0, 3.3
        return True, False, 47.0, 100.0, 69600.0

    monkeypatch.setattr(planner, "_dense_check", fake_dense_check)

    with pytest.raises(GcopterPlanError, match="worsened"):
        planner.plan(np.zeros(3), np.zeros(3), empty, empty)
    assert calls["n"] == 3

    # With a valid active tail nearing its regen window, divergence falls back cleanly.
    calls["n"] = 0
    t_near_end = max(0.1, active.trajectory.duration - 0.5)
    p_act, v_act, _ = active.trajectory.sample(t_near_end)
    fb_plan = planner.plan(p_act, v_act, empty, empty, active=active, t_active=t_near_end)
    assert fb_plan.replan_failure is True
    assert fb_plan.info["mode"] == "fallback"
    assert calls["n"] == 3


def test_time_stretch_rejects_dyn_ok_false_after_15_iterations(monkeypatch):
    """GC-M2: Exhausting 15 time-stretch iterations with dyn_ok=False must raise, never accept."""
    cpp = _require_gcopter_cpp()
    from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_local_planner import (
        GcopterConfig,
        GcopterLocalPlanner,
        GcopterPlanError,
    )

    bounds = ([-0.5, -1.5, -1.0], [5.5, 1.5, 1.0])
    grid = cpp.OccupancyGrid(0.05, 0.2)
    planner = GcopterLocalPlanner(
        route=densify([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]], 0.25),
        grid=grid,
        bounds=bounds,
        wrench_envelope=_make_wrench_envelope(),
        mass=3.216,
        inertia=0.0136,
        v_max=0.15,
        depth_inflation=0.2,
        config=GcopterConfig(weight_scales=(10.0,), t_max_s=1e5),
    )
    empty = np.zeros((0, 3), dtype=float)
    active = planner.plan(np.zeros(3), np.zeros(3), empty, empty)

    calls = {"n": 0}

    def stubborn_dense_check(_coeffs, _times, _trees, _v0):
        calls["n"] += 1
        # Slowly decreasing violation that never worsens and never reaches <= 1.02.
        env_r = max(1.05, 1.25 - 0.01 * calls["n"])
        return True, False, 0.10, 0.8, env_r

    monkeypatch.setattr(planner, "_dense_check", stubborn_dense_check)

    with pytest.raises(GcopterPlanError, match="15 iterations"):
        planner.plan(np.zeros(3), np.zeros(3), empty, empty)
    # 1 weight_scale check + 15 loop-body checks + 1 post-loop else check = 17 calls
    assert calls["n"] == 17

    # With a valid active tail, exhausting 15 iterations falls back instead of accepting dyn_ok=False.
    calls["n"] = 0
    t_near_end = max(0.1, active.trajectory.duration - 0.5)
    p_act, v_act, _ = active.trajectory.sample(t_near_end)
    fb_plan = planner.plan(p_act, v_act, empty, empty, active=active, t_active=t_near_end)
    assert fb_plan.replan_failure is True
    assert fb_plan.info["mode"] == "fallback"


def test_time_stretch_aborts_when_exceeding_t_max_s(monkeypatch):
    cpp = _require_gcopter_cpp()
    import sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_local_planner as glp

    bounds = ([-0.5, -1.5, -1.0], [2.5, 1.5, 1.0])
    grid = cpp.OccupancyGrid(0.05, 0.2)
    planner = glp.GcopterLocalPlanner(
        route=densify([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], 0.25),
        grid=grid,
        bounds=bounds,
        wrench_envelope=_make_wrench_envelope(),
        mass=3.216,
        inertia=0.0136,
        v_max=0.15,
        depth_inflation=0.2,
        config=glp.GcopterConfig(weight_scales=(10.0,), t_max_s=50.0),
    )
    empty = np.zeros((0, 3), dtype=float)

    monkeypatch.setattr(
        planner,
        "_dense_check",
        lambda _coeffs, _times, _trees, _v0: (True, False, 0.10, 1.0, 400.0),
    )
    minco_calls = {"n": 0}
    orig_minco = glp._minco_coeffs_vtail

    def spy_minco(*args, **kwargs):
        minco_calls["n"] += 1
        return orig_minco(*args, **kwargs)

    monkeypatch.setattr(glp, "_minco_coeffs_vtail", spy_minco)

    with pytest.raises(glp.GcopterPlanError, match="t_max_s"):
        planner.plan(np.zeros(3), np.zeros(3), empty, empty)
    assert minco_calls["n"] == 0


def test_replan_preserves_continuous_initial_acc_and_clamps_to_envelope():
    """GC-M3: Replans preserve continuous a0 from active trajectory / state, clamped to envelope."""
    cpp = _require_gcopter_cpp()
    bounds = ([-0.5, -1.5, -1.0], [4.5, 1.5, 1.0])
    grid = cpp.OccupancyGrid(0.05, 0.2)
    planner = _make_planner(cpp, [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]], bounds, grid)
    empty = np.zeros((0, 3), dtype=float)

    plan1 = planner.plan(np.zeros(3), np.zeros(3), empty, empty)

    # Pick a timestamp on plan1 where acceleration is non-zero, and force a fresh replan
    # by perturbing v0 beyond reuse_vel_tol_mps so reuse_tail returns None.
    t_sample = min(1.0, 0.25 * plan1.trajectory.duration)
    p_act, v_act, a_act = plan1.trajectory.sample(t_sample)
    assert float(np.linalg.norm(a_act)) > 1e-4

    v_perturbed = v_act + np.array([0.05, 0.0, 0.0])
    plan2 = planner.plan(p_act, v_perturbed, empty, empty, active=plan1, t_active=t_sample)
    assert not plan2.reused
    assert not plan2.replan_failure
    _, _, a2_0 = plan2.trajectory.sample(0.0)
    expected_a0 = planner._clamp_initial_acc(v_perturbed, a_act)
    np.testing.assert_allclose(a2_0, expected_a0, atol=1e-6)
    assert float(np.linalg.norm(a2_0)) > 1e-4

    # Oversized a0 must be clamped into the wrench envelope while preserving direction.
    oversized_a0 = np.array([5.0, 0.0, 0.0], dtype=float)
    clamped_a0 = planner._clamp_initial_acc(np.array([0.05, 0.0, 0.0]), oversized_a0)
    assert clamped_a0[0] > 0.0
    assert clamped_a0[0] < oversized_a0[0]
    np.testing.assert_allclose(clamped_a0[1:], [0.0, 0.0], atol=1e-12)
    w6_clamped = np.concatenate([planner.mass * clamped_a0, np.zeros(3)])
    assert wrench_usage(planner._env_F, planner._env_g, w6_clamped) <= 1.0 + 1e-6

    # Explicit in-envelope a0 is preserved verbatim at t=0 of the planned trajectory.
    explicit_a0 = np.array([0.008, 0.0, 0.0], dtype=float)
    plan3 = planner.plan(
        np.zeros(3),
        np.array([0.05, 0.0, 0.0]),
        empty,
        empty,
        a0=explicit_a0,
    )
    assert not plan3.replan_failure
    _, _, a3_0 = plan3.trajectory.sample(0.0)
    np.testing.assert_allclose(a3_0, explicit_a0, atol=1e-6)


def test_no_dead_last_x_or_last_nseg_state():
    """GC-M4: Unused _last_x and _last_nseg dead state must be removed."""
    cpp = _require_gcopter_cpp()
    bounds = ([-0.5, -1.5, -1.0], [2.5, 1.5, 1.0])
    grid = cpp.OccupancyGrid(0.05, 0.2)
    planner = _make_planner(cpp, [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], bounds, grid)
    assert not hasattr(planner, "_last_x")
    assert not hasattr(planner, "_last_nseg")

    empty = np.zeros((0, 3), dtype=float)
    planner.plan(np.zeros(3), np.zeros(3), empty, empty)
    assert not hasattr(planner, "_last_x")
    assert not hasattr(planner, "_last_nseg")


def test_gcopter_replan_failure_without_reusable_tail_returns_hold_plan(monkeypatch):
    """H-4: Replan failure with no reusable tail must return a hold plan, not abort."""
    cpp = _require_gcopter_cpp()
    from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_local_planner import (
        GcopterPlanError,
    )

    bounds = ([-0.5, -1.5, -1.0], [2.5, 1.5, 1.0])
    grid = cpp.OccupancyGrid(0.05, 0.2)
    planner = _make_planner(cpp, [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], bounds, grid)
    empty = np.zeros((0, 3), dtype=float)
    active = planner.plan(np.zeros(3), np.zeros(3), empty, empty)

    # Force solver failure and no reusable tail
    monkeypatch.setattr(
        planner,
        "_dense_check",
        lambda *_a, **_kw: (False, True, 0.1, 0.5, 0.5),
    )
    monkeypatch.setattr(
        planner._guide,
        "reuse_tail",
        lambda *_a, **_kw: (None, "no-tail"),
    )

    # Initial plan (active=None) still raises
    with pytest.raises(GcopterPlanError):
        planner.plan(np.zeros(3), np.zeros(3), empty, empty, active=None)

    # Replan (active is not None) while moving returns a constant-deceleration brake plan (Medium-3)
    p_now = np.array([0.4, 0.0, 0.0])
    v_now = np.array([0.1, 0.0, 0.0])
    fb = planner.plan(p_now, v_now, empty, empty, active=active, t_active=0.5)
    assert fb.replan_failure is True
    assert fb.reused is False
    assert fb.reaches_goal is False
    assert fb.info["mode"] == "fallback"
    assert fb.info["primary_failure"]
    assert fb.info["has_valid_tail"] is False
    p_start, v_start, a_start = fb.trajectory.sample(0.0)
    np.testing.assert_allclose(p_start, p_now, atol=1e-9)
    np.testing.assert_allclose(v_start, v_now, atol=1e-9)
    assert a_start[0] < 0.0
    p_end, v_end, _ = fb.trajectory.sample(fb.trajectory.duration)
    assert p_end[0] > p_now[0]
    np.testing.assert_allclose(v_end, np.zeros(3), atol=1e-9)

    # Stationary replan failure returns a stationary hold
    fb_stat = planner.plan(p_now, np.zeros(3), empty, empty, active=active, t_active=0.5)
    p_s0, v_s0, _ = fb_stat.trajectory.sample(0.0)
    np.testing.assert_allclose(p_s0, p_now, atol=1e-9)
    np.testing.assert_allclose(v_s0, np.zeros(3), atol=1e-9)


def test_gcopter_dense_check_excludes_k0_and_filters_static_from_depth():
    """H-5: _dense_check excludes k=0, and static points are filtered from depth."""
    cpp = _require_gcopter_cpp()
    from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_local_planner import (
        GcopterConfig,
        GcopterLocalPlanner,
    )

    assert GcopterConfig().max_iter >= 25

    bounds = ([-0.5, -1.5, -1.0], [2.5, 1.5, 1.0])
    grid = cpp.OccupancyGrid(0.05, 0.2)
    planner = _make_planner(cpp, [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], bounds, grid)

    # Trajectory starts at x=0.0, moves to x=1.0 over 10s
    coeffs = np.zeros((1, 3, 6), dtype=float)
    coeffs[0, 0, 1] = 0.1
    times = np.array([10.0], dtype=float)

    # Obstacle at x=-0.10: at k=0 (x=0.0), dist=0.10 (violates 0.20), at k=1 (t=0.05, x=0.005)
    # Place obstacle at [-0.19, 0, 0]: at k=0 dist=0.19 -> 0.19-0.025=0.165 < 0.18 (would fail),
    # at k=1 (x=0.005) dist=0.195? Put at [-0.18, 0, 0] and faster speed 0.5 -> at k=1 x=0.025 -> dist=0.205 -> 0.205-0.025=0.18 >= 0.18!
    coeffs[0, 0, 1] = 0.5
    times = np.array([2.0], dtype=float)
    obs = np.array([[-0.200, 0.0, 0.0]], dtype=float)
    trees = [(cKDTree(obs), obs, 0.20, "depth")]
    clear_ok, _, _, _, _ = planner._dense_check(coeffs, times, trees, np.zeros(3))
    assert clear_ok is True

    # Static filtering removes points within 1.5 * resolution of static_pts
    static_pts = np.array([[1.0, 0.5, 0.0], [1.05, 0.5, 0.0]], dtype=float)
    depth_pts = np.array([[1.0, 0.5, 0.0], [1.02, 0.5, 0.0], [1.5, 0.0, 0.0]], dtype=float)
    filtered = GcopterLocalPlanner._filter_depth_from_static(depth_pts, static_pts, 0.05)
    assert len(filtered) == 1
    np.testing.assert_allclose(filtered[0], [1.5, 0.0, 0.0])


def test_gcopter_post_stretch_clearance_failure_triggers_reoptimization(monkeypatch):
    """H-5: If time-stretch yields dyn_ok=True but clear_ok=False, re-optimize."""
    cpp = _require_gcopter_cpp()
    import sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_local_planner as glp

    bounds = ([-0.5, -1.5, -1.0], [2.5, 1.5, 1.0])
    grid = cpp.OccupancyGrid(0.05, 0.2)
    planner = _make_planner(
        cpp, [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], bounds, grid,
        config=glp.GcopterConfig(weight_scales=(10.0,)),
    )
    empty = np.zeros((0, 3), dtype=float)

    solve_calls = {"n": 0}
    orig_solve = glp._cpp.solve_gcopter_minco_stage

    def spy_solve(*args, **kwargs):
        solve_calls["n"] += 1
        return orig_solve(*args, **kwargs)

    monkeypatch.setattr(glp._cpp, "solve_gcopter_minco_stage", spy_solve)

    check_calls = {"n": 0}

    def fake_dense_check(_coeffs, _times, _trees, _v0):
        check_calls["n"] += 1
        if check_calls["n"] <= 2:
            # Initial + stretch iter 0: dyn_ok=False
            return True, False, 0.20, 1.0, 1.5
        if check_calls["n"] == 3:
            # After stretch 1: dyn_ok=True, but clear_ok=False -> triggers re-optimization
            return False, True, 0.10, 0.5, 0.8
        # After re-optimization: both ok
        return True, True, 0.10, 0.5, 0.8

    monkeypatch.setattr(planner, "_dense_check", fake_dense_check)

    plan = planner.plan(np.zeros(3), np.zeros(3), empty, empty)
    assert not plan.replan_failure
    assert solve_calls["n"] == 2
    assert check_calls["n"] == 4


def test_gcopter_hold_trajectory_uses_directional_envelope_not_min_axis(monkeypatch):
    """M-3: Hold brake trajectory uses 0.8*a_env_max along v0, not min(a_max_axis)=0.031."""
    cpp = _require_gcopter_cpp()
    from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_local_planner import (
        GcopterLocalPlanner,
    )

    alloc = ThrustAllocator()
    envelope = wrench_envelope_halfspaces(alloc.A, alloc.fj_max, safety_margin=1.0)
    bounds = ([-0.5, -1.5, -1.0], [3.5, 1.5, 1.0])
    grid = cpp.OccupancyGrid(0.05, 0.2)
    planner = GcopterLocalPlanner(
        route=densify([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]], 0.25),
        grid=grid,
        bounds=bounds,
        wrench_envelope=envelope,
        mass=3.216,
        inertia=0.0136,
        v_max=0.25,
        depth_inflation=0.2,
    )
    empty = np.zeros((0, 3), dtype=float)
    active = planner.plan(np.zeros(3), np.zeros(3), empty, empty)

    monkeypatch.setattr(planner, "_dense_check", lambda *_a, **_kw: (False, True, 0.1, 0.5, 0.5))
    monkeypatch.setattr(planner._guide, "reuse_tail", lambda *_a, **_kw: (None, "no-tail"))

    a_min_axis = float(min(planner.config.a_max_axis))
    for v_now in (np.array([0.24, 0.0, 0.0]), np.array([0.18, 0.18, 0.0])):
        p_now = np.array([0.4, 0.0, 0.0])
        fb = planner.plan(p_now, v_now, empty, empty, active=active, t_active=0.5)
        assert fb.replan_failure is True
        assert fb.info["has_valid_tail"] is False

        _, v_start, a_start = fb.trajectory.sample(0.0)
        p_end, v_end, _ = fb.trajectory.sample(fb.trajectory.duration)
        np.testing.assert_allclose(v_start, v_now, atol=1e-9)
        np.testing.assert_allclose(v_end, np.zeros(3), atol=1e-9)

        a_dir = -v_now / float(np.linalg.norm(v_now))
        a_env_max = float(np.linalg.norm(planner._clamp_initial_acc(v_now, a_dir)))
        a_brake = float(np.linalg.norm(a_start))
        assert a_brake == pytest.approx(0.8 * a_env_max, rel=1e-4)
        assert a_brake > a_min_axis * 1.2
        stop_dist = float(np.linalg.norm(p_end - p_now))
        naive_min_axis_dist = 0.5 * float(np.dot(v_now, v_now)) / a_min_axis
        assert stop_dist < naive_min_axis_dist * 0.8


def test_gcopter_hold_trajectory_switches_to_max_decel_on_obstacle_violation(monkeypatch):
    """M-3: Hold trajectory switches from 0.8*a_env_max to 1.0*a_env_max on clearance violation."""
    cpp = _require_gcopter_cpp()
    from sobits_intball2_gnc.guidance.planners.gcopter_minco import (
        gcopter_local_planner as gcopter_mod,
    )
    from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_local_planner import (
        GcopterLocalPlanner,
    )

    alloc = ThrustAllocator()
    envelope = wrench_envelope_halfspaces(alloc.A, alloc.fj_max, safety_margin=1.0)
    bounds = ([-0.5, -1.5, -1.0], [3.5, 1.5, 1.0])
    grid = cpp.OccupancyGrid(0.05, 0.2)
    planner = GcopterLocalPlanner(
        route=densify([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]], 0.25),
        grid=grid,
        bounds=bounds,
        wrench_envelope=envelope,
        mass=3.216,
        inertia=0.0136,
        v_max=0.25,
        depth_inflation=0.2,
    )
    empty = np.zeros((0, 3), dtype=float)
    active = planner.plan(np.zeros(3), np.zeros(3), empty, empty)

    monkeypatch.setattr(planner, "_dense_check", lambda *_a, **_kw: (False, True, 0.1, 0.5, 0.5))
    monkeypatch.setattr(planner._guide, "reuse_tail", lambda *_a, **_kw: (None, "no-tail"))

    recorded_warnings: list[str] = []
    orig_warning = gcopter_mod._logger.warning

    def _capture_warning(msg, *args, **kwargs):
        recorded_warnings.append(msg % args if args else str(msg))
        return orig_warning(msg, *args, **kwargs)

    monkeypatch.setattr(gcopter_mod._logger, "warning", _capture_warning)

    p_now = np.array([0.0, 0.0, 0.0])
    v_now = np.array([0.24, 0.0, 0.0])
    a_env_max = float(np.linalg.norm(planner._clamp_initial_acc(v_now, np.array([-1.0, 0.0, 0.0]))))

    # Obstacle at x=0.80: 0.8*a_env_max stops at ~0.64m (dist=0.16 < 0.205 -> violation),
    # while 1.0*a_env_max stops at ~0.51m (dist=0.29 >= 0.205 -> clear).
    obs_switch = np.array([[0.80, 0.0, 0.0]], dtype=float)
    fb_max = planner.plan(p_now, v_now, empty, obs_switch, active=active, t_active=0.5)
    _, _, a_start_max = fb_max.trajectory.sample(0.0)
    p_end_max, v_end_max, _ = fb_max.trajectory.sample(fb_max.trajectory.duration)
    assert float(np.linalg.norm(a_start_max)) == pytest.approx(a_env_max, rel=1e-4)
    assert p_end_max[0] < 0.595
    np.testing.assert_allclose(v_end_max, np.zeros(3), atol=1e-9)
    assert not any("violates obstacle clearance" in msg for msg in recorded_warnings)

    # Obstacle at x=0.65: even 1.0*a_env_max violates clearance -> logs warning and still uses 1.0*a_env_max.
    recorded_warnings.clear()
    obs_too_close = np.array([[0.65, 0.0, 0.0]], dtype=float)
    fb_warn = planner.plan(p_now, v_now, empty, obs_too_close, active=active, t_active=0.5)
    _, _, a_start_warn = fb_warn.trajectory.sample(0.0)
    assert float(np.linalg.norm(a_start_warn)) == pytest.approx(a_env_max, rel=1e-4)
    assert any("violates obstacle clearance" in msg for msg in recorded_warnings)


def test_gcopter_post_reopt_dyn_infeasible_recovers_via_time_stretch(monkeypatch):
    """A-1 / M-2: If post-reopt _dense_check returns dyn_ok=False, time-stretch updates T and coeffs and recovers."""
    cpp = _require_gcopter_cpp()
    import sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_local_planner as glp

    bounds = ([-0.5, -1.5, -1.0], [2.5, 1.5, 1.0])
    grid = cpp.OccupancyGrid(0.05, 0.2)
    planner = _make_planner(
        cpp,
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        bounds,
        grid,
        config=glp.GcopterConfig(weight_scales=(10.0,)),
    )
    empty = np.zeros((0, 3), dtype=float)

    solve_calls = {"n": 0}
    orig_solve = glp._cpp.solve_gcopter_minco_stage

    def spy_solve(*args, **kwargs):
        solve_calls["n"] += 1
        return orig_solve(*args, **kwargs)

    monkeypatch.setattr(glp._cpp, "solve_gcopter_minco_stage", spy_solve)

    check_calls = {"n": 0}
    recorded_times = []
    recorded_coeffs = []

    def fake_dense_check(_coeffs, _times, _trees, _v0):
        check_calls["n"] += 1
        recorded_times.append(np.asarray(_times, dtype=float).copy())
        recorded_coeffs.append(np.asarray(_coeffs, dtype=float).copy())
        if check_calls["n"] <= 2:
            # Initial + stretch iter 0: dyn_ok=False
            return True, False, 0.20, 1.0, 1.5
        if check_calls["n"] == 3:
            # After stretch 1: dyn_ok=True, clear_ok=False -> triggers re-optimization
            return False, True, 0.10, 0.5, 0.8
        if check_calls["n"] in (4, 5):
            # Immediately after re-opt (4) and after 1st post-reopt stretch (5): dyn_ok=False
            return True, False, 0.18 if check_calls["n"] == 4 else 0.16, 0.9, 1.2 if check_calls["n"] == 4 else 1.05
        # After 2nd post-reopt stretch (6): recovers both dyn_ok and clear_ok
        return True, True, 0.12, 0.6, 0.85

    monkeypatch.setattr(planner, "_dense_check", fake_dense_check)

    plan = planner.plan(np.zeros(3), np.zeros(3), empty, empty)
    assert not plan.replan_failure
    assert solve_calls["n"] == 2
    assert check_calls["n"] == 6
    assert plan.info["stretch_count"] == 3

    # M-2: Verify post-reopt time stretch actually updates T and coeffs (v_denom = 0.15).
    factor_1 = (0.18 / 0.15) * 1.03  # 1.236
    factor_2 = (0.16 / 0.15) * 1.03  # 1.098666...
    t4 = float(np.sum(recorded_times[3]))
    t5 = float(np.sum(recorded_times[4]))
    t6 = float(np.sum(recorded_times[5]))
    assert t5 == pytest.approx(t4 * factor_1, rel=1e-6)
    assert t6 == pytest.approx(t4 * factor_1 * factor_2, rel=1e-6)
    assert not np.allclose(recorded_coeffs[4], recorded_coeffs[3])
    assert not np.allclose(recorded_coeffs[5], recorded_coeffs[4])
    assert plan.trajectory.duration == pytest.approx(t6, rel=1e-6)


def test_gcopter_post_reopt_dyn_infeasible_exhausted_includes_diagnostics(monkeypatch):
    """A-1 / M-2: Exhausting post-reopt time-stretch stretches T/coeffs and raises dynamic feasibility error."""
    cpp = _require_gcopter_cpp()
    import sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_local_planner as glp

    bounds = ([-0.5, -1.5, -1.0], [2.5, 1.5, 1.0])
    grid = cpp.OccupancyGrid(0.05, 0.2)
    planner = _make_planner(
        cpp,
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        bounds,
        grid,
        config=glp.GcopterConfig(weight_scales=(10.0,)),
    )
    empty = np.zeros((0, 3), dtype=float)

    check_calls = {"n": 0}
    recorded_times = []
    recorded_coeffs = []

    def fake_dense_check(_coeffs, _times, _trees, _v0):
        check_calls["n"] += 1
        recorded_times.append(np.asarray(_times, dtype=float).copy())
        recorded_coeffs.append(np.asarray(_coeffs, dtype=float).copy())
        if check_calls["n"] <= 2:
            return True, False, 0.20, 1.0, 1.5
        if check_calls["n"] == 3:
            return False, True, 0.10, 0.5, 0.8
        # Post-reopt stays dyn_ok=False with non-worsening violation across all 5 retries
        return True, False, 0.18, 0.9, 1.10

    monkeypatch.setattr(planner, "_dense_check", fake_dense_check)

    with pytest.raises(glp.GcopterPlanError) as exc_info:
        planner.plan(np.zeros(3), np.zeros(3), empty, empty)
    msg = str(exc_info.value)
    assert "failed dynamic feasibility check" in msg
    assert "stretch_count=6" in msg
    assert "max_spd=" in msg
    assert "env_r=" in msg
    assert "clear_ok=" in msg
    assert check_calls["n"] == 9  # 3 pre-reopt + 1 post-reopt + 5 post-reopt stretch retries

    # Verify all 5 post-reopt stretches actually expanded T and updated coeffs.
    factor = (0.18 / 0.15) * 1.03
    assert float(np.sum(recorded_times[8])) == pytest.approx(
        float(np.sum(recorded_times[3])) * (factor**5), rel=1e-6
    )
    assert not np.allclose(recorded_coeffs[8], recorded_coeffs[3])


def test_gcopter_post_reopt_time_stretch_clearance_failure_raises_clearance_error(monkeypatch):
    """M-2 safety regression: post-reopt stretch producing dyn_ok=True, clear_ok=False raises clearance error."""
    cpp = _require_gcopter_cpp()
    import sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_local_planner as glp

    bounds = ([-0.5, -1.5, -1.0], [2.5, 1.5, 1.0])
    grid = cpp.OccupancyGrid(0.05, 0.2)
    planner = _make_planner(
        cpp,
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        bounds,
        grid,
        config=glp.GcopterConfig(weight_scales=(10.0,), reject_colliding_plan=True),
    )
    empty = np.zeros((0, 3), dtype=float)

    check_calls = {"n": 0}
    recorded_times = []

    def fake_dense_check(_coeffs, _times, _trees, _v0):
        check_calls["n"] += 1
        recorded_times.append(np.asarray(_times, dtype=float).copy())
        if check_calls["n"] <= 2:
            return True, False, 0.20, 1.0, 1.5
        if check_calls["n"] == 3:
            return False, True, 0.10, 0.5, 0.8
        if check_calls["n"] == 4:
            # Post-reopt: dyn_ok=False -> triggers post-reopt stretch
            return True, False, 0.18, 0.9, 1.15
        # After 1st post-reopt stretch: dynamically feasible, but clearance broke
        return False, True, 0.12, 0.6, 0.85

    monkeypatch.setattr(planner, "_dense_check", fake_dense_check)

    with pytest.raises(glp.GcopterPlanError) as exc_info:
        planner.plan(np.zeros(3), np.zeros(3), empty, empty)
    msg = str(exc_info.value)
    assert "failed dense clearance check" in msg
    assert "clear_ok=False" in msg
    assert "stretch_count=2" in msg
    assert check_calls["n"] == 5
    factor = (0.18 / 0.15) * 1.03
    assert float(np.sum(recorded_times[4])) == pytest.approx(
        float(np.sum(recorded_times[3])) * factor, rel=1e-6
    )


def test_gcopter_plan_uses_single_grid_snapshot_consistently(monkeypatch):
    """Minor 5: a single plan() call takes one snapshot and uses it for A*, SFC build, and dense validation."""
    cpp = _require_gcopter_cpp()
    import sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_local_planner as glp

    live_grid = cpp.OccupancyGrid(0.05, 0.2)
    snap_calls = {"n": 0}
    live_res_reads = {"n": 0}
    snaps = []

    class _SpyLiveGrid:
        def __init__(self, inner):
            self._inner = inner

        @property
        def resolution(self):
            live_res_reads["n"] += 1
            return self._inner.resolution

        def snapshot(self):
            snap_calls["n"] += 1
            s = self._inner.snapshot()
            snaps.append(s)
            return s

        def __getattr__(self, name):
            return getattr(self._inner, name)

    spy_grid = _SpyLiveGrid(live_grid)
    bounds = ([-0.5, -1.5, -1.0], [2.5, 1.5, 1.0])
    planner = _make_planner(
        cpp,
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        bounds,
        spy_grid,
        config=glp.GcopterConfig(weight_scales=(10.0,)),
    )

    seen_in_build_polys = []
    seen_in_clearance = []
    orig_build_polys = planner._build_polys
    orig_check_clear = planner._check_trees_clearance

    def _spy_build_polys(waypoints, point_sets, *, grid=None):
        seen_in_build_polys.append(planner._active_grid(grid))
        return orig_build_polys(waypoints, point_sets, grid=grid)

    def _spy_check_clear(pos, trees, *, grid=None):
        seen_in_clearance.append(planner._active_grid(grid))
        return orig_check_clear(pos, trees, grid=grid)

    monkeypatch.setattr(planner, "_build_polys", _spy_build_polys)
    monkeypatch.setattr(planner, "_check_trees_clearance", _spy_check_clear)

    live_res_reads["n"] = 0
    empty = np.zeros((0, 3), dtype=float)
    plan = planner.plan(np.zeros(3), np.zeros(3), empty, empty)
    assert plan is not None and not plan.replan_failure
    assert snap_calls["n"] == 1
    assert live_res_reads["n"] == 0
    assert len(seen_in_build_polys) == 1 and seen_in_build_polys[0] is snaps[0]
    assert len(seen_in_clearance) >= 1 and all(g is snaps[0] for g in seen_in_clearance)
    assert planner._solve_grid is None


def test_gap2_wall_start_escape_aligns_cpp_sfc_and_post_check():
    from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_local_planner import (
        GcopterConfig, GcopterLocalPlanner, GcopterPlanError,
    )
    import sobits_intball2_gnc_cpp as cpp
    grid = cpp.OccupancyGrid(0.05, 0.20)
    cfg = GcopterConfig(
        wall_inflation_m=0.20,
        allow_uninflated_start_escape=True,
        start_escape_robot_radius_m=0.10,
        start_escape_max_m=0.25,
        human_hard_floor_m=0.25,
        sfc_backend="box",
    )
    bounds = (np.array([-1.0, -1.0, -1.0]), np.array([4.0, 2.0, 2.0]))
    planner = GcopterLocalPlanner(
        route=densify([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], 0.25),
        grid=grid,
        bounds=bounds,
        wrench_envelope=_make_wrench_envelope(),
        mass=3.216,
        inertia=0.0136,
        v_max=0.15,
        depth_inflation=0.25,
        config=cfg,
    )
    wps = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=float)
    wall_near_start = np.array([[0.02, 0.11, 0.0]], dtype=float)
    empty_depth = np.zeros((0, 3), dtype=float)

    # Static wall at 0.11 m near start passes when allow_uninflated_start_escape=True
    corridors, _n_pl, _n_rel, _trees = planner._build_polys(
        wps, [(empty_depth, 0.25, "depth"), (wall_near_start, 0.20, "static")], grid=grid,
    )
    assert len(corridors) == 2

    # Static wall at 0.09 m (< 0.10 m robot radius) still fails
    wall_too_close = np.array([[0.02, 0.09, 0.0]], dtype=float)
    with pytest.raises(GcopterPlanError):
        planner._build_polys(
            wps, [(empty_depth, 0.25, "depth"), (wall_too_close, 0.20, "static")], grid=grid,
        )

    # Dynamic/depth obstacle at 0.11 m still fails (human_hard_floor_m never relaxed)
    with pytest.raises(GcopterPlanError):
        planner._build_polys(
            wps, [(wall_near_start, 0.25, "depth"), (empty_depth, 0.20, "static")], grid=grid,
        )


def test_overextension_guard_config_defaults_and_validation():
    from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_local_planner import (
        GcopterConfig,
    )

    cfg = GcopterConfig()
    assert cfg.overextension_guard is False
    assert cfg.overext_time_ratio == pytest.approx(3.0)
    assert cfg.overext_time_floor_s == pytest.approx(25.0)
    assert cfg.overext_overshoot_final_m == pytest.approx(0.35)
    assert cfg.overext_overshoot_mid_m == pytest.approx(0.50)
    assert cfg.overext_min_chord_m == pytest.approx(0.30)

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        for field in (
            "overext_time_ratio",
            "overext_time_floor_s",
            "overext_overshoot_final_m",
            "overext_overshoot_mid_m",
            "overext_min_chord_m",
        ):
            with pytest.raises(ValueError):
                GcopterConfig(**{field: bad_val})

    with pytest.raises(ValueError):
        GcopterConfig(overext_time_ratio=0.99)
    for field in (
        "overext_time_floor_s",
        "overext_overshoot_final_m",
        "overext_overshoot_mid_m",
        "overext_min_chord_m",
    ):
        with pytest.raises(ValueError):
            GcopterConfig(**{field: 0.0})
        with pytest.raises(ValueError):
            GcopterConfig(**{field: -0.1})


def test_overextension_guard_accepts_nominal_straight_high_v0_and_l_shape():
    cpp = _require_gcopter_cpp()
    bounds = ([-0.5, -1.5, -1.0], [2.5, 2.5, 1.0])
    grid = cpp.OccupancyGrid(0.05, 0.2)
    cfg = __import__(
        "sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_local_planner",
        fromlist=["GcopterConfig"],
    ).GcopterConfig(overextension_guard=True)
    empty = np.zeros((0, 3), dtype=float)

    # Straight-line nominal
    p_straight = _make_planner(cpp, [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], bounds, grid, config=cfg)
    plan1 = p_straight.plan(np.zeros(3), np.zeros(3), empty, empty)
    assert plan1 is not None and not plan1.replan_failure

    # High initial speed v0=0.15 along segment
    plan2 = p_straight.plan(np.zeros(3), np.array([0.15, 0.0, 0.0]), empty, empty)
    assert plan2 is not None and not plan2.replan_failure

    # L-shaped route
    p_l = _make_planner(
        cpp, [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]], bounds, grid, config=cfg
    )
    plan3 = p_l.plan(np.zeros(3), np.zeros(3), empty, empty)
    assert plan3 is not None and not plan3.replan_failure


def test_overextension_guard_time_stretch_rejection():
    cpp = _require_gcopter_cpp()
    from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_local_planner import (
        GcopterConfig,
        GcopterPlanError,
    )

    bounds = ([-0.5, -1.5, -1.0], [2.5, 1.5, 1.0])
    grid = cpp.OccupancyGrid(0.05, 0.2)
    cfg = GcopterConfig(overextension_guard=True, overext_time_floor_s=1.0, overext_time_ratio=1.0)
    planner = _make_planner(cpp, [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], bounds, grid, config=cfg)

    # Direct check raises GcopterPlanError with overextension/time
    pos = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=float)
    wps = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=float)
    with pytest.raises(GcopterPlanError, match="overextension: time"):
        planner._check_overextension(
            pos, 100.0, 10.0, wps, np.zeros(3), np.zeros(3), np.array([2.0, 0.0, 0.0]), True
        )

    # Via plan() with tight budget (duration > 1.0 * t0_sum) raises GcopterPlanError when active is None
    empty = np.zeros((0, 3), dtype=float)
    with pytest.raises(GcopterPlanError, match="overextension: time"):
        planner.plan(np.zeros(3), np.zeros(3), empty, empty)


def test_overextension_guard_synthetic_overshoot_cases():
    cpp = _require_gcopter_cpp()
    from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_local_planner import (
        GcopterConfig,
        GcopterPlanError,
    )

    bounds = ([-0.5, -1.5, -1.0], [3.5, 1.5, 1.0])
    grid = cpp.OccupancyGrid(0.05, 0.2)
    cfg = GcopterConfig(overextension_guard=True)
    planner = _make_planner(cpp, [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], bounds, grid, config=cfg)

    p0 = np.array([0.0, 0.0, 0.0])
    plan_end = np.array([1.0, 0.0, 0.0])
    wps = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=float)

    # 1. axis=seg overshoot rejection (> 0.35 m for final)
    pos_bad = np.array([[0.0, 0.0, 0.0], [1.45, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=float)
    with pytest.raises(GcopterPlanError, match="overshoot axis=seg"):
        planner._check_overextension(pos_bad, 10.0, 8.0, wps, p0, np.zeros(3), plan_end, True)

    # 2. 0.1 m overshoot passes
    pos_ok = np.array([[0.0, 0.0, 0.0], [1.10, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=float)
    planner._check_overextension(pos_ok, 10.0, 8.0, wps, p0, np.zeros(3), plan_end, True)

    # 3. chord=0.2 m (< overext_min_chord_m=0.30) skips overshoot check
    short_end = np.array([0.20, 0.0, 0.0])
    short_wps = np.array([[0.0, 0.0, 0.0], [0.20, 0.0, 0.0]], dtype=float)
    pos_short_os = np.array([[0.0, 0.0, 0.0], [0.90, 0.0, 0.0], [0.20, 0.0, 0.0]], dtype=float)
    planner._check_overextension(
        pos_short_os, 10.0, 8.0, short_wps, p0, np.zeros(3), short_end, True
    )

    # 4. Duplicate last 2 waypoints (wps[-1] == wps[-2]) causes no zero-division
    dup_wps = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=float)
    planner._check_overextension(pos_ok, 10.0, 8.0, dup_wps, p0, np.zeros(3), plan_end, True)

    # 5. v0=0.15 along segment passes due to braking-distance compensation
    v0_fast = np.array([0.15, 0.0, 0.0])
    a_brk = float(np.linalg.norm(planner._clamp_initial_acc(v0_fast, np.array([-1.0, 0.0, 0.0]))))
    d_brk = (0.15 ** 2) / (2.0 * a_brk)
    # Overshoot of (0.35 + 0.5 * d_brk) exceeds base 0.35 but is within compensated allowance
    os_compensated = 0.35 + 0.5 * d_brk
    pos_fast_ok = np.array(
        [[0.0, 0.0, 0.0], [1.0 + os_compensated, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=float
    )
    planner._check_overextension(pos_fast_ok, 10.0, 8.0, wps, p0, v0_fast, plan_end, True)


def test_overextension_guard_active_replan_triggers_fallback(monkeypatch):
    cpp = _require_gcopter_cpp()
    from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_local_planner import (
        GcopterConfig,
        GcopterPlanError,
    )

    bounds = ([-0.5, -1.5, -1.0], [2.5, 1.5, 1.0])
    grid = cpp.OccupancyGrid(0.05, 0.2)
    empty = np.zeros((0, 3), dtype=float)

    # First generate a valid active plan with guard OFF
    p_base = _make_planner(
        cpp, [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], bounds, grid, config=GcopterConfig(overextension_guard=False)
    )
    active_plan = p_base.plan(np.zeros(3), np.zeros(3), empty, empty)
    assert active_plan is not None and not active_plan.replan_failure

    # Now replan with overextension_guard=True and simulate _check_overextension rejection
    p_strict = _make_planner(
        cpp,
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        bounds,
        grid,
        config=GcopterConfig(overextension_guard=True),
    )

    def _reject(*_args, **_kwargs):
        raise GcopterPlanError("gcopter overextension: synthetic")

    monkeypatch.setattr(p_strict, "_check_overextension", _reject)
    t_sample = min(1.0, 0.25 * active_plan.trajectory.duration)
    p_act, v_act, _ = active_plan.trajectory.sample(t_sample)
    # Perturb position off-trajectory so reuse_tail declines and replanning runs
    fb_plan = p_strict.plan(
        p_act + np.array([0.0, 0.5, 0.0]),
        v_act,
        empty,
        empty,
        active=active_plan,
        t_active=t_sample,
    )
    assert fb_plan.replan_failure is True
    assert fb_plan.info["mode"] == "fallback"
    assert "overextension" in fb_plan.info["primary_failure"]
