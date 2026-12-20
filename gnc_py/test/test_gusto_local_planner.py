"""Unit tests for GustoTrajectory and GustoLocalPlanner."""

import numpy as np
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from sobits_intball2_gnc.control.allocators.thrust_allocator import ThrustAllocator
from sobits_intball2_gnc.common.dynamics.wrench_envelope import wrench_envelope_halfspaces
from sobits_intball2_gnc.guidance.planners.scp_gusto.gusto_local_planner import (
    GustoConfig,
    GustoLocalPlanner,
    GustoPlanError,
    _attitude_reference,
)
from sobits_intball2_gnc.guidance.planners.scp_gusto.gusto_trajectory import GustoTrajectory
from sobits_intball2_gnc.guidance.search.reference_route import densify


def _reference_sample_plan(X, V, A, kdt, plan_dt=0.05):
    n_knots = len(A)
    total = n_knots * kdt
    n_steps = int(round(total / plan_dt))
    t = np.arange(n_steps + 1) * plan_dt
    t[-1] = total
    pos = np.empty((n_steps + 1, 3))
    vel = np.empty((n_steps + 1, 3))
    acc = np.empty((n_steps, 3))
    for i, ti in enumerate(t):
        k = min(int(ti / kdt), n_knots - 1)
        s = ti - k * kdt
        pos[i] = X[k] + V[k] * s + 0.5 * A[k] * s * s
        vel[i] = V[k] + A[k] * s
        if i < n_steps:
            acc[i] = A[k]
    return t, pos, vel, acc


def test_gusto_trajectory_matches_reference_and_slices():
    rng = np.random.default_rng(42)
    n_knots = 4
    kdt = 0.52
    A = rng.normal(scale=0.02, size=(n_knots, 3))
    X = np.zeros((n_knots + 1, 3), dtype=float)
    V = np.zeros((n_knots + 1, 3), dtype=float)
    for k in range(n_knots):
        X[k + 1] = X[k] + V[k] * kdt + 0.5 * A[k] * kdt * kdt
        V[k + 1] = V[k] + A[k] * kdt

    ref_t, ref_pos, ref_vel, ref_acc = _reference_sample_plan(X, V, A, kdt, plan_dt=0.05)
    traj = GustoTrajectory.from_knots(X, V, A, kdt, plan_dt=0.05)

    assert traj.duration == pytest.approx(ref_t[-1])
    pos, vel, acc = traj.sample_many(ref_t)
    np.testing.assert_allclose(pos, ref_pos, atol=1e-12)
    np.testing.assert_allclose(vel, ref_vel, atol=1e-12)
    np.testing.assert_allclose(acc[:-1], ref_acc, atol=1e-12)
    np.testing.assert_allclose(acc[-1], ref_acc[-1], atol=1e-12)

    for k, ti in enumerate(ref_t):
        p_k, v_k, a_k = traj.sample(float(ti))
        np.testing.assert_allclose(p_k, ref_pos[k], atol=1e-12)
        np.testing.assert_allclose(v_k, ref_vel[k], atol=1e-12)
        want_a = ref_acc[min(k, len(ref_acc) - 1)]
        np.testing.assert_allclose(a_k, want_a, atol=1e-12)

    # Linear interpolation between grid samples
    t_mid = 0.5 * (ref_t[3] + ref_t[4])
    p_m, v_m, a_m = traj.sample(t_mid)
    np.testing.assert_allclose(p_m, 0.5 * (ref_pos[3] + ref_pos[4]), atol=1e-12)
    np.testing.assert_allclose(v_m, 0.5 * (ref_vel[3] + ref_vel[4]), atol=1e-12)
    np.testing.assert_allclose(a_m, ref_acc[3], atol=1e-12)

    # Clamping outside [0, duration]
    p_lo, v_lo, a_lo = traj.sample(-0.5)
    p_0, v_0, a_0 = traj.sample(0.0)
    np.testing.assert_allclose(p_lo, p_0, atol=1e-12)
    np.testing.assert_allclose(v_lo, v_0, atol=1e-12)
    np.testing.assert_allclose(a_lo, a_0, atol=1e-12)

    p_hi, v_hi, a_hi = traj.sample(10.0)
    p_end, v_end, a_end = traj.sample(traj.duration)
    np.testing.assert_allclose(p_hi, p_end, atol=1e-12)
    np.testing.assert_allclose(v_hi, v_end, atol=1e-12)
    np.testing.assert_allclose(a_hi, a_end, atol=1e-12)

    # Slicing both on and off the 0.05 s sample grid preserves values
    for t_cut in (0.50, 0.525):
        sliced = traj.slice_from(t_cut)
        assert sliced.duration == pytest.approx(traj.duration - t_cut)
        u_grid = np.linspace(0.0, sliced.duration, 60)
        sp, sv, sa = sliced.sample_many(u_grid)
        op, ov, oa = traj.sample_many(t_cut + u_grid)
        np.testing.assert_allclose(sp, op, atol=1e-12)
        np.testing.assert_allclose(sv, ov, atol=1e-12)
        np.testing.assert_allclose(sa, oa, atol=1e-12)


def _require_gusto_cpp():
    cpp = pytest.importorskip("sobits_intball2_gnc_cpp")
    if not getattr(cpp, "HAS_OSQP", False) or not hasattr(cpp, "ScpSubproblemSolver"):
        pytest.skip("OSQP / scp_gusto C++ bindings are not built")
    return cpp


def _make_wrench_envelope(safety_margin: float = 0.7):
    alloc = ThrustAllocator()
    return wrench_envelope_halfspaces(alloc.A, alloc.fj_max, safety_margin=safety_margin)


def _make_planner(route_pts, bounds, grid, config=None, mass: float = 3.216, env_margin: float = 0.7):
    return GustoLocalPlanner(
        route=densify(route_pts, 0.25),
        grid=grid,
        bounds=bounds,
        wrench_envelope=_make_wrench_envelope(safety_margin=env_margin),
        mass=mass,
        inertia=0.0136,
        v_max=0.15,
        depth_inflation=0.2,
        config=config,
    )


def test_free_space_straight_route_succeeds_and_respects_boundary_and_vmax():
    cpp = _require_gusto_cpp()
    bounds = ([-0.5, -1.5, -1.0], [2.5, 1.5, 1.0])
    grid = cpp.OccupancyGrid(0.05, 0.2)
    planner = _make_planner([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], bounds, grid)

    p0 = np.array([0.0, 0.0, 0.0])
    v0 = np.array([0.05, 0.0, 0.0])
    empty = np.zeros((0, 3), dtype=float)

    plan = planner.plan(p0, v0, empty, empty)

    assert not plan.reused
    assert not plan.replan_failure
    assert plan.reaches_goal

    p_start, v_start, _ = plan.trajectory.sample(0.0)
    np.testing.assert_allclose(p_start, p0, atol=1e-4)
    np.testing.assert_allclose(v_start, v0, atol=1e-4)

    t_grid = np.linspace(0.0, plan.trajectory.duration, 200)
    pos, vel, _ = plan.trajectory.sample_many(t_grid)
    assert float(np.linalg.norm(vel, axis=1).max()) <= 0.15 + 1e-4
    np.testing.assert_allclose(pos[-1], [2.0, 0.0, 0.0], atol=1e-4)


def test_static_box_obstacle_maintains_clearance():
    cpp = _require_gusto_cpp()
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

    planner = _make_planner([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]], bounds, grid)
    empty_depth = np.zeros((0, 3), dtype=float)

    plan = planner.plan(np.zeros(3), np.zeros(3), static_points, empty_depth)

    assert not plan.replan_failure
    t_grid = np.linspace(0.0, plan.trajectory.duration, 200)
    pos, _, _ = plan.trajectory.sample_many(t_grid)
    dist, _ = cKDTree(static_points).query(pos)
    clearance = float(np.min(dist)) - 0.5 * res
    assert clearance >= planner.config.wall_inflation_m - 0.02 - 1e-6


def test_active_plan_reuses_tail_when_valid():
    cpp = _require_gusto_cpp()
    bounds = ([-0.5, -1.5, -1.0], [2.5, 1.5, 1.0])
    grid = cpp.OccupancyGrid(0.05, 0.2)
    planner = _make_planner([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], bounds, grid)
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


def test_envelope_world_matches_benchmark_yaw_ref_expectations():
    cpp = _require_gusto_cpp()
    bounds = ([-0.5, -1.5, -1.0], [2.5, 1.5, 1.0])
    grid = cpp.OccupancyGrid(0.05, 0.2)
    planner = _make_planner([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], bounds, grid)

    # Expected quaternions [x, y, z, w] recorded from the reference attitude_reference implementation.
    cases = [
        (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0, 1.0])),
        (np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 0.7071067811865475, 0.7071067811865475])),
        (np.array([-1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0, 0.0])),
        (np.array([1.0, 1.0, 0.5]), np.array([0.0, -0.18257418583505539, 0.36514837167011077, 0.9128709291752768])),
        (np.array([0.01, 0.0, 0.0]), np.array([0.0, 0.0, 0.0, 1.0])),
        (
            np.array([0.0, -0.5, 0.8660254037844386]),
            np.array([0.0, -0.6123724356957945, -0.35355339059327384, 0.7071067811865475]),
        ),
    ]
    env_F, env_g = _make_wrench_envelope()
    for direction, q_want in cases:
        q_got = _attitude_reference(direction[None, :], speed_threshold=0.02)[0]
        np.testing.assert_allclose(q_got, q_want, atol=1e-12)

        Hw_got, h_got = planner._envelope_world(direction)
        R_want = Rotation.from_quat(q_want).as_matrix()
        Hw_raw = (env_F[:, :3] @ R_want.T) * planner.mass
        scale = np.max(np.abs(Hw_raw), axis=1)
        scale = np.where(scale > 1e-12, scale, 1.0)
        np.testing.assert_allclose(Hw_got, Hw_raw / scale[:, None], atol=1e-12)
        np.testing.assert_allclose(h_got, env_g / scale, atol=1e-12)


def test_gum4_envelope_safety_and_configured_mass_applied():
    """GU-M4: envelope_safety scales _envelope_world and configured mass replaces hardcoded 3.216."""
    cpp = _require_gusto_cpp()
    bounds = ([-0.5, -1.5, -1.0], [2.5, 1.5, 1.0])
    grid = cpp.OccupancyGrid(0.05, 0.2)
    route_pts = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]

    # Configured mass (6.432 kg = 2x default 3.216 kg) must scale _a_max_axis inversely.
    custom_mass = 6.432
    planner_heavy = _make_planner(route_pts, bounds, grid, mass=custom_mass)
    expected_a_max = np.array([0.181, 0.0996, 0.122], dtype=float) / custom_mass
    np.testing.assert_allclose(planner_heavy._a_max_axis, expected_a_max, atol=1e-12)

    # Changing envelope_safety from 0.7 to 0.5 scales _envelope_world h by 0.5 / 0.7.
    planner_07 = _make_planner(
        route_pts, bounds, grid,
        config=GustoConfig(envelope_safety=0.7, input_envelope_safety=0.7),
        env_margin=0.7,
    )
    planner_05 = _make_planner(
        route_pts, bounds, grid,
        config=GustoConfig(envelope_safety=0.5, input_envelope_safety=0.7),
        env_margin=0.7,
    )
    planner_unscaled = _make_planner(
        route_pts, bounds, grid,
        config=GustoConfig(envelope_safety=0.7, input_envelope_safety=1.0),
        env_margin=1.0,
    )
    direction = np.array([1.0, 0.5, 0.0], dtype=float)
    Hw_07, h_07 = planner_07._envelope_world(direction)
    Hw_05, h_05 = planner_05._envelope_world(direction)
    Hw_un, h_un = planner_unscaled._envelope_world(direction)

    np.testing.assert_allclose(Hw_05, Hw_07, atol=1e-12)
    np.testing.assert_allclose(h_05, h_07 * (0.5 / 0.7), atol=1e-12)
    np.testing.assert_allclose(Hw_un, Hw_07, atol=1e-12)
    np.testing.assert_allclose(h_un, h_07, atol=1e-12)


def test_gum3_planner_escapes_1mm_initial_intrusion():
    """GU-M3: GustoLocalPlanner succeeds when p0 starts 1 mm inside inflation buffer."""
    cpp = _require_gusto_cpp()
    bounds = ([-0.5, -1.5, -1.0], [2.5, 1.5, 1.0])
    res = 0.05
    grid = cpp.OccupancyGrid(res, 0.2)
    planner = _make_planner([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], bounds, grid)

    # Pillar 1: wall_inflation_m=0.18, static continuous (no half_res) -> 0.179 m gives 1 mm intrusion.
    static_pts = np.array([[-0.179, 0.0, 0.0]], dtype=float)
    empty_depth = np.zeros((0, 3), dtype=float)

    plan = planner.plan(np.zeros(3), np.zeros(3), static_pts, empty_depth)
    assert not plan.replan_failure
    assert plan.reaches_goal


def test_missing_osqp_raises_gusto_plan_error(monkeypatch):
    cpp = _require_gusto_cpp()
    import sobits_intball2_gnc.guidance.planners.scp_gusto.gusto_local_planner as glp

    bounds = ([-0.5, -1.5, -1.0], [2.5, 1.5, 1.0])
    grid = cpp.OccupancyGrid(0.05, 0.2)
    monkeypatch.setattr(glp, "_cpp", None)
    with pytest.raises(GustoPlanError):
        _make_planner([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], bounds, grid)


def test_adopted_config_defaults():
    cfg = GustoConfig()
    assert cfg.alpha == pytest.approx(0.75)
    assert cfg.retry_time_scale == pytest.approx(1.3)
    assert cfg.reuse_depth_clearance_m == pytest.approx(0.20)
    assert cfg.gusto_rho_good == pytest.approx(0.1)
    assert cfg.gusto_rho_accept == pytest.approx(0.9)
    assert cfg.omega_grow == pytest.approx(2.0)
    assert cfg.omega_max == pytest.approx(1e5)
    assert cfg.viol_tol == pytest.approx(1e-3)
    assert cfg.post_viol_tol == pytest.approx(1e-3)


def test_gusto_config_forwards_rho_omega_and_validates_envelope_safety(monkeypatch):
    cpp = _require_gusto_cpp()
    bounds = ([-0.5, -1.5, -1.0], [2.5, 1.5, 1.0])
    grid = cpp.OccupancyGrid(0.05, 0.2)
    route_pts = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]

    for bad_cfg in (
        GustoConfig(envelope_safety=0.0),
        GustoConfig(envelope_safety=1.05),
        GustoConfig(envelope_safety=float("nan")),
        GustoConfig(input_envelope_safety=0.0),
        GustoConfig(input_envelope_safety=1.2),
        GustoConfig(input_envelope_safety=float("inf")),
    ):
        with pytest.raises(ValueError, match="envelope_safety"):
            _make_planner(route_pts, bounds, grid, config=bad_cfg)

    captured = {}
    orig_cls = cpp.ScpSubproblemSolver

    class _RecordingSolver:
        def __init__(self, *args, **kwargs):
            self._inner = orig_cls(*args, **kwargs)

        def solve_trajectory(self, *args, **kwargs):
            captured.update(kwargs)
            return self._inner.solve_trajectory(*args, **kwargs)

    monkeypatch.setattr(cpp, "ScpSubproblemSolver", _RecordingSolver)
    cfg = GustoConfig(
        gusto_rho_good=0.15,
        gusto_rho_accept=0.85,
        omega_grow=3.0,
        omega_max=5e4,
    )
    planner = _make_planner(route_pts, bounds, grid, config=cfg)
    empty = np.zeros((0, 3), dtype=float)
    plan = planner.plan(np.zeros(3), np.zeros(3), empty, empty)
    assert not plan.replan_failure
    assert captured["gusto_rho_good"] == pytest.approx(0.15)
    assert captured["gusto_rho_accept"] == pytest.approx(0.85)
    assert captured["omega_grow"] == pytest.approx(3.0)
    assert captured["omega_max"] == pytest.approx(5e4)


def test_gusto_m3_viol_tol_and_clearance_retry_densifies_knots_and_nudges_guide(monkeypatch):
    """M-3: viol_tol is practical (~1e-3) and clearance retries densify knots & nudge guide."""
    import types
    import sobits_intball2_gnc.guidance.planners.scp_gusto.gusto_local_planner as glp

    assert GustoConfig().viol_tol >= 1e-3

    calls = []

    class FakeScpSolver:
        def __init__(self, p0, goal, n_knots, dt, *args, **kwargs):
            self.p0 = np.asarray(p0, dtype=float)
            self.goal = np.asarray(goal, dtype=float)
            self.n_knots = int(n_knots)
            self.dt = float(dt)

        def solve_trajectory(self, ref, *args, **kwargs):
            calls.append((self.n_knots, self.n_knots * self.dt, np.asarray(ref, dtype=float).copy()))
            X = np.linspace(self.p0, self.goal, self.n_knots + 1)
            if len(calls) < 3:
                # Place middle knot right on obstacle at [1.0, 0.0, 0.0] to trigger clearance retry
                X[self.n_knots // 2] = np.array([1.0, 0.0, 0.0])
            else:
                # Attempt 3 succeeds cleanly around obstacle
                s = np.linspace(0.0, 1.0, self.n_knots + 1)
                X[:, 1] += 0.5 * np.sin(np.pi * s)
            V = np.zeros_like(X)
            A = np.zeros((self.n_knots, 3), dtype=float)
            return True, True, 3, "solved", 0.0, 0.0, X, V, A

    fake_cpp = types.SimpleNamespace(HAS_OSQP=True, ScpSubproblemSolver=FakeScpSolver)
    monkeypatch.setattr(glp, "_cpp", fake_cpp)

    class FakeGrid:
        resolution = 0.05

        def is_occupied_world(self, *_a):
            return False

    bounds = ([-0.5, -1.5, -1.0], [2.5, 1.5, 1.0])
    planner = GustoLocalPlanner(
        route=densify([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], 0.25),
        grid=FakeGrid(),
        bounds=bounds,
        wrench_envelope=_make_wrench_envelope(),
        mass=3.216,
        inertia=0.0136,
        v_max=0.15,
        depth_inflation=0.20,
    )
    # Bypass LocalGuide A* to keep the unit test OSQP-free and deterministic
    wps = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=float)
    monkeypatch.setattr(planner._guide, "walked_goal", lambda _p: (np.array([2.0, 0.0, 0.0]), True))
    monkeypatch.setattr(planner._guide, "guide_waypoints", lambda _p, _g: wps.copy())
    monkeypatch.setattr(planner._guide, "truncate_waypoints", lambda w: (w, False))

    depth_obs = np.array([[1.0, -0.05, 0.0]], dtype=float)
    empty_static = np.zeros((0, 3), dtype=float)
    plan = planner.plan(np.zeros(3), np.zeros(3), empty_static, depth_obs)

    assert not plan.replan_failure
    assert len(calls) == 3
    # Attempt 1 -> 2 -> 3 did NOT stretch time on clearance failures, but DID increase n_knots
    assert calls[1][1] == pytest.approx(calls[0][1])
    assert calls[2][1] == pytest.approx(calls[0][1])
    assert calls[1][0] > calls[0][0]
    assert calls[2][0] > calls[1][0]
    # Attempt 3 nudged intermediate guide waypoint away from [1.0, 0.0, 0.0]
    assert float(np.max(np.abs(calls[2][2][:, 1]))) > 0.1


def test_gusto_medium4_per_knot_max_violation_and_post_viol_tol(monkeypatch):
    """M-2: Solver receives knot-scaled viol_tol matching C++ sum check; post_viol_tol gates per-knot max."""
    import types
    import sobits_intball2_gnc.guidance.planners.scp_gusto.gusto_local_planner as glp

    # 20 knots each with 0.0005 m violation (< 1e-3): sum is 0.010 (> 1e-3), max is 0.0005 (<= 1e-3)
    depth_pts = np.array([[1.0, 0.0, 0.0]], dtype=float)
    tree = cKDTree(depth_pts)
    # depth_inflation=0.20, half_res=0.025 -> center dist 0.2245 gives surf=0.1995 -> viol=0.0005
    knots = np.tile(np.array([[1.0, 0.2245, 0.0]]), (20, 1))
    viol = glp._true_point_violation(knots, tree, None, 0.05, 0.20, 0.15)
    assert viol == pytest.approx(0.0005, abs=1e-9)

    seen_calls = []

    def _cpp_sum_violation(X_arr, d_pts, s_pts, res, d_inf, w_inf):
        half_res = 0.5 * float(res)
        total = 0.0
        for xk in X_arr[1:]:
            if len(d_pts) > 0:
                surf = float(np.min(np.linalg.norm(d_pts - xk, axis=1))) - half_res
                if surf < d_inf:
                    total += d_inf - surf
            if len(s_pts) > 0:
                surf = float(np.min(np.linalg.norm(s_pts - xk, axis=1))) - half_res
                if surf < w_inf:
                    total += w_inf - surf
        return total

    class FakeScpSolver:
        def __init__(self, p0, goal, n_knots, dt, *args, **kwargs):
            self.p0 = np.asarray(p0, dtype=float)
            self.goal = np.asarray(goal, dtype=float)
            self.n_knots = int(n_knots)

        def solve_trajectory(self, ref, d_pts, s_pts, res, k_d, k_s, spacing, d_inf, bd, w_inf, bw,
                             rho0, rmin, rmax, step_tol, viol_tol, max_iter, **kwargs):
            X = np.linspace(self.p0, self.goal, self.n_knots + 1)
            X[1:-1, 0] = 1.0
            X[1:-1, 1] = 0.2245  # 0.0005 m violation at every interior knot (k=1..n_knots-1)
            V = np.zeros_like(X)
            A = np.zeros((self.n_knots, 3), dtype=float)
            total_viol = _cpp_sum_violation(X, d_pts, s_pts, res, d_inf, w_inf)
            # Replicate C++ scp_gusto_solver.cpp:688-691 summed-violation rejection
            ok = total_viol <= viol_tol
            seen_calls.append((self.n_knots, float(viol_tol), float(total_viol), ok))
            return ok, ok, 2, ("solved" if ok else "viol_tol_exceeded"), 0.0, float(total_viol), X, V, A

    fake_cpp = types.SimpleNamespace(HAS_OSQP=True, ScpSubproblemSolver=FakeScpSolver)
    monkeypatch.setattr(glp, "_cpp", fake_cpp)

    class FakeGrid:
        resolution = 0.05

        def is_occupied_world(self, *_a):
            return False

    def _build_planner(cfg_obj):
        p = GustoLocalPlanner(
            route=densify([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], 0.25),
            grid=FakeGrid(),
            bounds=([-0.5, -1.5, -1.0], [2.5, 1.5, 1.0]),
            wrench_envelope=_make_wrench_envelope(),
            mass=3.216,
            inertia=0.0136,
            v_max=0.15,
            depth_inflation=0.20,
            config=cfg_obj,
        )
        wps = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=float)
        monkeypatch.setattr(p._guide, "walked_goal", lambda _p: (np.array([2.0, 0.0, 0.0]), True))
        monkeypatch.setattr(p._guide, "guide_waypoints", lambda _p, _g: wps.copy())
        monkeypatch.setattr(p._guide, "truncate_waypoints", lambda w: (w, False))
        return p

    # 1) Default config (viol_tol=1e-3, post_viol_tol=1e-3): sum exceeds 1e-3, but scaled solver_viol_tol
    #    allows C++ to succeed while per-knot max (0.0005) passes post_viol_tol (1e-3).
    planner = _build_planner(GustoConfig())
    plan = planner.plan(np.zeros(3), np.zeros(3), np.zeros((0, 3)), depth_pts)
    assert not plan.replan_failure
    assert len(seen_calls) == 1
    n_k, passed_tol, total_viol, ok = seen_calls[0]
    assert total_viol > 1e-3
    assert passed_tol == pytest.approx(1e-3 * max(1, n_k - 1))
    assert ok is True

    # 2) Tighter post_viol_tol (1e-4) rejects the 0.0005 m per-knot violation even though C++ passed.
    seen_calls.clear()
    planner_strict = _build_planner(GustoConfig(viol_tol=1e-3, post_viol_tol=1e-4, max_time_retries=0))
    with pytest.raises(GustoPlanError, match="scp gusto failed"):
        planner_strict.plan(np.zeros(3), np.zeros(3), np.zeros((0, 3)), depth_pts)
    assert len(seen_calls) == 1
    assert seen_calls[0][3] is True
