"""Unit tests for IpcMpcLocalPlanner (direct_ipc) and TrackerBuilder wiring."""
import numpy as np
import pytest

try:
    import sobits_intball2_gnc_cpp
except ImportError:
    sobits_intball2_gnc_cpp = None

HAS_IPC_MPC = bool(getattr(sobits_intball2_gnc_cpp, "HAS_IPC_MPC", False))

from sobits_intball2_gnc.guidance.executor.planning_context import PlanningContext
from sobits_intball2_gnc.guidance.executor.tracker_builder import (
    TrackerBuilder,
    TrajectoryBuildError,
)
from sobits_intball2_gnc.guidance.guidance_params import (
    GUIDANCE_PARAM_DEFAULTS,
    _GOAL_EXECUTE_PARAMS,
)
from sobits_intball2_gnc.guidance.trajectory_tracking.direct_force_tracker import (
    DirectForceTracker,
)
from sobits_intball2_gnc.guidance.planners.common.local_plan import LocalPlanError
from sobits_intball2_gnc.guidance.planners.ipc_mpc.ipc_mpc_local_planner import (
    IpcMpcConfig,
    IpcMpcLocalPlanner,
    has_ipc_mpc,
)
from sobits_intball2_gnc.guidance.search.obstacle_map import ObstacleSnapshot

requires_ipc_mpc = pytest.mark.skipif(
    not HAS_IPC_MPC,
    reason="sobits_intball2_gnc_cpp built without OSQP (HAS_IPC_MPC=False)",
)


def _box_wrench_envelope(f_max=(0.181, 0.0996, 0.122), t_max=(0.008, 0.008, 0.008)):
    """Simple 12-face axis-aligned 6-DoF wrench box for fast unit tests."""
    H = np.vstack([np.eye(6), -np.eye(6)])
    g = np.array(list(f_max) + list(t_max) + list(f_max) + list(t_max), dtype=float)
    return H, g


class _DummyLogger:
    def info(self, _m):
        pass

    def warn(self, _m):
        pass

    def error(self, _m):
        pass


class _DummyTf:
    def get_pose(self):
        return (np.array([10.95, -5.0, 4.9]), np.array([0.0, 0.0, 0.0, 1.0]), 1.0)


def test_guidance_params_expose_ipc_keys():
    for key in (
        "ipc_local_max_vel",
        "ipc_control_dt",
        "ipc_horizon",
        "ipc_mpc_dt",
        "ipc_goal_facing_hold_m",
        "ipc_path_facing_max_rate_deg",
        "ipc_stale_timeout",
    ):
        assert f"guidance.{key}" in GUIDANCE_PARAM_DEFAULTS
        assert key in _GOAL_EXECUTE_PARAMS


def test_direct_ipc_rejects_look_at_and_missing_osqp(monkeypatch):
    builder = TrackerBuilder(
        _DummyTf(),
        lambda _s: True,
        _DummyLogger(),
        target_speed=0.15,
        max_accel=0.03,
        max_angular_rate=0.5,
        wrench_envelope=_box_wrench_envelope(),
        mass=3.216,
        inertia=0.0136,
    )
    ctx_look_at = PlanningContext(
        p0=[10.95, -5.0, 4.9],
        q0=[0.0, 0.0, 0.0, 1.0],
        p_target=[10.95, -6.5, 4.9],
        wrench_envelope=_box_wrench_envelope(),
        mass=3.216,
        attitude_mode="look_at",
    )
    with pytest.raises(TrajectoryBuildError, match="look_at"):
        builder.build_from_context("direct_ipc", ctx_look_at, {"async_solve": False})

    ctx_via = PlanningContext(
        p0=[10.95, -5.0, 4.9],
        q0=[0.0, 0.0, 0.0, 1.0],
        p_target=[10.95, -6.5, 4.9],
        via_waypoints=[[10.95, -5.75, 4.9]],
        wrench_envelope=_box_wrench_envelope(),
        mass=3.216,
        attitude_mode="face_travel",
    )
    with pytest.raises(TrajectoryBuildError, match="via_waypoints"):
        builder.build_from_context("direct_ipc", ctx_via, {"async_solve": False})

    # Verify clean gating when HAS_IPC_MPC is False
    if sobits_intball2_gnc_cpp is not None:
        monkeypatch.setattr(sobits_intball2_gnc_cpp, "HAS_IPC_MPC", False, raising=False)
    assert not has_ipc_mpc()
    if sobits_intball2_gnc_cpp is not None:
        with pytest.raises(ImportError, match="HAS_IPC_MPC=False"):
            IpcMpcLocalPlanner(
                np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
                [1.0, 0.0, 0.0],
                wrench_envelope=_box_wrench_envelope(),
                mass=3.216,
            )
    ctx_ok = builder.make_context(
        p0=[10.95, -5.0, 4.9],
        q0=[0.0, 0.0, 0.0, 1.0],
        p_target=[10.95, -6.5, 4.9],
        attitude_mode="face_travel",
    )
    with pytest.raises(TrajectoryBuildError, match="HAS_IPC_MPC=False"):
        builder.build_from_context("direct_ipc", ctx_ok, {"async_solve": False})


@requires_ipc_mpc
def test_ipc_mpc_goal_seeking_smoke():
    p0 = np.array([10.95, -5.0, 4.9])
    goal = np.array([10.95, -7.0, 4.9])
    route = np.vstack([p0, goal])
    cfg = IpcMpcConfig(v_max=0.15, horizon=20, mpc_dt=0.35)
    planner = IpcMpcLocalPlanner(
        route,
        goal,
        wrench_envelope=_box_wrench_envelope(),
        mass=3.216,
        config=cfg,
    )
    plan = planner.solve(
        p0,
        np.zeros(3),
        np.array([0.0, 0.0, 0.0, 1.0]),
        np.zeros(3),
        obs_snapshot=None,
        t_now=0.0,
        initial=True,
    )
    assert plan.p_seq.shape == (cfg.horizon + 1, 3)
    assert plan.v_seq.shape == (cfg.horizon + 1, 3)
    assert plan.a_seq.shape == (cfg.horizon, 3)
    assert np.all(np.isfinite(plan.p_seq))
    assert np.all(np.isfinite(plan.v_seq))
    assert np.all(np.isfinite(plan.a_seq))
    assert np.linalg.norm(goal - plan.p_seq[-1]) < np.linalg.norm(goal - p0)
    assert np.linalg.norm(plan.a_seq[0]) > 1e-6


@requires_ipc_mpc
def test_ipc_mpc_corridor_two_layer_inflation_and_sfc_rebuild(monkeypatch):
    p0 = np.array([10.95, -5.0, 4.9])
    goal = np.array([10.95, -7.0, 4.9])
    route = np.vstack([p0, goal])
    planner = IpcMpcLocalPlanner(
        route,
        goal,
        wrench_envelope=_box_wrench_envelope(),
        mass=3.216,
    )

    recorded_inflations = []
    orig_build = sobits_intball2_gnc_cpp.build_corridor_planes

    def _spy_build(wps, point_sets, **kwargs):
        recorded_inflations.append([float(infl) for _, infl in point_sets])
        return orig_build(wps, point_sets, **kwargs)

    monkeypatch.setattr(planner._cpp, "build_corridor_planes", _spy_build)

    # Wall points offset +0.55 m in +x (static, 0.15 m inflation) and depth obstacle offset -0.55 m in -x (0.20 m inflation)
    static_pts = np.array([[11.50, -5.5, 4.9], [11.50, -6.0, 4.9], [11.50, -6.5, 4.9]])
    depth_pts = np.array([[10.40, -5.8, 4.9], [10.40, -6.2, 4.9]])

    snap1 = ObstacleSnapshot(
        version=1,
        static_points=static_pts,
        depth_points=depth_pts,
        static_esdf=None,
        depth_stamp=1.0,
        depth_point_count=len(depth_pts),
        static_point_count=len(static_pts),
        inflation=0.20,
    )

    plan1 = planner.solve(
        p0, np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(3), snap1, t_now=0.0, initial=True
    )
    assert plan1.info["n_sfc_builds"] == 1
    assert plan1.info["n_corridors"] >= 1
    assert plan1.info["n_static_points"] == len(static_pts)
    assert plan1.info["n_depth_points"] == len(depth_pts)
    # 2-layer inflation: depth=0.20 m, static=0.15 m
    assert recorded_inflations[-1] == pytest.approx([0.20, 0.15])

    # Unchanged (depth_stamp, len(depth_points)) and small move -> SFC cache reused
    plan2 = planner.solve(
        p0 + np.array([0.0, -0.05, 0.0]),
        np.array([0.0, -0.05, 0.0]),
        np.array([0.0, 0.0, 0.0, 1.0]),
        plan1.a_seq[0],
        snap1,
        t_now=0.10,
        initial=False,
    )
    assert plan2.info["n_sfc_builds"] == 1

    # A new depth frame with the same points far from the guide does not rebuild
    snap2 = ObstacleSnapshot(
        version=2,
        static_points=static_pts,
        depth_points=depth_pts,
        static_esdf=None,
        depth_stamp=1.5,
        depth_point_count=len(depth_pts),
        static_point_count=len(static_pts),
        inflation=0.20,
    )
    plan3 = planner.solve(
        p0 + np.array([0.0, -0.08, 0.0]),
        np.array([0.0, -0.05, 0.0]),
        np.array([0.0, 0.0, 0.0, 1.0]),
        plan2.a_seq[0],
        snap2,
        t_now=0.50,
        initial=False,
    )
    assert plan3.info["n_sfc_builds"] == 1

    # A large change of the cloud rebuilds once 0.4 s have passed
    far = np.array([[10.40, -5.8 - 0.01 * k, 4.9] for k in range(60)])
    depth_pts_more = np.vstack([depth_pts, far])
    snap3 = ObstacleSnapshot(
        version=3,
        static_points=static_pts,
        depth_points=depth_pts_more,
        static_esdf=None,
        depth_stamp=2.0,
        depth_point_count=len(depth_pts_more),
        static_point_count=len(static_pts),
        inflation=0.20,
    )
    plan4 = planner.solve(
        p0 + np.array([0.0, -0.10, 0.0]),
        np.array([0.0, -0.05, 0.0]),
        np.array([0.0, 0.0, 0.0, 1.0]),
        plan3.a_seq[0],
        snap3,
        t_now=0.60,
        initial=False,
    )
    assert plan4.info["n_sfc_builds"] == 2
    assert np.all(np.isfinite(plan4.p_seq))

    # A point that lands on the guide rebuilds after the short interference period
    on_guide = np.vstack([depth_pts_more, [[10.95, -6.2, 4.9]]])
    snap4 = ObstacleSnapshot(
        version=4,
        static_points=static_pts,
        depth_points=on_guide,
        static_esdf=None,
        depth_stamp=2.1,
        depth_point_count=len(on_guide),
        static_point_count=len(static_pts),
        inflation=0.20,
    )
    try:
        planner.solve(
            p0 + np.array([0.0, -0.12, 0.0]),
            np.array([0.0, -0.05, 0.0]),
            np.array([0.0, 0.0, 0.0, 1.0]),
            plan4.a_seq[0],
            snap4,
            t_now=0.85,
            initial=False,
        )
    except LocalPlanError:
        pass  # the point sits on the route: stopping is the safe answer
    assert planner.n_sfc_builds == 3


@requires_ipc_mpc
def test_tracker_builder_wires_direct_ipc():
    vel_calls = []
    builder = TrackerBuilder(
        _DummyTf(),
        lambda _s: True,
        _DummyLogger(),
        target_speed=0.15,
        max_accel=0.03,
        max_angular_rate=0.5,
        wrench_envelope=_box_wrench_envelope(),
        mass=3.216,
        inertia=0.0136,
        velocity_fn=lambda: (vel_calls.append(1) or np.zeros(3)),
        angular_velocity_fn=lambda: np.zeros(3),
    )
    ctx = builder.make_context(
        p0=[10.95, -5.0, 4.9],
        q0=[0.0, 0.0, 0.0, 1.0],
        p_target=[10.95, -6.5, 4.9],
        attitude_mode="face_travel",
    )
    tracker, traj = builder.build_from_context(
        "direct_ipc", ctx, {"horizon": 15, "async_solve": False}
    )
    try:
        assert traj is None
        assert isinstance(tracker, DirectForceTracker)
        p, v, a, q = tracker.sample(0.0)
        assert np.all(np.isfinite(p)) and np.all(np.isfinite(a))
        assert tracker.last_direct_force is not None
        assert len(vel_calls) == 1
    finally:
        tracker.close()


@requires_ipc_mpc
def test_ipc_mpc_envelope_no_double_scaling_parity():
    raw_f_max = (0.181, 0.0996, 0.122)
    raw_t_max = (0.008, 0.008, 0.008)
    H_raw, g_raw = _box_wrench_envelope(f_max=raw_f_max, t_max=raw_t_max)
    # Production wrench_envelope arrives pre-scaled by 0.70
    prod_env = (H_raw, g_raw * 0.70)
    cfg = IpcMpcConfig(envelope_safety=0.58, input_envelope_safety=0.70)
    planner = IpcMpcLocalPlanner(
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        [1.0, 0.0, 0.0],
        wrench_envelope=prod_env,
        mass=3.216,
        config=cfg,
    )
    # Should equal raw * 0.58, NOT raw * 0.70 * 0.58
    np.testing.assert_allclose(planner._h_body, g_raw * 0.58, rtol=1e-12, atol=1e-12)

    # Fallback wrench_envelope=None scales unscaled default box once by envelope_safety
    planner_none = IpcMpcLocalPlanner(
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        [1.0, 0.0, 0.0],
        wrench_envelope=None,
        mass=3.216,
        config=cfg,
    )
    expected_default = np.array(list(raw_f_max) + list(raw_f_max), dtype=float) * 0.58
    np.testing.assert_allclose(planner_none._h_body, expected_default, rtol=1e-12, atol=1e-12)

    with pytest.raises(ValueError, match="envelope_safety"):
        IpcMpcLocalPlanner(
            np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
            [1.0, 0.0, 0.0],
            wrench_envelope=prod_env,
            mass=3.216,
            config=IpcMpcConfig(input_envelope_safety=0.0),
        )


@requires_ipc_mpc
def test_ipc_mpc_solver_failure_and_non_finite_output(monkeypatch):
    p0 = np.array([10.95, -5.0, 4.9])
    goal = np.array([10.95, -7.0, 4.9])
    planner = IpcMpcLocalPlanner(
        np.vstack([p0, goal]),
        goal,
        wrench_envelope=_box_wrench_envelope(),
        mass=3.216,
    )

    monkeypatch.setattr(
        planner._cpp,
        "solve_ipc_mpc",
        lambda **_kw: {"success": False, "status": "primal_infeasible"},
    )
    with pytest.raises(LocalPlanError, match="primal_infeasible"):
        planner.solve(
            p0, np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(3), initial=True
        )

    N = planner.config.horizon
    nan_P = np.zeros((N + 1, 3), dtype=float)
    nan_P[1, 0] = np.nan
    monkeypatch.setattr(
        planner._cpp,
        "solve_ipc_mpc",
        lambda **_kw: {
            "success": True,
            "status": "solved",
            "P": nan_P,
            "V": np.zeros((N + 1, 3), dtype=float),
            "A": np.zeros((N + 1, 3), dtype=float),
            "U": np.zeros((N, 3), dtype=float),
            "max_slack": 0.0,
        },
    )
    with pytest.raises(LocalPlanError, match="non-finite"):
        planner.solve(
            p0, np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(3), initial=True
        )


@requires_ipc_mpc
def test_ipc_mpc_non_identity_quaternion():
    p0 = np.array([10.95, -5.0, 4.9])
    goal = np.array([10.95, -7.0, 4.9])
    cfg = IpcMpcConfig(v_max=0.15, horizon=15, mpc_dt=0.35)
    planner = IpcMpcLocalPlanner(
        np.vstack([p0, goal]),
        goal,
        wrench_envelope=_box_wrench_envelope(),
        mass=3.216,
        config=cfg,
    )
    # 90-degree yaw rotation around Z swaps body X and Y axes in world frame
    q_yaw90 = np.array([0.0, 0.0, np.sin(np.pi / 4.0), np.cos(np.pi / 4.0)])
    Hw_id, _ = planner._envelope_world(np.array([0.0, 0.0, 0.0, 1.0]))
    Hw_rot, _ = planner._envelope_world(q_yaw90)
    assert not np.allclose(Hw_id, Hw_rot)

    plan = planner.solve(
        p0, np.zeros(3), q_yaw90, np.zeros(3), obs_snapshot=None, t_now=0.0, initial=True
    )
    assert np.all(np.isfinite(plan.p_seq))
    assert np.all(np.isfinite(plan.a_seq))
    assert np.linalg.norm(goal - plan.p_seq[-1]) < np.linalg.norm(goal - p0)


@requires_ipc_mpc
def test_tracker_builder_direct_ipc_reference_route_and_local_plan_error(monkeypatch):
    builder = TrackerBuilder(
        _DummyTf(),
        lambda _s: True,
        _DummyLogger(),
        target_speed=0.15,
        max_accel=0.03,
        max_angular_rate=0.5,
        wrench_envelope=_box_wrench_envelope(),
        mass=3.216,
        inertia=0.0136,
    )
    ref_route = [
        [10.95, -5.0, 4.9],
        [11.05, -5.75, 4.9],
        [10.95, -6.5, 4.9],
    ]
    ctx = builder.make_context(
        p0=[10.95, -5.0, 4.9],
        q0=[0.0, 0.0, 0.0, 1.0],
        p_target=[10.95, -6.5, 4.9],
        reference_route=ref_route,
        attitude_mode="face_travel",
    )
    tracker, traj = builder.build_from_context(
        "direct_ipc", ctx, {"horizon": 15, "async_solve": False}
    )
    try:
        assert traj is None
        assert isinstance(tracker, DirectForceTracker)
        # The route is not densified: one corridor segment per global-route segment
        assert len(tracker._planner._route_pts) == len(ref_route)
    finally:
        tracker.close()

    # LocalPlanError during initial solve must be caught as TrajectoryBuildError (not NameError)
    def _fail_solve(*_args, **_kwargs):
        raise LocalPlanError("simulated initial solve failure")

    monkeypatch.setattr(IpcMpcLocalPlanner, "solve", _fail_solve)
    with pytest.raises(TrajectoryBuildError, match="initial plan failed"):
        builder.build_from_context(
            "direct_ipc", ctx, {"horizon": 15, "async_solve": False}
        )


def _person_snapshot(points, version=1):
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    return ObstacleSnapshot(
        version=version,
        static_points=np.zeros((0, 3)),
        depth_points=pts,
        static_esdf=None,
        depth_stamp=float(version),
        depth_point_count=len(pts),
        static_point_count=0,
        inflation=0.20,
    )


def _blocked_planner():
    """Straight route along -y with an obstacle on it, known to the grid and depth points."""
    grid = sobits_intball2_gnc_cpp.OccupancyGrid(0.05, 0.20)
    centre = np.array([10.95, -5.8, 4.9])
    grid.add_box(list(centre), [0.15, 0.15, 0.15])
    bounds = (np.array([9.0, -9.0, 3.0]), np.array([13.0, -3.0, 7.0]))
    p0 = np.array([10.95, -5.0, 4.9])
    goal = np.array([10.95, -7.0, 4.9])
    planner = IpcMpcLocalPlanner(
        np.vstack([p0, goal]),
        goal,
        wrench_envelope=_box_wrench_envelope(),
        mass=3.216,
        grid=grid,
        bounds=bounds,
    )
    return planner, p0, centre


@requires_ipc_mpc
def test_ipc_mpc_detours_around_obstacle_on_the_route():
    planner, p0, centre = _blocked_planner()
    snap = _person_snapshot([centre])
    plan = planner.solve(
        p0, np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(3), snap,
        t_now=0.0, initial=True,
    )
    wps = planner._guide_wps
    assert len(wps) >= 3  # bent around the obstacle, not the straight route
    assert np.min(np.linalg.norm(plan.p_seq - centre, axis=1)) >= 0.15


@requires_ipc_mpc
def test_ipc_mpc_without_grid_keeps_the_straight_guide():
    planner, p0, _ = _blocked_planner()
    plain = IpcMpcLocalPlanner(
        planner._route_pts, planner._goal, _box_wrench_envelope(), 3.216
    )
    plain.solve(
        p0, np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(3), None,
        t_now=0.0, initial=True,
    )
    assert len(plain._guide_wps) == 2


@requires_ipc_mpc
def test_ipc_mpc_stops_when_the_corridor_cannot_be_built(monkeypatch):
    planner, p0, centre = _blocked_planner()
    monkeypatch.setattr(
        planner._cpp,
        "build_corridor_planes",
        lambda *a, **k: (False, "forced", [], 0, 0),
    )
    with pytest.raises(LocalPlanError, match="corridor build failed"):
        planner.solve(
            p0, np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(3),
            _person_snapshot([centre]), t_now=0.0, initial=True,
        )


@requires_ipc_mpc
def test_ipc_mpc_stops_when_the_horizon_touches_a_point():
    planner, p0, _ = _blocked_planner()
    P = np.linspace(p0, p0 + np.array([0.0, -1.0, 0.0]), 20)
    on_path = _person_snapshot([P[10] + np.array([0.05, 0.0, 0.0])])
    with pytest.raises(LocalPlanError, match="depth_points clearance"):
        planner._check_horizon_clearance(P, on_path)
    far = _person_snapshot([P[10] + np.array([0.5, 0.0, 0.0])])
    planner._check_horizon_clearance(P, far)


@requires_ipc_mpc
def test_direct_force_tracker_forwards_a_replaced_grid_to_the_planner():
    planner, _, _ = _blocked_planner()
    tracker = DirectForceTracker.__new__(DirectForceTracker)
    tracker._planner = planner
    new_grid = sobits_intball2_gnc_cpp.OccupancyGrid(0.05, 0.20)
    tracker.set_obstacle_grid(new_grid)
    assert planner._guide.grid is new_grid
