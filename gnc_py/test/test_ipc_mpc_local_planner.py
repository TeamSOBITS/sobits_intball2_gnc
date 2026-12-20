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
from sobits_intball2_gnc.guidance.search.obstacle_types import ObstacleSnapshot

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
    recorded_kwargs = []
    orig_build = sobits_intball2_gnc_cpp.build_ipc_corridor_planes

    def _spy_build(wps, point_sets, **kwargs):
        recorded_inflations.append([float(infl) for _, infl in point_sets])
        recorded_kwargs.append(dict(kwargs))
        return orig_build(wps, point_sets, **kwargs)

    monkeypatch.setattr(planner._cpp, "build_ipc_corridor_planes", _spy_build)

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
    assert plan1.info["sfc_backend"] == "firi"
    # 2-layer inflation: depth=0.20 m, static=0.15 m + IP-00 FIRI backend & half_res=0.025 m
    assert recorded_inflations[-1] == pytest.approx([0.20, 0.15])
    assert recorded_kwargs[-1]["sfc_backend"] == "firi"
    assert recorded_kwargs[-1]["voxel_half_res_m"] == pytest.approx(0.025)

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

    # A point that lands on the guide triggers interference rebuild; with EMVP singular
    # check (dist < 1e-3), corridor build cleanly raises LocalPlanError rather than accepting.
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
    with pytest.raises(LocalPlanError):
        planner.solve(
            p0 + np.array([0.0, -0.12, 0.0]),
            np.array([0.0, -0.05, 0.0]),
            np.array([0.0, 0.0, 0.0, 1.0]),
            plan4.a_seq[0],
            snap4,
            t_now=0.85,
            initial=False,
        )
    # Previous valid corridors must NOT be wiped on failed rebuild (IP-M2)
    assert len(planner.corridors) >= 1


def _make_dummy_obstacle_map():
    from types import SimpleNamespace

    grid = sobits_intball2_gnc_cpp.OccupancyGrid(0.05, 0.20)
    bounds = (np.array([9.0, -9.0, 3.0]), np.array([13.0, -3.0, 7.0]))
    return SimpleNamespace(
        grid=grid,
        depth_bounds=bounds,
        uses_depth=True,
        static_points=np.zeros((0, 3)),
        sensor_fresh_fn=None,
        depth_occupied_cells=lambda: np.zeros((0, 3)),
        snapshot=lambda include_esdf=False: _person_snapshot([]),
        add_listener=lambda _cb: None,
    )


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
        obstacle_map=_make_dummy_obstacle_map(),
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
            "max_sfc_slack": 0.0,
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
        obstacle_map=_make_dummy_obstacle_map(),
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
        # Route is densified to <= 0.25 m spacing (SFC rebuild throttling stays ON)
        route_pts = tracker._planner._route_pts
        assert len(route_pts) > len(ref_route)
        seg_lens = np.linalg.norm(np.diff(route_pts, axis=0), axis=1)
        assert float(np.max(seg_lens)) <= 0.25 + 1e-6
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


def _person_snapshot(points, version=1, static_points=None):
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    s_pts = (
        np.zeros((0, 3), dtype=float)
        if static_points is None
        else np.asarray(static_points, dtype=float).reshape(-1, 3)
    )
    return ObstacleSnapshot(
        version=version,
        static_points=s_pts,
        depth_points=pts,
        static_esdf=None,
        depth_stamp=float(version),
        depth_point_count=len(pts),
        static_point_count=len(s_pts),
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
        "build_ipc_corridor_planes",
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
def test_ipc_mpc_sfc_backend_validation_and_widened_crop_pad(monkeypatch):
    """IP-00: Validate sfc_backend choices, default 'firi', and crop pad >= 1.125 m."""
    p0 = np.array([10.95, -5.0, 4.9])
    goal = np.array([10.95, -7.0, 4.9])
    route = np.vstack([p0, goal])

    assert IpcMpcConfig().sfc_backend == "firi"
    assert IpcMpcConfig().sfc_voxel_half_res_m == pytest.approx(0.025)

    with pytest.raises(ValueError, match="sfc_backend"):
        IpcMpcLocalPlanner(
            route, goal, _box_wrench_envelope(), 3.216,
            config=IpcMpcConfig(sfc_backend="unknown"),
        )

    # Point at +1.05 m lateral offset lies outside old 0.95 m pad but inside new >= 1.125 m pad.
    far_edge_pt = np.array([[10.95 + 1.05, -6.0, 4.9]])
    snap = _person_snapshot(far_edge_pt)

    orig_build = sobits_intball2_gnc_cpp.build_ipc_corridor_planes
    for backend in ("box", "emvp", "firi"):
        planner = IpcMpcLocalPlanner(
            route, goal, _box_wrench_envelope(), 3.216,
            config=IpcMpcConfig(sfc_backend=backend),
        )
        seen_counts = []

        def _spy(wps, point_sets, _orig=orig_build, _counts=seen_counts, **kwargs):
            _counts.append(sum(len(pts) for pts, _ in point_sets))
            return _orig(wps, point_sets, **kwargs)

        monkeypatch.setattr(planner._cpp, "build_ipc_corridor_planes", _spy)
        plan = planner.solve(
            p0, np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(3), snap,
            t_now=0.0, initial=True,
        )
        assert plan.info["sfc_backend"] == backend
        assert seen_counts[-1] == 1, f"1.05 m point was cropped out under backend={backend}"


@requires_ipc_mpc
def test_ipc_mpc_slack_gate_rejects_excessive_slack(monkeypatch):
    """IP-01: Planner rejects heavily slacked QP solutions via max_accept_sfc_slack_m."""
    p0 = np.array([10.95, -5.0, 4.9])
    goal = np.array([10.95, -7.0, 4.9])
    cfg = IpcMpcConfig(max_accept_sfc_slack_m=0.02)
    planner = IpcMpcLocalPlanner(
        np.vstack([p0, goal]), goal, _box_wrench_envelope(), 3.216, config=cfg
    )
    N = cfg.horizon
    monkeypatch.setattr(
        planner._cpp,
        "solve_ipc_mpc",
        lambda **_kw: {
            "success": True,
            "status": "solved",
            "P": np.tile(p0, (N + 1, 1)),
            "V": np.zeros((N + 1, 3), dtype=float),
            "A": np.zeros((N + 1, 3), dtype=float),
            "U": np.zeros((N, 3), dtype=float),
            "max_slack": 0.08,
            "max_sfc_slack": 0.08,
        },
    )
    with pytest.raises(LocalPlanError, match="SFC slack"):
        planner.solve(
            p0, np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(3), initial=True
        )


@requires_ipc_mpc
def test_ipc_mpc_preserves_corridors_near_goal_and_empty_cloud():
    """IP-M2: Never wipe cached corridors to [] near goal (has_valid_seg==False) or on empty cloud."""
    p0 = np.array([10.95, -5.0, 4.9])
    goal = np.array([10.95, -7.0, 4.9])
    route = np.vstack([p0, goal])
    planner = IpcMpcLocalPlanner(route, goal, _box_wrench_envelope(), 3.216)

    wall_pts = np.array([[11.45, -5.5, 4.9], [11.45, -6.5, 4.9], [11.45, -7.0, 4.9]])
    snap_obs = _person_snapshot([], version=1, static_points=wall_pts)

    plan1 = planner.solve(
        p0, np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(3), snap_obs,
        t_now=0.0, initial=True,
    )
    assert plan1.info["n_corridors"] >= 1
    assert len(planner.corridors) >= 1

    # 1) Arrive within <= 1e-4 m of goal (has_valid_seg == False) -> must preserve corridor
    near_goal = goal + np.array([0.0, 1e-5, 0.0])
    plan_goal = planner.solve(
        near_goal, np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(3), snap_obs,
        t_now=2.0, initial=False,
    )
    assert plan_goal.info["n_corridors"] >= 1
    assert len(planner.corridors) >= 1

    # 2) Temporarily empty obstacle snapshot -> must NOT wipe corridors to []
    snap_empty = _person_snapshot([], version=2, static_points=np.zeros((0, 3)))
    plan_empty = planner.solve(
        p0 + np.array([0.0, -1.5, 0.0]),
        np.zeros(3),
        np.array([0.0, 0.0, 0.0, 1.0]),
        np.zeros(3),
        snap_empty,
        t_now=4.0,
        initial=True,
    )
    assert plan_empty.info["n_corridors"] >= 1
    assert len(planner.corridors) >= 1

    # 3) First tick already at goal with obstacles -> builds local hold corridor (not [])
    planner_at_goal = IpcMpcLocalPlanner(route, goal, _box_wrench_envelope(), 3.216)
    plan_hold = planner_at_goal.solve(
        near_goal, np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(3), snap_obs,
        t_now=0.0, initial=True,
    )
    assert plan_hold.info["n_corridors"] >= 1
    assert len(planner_at_goal.corridors) >= 1


@requires_ipc_mpc
def test_ipc_mpc_refreshes_corridor_from_obstacle_to_free_space(monkeypatch):
    """B1 / IP-M2 regression: exiting obstacles into free space (point_sets==[]) must rebuild fresh corridors."""
    p0 = np.array([10.95, -5.0, 4.9])
    goal = np.array([10.95, -14.0, 4.9])
    route = np.vstack([p0, goal])
    cfg = IpcMpcConfig(horizon_guide_m=3.5, max_accept_sfc_slack_m=0.02)
    planner = IpcMpcLocalPlanner(route, goal, _box_wrench_envelope(), 3.216, config=cfg)

    recorded_point_set_lens = []
    orig_build = sobits_intball2_gnc_cpp.build_ipc_corridor_planes

    def _spy_build(wps, point_sets, **kwargs):
        recorded_point_set_lens.append(len(point_sets))
        return orig_build(wps, point_sets, **kwargs)

    monkeypatch.setattr(planner._cpp, "build_ipc_corridor_planes", _spy_build)

    # Step 1: Near static wall -> builds obstacle-constrained corridor spanning y in [-5.0, -8.5].
    wall_pts = np.array([[11.45, -5.5, 4.9], [11.45, -6.5, 4.9]])
    snap = _person_snapshot([], version=1, static_points=wall_pts)
    q_id = np.array([0.0, 0.0, 0.0, 1.0])
    plan1 = planner.solve(p0, np.zeros(3), q_id, np.zeros(3), snap, t_now=0.0, initial=True)
    assert plan1.info["n_sfc_builds"] == 1
    assert plan1.info["n_static_points"] == len(wall_pts)
    assert plan1.info["max_sfc_slack"] <= 0.02
    assert recorded_point_set_lens == [1]

    # Step 2: Advance into obstacle-free space well past the stale corridor (distance to wall > 1.125 m
    # so cropped point_sets == []). Must rebuild fresh world-box corridors covering the new waypoints
    # rather than pinning to the stale corridor and failing IP-01 max_sfc_slack > 0.02 m.
    p_free = np.array([10.95, -10.5, 4.9])
    plan2 = planner.solve(
        p_free,
        np.array([0.0, -0.10, 0.0]),
        q_id,
        plan1.a_seq[0],
        snap,
        t_now=2.0,
        initial=False,
    )
    assert plan2.info["n_sfc_builds"] == 2
    assert plan2.info["n_static_points"] == 0
    assert plan2.info["n_depth_points"] == 0
    assert plan2.info["n_corridors"] >= 1
    assert plan2.info["max_sfc_slack"] <= 0.02
    assert recorded_point_set_lens == [1, 0]
    assert np.all(np.isfinite(plan2.p_seq))
    assert np.linalg.norm(goal - plan2.p_seq[-1]) < np.linalg.norm(goal - p_free)

    # Verify the refreshed corridor halfspaces actually cover the new waypoints (including p_free & tail).
    for wp in planner._guide_wps:
        assert any(
            np.all(A @ wp <= b + 1e-6) for A, b in plan2.sfc_halfspaces
        ), f"Waypoint {wp} is not contained in refreshed free-space corridor"


@requires_ipc_mpc
def test_ipc_mpc_static_clearance_floor_and_interstep_passthrough():
    """IP-M4: min_static_clearance_m >= 0.125 m AND continuous inter-step interpolation check."""
    cfg = IpcMpcConfig()
    assert cfg.min_static_clearance_m >= 0.125
    assert cfg.min_depth_clearance_m >= 0.125

    planner, p0, _ = _blocked_planner()
    P_line = np.linspace(p0, p0 + np.array([0.0, -1.0, 0.0]), 20)

    # Static wall 0.10 m from trajectory (below 0.125 m body+half-res floor, above old 0.05 m)
    near_static = _person_snapshot([], static_points=[P_line[10] + np.array([0.10, 0.0, 0.0])])
    with pytest.raises(LocalPlanError, match="static_points clearance"):
        planner._check_horizon_clearance(P_line, near_static)

    # Inter-step pass-through: two discrete knots spaced 0.30 m apart are each >= 0.15 m
    # from the obstacle at midpoint + 0.05 m lateral, so discrete-only checking misses it,
    # while continuous sub-sampling catches the 0.05 m < 0.125 m violation.
    P_coarse = np.array([[0.0, 0.0, 0.0], [0.30, 0.0, 0.0]], dtype=float)
    mid_obs = np.array([[0.15, 0.05, 0.0]], dtype=float)
    assert float(np.min(np.linalg.norm(P_coarse - mid_obs, axis=1))) > 0.15
    with pytest.raises(LocalPlanError, match="depth_points clearance"):
        planner._check_horizon_clearance(P_coarse, _person_snapshot(mid_obs))
    with pytest.raises(LocalPlanError, match="static_points clearance"):
        planner._check_horizon_clearance(P_coarse, _person_snapshot([], static_points=mid_obs))


@requires_ipc_mpc
def test_direct_force_tracker_forwards_a_replaced_grid_to_the_planner():
    planner, _, _ = _blocked_planner()
    tracker = DirectForceTracker.__new__(DirectForceTracker)
    tracker._planner = planner
    new_grid = sobits_intball2_gnc_cpp.OccupancyGrid(0.05, 0.20)
    tracker.set_obstacle_grid(new_grid)
    assert planner._guide.grid is new_grid


@requires_ipc_mpc
def test_ipc_mpc_require_guide_fail_fast_and_backward_compat():
    grid = sobits_intball2_gnc_cpp.OccupancyGrid(0.05, 0.20)
    bounds = (np.array([9.0, -9.0, 3.0]), np.array([13.0, -3.0, 7.0]))
    route = np.array([[10.95, -5.0, 4.9], [10.95, -6.5, 4.9]])
    goal = route[-1]

    # Backward-compatible default: require_guide=False allows grid=None, bounds=None
    plain = IpcMpcLocalPlanner(route, goal, _box_wrench_envelope(), 3.216)
    assert plain._guide is None

    # Partial grid/bounds always fails fast
    with pytest.raises(ValueError, match="both be provided"):
        IpcMpcLocalPlanner(route, goal, _box_wrench_envelope(), 3.216, grid=grid, bounds=None)
    with pytest.raises(ValueError, match="both be provided"):
        IpcMpcLocalPlanner(route, goal, _box_wrench_envelope(), 3.216, grid=None, bounds=bounds)

    # require_guide=True rejects missing grid, missing bounds, or <2 route points
    with pytest.raises(ValueError, match="require_guide=True"):
        IpcMpcLocalPlanner(route, goal, _box_wrench_envelope(), 3.216, require_guide=True)
    with pytest.raises(ValueError, match="route_points"):
        IpcMpcLocalPlanner(
            np.array([[10.95, -5.0, 4.9]]),
            goal,
            _box_wrench_envelope(),
            3.216,
            grid=grid,
            bounds=bounds,
            require_guide=True,
        )
    with pytest.raises(ValueError, match="route_points"):
        IpcMpcLocalPlanner(
            None,
            goal,
            _box_wrench_envelope(),
            3.216,
            grid=grid,
            bounds=bounds,
            require_guide=True,
        )

    # Valid inputs with require_guide=True succeed with active LocalGuide
    guided = IpcMpcLocalPlanner(
        route, goal, _box_wrench_envelope(), 3.216, grid=grid, bounds=bounds, require_guide=True
    )
    assert guided._guide is not None


@requires_ipc_mpc
def test_tracker_builder_direct_ipc_rejects_missing_obstacle_map():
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
        obstacle_map=None,
    )
    ctx = builder.make_context(
        p0=[10.95, -5.0, 4.9],
        q0=[0.0, 0.0, 0.0, 1.0],
        p_target=[10.95, -6.5, 4.9],
        attitude_mode="face_travel",
    )
    with pytest.raises(TrajectoryBuildError, match="require_guide=True"):
        builder.build_from_context("direct_ipc", ctx, {"horizon": 15, "async_solve": False})


@requires_ipc_mpc
def test_ipc_mpc_coupled_torque_envelope_and_residual_floor_guard():
    # Coupled 6-DoF envelope where positive torque consumes force budget on every facet
    H_f = np.vstack([np.eye(3), -np.eye(3)])
    H_t = np.vstack([np.eye(3) * 10.0, np.eye(3) * 10.0])
    H_env = np.hstack([H_f, H_t])
    h_true = np.array([0.18, 0.10, 0.12, 0.18, 0.10, 0.12], dtype=float)
    h_env = h_true * 0.70  # pre-scaled at input_envelope_safety=0.70

    cfg = IpcMpcConfig(
        horizon=12,
        envelope_safety=0.58,
        input_envelope_safety=0.70,
        dist_envelope_cap=0.90,
        max_torque_deduction_ratio=0.75,
        min_residual_ratio=0.25,
    )
    route = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    planner = IpcMpcLocalPlanner(
        route, [2.0, 0.0, 0.0], wrench_envelope=(H_env, h_env), mass=3.216, config=cfg
    )
    q_id = np.array([0.0, 0.0, 0.0, 1.0])

    # Zero torque gives exact un-subtracted inner envelope (no double-scaling)
    _, h_zero = planner._envelope_world(q_id, tau_est_body=np.zeros(3))
    np.testing.assert_allclose(h_zero, h_true * 0.58, rtol=1e-12, atol=1e-12)

    # Moderate torque where h_cap - H_tau @ tau < h_body tightens the force envelope
    tau_mod = np.array([0.010, 0.005, 0.006])
    _, h_mod = planner._envelope_world(q_id, tau_est_body=tau_mod)
    assert np.all(h_mod < h_zero)
    assert np.all(h_mod > 0.0)

    # Extreme attitude PD torque spike would drive unguarded (h_cap - H_tau @ tau) << 0;
    # residual-floor / torque-deduction cap MUST keep h_rem strictly positive and prevent stall.
    tau_extreme = np.array([0.50, 0.50, 0.50])
    assert np.all(h_true * 0.90 - H_t @ tau_extreme < 0.0)
    H_ext, h_ext = planner._envelope_world(q_id, tau_est_body=tau_extreme)
    expected_floor = np.maximum(
        cfg.min_residual_ratio * (h_true * cfg.envelope_safety),
        np.minimum(
            h_true * cfg.envelope_safety,
            h_true * (cfg.dist_envelope_cap - cfg.max_torque_deduction_ratio),
        ),
    )
    np.testing.assert_allclose(h_ext, expected_floor, rtol=1e-12, atol=1e-12)
    assert np.all(h_ext > 0.0)

    # Even under an extreme torque spike, solve() produces a non-zero forward acceleration
    plan = planner.solve(
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        q_id,
        [0.0, 0.0, 0.0],
        t_now=0.0,
        initial=True,
        tau_est_body=tau_extreme,
    )
    assert np.all(np.isfinite(plan.a_seq))
    assert float(plan.a_seq[0, 0]) > 1e-4
    assert np.all(H_ext @ (3.216 * plan.a_seq[0]) <= h_ext + 1e-9)


@requires_ipc_mpc
def test_ipc_mpc_self_estimated_tau_fallback_and_non_negative_h_guard():
    H_f = np.vstack([np.eye(3), -np.eye(3)])
    H_t = np.vstack([np.eye(3) * 10.0, np.eye(3) * 10.0])
    H_env = np.hstack([H_f, H_t])
    h_true = np.array([0.18, 0.10, 0.12, 0.18, 0.10, 0.12], dtype=float)
    h_env = h_true * 0.70

    # 1. With min_residual_ratio=0.0 and large max_torque_deduction_ratio, h_res_cap must be >= 0.0
    cfg_zero_floor = IpcMpcConfig(
        horizon=12,
        envelope_safety=0.58,
        input_envelope_safety=0.70,
        dist_envelope_cap=0.90,
        max_torque_deduction_ratio=2.0,
        min_residual_ratio=0.0,
    )
    route = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    planner_zf = IpcMpcLocalPlanner(
        route, [2.0, 0.0, 0.0], wrench_envelope=(H_env, h_env), mass=3.216, config=cfg_zero_floor
    )
    q_id = np.array([0.0, 0.0, 0.0, 1.0])
    _, h_ext = planner_zf._envelope_world(q_id, tau_est_body=np.array([0.50, 0.50, 0.50]))
    assert np.all(h_ext >= 0.0)

    # 2. initial=False + tau_est_body=None fallback regression test
    cfg = IpcMpcConfig(horizon=12)
    planner = IpcMpcLocalPlanner(
        route, [2.0, 0.0, 0.0], wrench_envelope=(H_env, h_env), mass=3.216, config=cfg
    )
    p0 = planner.solve(
        [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], q_id, [0.0, 0.0, 0.0], t_now=0.0, initial=True
    )
    assert np.all(np.isfinite(p0.a_seq))
    q_yaw = np.array([0.0, 0.0, np.sin(0.2), np.cos(0.2)])
    p1 = planner.solve(
        [0.1, 0.0, 0.0], [0.1, 0.0, 0.0], q_yaw, p0.a_seq[0], t_now=0.10, initial=False, tau_est_body=None
    )
    assert np.all(np.isfinite(p1.a_seq))
    assert np.all(np.isfinite(p1.p_seq))


def test_ipc_mpc_clearance_floors_have_real_margin_without_osqp(monkeypatch):
    """H-6: min_depth_clearance_m / min_static_clearance_m include real physical margin."""
    import types
    import sys

    cfg = IpcMpcConfig()
    assert cfg.min_depth_clearance_m >= 0.18
    assert cfg.min_static_clearance_m >= 0.16
    assert cfg.corridor_substeps >= 2

    fake_cpp = types.SimpleNamespace(HAS_IPC_MPC=True)
    monkeypatch.setitem(sys.modules, "sobits_intball2_gnc_cpp", fake_cpp)
    route = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    planner = IpcMpcLocalPlanner(route, [2.0, 0.0, 0.0], _box_wrench_envelope(), 3.216, config=cfg)

    P_line = np.linspace([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 11)
    # Depth point at 0.15 m (< 0.18 m floor, > old 0.125 m) must be rejected
    snap_bad_depth = ObstacleSnapshot(
        version=1, static_points=np.zeros((0, 3)),
        depth_points=np.array([[0.5, 0.15, 0.0]]), static_esdf=None,
        depth_stamp=1.0, depth_point_count=1, static_point_count=0, inflation=0.20,
    )
    with pytest.raises(LocalPlanError, match="depth_points clearance"):
        planner._check_horizon_clearance(P_line, snap_bad_depth)

    # Static point at 0.14 m (< 0.16 m floor, > old 0.125 m) must be rejected
    snap_bad_static = ObstacleSnapshot(
        version=1, static_points=np.array([[0.5, 0.14, 0.0]]),
        depth_points=np.zeros((0, 3)), static_esdf=None,
        depth_stamp=1.0, depth_point_count=0, static_point_count=1, inflation=0.20,
    )
    with pytest.raises(LocalPlanError, match="static_points clearance"):
        planner._check_horizon_clearance(P_line, snap_bad_static)

    # Depth point at 0.20 m (>= 0.18 m floor, < 0.225 m nominal) passes but flags nominal_violated
    snap_nom = ObstacleSnapshot(
        version=1, static_points=np.zeros((0, 3)),
        depth_points=np.array([[0.5, 0.20, 0.0]]), static_esdf=None,
        depth_stamp=1.0, depth_point_count=1, static_point_count=0, inflation=0.20,
    )
    assert planner._check_horizon_clearance(P_line, snap_nom) is True


def test_ipc_mpc_corridor_substeps_subdivides_and_downsamples(monkeypatch):
    """H-7: solve() subdivides horizon by corridor_substeps for OSQP and downsamples output."""
    import types
    import sys

    captured = {}

    def fake_solve_ipc_mpc(**kwargs):
        captured["dt"] = kwargs["dt"]
        captured["p_ref_len"] = len(kwargs["p_ref"])
        captured["weights"] = {k: kwargs[k] for k in ("w_p", "w_v", "w_a", "w_u", "w_du", "w_s1", "w_s2", "w_pN", "w_vN", "w_aN")}
        N_sub = len(kwargs["p_ref"])
        dt_sub = kwargs["dt"]
        a_const = np.array([0.01, 0.0, 0.0])
        V = np.zeros((N_sub + 1, 3), dtype=float)
        P = np.zeros((N_sub + 1, 3), dtype=float)
        A = np.tile(a_const, (N_sub + 1, 1))
        for k in range(N_sub):
            V[k + 1] = V[k] + a_const * dt_sub
            P[k + 1] = P[k] + V[k] * dt_sub + 0.5 * a_const * (dt_sub ** 2)
        return {
            "success": True,
            "status": "solved",
            "P": P,
            "V": V,
            "A": A,
            "U": np.zeros((N_sub, 3), dtype=float),
            "max_slack": 0.0,
            "max_sfc_slack": 0.0,
        }

    fake_cpp = types.SimpleNamespace(HAS_IPC_MPC=True, solve_ipc_mpc=fake_solve_ipc_mpc)
    monkeypatch.setitem(sys.modules, "sobits_intball2_gnc_cpp", fake_cpp)

    cfg = IpcMpcConfig(horizon=10, mpc_dt=0.35, corridor_substeps=2)
    route = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    planner = IpcMpcLocalPlanner(route, [2.0, 0.0, 0.0], _box_wrench_envelope(), 3.216, config=cfg)

    plan = planner.solve(
        [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0],
        obs_snapshot=None, t_now=0.0, initial=True,
    )
    assert captured["dt"] == pytest.approx(0.175)
    assert captured["p_ref_len"] == 20
    assert plan.p_seq.shape == (11, 3)
    assert plan.v_seq.shape == (11, 3)
    assert plan.a_seq.shape == (10, 3)
    assert plan.dt == pytest.approx(0.35)
    assert plan.info["corridor_substeps"] == 2
    np.testing.assert_allclose((plan.v_seq[1:] - plan.v_seq[:-1]) / plan.dt, plan.a_seq, atol=1e-12)


def test_ipc_mpc_stage_weight_scaling_time_limit_and_shape_guard(monkeypatch):
    """M-1 + Low-8: Stage weights (except w_du) scale by 1/substeps, w_du stays unscaled, time limit >= 0.10, shape mismatch raises."""
    import types
    import sys

    assert IpcMpcConfig().osqp_time_limit_s >= 0.10

    captured = {}

    def fake_solve_ipc_mpc(**kwargs):
        captured.update(kwargs)
        N_sub = len(kwargs["p_ref"])
        return {
            "success": True,
            "status": "solved",
            "P": np.zeros((N_sub + 1, 3), dtype=float),
            "V": np.zeros((N_sub + 1, 3), dtype=float),
            "A": np.zeros((N_sub + 1, 3), dtype=float),
            "U": np.zeros((N_sub, 3), dtype=float),
            "max_slack": 0.0,
            "max_sfc_slack": 0.0,
        }

    fake_cpp = types.SimpleNamespace(HAS_IPC_MPC=True, solve_ipc_mpc=fake_solve_ipc_mpc)
    monkeypatch.setitem(sys.modules, "sobits_intball2_gnc_cpp", fake_cpp)

    cfg = IpcMpcConfig(horizon=10, mpc_dt=0.35, corridor_substeps=2)
    route = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    planner = IpcMpcLocalPlanner(route, [2.0, 0.0, 0.0], _box_wrench_envelope(), 3.216, config=cfg)
    planner.solve(
        [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0],
        obs_snapshot=None, t_now=0.0, initial=True,
    )
    for k in ("w_p", "w_v", "w_a", "w_u", "w_s1", "w_s2"):
        assert captured[k] == pytest.approx(getattr(cfg, k) / 2.0)
    for k in ("w_du", "w_pN", "w_vN", "w_aN"):
        assert captured[k] == pytest.approx(getattr(cfg, k))

    # Low-8: Mismatched output length from solver raises LocalPlanError instead of mislabeling dt
    def bad_shape_solve(**kwargs):
        N_out = cfg.horizon
        return {
            "success": True,
            "status": "solved",
            "P": np.zeros((N_out + 1, 3), dtype=float),
            "V": np.zeros((N_out + 1, 3), dtype=float),
            "A": np.zeros((N_out + 1, 3), dtype=float),
            "U": np.zeros((N_out, 3), dtype=float),
            "max_slack": 0.0,
            "max_sfc_slack": 0.0,
        }

    monkeypatch.setattr(planner._cpp, "solve_ipc_mpc", bad_shape_solve)
    with pytest.raises(LocalPlanError, match="unexpected trajectory shape"):
        planner.solve(
            [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0],
            obs_snapshot=None, t_now=0.1, initial=False,
        )


@requires_ipc_mpc
def test_ipc_mpc_detour_propagates_local_plan_error_when_clearance_mode_off(monkeypatch):
    """B-1 / W-6: Default OFF (clearance_mode=False) must propagate LocalPlanError from guide_waypoints."""
    planner, p0, centre = _blocked_planner()
    assert planner.config.clearance_aware_astar is False
    assert planner.config.clearance_preserving_shortcut is False

    def _raise_local_plan_error(*_args, **_kwargs):
        raise LocalPlanError("simulated A* failure")

    monkeypatch.setattr(planner._guide, "guide_waypoints", _raise_local_plan_error)
    wps = np.vstack([p0, planner._goal])
    with pytest.raises(LocalPlanError, match="simulated A\\* failure"):
        planner._detour_if_blocked(p0, wps, True, obs_snapshot=_person_snapshot([centre]))


@requires_ipc_mpc
def test_ipc_mpc_detour_clearance_mode_skips_clear_segment_and_falls_back_on_error(monkeypatch):
    """W-6: clearance_mode=True skips guide_waypoints when clear, and falls back to (wps, is_final) on error."""
    grid = sobits_intball2_gnc_cpp.OccupancyGrid(0.05, 0.20)
    bounds = (np.array([9.0, -9.0, 3.0]), np.array([13.0, -3.0, 7.0]))
    p0 = np.array([10.95, -5.0, 4.9])
    goal = np.array([10.95, -7.0, 4.9])
    wps = np.vstack([p0, goal])
    cfg = IpcMpcConfig(clearance_aware_astar=True)
    planner = IpcMpcLocalPlanner(
        wps,
        goal,
        wrench_envelope=_box_wrench_envelope(),
        mass=3.216,
        config=cfg,
        grid=grid,
        bounds=bounds,
    )

    calls = []

    def _fail_guide(*args, **kwargs):
        calls.append((args, kwargs))
        raise LocalPlanError("simulated clearance detour failure")

    monkeypatch.setattr(planner._guide, "guide_waypoints", _fail_guide)

    # 1) Straight free segment with ample clearance -> guide_waypoints is skipped
    snap_clear = _person_snapshot(
        [[11.95, -6.0, 4.9]],
        static_points=[[9.95, -6.0, 4.9]],
    )
    out_wps, out_final = planner._detour_if_blocked(p0, wps, True, obs_snapshot=snap_clear)
    assert len(calls) == 0
    np.testing.assert_array_equal(out_wps, wps)
    assert out_final is True

    # 2) Insufficient clearance triggers guide_waypoints; exception falls back safely to (wps, is_final)
    snap_close = _person_snapshot([[11.05, -6.0, 4.9]])
    fb_wps, fb_final = planner._detour_if_blocked(p0, wps, False, obs_snapshot=snap_close)
    assert len(calls) == 1
    np.testing.assert_array_equal(fb_wps, wps)
    assert fb_final is False


@requires_ipc_mpc
@pytest.mark.parametrize(
    "field_name",
    [
        "min_static_clearance_m",
        "human_hard_floor_m",
        "static_inflation_m",
        "depth_inflation_m",
    ],
)
def test_ipc_mpc_rejects_negative_clearance_and_inflation_params(field_name):
    """N7 / W-6: Negative clearance or inflation parameters must raise ValueError."""
    route = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    cfg = IpcMpcConfig(**{field_name: -0.01})
    with pytest.raises(ValueError, match=field_name):
        IpcMpcLocalPlanner(
            route,
            [1.0, 0.0, 0.0],
            wrench_envelope=_box_wrench_envelope(),
            mass=3.216,
            config=cfg,
        )
