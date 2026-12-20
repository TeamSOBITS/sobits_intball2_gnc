"""Unit tests for DialMpcLocalPlanner (direct_dial_mpc) and TrackerBuilder wiring."""
import os

import numpy as np
import pytest

sobits_intball2_gnc_cpp = pytest.importorskip("sobits_intball2_gnc_cpp")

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
from sobits_intball2_gnc.guidance.planners.dial_mpc.dial_mpc_local_planner import (
    DialMpcConfig,
    DialMpcLocalPlanner,
)
from sobits_intball2_gnc.guidance.search.obstacle_types import ObstacleSnapshot
from sobits_intball2_gnc.guidance.search.static_esdf_map import StaticEsdfMap

MAPS_DIR = os.path.join(os.path.dirname(__file__), "..", "maps")
JEM_BT = os.path.join(MAPS_DIR, "jem_octomap.bt")


def _box_wrench_envelope(f_max=(0.181, 0.0996, 0.122), t_max=(0.008, 0.008, 0.008)):
    """Simple 12-face axis-aligned 6-DoF wrench box for fast unit tests."""
    H = np.vstack([np.eye(6), -np.eye(6)])
    g = np.array(list(f_max) + list(t_max) + list(f_max) + list(t_max), dtype=float)
    return H, g


@pytest.mark.parametrize(
    "cfg",
    [
        DialMpcConfig.dial_mpc_preset(v_max=0.15, n_sample=64, n_diffuse=2, n_diffuse_init=2),
    ],
)
def test_dial_mpc_goal_seeking_smoke(cfg):
    p0 = np.array([10.95, -5.0, 4.9])
    goal = np.array([10.95, -7.0, 4.9])
    route = np.vstack([p0, goal])
    planner = DialMpcLocalPlanner(
        route,
        goal,
        wrench_envelope=_box_wrench_envelope(),
        mass=3.216,
        config=cfg,
        static_esdf=None,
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
    assert np.all(np.isfinite(plan.a_seq))
    # Predicted end position should move strictly closer to the goal.
    d0 = np.linalg.norm(goal - p0)
    d_end = np.linalg.norm(goal - plan.p_seq[-1])
    assert d_end < d0


def test_dial_mpc_obstacle_avoidance_with_depth_and_esdf():
    esdf = StaticEsdfMap.load_or_build(map_file=JEM_BT, resolution=0.05)
    assert esdf is not None
    p0 = np.array([10.95, -5.0, 4.9])
    goal = np.array([10.95, -7.5, 4.9])
    route = np.vstack([p0, goal])
    # Place a cluster of depth obstacle points directly on the aisle centerline at y=-6.0
    xs = np.linspace(10.80, 11.10, 4)
    zs = np.linspace(4.75, 5.05, 4)
    grid_x, grid_z = np.meshgrid(xs, zs)
    depth_pts = np.column_stack(
        [grid_x.ravel(), np.full(grid_x.size, -6.0), grid_z.ravel()]
    )
    snap = ObstacleSnapshot(
        version=1,
        static_points=np.zeros((0, 3)),
        depth_points=depth_pts,
        static_esdf=esdf,
        depth_stamp=1.0,
        depth_point_count=len(depth_pts),
        static_point_count=0,
        inflation=0.2,
    )
    cfg = DialMpcConfig.dial_mpc_preset(v_max=0.15, n_sample=128, n_diffuse=3, n_diffuse_init=3)
    planner = DialMpcLocalPlanner(
        route, goal, wrench_envelope=_box_wrench_envelope(), mass=3.216, config=cfg, static_esdf=esdf
    )
    plan = planner.solve(
        p0,
        np.array([0.0, -0.05, 0.0]),
        np.array([0.0, 0.0, 0.0, 1.0]),
        np.zeros(3),
        obs_snapshot=snap,
        t_now=0.0,
        initial=True,
    )
    assert np.all(np.isfinite(plan.p_seq))
    assert plan.info["n_obs_points"] > 0
    assert plan.info["min_obs_dist"] > 0.0


def test_dial_mpc_empty_obstacles_and_zero_distance_edge_case():
    p0 = np.array([1.0, 2.0, 3.0])
    cfg = DialMpcConfig.dial_mpc_preset(v_max=0.15, n_sample=32, n_diffuse=1, n_diffuse_init=1)
    planner = DialMpcLocalPlanner(
        None,
        p0,
        wrench_envelope=_box_wrench_envelope(),
        mass=3.216,
        config=cfg,
        static_esdf=None,
    )
    empty_snap = ObstacleSnapshot(
        version=0,
        static_points=np.zeros((0, 3)),
        depth_points=np.zeros((0, 3)),
        static_esdf=None,
        depth_stamp=None,
        depth_point_count=0,
        static_point_count=0,
        inflation=0.2,
    )
    plan = planner.solve(
        p0, np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(3), empty_snap, initial=True
    )
    assert np.all(np.isfinite(plan.a_seq))
    assert plan.info["n_obs_points"] == 0


@pytest.mark.parametrize("mode", ["direct_dial_mpc"])
def test_tracker_builder_wires_direct_modes_and_rejects_look_at(mode):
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
    assert ctx.velocity_fn is not None
    assert ctx.angular_velocity_fn is not None

    tracker, traj = builder.build_from_context(
        mode, ctx, {"n_sample": 32, "n_diffuse": 1, "async_solve": False}
    )
    assert traj is None
    assert isinstance(tracker, DirectForceTracker)
    p, v, a, q = tracker.sample(0.0)
    assert np.all(np.isfinite(p)) and np.all(np.isfinite(a))
    assert tracker.last_direct_force is not None
    assert len(vel_calls) == 1

    # look_at must be rejected explicitly
    ctx_look_at = PlanningContext(
        p0=[10.95, -5.0, 4.9],
        q0=[0.0, 0.0, 0.0, 1.0],
        p_target=[10.95, -6.5, 4.9],
        wrench_envelope=_box_wrench_envelope(),
        mass=3.216,
        attitude_mode="look_at",
    )
    with pytest.raises(TrajectoryBuildError, match="look_at"):
        builder.build_from_context(mode, ctx_look_at, {"n_sample": 32, "async_solve": False})


def test_guidance_params_expose_dial_mpc_keys():
    for key in (
        "dial_mpc_local_max_vel",
        "dial_mpc_control_dt",
        "dial_mpc_horizon",
        "dial_mpc_n_sample",
        "dial_mpc_n_diffuse",
        "dial_mpc_stale_timeout",
    ):
        assert f"guidance.{key}" in GUIDANCE_PARAM_DEFAULTS
        assert key in _GOAL_EXECUTE_PARAMS


def test_dial_mpc_envelope_no_double_scaling_parity():
    raw_f_max = (0.181, 0.0996, 0.122)
    raw_t_max = (0.008, 0.008, 0.008)
    H_raw, g_raw = _box_wrench_envelope(f_max=raw_f_max, t_max=raw_t_max)
    # Production wrench_envelope arrives pre-scaled by 0.70
    prod_env = (H_raw, g_raw * 0.70)
    cfg = DialMpcConfig(envelope_safety=0.58, input_envelope_safety=0.70)
    planner = DialMpcLocalPlanner(
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        [1.0, 0.0, 0.0],
        wrench_envelope=prod_env,
        mass=3.216,
        config=cfg,
    )
    # Should equal raw * 0.58, NOT raw * 0.70 * 0.58
    np.testing.assert_allclose(planner._h_body, g_raw * 0.58, rtol=1e-12, atol=1e-12)

    # Fallback wrench_envelope=None scales unscaled default box once by envelope_safety
    mass = 3.216
    a_max_axis = (0.056, 0.031, 0.038)
    planner_none = DialMpcLocalPlanner(
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        [1.0, 0.0, 0.0],
        wrench_envelope=None,
        mass=mass,
        config=cfg,
        a_max_axis=a_max_axis,
    )
    expected_default = (
        np.array(list(a_max_axis) + list(a_max_axis), dtype=float) * mass * 0.58
    )
    np.testing.assert_allclose(planner_none._h_body, expected_default, rtol=1e-12, atol=1e-12)

    for bad_cfg in (
        DialMpcConfig(envelope_safety=0.0),
        DialMpcConfig(envelope_safety=float("nan")),
        DialMpcConfig(input_envelope_safety=0.0),
        DialMpcConfig(input_envelope_safety=float("inf")),
    ):
        with pytest.raises(ValueError, match="envelope_safety"):
            DialMpcLocalPlanner(
                np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
                [1.0, 0.0, 0.0],
                wrench_envelope=prod_env,
                mass=mass,
                config=bad_cfg,
            )


def _coupled_6dof_wrench_envelope(safety_margin=0.70):
    """Simple 6-DoF coupled wrench polytope where torque consumes force budget."""
    # 6 coupled facets: +/- Fx + 10 * Tx <= 0.18, +/- Fy + 10 * Ty <= 0.10, +/- Fz + 10 * Tz <= 0.12
    H_f = np.vstack([np.eye(3), -np.eye(3)])
    H_t = np.vstack([np.eye(3) * 10.0, np.eye(3) * 10.0])
    H = np.hstack([H_f, H_t])
    h_true = np.array([0.18, 0.10, 0.12, 0.18, 0.10, 0.12], dtype=float)
    return H, h_true * float(safety_margin)


def test_dial_mpc_coupled_torque_envelope_subtraction():
    H_env, h_env = _coupled_6dof_wrench_envelope(safety_margin=0.70)
    h_true = h_env / 0.70
    cfg = DialMpcConfig.dial_mpc_preset(v_max=0.15, n_sample=64, horizon=10)
    route = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    planner = DialMpcLocalPlanner(
        route,
        [2.0, 0.0, 0.0],
        wrench_envelope=(H_env, h_env),
        mass=3.216,
        config=cfg,
    )
    q_id = np.array([0.0, 0.0, 0.0, 1.0])

    # Zero torque preserves exact inner (0.58) and outer (0.90) scaling without double-scaling
    _, h_inner_zero = planner._world_envelope(q_id, outer=False, tau_est_body=np.zeros(3))
    _, h_outer_zero = planner._world_envelope(q_id, outer=True, tau_est_body=np.zeros(3))
    np.testing.assert_allclose(h_inner_zero, h_true * 0.58, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(h_outer_zero, h_true * 0.90, rtol=1e-12, atol=1e-12)

    # Nonzero attitude torque shrinks both inner and outer residual force envelopes
    tau = np.array([0.008, 0.003, 0.002])
    h_tau = H_env[:, 3:6] @ tau
    expected_outer = np.maximum(0.0, h_true * 0.90 - h_tau)
    expected_inner = np.minimum(np.maximum(0.0, h_true * 0.58 - 0.5 * h_tau), expected_outer)
    H_c, h_c_outer = planner._world_envelope(q_id, outer=True, tau_est_body=tau)
    _, h_c_inner = planner._world_envelope(q_id, outer=False, tau_est_body=tau)
    np.testing.assert_allclose(h_c_outer, expected_outer, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(h_c_inner, expected_inner, rtol=1e-12, atol=1e-12)
    assert np.all(h_c_outer < h_outer_zero)

    # solve() projects a_seq[0] into the coupled outer envelope
    plan = planner.solve(
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        q_id,
        [0.0, 0.0, 0.0],
        t_now=0.0,
        initial=True,
        tau_est_body=tau,
    )
    f0 = 3.216 * plan.a_seq[0]
    assert np.all(H_c @ f0 <= h_c_outer + 1e-9)


def test_dial_mpc_self_estimated_tau_fallback_when_initial_false_and_tau_none():
    H_env, h_env = _coupled_6dof_wrench_envelope(safety_margin=0.70)
    cfg = DialMpcConfig.dial_mpc_preset(v_max=0.15, n_sample=64, horizon=10)
    route = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    planner = DialMpcLocalPlanner(
        route,
        [2.0, 0.0, 0.0],
        wrench_envelope=(H_env, h_env),
        mass=3.216,
        config=cfg,
    )
    q_id = np.array([0.0, 0.0, 0.0, 1.0])
    # Initial solve primes _last_q_des / _last_quat / _last_solve_t
    p0 = planner.solve(
        [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], q_id, [0.0, 0.0, 0.0], t_now=0.0, initial=True
    )
    assert np.all(np.isfinite(p0.a_seq))
    # Subsequent solve with initial=False and tau_est_body=None exercises fallback self-estimation
    q_yaw = np.array([0.0, 0.0, np.sin(0.2), np.cos(0.2)])
    p1 = planner.solve(
        [0.1, 0.0, 0.0], [0.1, 0.0, 0.0], q_yaw, p0.a_seq[0], t_now=0.10, initial=False, tau_est_body=None
    )
    assert np.all(np.isfinite(p1.a_seq))
    assert np.all(np.isfinite(p1.p_seq))


def test_dial_mpc_di05_full_cloud_collision_beyond_cap():
    """DI-05: default cap is raised >32 and final p_seq is verified against the FULL cloud."""
    assert DialMpcConfig().max_obs_points >= 64

    p0 = np.array([0.0, 0.0, 0.0])
    goal = np.array([2.0, 0.0, 0.0])
    route = np.vstack([p0, goal])
    v0 = np.array([0.15, 0.0, 0.0])
    # 32 distractor points in a ring at r=0.24 m around p0 (outside obs_hard_dist=0.22,
    # score = 0.24 + 0.35*0.24 = 0.324) so they strictly fill the 32-point cap.
    angles = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
    distractors = np.column_stack(
        [np.zeros(32), 0.24 * np.cos(angles), 0.24 * np.sin(angles)]
    )
    cfg = DialMpcConfig.dial_mpc_preset(
        v_max=0.15, n_sample=64, n_diffuse=2, n_diffuse_init=2, max_obs_points=32, obs_voxel_m=0.0
    )
    snap_ring = ObstacleSnapshot(
        version=1,
        static_points=np.zeros((0, 3)),
        depth_points=distractors,
        static_esdf=None,
        depth_stamp=1.0,
        depth_point_count=len(distractors),
        static_point_count=0,
        inflation=0.2,
    )
    planner_ring = DialMpcLocalPlanner(
        route, goal, wrench_envelope=_box_wrench_envelope(), mass=3.216, config=cfg
    )
    plan_ring = planner_ring.solve(
        p0, v0, np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(3), obs_snapshot=snap_ring, initial=True
    )
    assert plan_ring.collided is False

    # Place a 33rd obstacle point directly on the late p_seq (x > 1.0 m -> score > 0.35 > 0.324)
    # so it is excluded from the 32-point solver cap yet MUST be caught by full-cloud verification.
    hidden_pt = plan_ring.p_seq[-1].copy()
    assert float(np.linalg.norm(hidden_pt - p0)) > 1.0
    full_cloud = np.vstack([distractors, hidden_pt[None, :]])

    snap = ObstacleSnapshot(
        version=1,
        static_points=np.zeros((0, 3)),
        depth_points=full_cloud,
        static_esdf=None,
        depth_stamp=1.0,
        depth_point_count=len(full_cloud),
        static_point_count=0,
        inflation=0.2,
    )
    planner = DialMpcLocalPlanner(
        route, goal, wrench_envelope=_box_wrench_envelope(), mass=3.216, config=cfg
    )
    plan = planner.solve(
        p0,
        v0,
        np.array([0.0, 0.0, 0.0, 1.0]),
        np.zeros(3),
        obs_snapshot=snap,
        initial=True,
    )
    assert plan.info["n_obs_points"] == 32
    assert plan.collided is True
    assert plan.info["collided"] is True
    assert plan.info["min_obs_dist"] < cfg.obs_hard_dist


def test_dial_mpc_di_m1_esdf_none_and_oob_static_points_fallback():
    """DI-M1: static_points fallback activates when ESDF is None or out-of-bounds."""
    p0 = np.array([0.0, 0.0, 0.0])
    goal = np.array([1.8, 0.0, 0.0])
    route = np.vstack([p0, goal])
    # Static wall cluster right on the straight route at x=0.80.
    static_wall = np.array(
        [
            [0.80, 0.00, 0.00],
            [0.80, 0.05, 0.00],
            [0.80, -0.05, 0.00],
            [0.80, 0.00, 0.05],
            [0.80, 0.00, -0.05],
        ],
        dtype=float,
    )
    cfg = DialMpcConfig.dial_mpc_preset(
        v_max=0.15, n_sample=256, n_diffuse=4, n_diffuse_init=4, horizon=25
    )

    # Case 1: static_esdf=None
    snap_none = ObstacleSnapshot(
        version=1,
        static_points=static_wall,
        depth_points=np.zeros((0, 3)),
        static_esdf=None,
        depth_stamp=None,
        depth_point_count=0,
        static_point_count=len(static_wall),
        inflation=0.2,
    )
    planner_none = DialMpcLocalPlanner(
        route, goal, wrench_envelope=_box_wrench_envelope(), mass=3.216, config=cfg, static_esdf=None
    )
    plan_none = planner_none.solve(
        p0,
        np.array([0.10, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.0, 1.0]),
        np.zeros(3),
        obs_snapshot=snap_none,
        initial=True,
    )
    assert plan_none.info["used_static_fallback"] is True
    assert plan_none.info["n_obs_points"] == len(static_wall)
    assert plan_none.collided is False
    assert plan_none.info["min_obs_dist"] >= cfg.obs_hard_dist

    # Case 2: ESDF does not cover goal (out of ESDF bounds) -> must fall back to static_points
    tiny_esdf = StaticEsdfMap(
        values=np.full((5, 5, 5), 2.0, dtype=np.float32),
        origin=np.array([-0.1, -0.1, -0.1]),
        resolution=0.05,
    )
    snap_oob = ObstacleSnapshot(
        version=1,
        static_points=static_wall,
        depth_points=np.zeros((0, 3)),
        static_esdf=tiny_esdf,
        depth_stamp=None,
        depth_point_count=0,
        static_point_count=len(static_wall),
        inflation=0.2,
    )
    planner_oob = DialMpcLocalPlanner(
        route,
        goal,
        wrench_envelope=_box_wrench_envelope(),
        mass=3.216,
        config=cfg,
        static_esdf=tiny_esdf,
    )
    plan_oob = planner_oob.solve(
        p0,
        np.array([0.10, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.0, 1.0]),
        np.zeros(3),
        obs_snapshot=snap_oob,
        initial=True,
    )
    assert plan_oob.info["used_static_fallback"] is True
    assert plan_oob.info["n_obs_points"] == len(static_wall)
    assert plan_oob.collided is False
    assert plan_oob.info["min_obs_dist"] >= cfg.obs_hard_dist


def test_dial_mpc_di_m2_corridor_selection_follows_curved_p_ref():
    """DI-M2: _select_corridor_points selects points along curved p_ref, not straight chord."""
    from sobits_intball2_gnc.guidance.planners.dial_mpc.dial_mpc_local_planner import (
        _select_corridor_points,
    )

    pos = np.array([0.0, 0.0, 0.0])
    # Curved U/V detour: [0,0,0] -> [1,2,0] -> [2,0,0]. Straight chord is along y=0.
    p_ref = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.5, 1.0, 0.0],
            [1.0, 2.0, 0.0],
            [1.5, 1.0, 0.0],
            [2.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    detour_pts = np.array([[1.0, 2.0, 0.0], [0.95, 1.95, 0.0]], dtype=float)
    chord_pts = np.array([[1.0, 0.0, 0.0], [1.05, 0.0, 0.0]], dtype=float)
    pts_all = np.vstack([chord_pts, detour_pts])

    selected = _select_corridor_points(
        pts_all,
        pos,
        p_ref,
        max_points=4,
        corridor_radius_m=0.4,
        voxel_m=0.0,
    )
    assert len(selected) == 2
    assert np.all(selected[:, 1] > 1.5)

    # Backward compatibility: 1D target still works as a straight segment pos -> target.
    selected_1d = _select_corridor_points(
        pts_all,
        pos,
        np.array([2.0, 0.0, 0.0]),
        max_points=4,
        corridor_radius_m=0.4,
        voxel_m=0.0,
    )
    assert len(selected_1d) == 2
    assert np.all(np.abs(selected_1d[:, 1]) < 0.1)


def test_dial_mpc_di_m3_min_residual_ratio_and_post_projection_rollout():
    """DI-M3: min_residual_ratio prevents zeroing a_seq[0], and p_seq/v_seq/collided update."""
    H_env, h_env = _coupled_6dof_wrench_envelope(safety_margin=0.70)
    h_true = h_env / 0.70
    route = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    q_id = np.array([0.0, 0.0, 0.0, 1.0])

    # Validate min_residual_ratio bounds
    for bad_ratio in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError, match="min_residual_ratio"):
            DialMpcLocalPlanner(
                route,
                [2.0, 0.0, 0.0],
                wrench_envelope=(H_env, h_env),
                mass=3.216,
                config=DialMpcConfig(min_residual_ratio=bad_ratio),
            )

    cfg = DialMpcConfig.dial_mpc_preset(
        v_max=0.15, n_sample=64, horizon=10, min_residual_ratio=0.25
    )
    planner = DialMpcLocalPlanner(
        route, [2.0, 0.0, 0.0], wrench_envelope=(H_env, h_env), mass=3.216, config=cfg
    )
    # Huge torque that exceeds h_cap on X facet (10 * 0.025 = 0.25 > 0.18 * 0.90 = 0.162).
    tau_huge = np.array([0.025, 0.0, 0.0])
    H_c, h_c_outer = planner._world_envelope(q_id, outer=True, tau_est_body=tau_huge)
    expected_floor = 0.25 * (h_true * cfg.dist_envelope_cap)
    assert np.all(h_c_outer >= expected_floor - 1e-12)
    assert np.all(h_c_outer > 0.0)

    p0 = np.array([0.0, 0.0, 0.0])
    v0 = np.array([0.0, 0.0, 0.0])
    plan = planner.solve(
        p0, v0, q_id, np.zeros(3), t_now=0.0, initial=True, tau_est_body=tau_huge
    )
    assert plan.info["a0_projected"] is True
    # Force authority must NOT be zeroed out.
    assert float(np.linalg.norm(plan.a_seq[0])) > 1e-4
    assert np.all(H_c @ (3.216 * plan.a_seq[0]) <= h_c_outer + 1e-9)

    # p_seq and v_seq must match exact double-integrator rollout of the projected a_seq.
    dt = plan.dt
    p_chk = p0.copy()
    v_chk = v0.copy()
    for k in range(len(plan.a_seq)):
        p_chk = p_chk + v_chk * dt + 0.5 * plan.a_seq[k] * (dt ** 2)
        v_chk = v_chk + plan.a_seq[k] * dt
        np.testing.assert_allclose(plan.p_seq[k + 1], p_chk, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(plan.v_seq[k + 1], v_chk, rtol=1e-12, atol=1e-12)

    # Place a depth obstacle directly at the post-projection p_seq[3] and verify collided updates.
    obs_on_proj = np.array([plan.p_seq[3].copy()], dtype=float)
    snap = ObstacleSnapshot(
        version=1,
        static_points=np.zeros((0, 3)),
        depth_points=obs_on_proj,
        static_esdf=None,
        depth_stamp=1.0,
        depth_point_count=1,
        static_point_count=0,
        inflation=0.2,
    )
    # Use max_obs_points=0 so solver doesn't dodge obs_on_proj, isolating post-projection check.
    cfg_zero_cap = DialMpcConfig.dial_mpc_preset(
        v_max=0.15, n_sample=64, horizon=10, min_residual_ratio=0.25, max_obs_points=0
    )
    planner2 = DialMpcLocalPlanner(
        route, [2.0, 0.0, 0.0], wrench_envelope=(H_env, h_env), mass=3.216, config=cfg_zero_cap
    )
    plan2 = planner2.solve(
        p0, v0, q_id, np.zeros(3), obs_snapshot=snap, t_now=0.0, initial=True, tau_est_body=tau_huge
    )
    assert plan2.info["a0_projected"] is True
    assert plan2.collided is True
    assert plan2.info["collided"] is True
    assert plan2.info["min_obs_dist"] < cfg_zero_cap.obs_hard_dist


def test_dial_mpc_corridor_selection_single_point_and_zero_length_p_ref():
    """Edge cases: single-point, empty, and degenerate zero-length p_ref in _select_corridor_points."""
    from sobits_intball2_gnc.guidance.planners.dial_mpc.dial_mpc_local_planner import (
        _select_corridor_points,
    )

    pos = np.array([0.0, 0.0, 0.0], dtype=float)
    pts_all = np.array(
        [[0.2, 0.0, 0.0], [0.0, 0.3, 0.0], [1.5, 0.0, 0.0]],
        dtype=float,
    )
    for p_ref in (
        np.array([[0.0, 0.0, 0.0]], dtype=float),
        np.zeros((0, 3), dtype=float),
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=float),
    ):
        sel = _select_corridor_points(
            pts_all, pos, p_ref, max_points=8, corridor_radius_m=0.5, voxel_m=0.0
        )
        assert sel.shape == (2, 3)
        assert np.all(np.linalg.norm(sel - pos[None, :], axis=1) <= 0.5 + 1e-9)


def test_dial_mpc_partially_oob_esdf_trajectory_and_nonfinite_guard():
    """Partially out-of-bounds rollout triggers OOB ESDF/static check; non-finite query raises."""
    from sobits_intball2_gnc.guidance.planners.dial_mpc.dial_mpc_local_planner import (
        _query_esdf_trilinear_batch,
    )

    # ESDF covers [0, 1.2] x [-0.2, 0.2] x [-0.2, 0.2], containing pos, goal, and straight p_ref.
    esdf = StaticEsdfMap(
        values=np.full((25, 9, 9), 1.0, dtype=np.float32),
        origin=np.array([0.0, -0.2, -0.2], dtype=float),
        resolution=0.05,
    )
    with pytest.raises(ValueError, match="finite"):
        _query_esdf_trilinear_batch(esdf, np.array([[np.nan, 0.0, 0.0]], dtype=float))
    with pytest.raises(ValueError, match="finite"):
        _query_esdf_trilinear_batch(esdf, np.array([[np.inf, 0.0, 0.0]], dtype=float))

    p0 = np.array([0.1, 0.0, 0.0], dtype=float)
    goal = np.array([0.9, 0.0, 0.0], dtype=float)
    route = np.vstack([p0, goal])
    # High +Y initial velocity forces early rollout states outside y <= 0.2 while p_ref stays in-bounds.
    v0_oob = np.array([0.05, 0.25, 0.0], dtype=float)
    cfg = DialMpcConfig.dial_mpc_preset(v_max=0.15, n_sample=64, horizon=10)
    planner = DialMpcLocalPlanner(
        route, goal, wrench_envelope=_box_wrench_envelope(), mass=3.216, config=cfg, static_esdf=esdf
    )
    plan_no_static = planner.solve(
        p0, v0_oob, np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(3), obs_snapshot=None, initial=True
    )
    assert plan_no_static.info["used_static_fallback"] is False
    inside = np.asarray(esdf.inside_grid(plan_no_static.p_seq[1:]), dtype=bool)
    assert np.any(~inside)
    assert plan_no_static.collided is False
    assert np.isfinite(plan_no_static.info["min_esdf"])

    # Place a static obstacle directly at an OOB rollout point and verify OOB static check catches it.
    oob_pt = plan_no_static.p_seq[1:][~inside][0].copy()
    snap = ObstacleSnapshot(
        version=1,
        static_points=oob_pt[None, :],
        depth_points=np.zeros((0, 3)),
        static_esdf=esdf,
        depth_stamp=None,
        depth_point_count=0,
        static_point_count=1,
        inflation=0.2,
    )
    planner2 = DialMpcLocalPlanner(
        route, goal, wrench_envelope=_box_wrench_envelope(), mass=3.216, config=cfg, static_esdf=esdf
    )
    plan_oob_hit = planner2.solve(
        p0, v0_oob, np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(3), obs_snapshot=snap, initial=True
    )
    assert plan_oob_hit.info["used_static_fallback"] is False
    assert plan_oob_hit.collided is True
    assert plan_oob_hit.info["min_obs_dist"] < cfg.obs_hard_dist


def test_dial_mpc_a0_projected_false_when_within_outer_envelope():
    """When torque is zero and a_seq[0] is inside the outer envelope, a0_projected is False."""
    H_env, h_env = _coupled_6dof_wrench_envelope(safety_margin=0.70)
    route = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=float)
    cfg = DialMpcConfig.dial_mpc_preset(v_max=0.15, n_sample=64, horizon=10)
    planner = DialMpcLocalPlanner(
        route, [2.0, 0.0, 0.0], wrench_envelope=(H_env, h_env), mass=3.216, config=cfg
    )
    plan = planner.solve(
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        np.array([0.0, 0.0, 0.0, 1.0]),
        np.zeros(3),
        t_now=0.0,
        initial=True,
        tau_est_body=np.zeros(3),
    )
    assert plan.info["a0_projected"] is False
    assert np.all(np.isfinite(plan.p_seq))
    assert np.all(np.isfinite(plan.a_seq))


def test_dial_mpc_h1_end_to_end_solve_s_and_post_check_cap():
    """H-1 / High-4: solve_s is end-to-end and nearest collision point in 4000-pt cloud is never dropped."""
    from sobits_intball2_gnc.guidance.planners.dial_mpc.dial_mpc_local_planner import (
        _min_distance_to_cloud,
    )

    assert DialMpcConfig().max_post_check_points is None

    p0 = np.array([0.0, 0.0, 0.0])
    goal = np.array([2.0, 0.0, 0.0])
    route = np.vstack([p0, goal])
    v0 = np.array([0.15, 0.0, 0.0])
    rng = np.random.default_rng(7)
    # 4000 distractor points inside the AABB (>= 0.35 m away from y=0, z=0) + 1 colliding point on path
    bg_cloud = rng.uniform(low=[-0.2, 0.35, -0.5], high=[2.2, 1.2, 0.5], size=(4000, 3))
    hit_pt = np.array([[1.0, 0.03, 0.0]], dtype=float)
    cloud_4001 = np.vstack([bg_cloud[:2000], hit_pt, bg_cloud[2000:]])

    traj_pts = np.column_stack([np.linspace(0.0, 2.0, 21), np.zeros(21), np.zeros(21)])
    d_full = _min_distance_to_cloud(traj_pts, cloud_4001, search_pad=2.0)
    d_capped = _min_distance_to_cloud(traj_pts, cloud_4001, search_pad=2.0, max_points=1500)
    assert d_full == pytest.approx(0.03, abs=1e-9)
    assert d_capped == pytest.approx(0.03, abs=1e-9)

    # Obtain clean rollout with only background points, then place 1 collision point on p_seq[-1]
    # beyond max_obs_points=32 so only post-check can catch it among 4000+ points.
    angles = np.linspace(0.0, 2.0 * np.pi, 40, endpoint=False)
    near_ring = np.column_stack([np.zeros(40), 0.25 * np.cos(angles), 0.25 * np.sin(angles)])
    bg_with_ring = np.vstack([near_ring, bg_cloud[:3960]])
    for post_cap in (None, 1500):
        cfg = DialMpcConfig.dial_mpc_preset(
            v_max=0.15,
            n_sample=64,
            horizon=10,
            max_obs_points=32,
            obs_voxel_m=0.0,
            max_post_check_points=post_cap,
        )
        planner_clean = DialMpcLocalPlanner(
            route, goal, wrench_envelope=_box_wrench_envelope(), mass=3.216, config=cfg
        )
        snap_clean = ObstacleSnapshot(
            version=1,
            static_points=np.zeros((0, 3)),
            depth_points=bg_with_ring,
            static_esdf=None,
            depth_stamp=1.0,
            depth_point_count=len(bg_with_ring),
            static_point_count=0,
            inflation=0.2,
        )
        plan_clean = planner_clean.solve(
            p0, v0, np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(3), obs_snapshot=snap_clean, initial=True
        )
        assert plan_clean.collided is False

        p_hit = plan_clean.p_seq[-1].copy()
        full_4001 = np.vstack([bg_with_ring[:2000], p_hit[None, :], bg_with_ring[2000:]])
        snap_hit = ObstacleSnapshot(
            version=2,
            static_points=np.zeros((0, 3)),
            depth_points=full_4001,
            static_esdf=None,
            depth_stamp=1.1,
            depth_point_count=len(full_4001),
            static_point_count=0,
            inflation=0.2,
        )
        planner_hit = DialMpcLocalPlanner(
            route, goal, wrench_envelope=_box_wrench_envelope(), mass=3.216, config=cfg
        )
        plan_hit = planner_hit.solve(
            p0, v0, np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(3), obs_snapshot=snap_hit, initial=True
        )
        assert plan_hit.info["solve_s"] > 0.0
        assert plan_hit.collided is True
        assert plan_hit.info["min_obs_dist"] < cfg.obs_hard_dist


def test_dial_mpc_h2_static_walls_do_not_cap_vmax_and_dynamic_scales():
    """H-2: static wall depth points within 0.48 m do not cap v_max=0.24 to 0.14; dynamic points scale with v_max."""
    from sobits_intball2_gnc.guidance.planners.dial_mpc.dial_mpc_local_planner import (
        _filter_dynamic_depth_points,
    )

    p0 = np.array([0.0, 0.0, 0.0])
    goal = np.array([3.0, 0.0, 0.0])
    route = np.vstack([p0, goal])
    # Static wall at y = +0.42 m (within obs_safe_dist + 0.10 = 0.48 m)
    wall_pts = np.column_stack([np.linspace(0.0, 3.0, 31), np.full(31, 0.42), np.zeros(31)])
    dyn_pts = np.array([[1.0, 0.25, 0.0]])  # dynamic obstacle away from static wall

    filtered = _filter_dynamic_depth_points(np.vstack([wall_pts, dyn_pts]), wall_pts, esdf_obj=None)
    assert len(filtered) == 1
    np.testing.assert_allclose(filtered[0], dyn_pts[0])

    # Spy on _cpp.solve_dial_mpc to inspect p_ref / v_ref passed to C++
    captured = {}
    cfg = DialMpcConfig.dial_mpc_preset(v_max=0.24, n_sample=64, horizon=12)
    planner = DialMpcLocalPlanner(route, goal, wrench_envelope=_box_wrench_envelope(), mass=3.216, config=cfg)
    orig_cpp = planner._cpp

    class _SpyCpp:
        def solve_dial_mpc(self, **kwargs):
            captured["v_ref"] = np.asarray(kwargs["v_ref"], dtype=float).copy()
            return orig_cpp.solve_dial_mpc(**kwargs)

    planner._cpp = _SpyCpp()

    # Case 1: Only static wall within 0.48 m -> full v_max=0.24 cruise (not capped at 0.14)
    snap_wall = ObstacleSnapshot(
        version=1,
        static_points=wall_pts,
        depth_points=wall_pts,
        static_esdf=None,
        depth_stamp=1.0,
        depth_point_count=len(wall_pts),
        static_point_count=len(wall_pts),
        inflation=0.2,
    )
    planner.solve(p0, np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(3), obs_snapshot=snap_wall, initial=True)
    max_vref_wall = float(np.max(np.linalg.norm(captured["v_ref"], axis=1)))
    assert max_vref_wall > 0.20

    # Case 2: Dynamic depth point within 0.48 m -> scaled with v_max (0.70 * 0.24 = 0.168 > 0.14)
    snap_dyn = ObstacleSnapshot(
        version=2,
        static_points=wall_pts,
        depth_points=np.vstack([wall_pts, dyn_pts]),
        static_esdf=None,
        depth_stamp=1.1,
        depth_point_count=len(wall_pts) + 1,
        static_point_count=len(wall_pts),
        inflation=0.2,
    )
    planner.solve(p0, np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(3), obs_snapshot=snap_dyn, initial=False)
    max_vref_dyn = float(np.max(np.linalg.norm(captured["v_ref"], axis=1)))
    assert 0.15 < max_vref_dyn < 0.19


def test_dial_mpc_h3_goal_soft_obs_taper_and_stagnation_radius():
    """H-3: near goal (< 0.35 m), w_obs_soft tapers smoothly while w_obs_hard stays 5000 and stagnation works down to 0.10 m."""
    goal = np.array([2.0, 0.0, 0.0])
    route = np.array([[0.0, 0.0, 0.0], goal], dtype=float)
    cfg = DialMpcConfig.dial_mpc_preset(
        v_max=0.15, n_sample=64, horizon=10, stagnation_window_s=1.0, stagnation_min_progress_m=0.05
    )
    planner = DialMpcLocalPlanner(route, goal, wrench_envelope=_box_wrench_envelope(), mass=3.216, config=cfg)
    orig_cpp = planner._cpp
    captured = {}

    class _SpyCpp:
        def solve_dial_mpc(self, **kwargs):
            captured["w_obs_soft"] = kwargs["w_obs_soft"]
            captured["w_obs_hard"] = kwargs["w_obs_hard"]
            return orig_cpp.solve_dial_mpc(**kwargs)

    planner._cpp = _SpyCpp()

    # At 0.225 m from goal: taper = (0.225 - 0.10) / 0.25 = 0.5 -> w_obs_soft = 0.5 * 400 = 200
    planner.solve(
        np.array([1.775, 0.0, 0.0]),
        np.zeros(3),
        np.array([0.0, 0.0, 0.0, 1.0]),
        np.zeros(3),
        t_now=0.0,
        initial=True,
    )
    assert captured["w_obs_soft"] == pytest.approx(0.5 * cfg.w_obs_soft, rel=1e-6)
    assert captured["w_obs_hard"] == pytest.approx(5000.0, rel=1e-6)

    # At 0.08 m from goal: w_obs_soft tapers to 0.0, w_obs_hard remains 5000.0
    planner.solve(
        np.array([1.92, 0.0, 0.0]),
        np.zeros(3),
        np.array([0.0, 0.0, 0.0, 1.0]),
        np.zeros(3),
        t_now=0.1,
        initial=False,
    )
    assert captured["w_obs_soft"] == pytest.approx(0.0, abs=1e-9)
    assert captured["w_obs_hard"] == pytest.approx(5000.0, rel=1e-6)

    # Stagnation check: active at 0.20 m from goal, disabled at 0.08 m from goal
    planner._pos_history.clear()
    assert planner._check_stagnation(0.0, np.array([1.80, 0.0, 0.0])) is False
    assert planner._check_stagnation(1.1, np.array([1.80, 0.0, 0.0])) is True
    assert planner._check_stagnation(2.2, np.array([1.92, 0.0, 0.0])) is False


def test_dial_mpc_a2_consecutive_collided_resets_warm_start_and_boosts_sigma():
    """A-2: Consecutive collided solves zero-reset u_init and boost sigma_scale; clean solve resets counter."""
    goal = np.array([2.0, 0.0, 0.0], dtype=float)
    route = np.array([[0.0, 0.0, 0.0], goal], dtype=float)
    cfg = DialMpcConfig.dial_mpc_preset(
        v_max=0.06,
        n_sample=32,
        horizon=8,
        collided_reset_threshold=3,
        collided_sigma_boost=2.0,
    )
    planner = DialMpcLocalPlanner(
        route, goal, wrench_envelope=_box_wrench_envelope(), mass=3.216, config=cfg
    )
    orig_cpp = planner._cpp
    records = []
    force_collided = {"value": True}

    class _SpyCpp:
        def solve_dial_mpc(self, **kwargs):
            records.append(
                {
                    "u_init": np.asarray(kwargs["u_init"], dtype=float).copy(),
                    "sigma_scale": float(kwargs["sigma_scale"]),
                    "n_diffuse": int(kwargs["n_diffuse"]),
                }
            )
            res = orig_cpp.solve_dial_mpc(**kwargs)
            res = dict(res)
            res["u_knots"] = np.full_like(np.asarray(res["u_knots"], dtype=float), 0.4)
            res["collided"] = bool(force_collided["value"])
            return res

    planner._cpp = _SpyCpp()
    p0 = np.array([0.0, 0.0, 0.0], dtype=float)
    v0 = np.zeros(3, dtype=float)
    q0 = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
    a0 = np.zeros(3, dtype=float)
    zero_tau = np.zeros(3, dtype=float)

    # Call 0 (initial), 1, 2: all collided=True -> consecutive_collided reaches 3
    for i in range(3):
        plan = planner.solve(
            p0, v0, q0, a0, t_now=0.1 * i, initial=(i == 0), tau_est_body=zero_tau
        )
        assert plan.info["a0_projected"] is False
        assert plan.collided is True
        assert plan.info["collided_reset"] is False
        assert plan.info["consecutive_collided"] == i + 1
    assert records[0]["n_diffuse"] == cfg.n_diffuse_init
    assert records[1]["n_diffuse"] == cfg.n_diffuse

    # Call 3: threshold (3) reached -> u_init zero-reset, sigma boosted, and n_diffuse_init used (L-2)
    force_collided["value"] = False
    plan_reset = planner.solve(p0, v0, q0, a0, t_now=0.3, initial=False, tau_est_body=zero_tau)
    assert plan_reset.info["a0_projected"] is False
    assert plan_reset.info["collided_reset"] is True
    assert planner.n_collided_resets == 1
    np.testing.assert_allclose(records[3]["u_init"], np.zeros_like(records[3]["u_init"]), atol=1e-12)
    expected_reset_sigma = min(
        cfg.collided_sigma_max, planner._sigma_scale_eff * cfg.collided_sigma_boost
    )
    assert records[3]["sigma_scale"] == pytest.approx(expected_reset_sigma, rel=1e-6)
    assert records[3]["n_diffuse"] == cfg.n_diffuse_init
    # Clean solve resets consecutive counter
    assert plan_reset.collided is False
    assert plan_reset.info["consecutive_collided"] == 0

    # Call 4: normal warm start resumes with non-zero u_init, baseline sigma, and normal n_diffuse
    plan_next = planner.solve(p0, v0, q0, a0, t_now=0.4, initial=False, tau_est_body=zero_tau)
    assert plan_next.info["a0_projected"] is False
    assert plan_next.info["collided_reset"] is False
    assert float(np.linalg.norm(records[4]["u_init"])) > 0.1
    assert records[4]["sigma_scale"] == pytest.approx(planner._sigma_scale_eff, rel=1e-6)
    assert records[4]["n_diffuse"] == cfg.n_diffuse


def test_dial_mpc_a2_stagnation_detects_oscillation_and_allows_slow_progress():
    """A-2: Back-and-forth oscillation triggers long-window progress stagnation; slow steady progress does not."""
    goal = np.array([3.0, 0.0, 0.0], dtype=float)
    route = np.array([[0.0, 0.0, 0.0], goal], dtype=float)
    cfg = DialMpcConfig.dial_mpc_preset(
        v_max=0.06,
        n_sample=32,
        horizon=8,
        stagnation_window_s=3.0,
        stagnation_min_progress_m=0.05,
        stagnation_progress_window_s=8.0,
        stagnation_min_goal_progress_m=0.15,
    )
    planner = DialMpcLocalPlanner(
        route, goal, wrench_envelope=_box_wrench_envelope(), mass=3.216, config=cfg
    )

    # Case 1: Oscillating back and forth with 0.20 m amplitude and 4.0 s period.
    # At t=9.0s vs t=6.0s (3s window): x(9)=1.20, x(6)=1.00 -> disp=0.20m (>=0.05m, short window misses it!)
    # At t=9.0s vs t=1.0s (8s window): x(9)=1.20, x(1)=1.20 -> net progress=0.0m (<0.15m, caught!)
    planner._pos_history.clear()
    triggered = False
    for step in range(21):  # t = 0.0 .. 10.0 s in 0.5 s increments
        t = 0.5 * step
        x = 1.0 + 0.20 * np.sin(2.0 * np.pi * t / 4.0)
        y = 0.15 * np.cos(2.0 * np.pi * t / 4.0)
        is_stag = planner._check_stagnation(t, np.array([x, y, 0.0], dtype=float))
        if abs(t - 9.0) < 1e-9:
            assert is_stag is True
        if is_stag:
            triggered = True
    assert triggered is True

    # Case 2: Steady slow progress at 0.06 m/s (0.48 m over 8 s >= 0.15 m) -> never stagnates
    planner._pos_history.clear()
    for step in range(21):
        t = 0.5 * step
        pos = np.array([0.06 * t, 0.0, 0.0], dtype=float)
        assert planner._check_stagnation(t, pos) is False

    # Case 3: Verify solve() boosts sigma_scale and increments n_stagnation_boosts on oscillation
    planner._pos_history.clear()
    orig_cpp = planner._cpp
    sigmas = []

    class _SpyCpp:
        def solve_dial_mpc(self, **kwargs):
            sigmas.append(float(kwargs["sigma_scale"]))
            return orig_cpp.solve_dial_mpc(**kwargs)

    planner._cpp = _SpyCpp()
    q0 = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
    for step in range(19):  # t = 0.0 .. 9.0 s
        t = 0.5 * step
        x = 1.0 + 0.20 * np.sin(2.0 * np.pi * t / 4.0)
        plan = planner.solve(
            np.array([x, 0.0, 0.0], dtype=float),
            np.zeros(3),
            q0,
            np.zeros(3),
            t_now=t,
            initial=(step == 0),
        )
    assert plan.info["stagnated"] is True
    assert planner.n_stagnation_boosts >= 1
    assert sigmas[-1] > planner._sigma_scale_eff


def test_dial_mpc_m1_m3_no_false_positive_on_l_curve_detour_low_speed_and_near_obstacle():
    """M-1 / M-3: No false-positive long-window stagnation on 0.06 m/s L-curve/detour, 0.03 m/s, or near obstacles."""
    # 1. 0.06 m/s L-shaped curve: (0,0,0) -> (1.0,0,0) -> (1.0,1.0,0)
    goal_l = np.array([1.0, 1.0, 0.0], dtype=float)
    route_l = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]], dtype=float)
    cfg_06 = DialMpcConfig.dial_mpc_preset(
        v_max=0.06,
        n_sample=32,
        horizon=8,
        stagnation_window_s=3.0,
        stagnation_min_progress_m=0.05,
        stagnation_progress_window_s=8.0,
        stagnation_min_goal_progress_m=0.15,
    )
    planner_l = DialMpcLocalPlanner(
        route_l, goal_l, wrench_envelope=_box_wrench_envelope(), mass=3.216, config=cfg_06
    )
    for step in range(33):  # t = 0.0 .. 16.0 s (s = 0.0 .. 0.96 m -> past corner at s = 1.0 m)
        t = 0.5 * step
        s = 0.06 * t
        pos = np.array([s, 0.0, 0.0], dtype=float) if s <= 1.0 else np.array([1.0, s - 1.0, 0.0], dtype=float)
        assert planner_l._check_stagnation(t, pos) is False

    # 2. v_max=0.03 m/s slow progress: 0.018 m/s yields 0.144 m over 8 s (< fixed 0.15 m, >= scaled 0.072 m)
    goal_slow = np.array([3.0, 0.0, 0.0], dtype=float)
    route_slow = np.array([[0.0, 0.0, 0.0], goal_slow], dtype=float)
    cfg_03 = DialMpcConfig.dial_mpc_preset(
        v_max=0.03,
        n_sample=32,
        horizon=8,
        stagnation_window_s=3.0,
        stagnation_min_progress_m=0.05,
        stagnation_progress_window_s=8.0,
        stagnation_min_goal_progress_m=0.15,
    )
    planner_03 = DialMpcLocalPlanner(
        route_slow, goal_slow, wrench_envelope=_box_wrench_envelope(), mass=3.216, config=cfg_03
    )
    for step in range(25):  # t = 0.0 .. 12.0 s
        t = 0.5 * step
        pos = np.array([0.018 * t, 0.0, 0.0], dtype=float)
        assert planner_03._check_stagnation(t, pos) is False

    # 3. Lateral detour at 0.06 m/s near an obstacle (min_obs_dist < obs_safe_dist) via solve():
    # Moving purely laterally (+y) gives zero route/goal progress, but must NOT trigger long-window stagnation
    # while near the obstacle (short-window displacement 3 s * 0.06 = 0.18 m >= 0.05 m).
    planner_detour = DialMpcLocalPlanner(
        route_slow, goal_slow, wrench_envelope=_box_wrench_envelope(), mass=3.216, config=cfg_06
    )
    q0 = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
    zero_tau = np.zeros(3, dtype=float)

    class _ObsSnap:
        def __init__(self, pts):
            self.depth_points = pts
            self.static_points = None
            self.static_esdf = None

    for step in range(21):  # t = 0.0 .. 10.0 s
        t = 0.5 * step
        pos = np.array([0.5, 0.06 * t, 0.0], dtype=float)
        # Keep an obstacle point 0.30 m ahead in +x (< obs_safe_dist=0.38 m, > obs_hard_dist=0.22 m)
        snap = _ObsSnap(np.array([[pos[0] + 0.30, pos[1], 0.0]], dtype=float))
        plan = planner_detour.solve(
            pos,
            np.array([0.0, 0.06, 0.0], dtype=float),
            q0,
            np.zeros(3),
            obs_snapshot=snap,
            t_now=t,
            initial=(step == 0),
            tau_est_body=zero_tau,
        )
        assert plan.info["stagnated"] is False
    assert planner_detour.n_stagnation_boosts == 0

    # 4. Complete stop (3 s displacement < 0.05 m) near an obstacle still triggers short-window stagnation
    planner_stop = DialMpcLocalPlanner(
        route_slow, goal_slow, wrench_envelope=_box_wrench_envelope(), mass=3.216, config=cfg_06
    )
    pos_stop = np.array([0.5, 0.0, 0.0], dtype=float)
    snap_stop = _ObsSnap(np.array([[0.80, 0.0, 0.0]], dtype=float))
    for step in range(9):  # t = 0.0 .. 4.0 s
        t = 0.5 * step
        plan_stop = planner_stop.solve(
            pos_stop,
            np.zeros(3),
            q0,
            np.zeros(3),
            obs_snapshot=snap_stop,
            t_now=t,
            initial=(step == 0),
            tau_est_body=zero_tau,
        )
    assert plan_stop.info["stagnated"] is True
    assert planner_stop.n_stagnation_boosts >= 1
