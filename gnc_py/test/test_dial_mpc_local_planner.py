"""Unit tests for DialMpcLocalPlanner (direct_dial_mpc / direct_mppi) and TrackerBuilder wiring."""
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
from sobits_intball2_gnc.guidance.search.obstacle_map import (
    ObstacleSnapshot,
    StaticEsdfMap,
)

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
        DialMpcConfig.mppi_preset(v_max=0.15, n_sample=64),
    ],
)
def test_dial_mpc_and_mppi_goal_seeking_smoke(cfg):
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
    cfg = DialMpcConfig.mppi_preset(v_max=0.15, n_sample=32)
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


@pytest.mark.parametrize("mode", ["direct_dial_mpc", "direct_mppi"])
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


def test_guidance_params_expose_dial_mpc_and_mppi_keys():
    for key in (
        "dial_mpc_local_max_vel",
        "dial_mpc_control_dt",
        "dial_mpc_horizon",
        "dial_mpc_n_sample",
        "dial_mpc_n_diffuse",
        "dial_mpc_stale_timeout",
        "mppi_local_max_vel",
        "mppi_control_dt",
        "mppi_horizon",
        "mppi_n_sample",
        "mppi_stale_timeout",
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
