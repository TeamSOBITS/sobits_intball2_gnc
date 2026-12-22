#!/usr/bin/env python3
"""Unit tests for Pillar 2: FOV alignment, in-place rotation, retreat cap, and axis-aware braking cap."""

import logging
import math
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from sobits_intball2_gnc.guidance.guidance_params import (
    GUIDANCE_PARAM_DEFAULTS,
)
from sobits_intball2_gnc.guidance.planners.common.local_plan import LocalPlanError
from sobits_intball2_gnc.guidance.safety import (
    GatekeeperDecision,
    GatekeeperState,
)
from sobits_intball2_gnc.guidance.trajectory_tracking.replan_trajectory_tracker import (
    ReplanTrajectoryTracker,
)
from sobits_intball2_gnc.guidance.utils.attitude_reference import compute_q_des
from sobits_intball2_gnc.guidance.utils.braking_cap import (
    DEFAULT_A_MAX_AXIS,
    angle_between_vectors_deg,
    camera_axis_world,
    compute_braking_speed_cap,
    compute_effective_braking_accel,
    compute_visible_free_distance,
)


class _DummyTraj:
    def __init__(self, p0, p1, duration, v_const=None, q_const=None):
        self.p0 = np.asarray(p0, dtype=float)
        self.p1 = np.asarray(p1, dtype=float)
        self.duration = float(duration)
        self._v_const = None if v_const is None else np.asarray(v_const, dtype=float)
        self._q_const = None if q_const is None else np.asarray(q_const, dtype=float)

    def sample(self, t):
        t_c = float(np.clip(t, 0.0, self.duration))
        s = t_c / self.duration if self.duration > 0.0 else 1.0
        p = self.p0 + s * (self.p1 - self.p0)
        if self._v_const is not None:
            v = self._v_const.copy() if t_c < self.duration else np.zeros(3)
        else:
            v = (self.p1 - self.p0) / self.duration if self.duration > 0.0 else np.zeros(3)
        a = np.zeros(3)
        return p, v, a

    def sample_many(self, times):
        ps, vs, as_ = [], [], []
        for t in times:
            p, v, a = self.sample(t)
            ps.append(p)
            vs.append(v)
            as_.append(a)
        return np.array(ps), np.array(vs), np.array(as_)

    def sample_quat(self, _t):
        return None if self._q_const is None else self._q_const.copy()


class _DummyPlanner:
    def __init__(self, traj_factory, v_max=0.24):
        self.grid = None
        self.v_max = v_max
        self.seen_v_max = []
        self._factory = traj_factory

    def plan(self, p, v, static, depth, active=None, t_active=0.0, t_now=None):
        self.seen_v_max.append(self.v_max)
        traj = self._factory(p)
        return SimpleNamespace(
            trajectory=traj,
            reaches_goal=True,
            reused=False,
            replan_failure=False,
            info={"solve_s": 0.01},
        )


class _DummyMap:
    def __init__(self, grid=None):
        self.static_points = np.zeros((0, 3), dtype=float)
        self.static_esdf = None
        self.grid = grid
        self.sensor_fresh_fn = None

    def depth_occupied_cells(self):
        return np.zeros((0, 3), dtype=float)


class _MockGrid:
    def __init__(self, state_fn, resolution=0.05):
        self.resolution = resolution
        self._state_fn = state_fn

    def depth_layer_enabled(self):
        return True

    def depth_state(self, p):
        return self._state_fn(np.asarray(p, dtype=float))


def test_low_speed_heading_freeze_fix_preserves_v1_and_unblocks_pillar2():
    prev_q = np.array([0.0, 0.0, 0.0, 1.0])  # facing +X
    v_low = np.array([0.0, 0.03, 0.0])       # 90 deg away, in 0.02-0.06 m/s band
    dt = 0.1
    max_rate = np.radians(20.0)

    # Legacy smooth_low_speed_heading=True without low_speed_full_rate throttles turn rate.
    q_legacy = compute_q_des(
        v_low, prev_q, speed_threshold=0.02, dt=dt, max_angular_rate=max_rate,
        smooth_low_speed_heading=True, low_speed_full_rate=False,
    )
    # Pillar 2 low_speed_full_rate=True turns at full max_angular_rate (20 deg/s * 0.1s = 2.0 deg).
    q_p2 = compute_q_des(
        v_low, prev_q, speed_threshold=0.02, dt=dt, max_angular_rate=max_rate,
        smooth_low_speed_heading=True, low_speed_full_rate=True,
    )
    ang_legacy = angle_between_vectors_deg(camera_axis_world(q_legacy), [1, 0, 0])
    ang_p2 = angle_between_vectors_deg(camera_axis_world(q_p2), [1, 0, 0])
    assert ang_p2 == pytest.approx(2.0, abs=1e-3)
    assert ang_legacy < ang_p2 * 0.5


def test_axis_aware_braking_cap_boundaries_and_rotated_attitude():
    q_id = np.array([0.0, 0.0, 0.0, 1.0])
    # Pure X, Y, Z axes
    ax = compute_effective_braking_accel([1, 0, 0], q_id, DEFAULT_A_MAX_AXIS, 0.88)
    ay = compute_effective_braking_accel([0, 1, 0], q_id, DEFAULT_A_MAX_AXIS, 0.88)
    az = compute_effective_braking_accel([0, 0, 1], q_id, DEFAULT_A_MAX_AXIS, 0.88)
    assert ax == pytest.approx(0.88 * DEFAULT_A_MAX_AXIS[0], rel=1e-6)
    assert ay == pytest.approx(0.88 * DEFAULT_A_MAX_AXIS[1], rel=1e-6)
    assert az == pytest.approx(0.88 * DEFAULT_A_MAX_AXIS[2], rel=1e-6)
    assert ay < az < ax

    # Yaw +90 deg around Z: world +X maps to body -Y -> effective accel equals Y-axis accel
    q_yaw90 = np.array([0.0, 0.0, math.sin(math.pi / 4.0), math.cos(math.pi / 4.0)])
    ax_rot = compute_effective_braking_accel([1, 0, 0], q_yaw90, DEFAULT_A_MAX_AXIS, 0.88)
    assert ax_rot == pytest.approx(ay, rel=1e-6)

    # d_visible_free <= d_m -> v_cap = 0.0
    assert compute_braking_speed_cap(0.120, [1, 0, 0], q_id, d_m=0.120) == 0.0
    assert compute_braking_speed_cap(0.050, [1, 0, 0], q_id, d_m=0.120) == 0.0

    # tau_gk = 0.70 s (0.2s depth delay) produces strictly lower cap than 0.50 s
    v_50 = compute_braking_speed_cap(0.80, [1, 0, 0], q_id, tau_gk=0.50, c_poly=1.875, d_m=0.120)
    v_70 = compute_braking_speed_cap(0.80, [1, 0, 0], q_id, tau_gk=0.70, c_poly=1.875, d_m=0.120)
    assert 0.0 < v_70 < v_50
    # Verify exact quadratic inequality holds
    d_stop = v_50 * 0.50 + 1.875 * (v_50 ** 2) / (2.0 * ax)
    assert d_stop == pytest.approx(0.80 - 0.120, abs=1e-9)


def test_visible_free_distance_unknown_and_history_corridor():
    # All UNKNOWN grid -> 0.0 when no traversed history
    grid_unk = _MockGrid(lambda _p: 1)
    assert compute_visible_free_distance([0, 0, 0], [1, 0, 0], 2.5, grid_unk) == 0.0

    # Known-free up to x = 1.0 m, then OCCUPIED
    grid_occ = _MockGrid(lambda p: 2 if p[0] >= 1.0 else 0)
    d_occ = compute_visible_free_distance([0, 0, 0], [1, 0, 0], 2.5, grid_occ)
    assert d_occ == pytest.approx(0.975, abs=0.04)

    # Out-of-FOV UNKNOWN grid, but traversed history covers [0, -0.6] along -X
    history = [[0.0, 0.0, 0.0], [-0.3, 0.0, 0.0], [-0.6, 0.0, 0.0]]
    d_hist = compute_visible_free_distance(
        [0, 0, 0], [-1, 0, 0], 2.5, grid_unk, traversed_history=history
    )
    assert d_hist >= 0.6


def test_tracker_inplace_rotation_fov_gate_and_no_deadlock():
    # Vehicle starts facing +X (q0 = identity), trajectory moves along +Y (90 deg away)
    p0 = np.array([0.0, 0.0, 0.0])
    goal = np.array([0.0, 2.0, 0.0])
    q0 = np.array([0.0, 0.0, 0.0, 1.0])
    # Include q_plan fixed at +X to verify Pillar 2 overrides q_plan when FOV violated!
    planner = _DummyPlanner(lambda p: _DummyTraj(p, goal, duration=10.0, q_const=q0))
    pose_state = {"p": p0.copy(), "q": q0.copy()}
    tracker = ReplanTrajectoryTracker(
        p0, goal,
        pose_fn=lambda: (pose_state["p"], pose_state["q"], 100.0),
        tf_fresh_fn=lambda _s: True,
        q0=q0,
        planner=planner,
        obstacle_map=_DummyMap(_MockGrid(lambda _p: 0)),
        path_facing_max_rate_deg=90.0,
        replan_period=10.0,
        async_replan=False,
        smooth_low_speed_heading=True,
        fov_alignment_enabled=True,
        fov_alignment_max_angle_deg=35.0,
        braking_cap_enabled=False,
    )

    dt = 0.1
    held_steps = 0
    resumed_steps = 0
    for k in range(1, 20):
        t = k * dt
        p_cmd, v_cmd, _a_cmd, q_cmd = tracker.sample(t)
        pose_state["p"] = p_cmd
        pose_state["q"] = q_cmd
        spd = float(np.linalg.norm(v_cmd))
        ang = angle_between_vectors_deg(camera_axis_world(q_cmd), [0.0, 1.0, 0.0])
        if ang > 35.0 + 1e-6:
            assert spd == 0.0
            assert tracker.last_fov_hold is True
            held_steps += 1
        else:
            if spd > 0.02:
                resumed_steps += 1
                assert ang <= 35.0 + 1e-6

    assert held_steps > 0
    assert resumed_steps > 0


def test_tracker_retreat_exception_caps_speed_without_fov_hold():
    p0 = np.array([0.0, 0.0, 0.0])
    goal = np.array([2.0, 0.0, 0.0])
    q0 = np.array([0.0, 0.0, 0.0, 1.0])  # camera facing +X
    planner = _DummyPlanner(lambda p: _DummyTraj(p, goal, duration=10.0))

    class _FakeGK:
        config = SimpleNamespace(enabled=True)
        state = GatekeeperState.BACKUP_STOP
        active_aux_trajectory = _DummyTraj([0, 0, 0], [-0.5, 0, 0], duration=2.0)  # retreating -X at 0.25 m/s
        aux_start_t = 0.0

        def is_monitor_due(self, _t, replan_failed=False):
            return True

        def evaluate(self, **_kwargs):
            return GatekeeperDecision(
                state=GatekeeperState.BACKUP_STOP,
                trajectory=self.active_aux_trajectory,
                traj_start_t=0.0,
                preserve_heading=True,
                reason="retreat_along_history",
            )

    tracker = ReplanTrajectoryTracker(
        p0, goal,
        pose_fn=lambda: (p0, q0, 1.0),
        tf_fresh_fn=lambda _s: True,
        q0=q0,
        planner=planner,
        obstacle_map=_DummyMap(_MockGrid(lambda _p: 0)),
        replan_period=10.0,
        async_replan=False,
        safety_gatekeeper=_FakeGK(),
        fov_alignment_enabled=True,
        fov_alignment_retreat_max_speed_mps=0.05,
        braking_cap_enabled=False,
    )
    _p, v_cmd, _a, q_cmd = tracker.sample(0.1)
    assert tracker.last_retreat_capped is True
    assert float(np.linalg.norm(v_cmd)) == pytest.approx(0.05, abs=1e-6)
    assert v_cmd[0] < 0.0  # retreating -X while camera still faces +X
    assert np.allclose(q_cmd, q0)


def test_tracker_braking_cap_scales_velocity_and_planner_hook():
    p0 = np.array([0.0, 0.0, 0.0])
    goal = np.array([2.0, 0.0, 0.0])
    q0 = np.array([0.0, 0.0, 0.0, 1.0])
    # Obstacle at x = 0.50 m -> d_visible_free ~ 0.475 m -> v_cap < 0.20 m/s
    grid = _MockGrid(lambda p: 2 if p[0] >= 0.50 else 0)
    planner = _DummyPlanner(lambda p: _DummyTraj(p, goal, duration=5.0), v_max=0.30)  # nominal 0.40 m/s
    tracker = ReplanTrajectoryTracker(
        p0, goal,
        pose_fn=lambda: (p0, q0, 1.0),
        tf_fresh_fn=lambda _s: True,
        q0=q0,
        planner=planner,
        obstacle_map=_DummyMap(grid),
        replan_period=10.0,
        async_replan=False,
        fov_alignment_enabled=True,
        braking_cap_enabled=True,
        braking_tau_gk_s=0.50,
        braking_c_poly=1.875,
        braking_margin_m=0.120,
        departure_look_enabled=False,
    )
    # _solve() must NOT overwrite planner.v_max; speed limiting is unified at tracking time.
    assert planner.seen_v_max[0] == pytest.approx(0.30)
    assert planner.v_max == pytest.approx(0.30)

    _p, v_cmd, _a, _q = tracker.sample(0.1)
    assert tracker.last_braking_v_cap_mps is not None
    assert float(np.linalg.norm(v_cmd)) <= tracker.last_braking_v_cap_mps + 1e-6


def test_pillar2_yaml_and_eval_wiring():
    from pathlib import Path

    cfg_dir = Path(__file__).resolve().parents[2] / "gnc_py" / "config"
    with (cfg_dir / "gnc_params.yaml").open("r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)["/**"]["ros__parameters"]["guidance"]
    with (cfg_dir / "replan_space_gcopter_override.yaml").open("r", encoding="utf-8") as f:
        rx_cfg = yaml.safe_load(f)["/**"]["ros__parameters"]["guidance"]
    with (cfg_dir / "v1_baseline_override.yaml").open("r", encoding="utf-8") as f:
        v1_cfg = yaml.safe_load(f)["/**"]["ros__parameters"]["guidance"]

    assert base_cfg["fov_alignment_enabled"] is True
    assert base_cfg["braking_cap_enabled"] is True
    assert rx_cfg["fov_alignment_enabled"] is True
    assert rx_cfg["braking_cap_enabled"] is True
    assert rx_cfg["braking_tau_gk_s"] == pytest.approx(0.50)
    assert rx_cfg["braking_c_poly"] == pytest.approx(1.875)
    assert rx_cfg["braking_margin_m"] == pytest.approx(0.120)
    assert v1_cfg["fov_alignment_enabled"] is False
    assert v1_cfg["braking_cap_enabled"] is False

    assert GUIDANCE_PARAM_DEFAULTS["guidance.fov_alignment_enabled"] is True
    assert GUIDANCE_PARAM_DEFAULTS["guidance.braking_cap_enabled"] is True

    from eval.gazebo.core.scenario import Scenario, method_parameters
    from eval.gazebo.metrics.tracking import fov_alignment_metrics, heading_tracking_errors
    from eval.headless.core.defaults import load_defaults
    from eval.headless.core.method_presets import get_method_preset
    from eval.headless.core.scenarios import build_scenario

    _p, rx_ov = method_parameters(Scenario("a", "replan_space_gcopter_wls", 0.15))
    assert rx_ov["guidance.fov_alignment_enabled"] is True
    assert rx_ov["guidance.braking_cap_enabled"] is True
    _p, v1_ov = method_parameters(Scenario("a", "replan_gcopter", 0.15))
    assert v1_ov["guidance.fov_alignment_enabled"] is False
    assert v1_ov["guidance.braking_cap_enabled"] is False

    ssot = load_defaults()
    hl_sc = build_scenario(ssot, pattern="a", level="nominal", seed=0)
    wls_preset = get_method_preset("replan_space_gcopter_wls")
    assert wls_preset.trajectory_tracking_mode == "replan_space_gcopter"
    req_x = wls_preset.build_execution_request(hl_sc, ssot)
    opts_x = req_x.to_tracker_options()
    assert opts_x["fov_alignment_enabled"] is True
    assert opts_x["braking_cap_enabled"] is True

    # Verify tracking.py fov_alignment_metrics & preserved keys
    t = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    control = {
        "sim_time": t,
        "x": np.array([0.0, 0.1, 0.2, 0.3, 0.28]),
        "y": np.zeros(5),
        "z": np.zeros(5),
        "qx": np.zeros(5),
        "qy": np.zeros(5),
        "qz": np.zeros(5),
        "qw": np.ones(5),
    }
    retreat_mask = np.array([False, False, False, False, True])
    m = fov_alignment_metrics(control, retreat_mask=retreat_mask)
    assert m["fov_aligned_fraction"] == pytest.approx(1.0)
    assert m["retreat_sample_count"] == 1
    assert m["retreat_speed_violations"] == 0
    legacy = heading_tracking_errors(control)
    assert "heading_err_rms_deg" in legacy and "heading_err_max_deg" in legacy


def test_m1_history_corridor_no_unknown_offset_and_stops_at_static_wall():
    grid_unk = _MockGrid(lambda _p: 1)

    # 1. History only at/near origin must NOT grant a 0.15 m offset into UNKNOWN.
    assert compute_visible_free_distance([0, 0, 0], [1, 0, 0], 2.5, grid_unk, traversed_history=[[0, 0, 0]]) == 0.0
    assert compute_visible_free_distance(
        [0, 0, 0], [1, 0, 0], 2.5, grid_unk, traversed_history=[[0, 0, 0], [0.05, 0, 0]]
    ) == 0.0

    # 2. History behind origin ([0..1] along +X, now at x=1.0) must NOT grant
    #    any distance in unobserved forward (+X) or sideways (+Y) UNKNOWN directions.
    hist_fwd = [[0.05 * i, 0.0, 0.0] for i in range(21)]
    assert compute_visible_free_distance([1.0, 0, 0], [1, 0, 0], 2.5, grid_unk, traversed_history=hist_fwd) == 0.0
    assert compute_visible_free_distance([1.0, 0, 0], [0, 1, 0], 2.5, grid_unk, traversed_history=hist_fwd) == 0.0

    # 3. Retreating along traversed history (-X from x=1.0) IS permitted.
    d_retreat = compute_visible_free_distance([1.0, 0, 0], [-1, 0, 0], 2.5, grid_unk, traversed_history=hist_fwd)
    assert d_retreat >= 0.95

    # 4. Static wall blocks both visible_free_distance and history corridor.
    class _StaticWallGrid:
        resolution = 0.05

        def depth_layer_enabled(self):
            return True

        def depth_state(self, _p):
            return 1  # UNKNOWN

        def static_occupied(self, p):
            return p[0] <= 0.60  # static wall at x <= 0.60 along the retreat path

    d_wall = compute_visible_free_distance(
        [1.0, 0, 0], [-1, 0, 0], 2.5, _StaticWallGrid(), traversed_history=hist_fwd
    )
    # Distance from x=1.0 to x=0.60 is 0.40 m; ray stops strictly before x=0.60.
    assert 0.30 <= d_wall <= 0.40


def test_m2_preserve_heading_t_active_clock_sync():
    p0 = np.array([0.0, 0.0, 0.0])
    goal = np.array([2.0, 0.0, 0.0])
    q0 = np.array([0.0, 0.0, 0.0, 1.0])
    # Nominal trajectory moving at 0.20 m/s along -X while preserve_heading=True on NOMINAL
    planner = _DummyPlanner(lambda p: _DummyTraj(p, [-2.0, 0.0, 0.0], duration=10.0))

    class _PreserveNominalGK:
        config = SimpleNamespace(enabled=True)
        state = GatekeeperState.NOMINAL
        active_aux_trajectory = None
        aux_start_t = 0.0

        def is_monitor_due(self, _t, replan_failed=False):
            return False

        def evaluate(self, **_kwargs):
            return GatekeeperDecision(
                state=GatekeeperState.NOMINAL,
                trajectory=None,
                traj_start_t=0.0,
                preserve_heading=True,
                reason="test_nominal_retreat",
            )

    tracker = ReplanTrajectoryTracker(
        p0, goal,
        pose_fn=lambda: (p0, q0, 1.0),
        tf_fresh_fn=lambda _s: True,
        q0=q0,
        planner=planner,
        obstacle_map=_DummyMap(_MockGrid(lambda _p: 0)),
        replan_period=10.0,
        async_replan=False,
        safety_gatekeeper=_PreserveNominalGK(),
        fov_alignment_enabled=True,
        fov_alignment_retreat_max_speed_mps=0.05,  # alpha_r = 0.05 / 0.20 = 0.25
        braking_cap_enabled=False,
    )
    tracker.sample(0.0)
    t_active_before = tracker._t_active
    dt = 0.1
    _p, v_cmd, _a, _q = tracker.sample(dt)
    assert float(np.linalg.norm(v_cmd)) == pytest.approx(0.05, abs=1e-6)
    # _t_active must rewind by (1.0 - alpha_r) * dt = 0.75 * 0.1 = 0.075 s
    assert tracker._t_active - t_active_before == pytest.approx(0.075, abs=1e-6)


def test_m3_freeze_timeout_warns_and_triggers_replan(caplog):
    p0 = np.array([0.0, 0.0, 0.0])
    goal = np.array([2.0, 0.0, 0.0])
    q0 = np.array([0.0, 0.0, 0.0, 1.0])
    # All UNKNOWN -> d_visible_free = 0.0 -> v_cap = 0.0 -> braking freeze
    planner = _DummyPlanner(lambda p: _DummyTraj(p, goal, duration=10.0))
    tracker = ReplanTrajectoryTracker(
        p0, goal,
        pose_fn=lambda: (p0, q0, 1.0),
        tf_fresh_fn=lambda _s: True,
        q0=q0,
        planner=planner,
        obstacle_map=_DummyMap(_MockGrid(lambda _p: 1)),
        replan_period=10.0,
        async_replan=False,
        fov_alignment_enabled=True,
        braking_cap_enabled=True,
        freeze_timeout_s=0.3,
        departure_look_enabled=False,
    )
    bl_logger = logging.getLogger("sobits_intball2_gnc.guidance.safety.braking_limiter")
    prev_propagate = bl_logger.propagate
    bl_logger.propagate = True
    try:
        with caplog.at_level(logging.DEBUG, logger=bl_logger.name):
            # k=1 (t=0.1): dt=0.0 -> elapsed=0.0
            tracker.sample(0.1)
            assert tracker.replan_requested is False
            assert tracker.freeze_timeout_triggered is False

            # k=2 (t=0.2): braking_freeze_elapsed=0.1 >= early_replan_s (0.09) -> early forced replan requested
            tracker.sample(0.2)
            assert tracker.replan_requested is True
            assert tracker.freeze_timeout_triggered is False
            assert tracker.freeze_timeout_count == 0

            # k=3 (t=0.3): early forced replan executes (distinct from freeze_timeout_s)
            tracker.sample(0.3)
            assert tracker.last_replan_occurred is True
            assert tracker.freeze_timeout_triggered is False
            assert tracker.freeze_timeout_count == 0

            # k=4 (t=0.4): freeze_elapsed=0.3 >= freeze_timeout_s (0.3) -> timeout failsafe triggers
            tracker.sample(0.4)
    finally:
        bl_logger.propagate = prev_propagate
    assert tracker.freeze_timeout_triggered is True
    assert tracker.freeze_timeout_count == 1
    assert tracker.replan_requested is True
    assert any("freeze timeout" in rec.message.lower() for rec in caplog.records)
    assert not any(
        rec.levelno >= logging.WARNING and "freeze timeout" in rec.message.lower()
        for rec in caplog.records
    )

    # Next sample executes the freeze-timeout replan (because _since_replan was set to _period)
    tracker.sample(0.5)
    assert tracker.last_replan_occurred is True


def test_m4_thread_safe_history_snapshot_and_solve_exception_logging(caplog):
    p0 = np.array([0.0, 0.0, 0.0])
    goal = np.array([2.0, 0.0, 0.0])
    q0 = np.array([0.0, 0.0, 0.0, 1.0])
    planner = _DummyPlanner(lambda p: _DummyTraj(p, goal, duration=10.0), v_max=0.24)
    pose_state = {"p": p0.copy()}
    tracker = ReplanTrajectoryTracker(
        p0, goal,
        pose_fn=lambda: (pose_state["p"], q0, 100.0),
        tf_fresh_fn=lambda _s: True,
        q0=q0,
        planner=planner,
        obstacle_map=_DummyMap(_MockGrid(lambda _p: 0)),
        replan_period=0.05,
        async_replan=False,
        fov_alignment_enabled=True,
        braking_cap_enabled=True,
    )

    errors = []

    def _writer():
        try:
            for i in range(100):
                pose_state["p"] = np.array([0.06 * i, 0.0, 0.0])
                tracker.sample(0.01 * (i + 1))
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    def _solver():
        try:
            for i in range(100):
                tracker._solve(np.array([0.06 * i, 0.0, 0.0]), np.array([0.2, 0.0, 0.0]), None, 0.0)
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    t1 = threading.Thread(target=_writer)
    t2 = threading.Thread(target=_solver)
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert not errors
    assert planner.v_max == pytest.approx(0.24)


def test_m5_q_plan_slerp_rate_limit_and_hysteresis():
    p0 = np.array([0.0, 0.0, 0.0])
    goal = np.array([2.0, 0.0, 0.0])
    q0 = np.array([0.0, 0.0, 0.0, 1.0])  # +X
    # q_plan is rotated +25 deg around Z (within 35 deg FOV, so q_plan is adopted,
    # but must be rate-limited via SLERP instead of jumping 25 deg in 0.1 s).
    ang_25 = math.radians(25.0)
    q_25 = np.array([0.0, 0.0, math.sin(ang_25 / 2.0), math.cos(ang_25 / 2.0)])
    planner = _DummyPlanner(lambda p: _DummyTraj(p, goal, duration=10.0, q_const=q_25))
    tracker = ReplanTrajectoryTracker(
        p0, goal,
        pose_fn=lambda: (p0, q0, 1.0),
        tf_fresh_fn=lambda _s: True,
        q0=q0,
        planner=planner,
        obstacle_map=_DummyMap(_MockGrid(lambda _p: 0)),
        path_facing_max_rate_deg=20.0,  # max 2.0 deg per 0.1 s step
        replan_period=10.0,
        async_replan=False,
        fov_alignment_enabled=True,
        braking_cap_enabled=False,
    )
    tracker.sample(0.0)
    _p, _v, _a, q_step1 = tracker.sample(0.1)
    step_ang = angle_between_vectors_deg(camera_axis_world(q_step1), [1.0, 0.0, 0.0])
    assert step_ang == pytest.approx(2.0, abs=0.2)

    # Hysteresis check: start at 36 deg -> enters FOV hold; at 32 deg -> stays in FOV hold;
    # at 29 deg -> exits FOV hold.
    ang_36 = math.radians(36.0)
    q_36 = np.array([0.0, 0.0, math.sin(ang_36 / 2.0), math.cos(ang_36 / 2.0)])
    planner2 = _DummyPlanner(lambda p: _DummyTraj(p, goal, duration=10.0))
    tracker2 = ReplanTrajectoryTracker(
        p0, goal,
        pose_fn=lambda: (p0, q_36, 1.0),
        tf_fresh_fn=lambda _s: True,
        q0=q_36,
        planner=planner2,
        obstacle_map=_DummyMap(_MockGrid(lambda _p: 0)),
        path_facing_max_rate_deg=40.0,  # 4 deg per 0.1 s step
        replan_period=10.0,
        async_replan=False,
        fov_alignment_enabled=True,
        fov_alignment_max_angle_deg=35.0,
        fov_hysteresis_deg=5.0,
        braking_cap_enabled=False,
    )
    tracker2.sample(0.0)  # 36 deg > 35 -> hold
    assert tracker2.last_fov_hold is True
    _p, v1, _a, q1 = tracker2.sample(0.1)  # ~32 deg (> 30 exit threshold) -> still held!
    assert tracker2.last_fov_angle_deg == pytest.approx(32.0, abs=0.5)
    assert tracker2.last_fov_hold is True
    assert float(np.linalg.norm(v1)) == 0.0
    _p, v2, _a, q2 = tracker2.sample(0.2)  # ~28 deg (<= 30 exit threshold) -> released!
    assert tracker2.last_fov_angle_deg == pytest.approx(28.0, abs=0.5)
    assert tracker2.last_fov_hold is False
    assert float(np.linalg.norm(v2)) > 0.05


def test_m5_minor_history_corridor_vectorized_speed():
    grid_unk = _MockGrid(lambda _p: 1)
    hist = [[0.02 * i, 0.0, 0.0] for i in range(500)]
    t0 = time.perf_counter()
    for _ in range(20):
        d = compute_visible_free_distance([9.98, 0.0, 0.0], [-1.0, 0.0, 0.0], 2.5, grid_unk, traversed_history=hist)
        assert d >= 2.4
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
    assert elapsed_ms < 5.0


def test_m1_cpp_occupancy_grid_static_occupied_blocks_history_and_braking_cap():
    sobits_intball2_gnc_cpp = pytest.importorskip("sobits_intball2_gnc_cpp")

    grid = sobits_intball2_gnc_cpp.OccupancyGrid(0.05, 0.10)
    grid.enable_depth_layer([-1.0, -1.0, -1.0], [2.0, 1.0, 1.0], init_unknown=True)
    # Static wall around x = 0.50 m (inflated to ~0.65 m).
    grid.add_box([0.50, 0.0, 0.0], [0.05, 0.50, 0.50])

    assert grid.static_occupied([0.50, 0.0, 0.0]) is True
    assert grid.static_occupied([0.90, 0.0, 0.0]) is False
    assert grid.depth_state([0.90, 0.0, 0.0]) == 1  # UNKNOWN

    # Traversed history extends from x = 0.0 to x = 1.0 (past the static wall).
    hist_fwd = [[0.05 * i, 0.0, 0.0] for i in range(21)]
    d_wall = compute_visible_free_distance(
        [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], 2.5, grid, traversed_history=hist_fwd
    )
    # Must stop before the inflated static wall (~0.30..0.40 m from x = 1.0), not reach 1.0 m.
    assert 0.25 <= d_wall <= 0.45

    q_id = np.array([0.0, 0.0, 0.0, 1.0])
    v_cap_wall = compute_braking_speed_cap(d_wall, [-1.0, 0.0, 0.0], q_id, d_m=0.120)
    v_cap_unblocked = compute_braking_speed_cap(1.0, [-1.0, 0.0, 0.0], q_id, d_m=0.120)
    assert 0.0 < v_cap_wall < v_cap_unblocked

    # Stopping at v_cap_wall stays strictly before the static wall.
    a_eff = compute_effective_braking_accel([-1.0, 0.0, 0.0], q_id, DEFAULT_A_MAX_AXIS, 0.88)
    d_stop = v_cap_wall * 0.50 + 1.875 * (v_cap_wall ** 2) / (2.0 * a_eff) + 0.120
    assert d_stop <= d_wall + 1e-9
    assert not grid.static_occupied([1.0 - d_stop, 0.0, 0.0])


def test_obstacle_map_init_unknown_body_cam_blind_spot_and_per_frame_sphere():
    sobits_intball2_gnc_cpp = pytest.importorskip("sobits_intball2_gnc_cpp")
    from sobits_intball2_gnc.guidance.search.obstacle_map import ObstacleMap

    omap = ObstacleMap(0.05, 0.10, map_file=None, depth_params=None, sphere_inflation=True)
    omap._depth_params = dict(
        p_hit=0.65,
        p_miss=0.35,
        p_min=0.12,
        p_max=0.90,
        p_occ=0.80,
        min_range=0.25,
        max_range=3.0,
        skip_pixel=1,
        init_unknown=True,
    )
    omap.grid.add_box([-0.20, 0.0, 0.0], [0.05, 0.5, 0.5])
    omap.grid.enable_depth_layer([-1.0, -1.0, -1.0], [3.5, 1.0, 1.0], **omap._depth_params)

    body_pos = [0.025, 0.025, 0.025]
    cam_origin = [0.175, 0.025, 0.025]
    rot_look_x = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    depth_hit = np.array([[1.85]], dtype=np.float32)

    for k in range(6):
        omap.integrate_depth(
            depth_hit,
            1.0,
            1.0,
            0.0,
            0.0,
            rot_look_x,
            cam_origin,
            stamp=1.0 + 0.1 * k,
            min_range=0.25,
            body_position=body_pos,
        )

    # Forward visible distance from body_pos sees past the blind spot and stops at the obstacle.
    d_fwd = omap.grid.visible_free_distance(body_pos, [1.0, 0.0, 0.0], 2.5, True)
    assert d_fwd > 1.5
    assert d_fwd < 2.05

    # Backward (-X) stops at the static wall (preserved).
    d_back = omap.grid.visible_free_distance(body_pos, [-1.0, 0.0, 0.0], 2.5, True)
    assert d_back <= 0.15

    # Unobserved -Y stops at the initial 0.30 m sphere boundary.
    d_side = omap.grid.visible_free_distance(body_pos, [0.0, -1.0, 0.0], 2.5, True)
    assert 0.20 < d_side <= 0.35

    # Moving to an unobserved location clears only the 0.10 m body sphere, not 0.20 m away.
    moved_body = [0.025, -0.60, 0.025]
    assert omap.grid.depth_state(moved_body) == 1  # UNKNOWN before frame
    omap.integrate_depth(
        depth_hit,
        1.0,
        1.0,
        0.0,
        0.0,
        rot_look_x,
        [0.175, -0.60, 0.025],
        stamp=2.0,
        min_range=0.25,
        body_position=moved_body,
    )
    assert omap.grid.depth_state(moved_body) == 0  # KNOWN_FREE after per-frame 0.10 m clear
    assert omap.grid.depth_state([0.025, -0.80, 0.025]) == 1  # UNKNOWN outside 0.10 m

    # clear_depth_layer resets the grid to UNKNOWN and re-arms the initial 0.30 m sphere clear.
    omap.clear_depth_layer()
    assert omap.grid.depth_state(body_pos) == 1
    assert omap._initial_unknown_sphere_cleared is False


def test_m3_freeze_timeout_emits_to_guidance_executor_logger():
    from sobits_intball2_gnc.control.allocators.thrust_allocator import ThrustAllocator
    from sobits_intball2_gnc.common.dynamics.wrench_envelope import wrench_envelope_halfspaces
    from sobits_intball2_gnc.guidance.executor.guidance_executor import GuidanceExecutor

    class _FakeLogger:
        def __init__(self):
            self.warnings = []

        def info(self, _msg):
            pass

        def warn(self, msg):
            self.warnings.append(str(msg))

        def error(self, _msg):
            pass

    class _FakeTf:
        def get_pose(self):
            return [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], 1.0

    class _FakePub:
        def publish(self, *_args, **_kwargs):
            pass

    p0 = np.array([0.0, 0.0, 0.0])
    goal = np.array([2.0, 0.0, 0.0])
    q0 = np.array([0.0, 0.0, 0.0, 1.0])
    planner = _DummyPlanner(lambda p: _DummyTraj(p, goal, duration=1.0))
    tracker = ReplanTrajectoryTracker(
        p0, goal,
        pose_fn=lambda: (p0, q0, 1.0),
        tf_fresh_fn=lambda _s: True,
        q0=q0,
        planner=planner,
        obstacle_map=_DummyMap(_MockGrid(lambda _p: 1)),
        replan_period=10.0,
        async_replan=False,
        fov_alignment_enabled=True,
        braking_cap_enabled=True,
        freeze_timeout_s=0.15,
        departure_look_enabled=False,
    )

    alloc = ThrustAllocator()
    clock_t = {"t": 0.0}
    fake_log = _FakeLogger()
    executor = GuidanceExecutor(
        _FakeTf(),
        _FakePub(),
        _FakePub(),
        clock_seconds_fn=lambda: clock_t["t"],
        spin_fn=lambda dt: clock_t.__setitem__("t", clock_t["t"] + dt),
        logger=fake_log,
        rate=10.0,
        allocator=alloc,
        wrench_envelope=wrench_envelope_halfspaces(alloc.A, alloc.fj_max),
        mass=3.216,
        inertia=0.0136,
        max_angular_rate=np.radians(90.0),
    )

    executor._run_trajectory(
        tracker,
        goal,
        feedback_cb=lambda *_args: None,
        is_cancel_requested=lambda: (
            clock_t["t"] >= 1.0
            or any("freeze timeout" in m.lower() for m in fake_log.warnings)
        ),
    )
    freeze_warns = [m for m in fake_log.warnings if "freeze timeout" in m.lower()]
    assert len(freeze_warns) >= 1


def test_solve_does_not_bake_low_v_cap_into_planner_v_max():
    p0 = np.array([0.0, 0.0, 0.0])
    goal = np.array([2.0, 0.0, 0.0])
    q0 = np.array([0.0, 0.0, 0.0, 1.0])
    # All UNKNOWN -> d_visible_free = 0.0 -> v_cap = 0.0 (previously baked 0.03 into v_max).
    planner = _DummyPlanner(lambda p: _DummyTraj(p, goal, duration=5.0), v_max=0.24)
    tracker = ReplanTrajectoryTracker(
        p0, goal,
        pose_fn=lambda: (p0, q0, 1.0),
        tf_fresh_fn=lambda _s: True,
        q0=q0,
        planner=planner,
        obstacle_map=_DummyMap(_MockGrid(lambda _p: 1)),
        replan_period=10.0,
        async_replan=False,
        fov_alignment_enabled=True,
        braking_cap_enabled=True,
    )
    tracker._solve(p0, np.array([0.2, 0.0, 0.0]), None, 0.0)
    assert all(v == pytest.approx(0.24) for v in planner.seen_v_max)
    assert planner.v_max == pytest.approx(0.24)


def test_braking_frozen_early_forced_replan_and_backup_stop_fallback():
    from sobits_intball2_gnc.guidance.safety import (
        GatekeeperState,
        SafetyGatekeeper,
        SafetyGatekeeperConfig,
    )

    p0 = np.array([0.0, 0.0, 0.0])
    goal = np.array([2.0, 0.0, 0.0])
    q0 = np.array([0.0, 0.0, 0.0, 1.0])

    class _ReuseAwarePlanner:
        def __init__(self):
            self.v_max = 0.24
            self.calls = []

        def plan(self, p, _v, _static, _depth, active=None, t_active=0.0):
            self.calls.append((active is None, float(t_active)))
            if active is not None:
                # Subsequent failsafe replan after freeze_timeout fails -> BACKUP_STOP
                return SimpleNamespace(
                    trajectory=active.trajectory,
                    reaches_goal=False,
                    reused=False,
                    replan_failure=(len(self.calls) >= 3),
                    info={"solve_s": 0.01},
                )
            return SimpleNamespace(
                trajectory=_DummyTraj(p, goal, duration=10.0),
                reaches_goal=True,
                reused=False,
                replan_failure=False,
                info={"solve_s": 0.01},
            )

    planner = _ReuseAwarePlanner()
    gk = SafetyGatekeeper(SafetyGatekeeperConfig(enabled=True, monitor_rate_hz=10.0))
    # freeze_timeout_s=1.0 -> early forced replan threshold = min(1.0, 0.3 * 1.0) = 0.3 s
    tracker = ReplanTrajectoryTracker(
        p0, goal,
        pose_fn=lambda: (p0, q0, 1.0),
        tf_fresh_fn=lambda _s: True,
        q0=q0,
        planner=planner,
        obstacle_map=_DummyMap(_MockGrid(lambda _p: 1)),
        replan_period=10.0,
        async_replan=False,
        safety_gatekeeper=gk,
        fov_alignment_enabled=True,
        braking_cap_enabled=True,
        freeze_timeout_s=1.0,
        departure_look_enabled=False,
    )
    assert len(planner.calls) == 1  # initial plan (active=None)

    # t = 0.0, 0.1, 0.2 -> braking_frozen elapsed = 0.2 s < 0.3 s: no forced replan yet
    for t in (0.0, 0.1, 0.2):
        tracker.sample(t)
    assert len(planner.calls) == 1

    # t = 0.3 -> braking_frozen elapsed = 0.3 s >= 0.3 s: schedules 1 forced replan with no reuse
    tracker.sample(0.3)
    assert tracker.replan_requested is True
    assert len(planner.calls) == 1

    # t = 0.4 -> executes the forced replan once with active=None (reuse suppressed)
    tracker.sample(0.4)
    assert len(planner.calls) == 2
    assert planner.calls[1] == (True, 0.0)

    # Continuing braking_frozen does NOT spam forced replans every tick
    for t in (0.5, 0.6, 0.7, 0.8, 0.9):
        tracker.sample(t)
    assert len(planner.calls) == 2

    # At t = 1.0 -> freeze_timeout_s=1.0 reached -> triggers failsafe -> Gatekeeper BACKUP_STOP on next tick
    tracker.sample(1.0)
    assert tracker.freeze_timeout_triggered is True
    tracker.sample(1.1)
    assert gk.state == GatekeeperState.BACKUP_STOP
    tracker.close()


@pytest.mark.parametrize("async_replan", [False, True])
def test_forced_replan_local_plan_error_falls_back_without_aborting(async_replan):
    from sobits_intball2_gnc.guidance.safety import (
        SafetyGatekeeper,
        SafetyGatekeeperConfig,
    )

    p0 = np.array([0.0, 0.0, 0.0])
    goal = np.array([2.0, 0.0, 0.0])
    q0 = np.array([0.0, 0.0, 0.0, 1.0])

    class _FailingForcedPlanner:
        def __init__(self):
            self.v_max = 0.24
            self.calls = []
            self.done_event = threading.Event()

        def plan(self, p, _v, _static, _depth, active=None, t_active=0.0):
            self.calls.append(active is None)
            if len(self.calls) == 1:
                return SimpleNamespace(
                    trajectory=_DummyTraj(p, goal, duration=10.0),
                    reaches_goal=True,
                    reused=False,
                    replan_failure=False,
                    info={"solve_s": 0.01},
                )
            self.done_event.set()
            raise LocalPlanError("forced replan infeasible")

    planner = _FailingForcedPlanner()
    gk = SafetyGatekeeper(SafetyGatekeeperConfig(enabled=True, monitor_rate_hz=10.0))
    tracker = ReplanTrajectoryTracker(
        p0, goal,
        pose_fn=lambda: (p0, q0, 1.0),
        tf_fresh_fn=lambda _s: True,
        q0=q0,
        planner=planner,
        obstacle_map=_DummyMap(_MockGrid(lambda _p: 1)),
        replan_period=10.0,
        async_replan=async_replan,
        safety_gatekeeper=gk,
        fov_alignment_enabled=True,
        braking_cap_enabled=True,
        freeze_timeout_s=1.0,
        departure_look_enabled=False,
    )
    initial_active = tracker._active

    # t=0.0..0.3 -> triggers early forced replan (active=None)
    for t in (0.0, 0.1, 0.2, 0.3):
        tracker.sample(t)
    # t=0.4 -> executes forced replan which raises LocalPlanError
    tracker.sample(0.4)
    if async_replan:
        assert planner.done_event.wait(timeout=2.0)
        deadline = time.monotonic() + 2.0
        while tracker._pending_thread is not None and tracker._pending_thread.is_alive():
            assert time.monotonic() < deadline
            time.sleep(0.005)
        tracker.sample(0.45)

    assert len(planner.calls) == 2
    assert planner.calls[1] is True
    assert tracker.failed is None
    assert not tracker.replanning_stopped
    assert tracker._active is initial_active
    assert tracker._last_replan_failed is True

    # Remaining freeze eventually escalates to Gatekeeper BACKUP_STOP without fatal abort
    for t in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1):
        if tracker._pending_thread is not None:
            tracker._pending_thread.join(timeout=1.0)
        tracker.sample(t)
    assert tracker.failed is None
    assert gk.state == GatekeeperState.BACKUP_STOP
    tracker.close()


def test_braking_freeze_replan_attempted_not_consumed_while_pending_thread_alive():
    p0 = np.array([0.0, 0.0, 0.0])
    goal = np.array([2.0, 0.0, 0.0])
    q0 = np.array([0.0, 0.0, 0.0, 1.0])

    started = threading.Event()
    release = threading.Event()

    class _BlockingAsyncPlanner:
        def __init__(self):
            self.v_max = 0.24
            self.calls = []

        def plan(self, p, _v, _static, _depth, active=None, t_active=0.0):
            self.calls.append(active is None)
            if len(self.calls) == 2:
                started.set()
                assert release.wait(timeout=2.0)
            return SimpleNamespace(
                trajectory=_DummyTraj(p, goal, duration=10.0),
                reaches_goal=True,
                reused=False,
                replan_failure=False,
                info={"solve_s": 0.01},
            )

    planner = _BlockingAsyncPlanner()
    tracker = ReplanTrajectoryTracker(
        p0, goal,
        pose_fn=lambda: (p0, q0, 1.0),
        tf_fresh_fn=lambda _s: True,
        q0=q0,
        planner=planner,
        obstacle_map=_DummyMap(_MockGrid(lambda _p: 1)),
        replan_period=0.2,
        async_replan=True,
        fov_alignment_enabled=True,
        braking_cap_enabled=True,
        freeze_timeout_s=1.0,
        departure_look_enabled=False,
    )

    tracker.sample(0.0)
    tracker.sample(0.1)
    # t=0.2 -> periodic async replan starts and blocks in background
    tracker.sample(0.2)
    assert started.wait(timeout=2.0)
    assert tracker._pending_thread is not None

    # t=0.3 -> early_replan_s (0.3s) reached while _pending_thread is alive:
    # _braking_freeze_replan_attempted must NOT be consumed yet.
    tracker.sample(0.3)
    assert tracker._braking_limiter.freeze_replan_attempted is False
    assert tracker._braking_limiter.force_replan_no_reuse is True

    # Release the background replan, adopt it on t=0.4, and run forced replan on t=0.5
    release.set()
    tracker._pending_thread.join(timeout=2.0)
    tracker.sample(0.4)
    # _pending_thread was still set at entry of sample(0.4) -> adopted at top, then _start_replan runs
    assert tracker._braking_limiter.freeze_replan_attempted is True
    assert tracker._braking_limiter.force_replan_no_reuse is False
    assert planner.calls[-1] is True


def test_braking_freeze_replan_attempted_not_consumed_during_post_recovery_hold():
    p0 = np.array([0.0, 0.0, 0.0])
    goal = np.array([2.0, 0.0, 0.0])
    q0 = np.array([0.0, 0.0, 0.0, 1.0])

    class _PostRecoveryPlanner:
        def __init__(self):
            self.v_max = 0.24
            self.calls = []
            self.fail_post_recovery = True

        def plan(self, p, _v, _static, _depth, active=None, t_active=0.0):
            self.calls.append(active is None)
            if len(self.calls) >= 2 and self.fail_post_recovery:
                return SimpleNamespace(
                    trajectory=_DummyTraj(p, goal, duration=10.0),
                    reaches_goal=False,
                    reused=False,
                    replan_failure=True,
                    info={"solve_s": 0.01},
                )
            return SimpleNamespace(
                trajectory=_DummyTraj(p, goal, duration=10.0),
                reaches_goal=True,
                reused=False,
                replan_failure=False,
                info={"solve_s": 0.01},
            )

    planner = _PostRecoveryPlanner()
    tracker = ReplanTrajectoryTracker(
        p0, goal,
        pose_fn=lambda: (p0, q0, 1.0),
        tf_fresh_fn=lambda _s: True,
        q0=q0,
        planner=planner,
        obstacle_map=_DummyMap(_MockGrid(lambda _p: 1)),
        replan_period=10.0,
        async_replan=False,
        fov_alignment_enabled=True,
        braking_cap_enabled=True,
        freeze_timeout_s=1.0,
        departure_look_enabled=False,
    )

    # t=0.0..0.3 -> braking_frozen accumulates past early_replan_s (0.3s)
    for t in (0.0, 0.1, 0.2, 0.3):
        tracker.sample(t)
    assert tracker._braking_limiter.freeze_replan_attempted is False
    assert tracker._braking_limiter.force_replan_no_reuse is True

    # Post-recovery hold starts before _start_replan executes at t=0.4:
    # _start_replan runs post-recovery replan (fails); must NOT consume freeze_replan_attempted
    tracker._awaiting_post_recovery_replan = True
    tracker._post_recovery_t = 0.35
    tracker.sample(0.4)
    assert len(planner.calls) == 2
    assert tracker._awaiting_post_recovery_replan is True
    assert tracker._braking_limiter.freeze_replan_attempted is False

    # Allow post-recovery replan to succeed on t=0.5 -> clears _awaiting_post_recovery_replan
    planner.fail_post_recovery = False
    tracker._since_replan = tracker._period
    tracker.sample(0.5)
    assert len(planner.calls) == 3
    assert tracker._awaiting_post_recovery_replan is False
    assert tracker._braking_limiter.freeze_replan_attempted is False

    # Freeze resumes at t=0.5 (0.1s), t=0.6 (0.2s), t=0.7 (0.3s >= early_replan_s) -> arms forced replan
    for t in (0.6, 0.7):
        tracker.sample(t)
    assert tracker._braking_limiter.force_replan_no_reuse is True
    assert tracker._braking_limiter.freeze_replan_attempted is False
    # t=0.8 -> forced braking-freeze replan executes and consumes the flag
    tracker.sample(0.8)
    assert len(planner.calls) == 4
    assert planner.calls[3] is True
    assert tracker._braking_limiter.freeze_replan_attempted is True
    assert tracker._braking_limiter.force_replan_no_reuse is False


def test_fov_hold_160_deg_turn_no_freeze_timeout_and_stalled_rotation_times_out():
    p0 = np.array([0.0, 0.0, 0.0])
    goal = np.array([2.0, 0.0, 0.0])
    # 160 deg yaw away from +x travel direction
    half_rad = np.radians(160.0) / 2.0
    q0 = np.array([0.0, 0.0, np.sin(half_rad), np.cos(half_rad)])
    planner = _DummyPlanner(lambda p: _DummyTraj(p, goal, duration=20.0))

    # Case 1: Normal 160 deg in-place turn at 20 deg/s (~6.5-8 s) does NOT freeze_timeout at 5.0 s
    tracker = ReplanTrajectoryTracker(
        p0, goal,
        pose_fn=lambda: (p0, q0, 1.0),
        tf_fresh_fn=lambda _s: True,
        q0=q0,
        planner=planner,
        obstacle_map=_DummyMap(_MockGrid(lambda _p: 0)),
        replan_period=30.0,
        async_replan=False,
        fov_alignment_enabled=True,
        fov_alignment_max_angle_deg=45.0,
        fov_hysteresis_deg=15.0,
        path_facing_max_rate_deg=20.0,
        braking_cap_enabled=False,
        freeze_timeout_s=5.0,
    )
    saw_fov_hold = False
    for k in range(1, 86):  # t = 0.1 .. 8.5 s
        tracker.sample(0.1 * k)
        if tracker.last_fov_hold:
            saw_fov_hold = True
        assert tracker.freeze_timeout_triggered is False
        assert tracker.freeze_timeout_count == 0
    assert saw_fov_hold is True
    assert tracker.last_fov_hold is False

    # Case 2: Rotation stalls (ang_err stops decreasing) -> times out at freeze_timeout_s (5.0 s)
    tracker_stall = ReplanTrajectoryTracker(
        p0, goal,
        pose_fn=lambda: (p0, q0, 1.0),
        tf_fresh_fn=lambda _s: True,
        q0=q0,
        planner=planner,
        obstacle_map=_DummyMap(_MockGrid(lambda _p: 0)),
        replan_period=30.0,
        async_replan=False,
        fov_alignment_enabled=True,
        fov_alignment_max_angle_deg=45.0,
        fov_hysteresis_deg=15.0,
        path_facing_max_rate_deg=20.0,
        braking_cap_enabled=False,
        freeze_timeout_s=5.0,
    )
    tracker_stall._heading_aligner.facing = lambda *args, **kwargs: tracker_stall._q.copy()
    for k in range(1, 50):  # t = 0.1 .. 4.9 s (< 5.0 s)
        tracker_stall.sample(0.1 * k)
        assert tracker_stall.freeze_timeout_triggered is False
    # At t = 5.1 s (5.0 s elapsed with stalled ang_err), freeze_timeout fires
    tracker_stall.sample(5.1)
    assert tracker_stall.freeze_timeout_triggered is True
    assert tracker_stall.freeze_timeout_count == 1
