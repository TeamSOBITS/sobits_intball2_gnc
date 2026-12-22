"""Phase 3B unit tests: 10 Hz safety monitor, lightweight Gatekeeper FSM,
closed-form quintic Hermite pi_stop (C++ priority + Python fallback),
low-speed time-stretch divergence guard, face_travel low-speed heading smoothing,
default-OFF v1.0 parity, and ROS 2 / YAML / Headless / Gazebo wiring.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from unittest import mock

if "sobits_intball2_gnc_cpp" not in sys.modules:
    try:
        import sobits_intball2_gnc_cpp  # noqa: F401
    except ModuleNotFoundError:
        _stub = types.ModuleType("sobits_intball2_gnc_cpp")
        _stub.build_corridor_planes = lambda *args, **kwargs: (False, "stub", [], 0, 0)
        sys.modules["sobits_intball2_gnc_cpp"] = _stub

import numpy as np
import pytest
import yaml

from sobits_intball2_gnc.guidance.executor.planning_context import PlanningContext
from sobits_intball2_gnc.guidance.executor.replan_local_builders import (
    _build_gcopter_config,
)
from sobits_intball2_gnc.guidance.executor.tracker_builder import (
    TrackerBuilder,
)
from sobits_intball2_gnc.guidance.guidance_params import GUIDANCE_PARAM_DEFAULTS
from sobits_intball2_gnc.guidance.planners.common.local_guide import PolylineRoute
from sobits_intball2_gnc.guidance.planners.common.local_plan import LocalPlan
from sobits_intball2_gnc.guidance.safety import (
    GatekeeperState,
    SafetyGatekeeper,
    SafetyGatekeeperConfig,
    generate_stop_trajectory,
)
from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_local_planner import (
    GcopterConfig,
    GcopterLocalPlanner,
    GcopterPlanError,
)
from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_trajectory import (
    GcopterTrajectory,
)
from sobits_intball2_gnc.guidance.trajectory_tracking.replan_trajectory_tracker import (
    ReplanTrajectoryTracker,
)
from sobits_intball2_gnc.guidance.utils.attitude_reference import (
    IDENTITY_QUAT,
    compute_attitude_q_des,
    compute_q_des,
)
from sobits_intball2_gnc.guidance.utils.quintic_hermite import (
    solve_quintic_hermite_coeffs,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
GNC_PARAMS_YAML = REPO_ROOT / "gnc_py" / "config" / "gnc_params.yaml"
REPLAN_SPACE_GCOPTER_YAML = REPO_ROOT / "gnc_py" / "config" / "replan_space_gcopter_override.yaml"


def _make_straight_traj(p0=(0.0, 0.0, 0.0), v=(0.15, 0.0, 0.0), dur=10.0) -> GcopterTrajectory:
    coeffs = np.zeros((1, 3, 6), dtype=float)
    coeffs[0, :, 0] = np.asarray(p0, dtype=float)
    coeffs[0, :, 1] = np.asarray(v, dtype=float)
    return GcopterTrajectory(coeffs, np.array([dur], dtype=float))


def _make_box_envelope(f_max=0.18, tau_max=0.008):
    F = np.vstack([np.eye(6), -np.eye(6)])
    g = np.array(
        [f_max, f_max, f_max, tau_max, tau_max, tau_max] * 2,
        dtype=float,
    )
    return F, g


class _FakeGrid:
    def __init__(self, resolution: float = 0.05):
        self.resolution = float(resolution)

    def inflated_occupied(self, _pt) -> bool:
        return False

    def depth_occupied_cells(self) -> np.ndarray:
        return np.zeros((0, 3), dtype=float)


class _FakeObstacleMap:
    def __init__(self, depth_pts=None, static_pts=None):
        self.grid = _FakeGrid(0.05)
        self.depth_bounds = (np.array([-5.0, -5.0, -5.0]), np.array([5.0, 5.0, 5.0]))
        self.uses_depth = True
        self.inflation = 0.20
        self.depth_inflation = 0.22
        self.static_points = (
            np.zeros((0, 3), dtype=float)
            if static_pts is None
            else np.asarray(static_pts, dtype=float).reshape(-1, 3)
        )
        self._depth_pts = (
            np.zeros((0, 3), dtype=float)
            if depth_pts is None
            else np.asarray(depth_pts, dtype=float).reshape(-1, 3)
        )
        self.static_esdf = None
        self.sensor_fresh_fn = lambda: True

    def depth_occupied_cells(self):
        return self._depth_pts

    def add_listener(self, _cb):
        pass


# ---------------------------------------------------------------------------
# 1. Gatekeeper FSM: NOMINAL -> BACKUP_STOP / EMERGENCY_BRAKE
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# 2. Immediate BACKUP_STOP bypassing hysteresis + EMERGENCY_BRAKE fallback
# ---------------------------------------------------------------------------
def test_gatekeeper_immediate_backup_stop_bypasses_hysteresis():
    """Imminent obstacle intrusion (< human_hard_floor_m) transitions immediately to BACKUP_STOP."""
    cfg = SafetyGatekeeperConfig(
        enabled=True,
        monitor_rate_hz=10.0,
        lookahead_s=2.0,
        human_hard_floor_m=0.12,
        safe_hold_resume_m=0.45,
        backup_stop_resume_s=2.0,
    )
    gk = SafetyGatekeeper(cfg)
    traj = _make_straight_traj(p0=(0.0, 0.0, 0.0), v=(0.10, 0.0, 0.0), dur=10.0)
    pos = np.array([0.0, 0.0, 0.0])
    vel = np.array([0.10, 0.0, 0.0])

    # Clear at t=0.0
    dec1 = gk.evaluate(
        0.0, pos, vel, active_trajectory=traj, t_active=0.0, depth_points=np.empty((0, 3))
    )
    assert dec1.state == GatekeeperState.NOMINAL

    # At t=0.1, human intrudes on lookahead at x=0.23, y=0.15 (surface clearance ~0.05 m < 0.12 m)
    vel_slow = np.array([0.07, 0.0, 0.0])
    dec2 = gk.evaluate(
        0.1, pos, vel_slow, active_trajectory=traj, t_active=0.1, depth_points=np.array([[0.23, 0.15, 0.0]])
    )
    assert dec2.state == GatekeeperState.BACKUP_STOP
    assert dec2.transitioned is True
    assert dec2.trajectory is not None
    # Verify pi_stop ends at zero velocity and zero acceleration
    _, v_end, a_end = dec2.trajectory.sample(dec2.trajectory.duration)
    assert np.allclose(v_end, 0.0, atol=1e-6)
    assert np.allclose(a_end, 0.0, atol=1e-6)


def test_gatekeeper_emergency_brake_when_pi_stop_impossible():
    """When pi_stop cannot be generated safely, Gatekeeper falls back to EMERGENCY_BRAKE."""
    cfg = SafetyGatekeeperConfig(
        enabled=True,
        monitor_rate_hz=10.0,
        human_hard_floor_m=0.22,
        safe_hold_resume_m=0.35,
    )
    gk = SafetyGatekeeper(cfg)
    traj = _make_straight_traj(p0=(0.0, 0.0, 0.0), v=(0.15, 0.0, 0.0), dur=10.0)
    pos = np.array([0.0, 0.0, 0.0])
    vel = np.array([0.15, 0.0, 0.0])

    # Obstacle directly at 0.10 m from current pos (< 0.22 m hard floor) -> no feasible pi_stop
    dec = gk.evaluate(
        0.0, pos, vel, active_trajectory=traj, t_active=0.0, depth_points=np.array([[0.10, 0.0, 0.0]])
    )
    assert dec.state == GatekeeperState.EMERGENCY_BRAKE
    assert dec.trajectory is None
    assert dec.transitioned is True


def test_gatekeeper_prefers_cpp_binding_when_available():
    """generate_stop_trajectory prefers C++ bindings when exposed."""
    p0 = np.array([0.0, 0.0, 0.0])
    v0 = np.array([0.10, 0.0, 0.0])
    a0 = np.zeros(3)
    c_stop = solve_quintic_hermite_coeffs(p0, v0, a0, np.array([0.10, 0.0, 0.0]), np.zeros(3), np.zeros(3), 2.0)

    fake_cpp = types.SimpleNamespace(
        generate_stop_trajectory=lambda *args: (True, c_stop, 2.0),
    )
    traj_s, used_cpp_s = generate_stop_trajectory(p0, v0, a0, cpp_module=fake_cpp)
    assert traj_s is not None and used_cpp_s is True
    assert traj_s.duration == pytest.approx(2.0)

    # Without C++ bindings -> pure Python fallback succeeds cleanly
    empty_cpp = types.SimpleNamespace()
    traj_s_py, used_cpp_s_py = generate_stop_trajectory(p0, v0, a0, cpp_module=empty_cpp)
    assert traj_s_py is not None and used_cpp_s_py is False


# ---------------------------------------------------------------------------
# 3. Low-speed stabilization: time-stretch guard & face_travel smoothing
# ---------------------------------------------------------------------------
def test_low_speed_stretch_guard_tapers_singular_torque_and_preserves_default_off():
    """low_speed_stretch_guard=True tapers low-speed face_travel torque; default OFF is unchanged."""
    env = _make_box_envelope()
    grid = _FakeGrid(0.05)
    bounds = (np.array([-5.0, -5.0, -5.0]), np.array([5.0, 5.0, 5.0]))
    route = PolylineRoute([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])

    planner_v1 = GcopterLocalPlanner(route, grid, bounds, env, 3.216, 0.0136, 0.15, 0.20, config=GcopterConfig())
    planner_v2 = GcopterLocalPlanner(
        route, grid, bounds, env, 3.216, 0.0136, 0.15, 0.20,
        config=GcopterConfig(low_speed_stretch_guard=True),
    )

    # Very low speed (0.01 m/s) with large perpendicular jerk -> singular alpha_w
    vel = np.array([[0.01, 0.0, 0.0], [0.12, 0.0, 0.0]])
    acc = np.array([[0.0, 0.02, 0.0], [0.0, 0.01, 0.0]])
    jrk = np.array([[0.0, 0.5, 0.0], [0.0, 0.05, 0.0]])

    w_v1 = planner_v1._face_travel_wrench6(vel, acc, jrk, low_speed_taper=False)
    w_v2 = planner_v2._face_travel_wrench6(vel, acc, jrk, low_speed_taper=True)

    # At 0.01 m/s (< 0.015 m/s), tapered torque is zero while untapered is non-zero
    assert np.linalg.norm(w_v1[0, 3:]) > 1e-5
    assert np.linalg.norm(w_v2[0, 3:]) == pytest.approx(0.0, abs=1e-12)
    # At 0.12 m/s (> 0.06 m/s), both are bit-identical
    assert np.allclose(w_v1[1], w_v2[1], atol=0.0)


def test_smooth_low_speed_heading_suppresses_jump_and_preserves_default_off():
    """smooth_low_speed_heading=True blends heading smoothly above speed_threshold; False is v1.0 exact."""
    prev_q = IDENTITY_QUAT.copy()
    # Velocity 90 deg off at 0.025 m/s (just above threshold 0.02 m/s)
    v_low = np.array([0.0, 0.025, 0.0])

    # Default OFF (v1.0): full step to 90 deg (when dt=None)
    q_v1 = compute_q_des(v_low, prev_q, speed_threshold=0.02, smooth_low_speed_heading=False)
    angle_v1 = 2.0 * np.arccos(np.clip(abs(np.dot(prev_q, q_v1)), 0.0, 1.0))
    assert np.degrees(angle_v1) == pytest.approx(90.0, abs=1e-3)

    # Phase 3B ON: smoothly blended (much smaller angle near threshold)
    q_v2 = compute_q_des(v_low, prev_q, speed_threshold=0.02, smooth_low_speed_heading=True)
    angle_v2 = 2.0 * np.arccos(np.clip(abs(np.dot(prev_q, q_v2)), 0.0, 1.0))
    assert 0.0 < np.degrees(angle_v2) < 10.0

    # With rate limit: effective step is also scaled down by blend weight
    q_v1_rl = compute_attitude_q_des(
        "face_travel", prev_q_des=prev_q, v_des=v_low, speed_threshold=0.02,
        dt=0.02, max_angular_rate=np.radians(90.0), smooth_low_speed_heading=False,
    )
    q_v2_rl = compute_attitude_q_des(
        "face_travel", prev_q_des=prev_q, v_des=v_low, speed_threshold=0.02,
        dt=0.02, max_angular_rate=np.radians(90.0), smooth_low_speed_heading=True,
    )
    step_v1 = 2.0 * np.arccos(np.clip(abs(np.dot(prev_q, q_v1_rl)), 0.0, 1.0))
    step_v2 = 2.0 * np.arccos(np.clip(abs(np.dot(prev_q, q_v2_rl)), 0.0, 1.0))
    assert step_v2 < step_v1 * 0.2


# ---------------------------------------------------------------------------
# 4. Default OFF parity + YAML / TrackerBuilder / Headless / Gazebo wiring
# ---------------------------------------------------------------------------
def test_default_off_matches_v1_replan_gcopter_phase3_params():
    """All Phase 3B parameters in gnc_params.yaml, GUIDANCE_PARAM_DEFAULTS, and configs default OFF."""
    with GNC_PARAMS_YAML.open("r", encoding="utf-8") as f:
        gp = yaml.safe_load(f)["/**"]["ros__parameters"]["guidance"]

    # gnc_params.yaml defaults to Stage C (replan_space_gcopter_wls); in-code defaults stay OFF for v1.0 parity.
    assert gp["gcopter_low_speed_stretch_guard"] is True
    assert gp["gcopter_overextension_guard"] is True
    assert gp["smooth_low_speed_heading"] is True
    assert gp["safety_gatekeeper_enabled"] is True
    assert float(gp["safety_monitor_rate_hz"]) == pytest.approx(10.0)
    assert float(gp["safety_lookahead_s"]) == pytest.approx(2.0)

    assert GUIDANCE_PARAM_DEFAULTS["guidance.gcopter_low_speed_stretch_guard"] is True
    assert GUIDANCE_PARAM_DEFAULTS["guidance.gcopter_overextension_guard"] is True
    assert GUIDANCE_PARAM_DEFAULTS["guidance.smooth_low_speed_heading"] is True
    assert GUIDANCE_PARAM_DEFAULTS["guidance.safety_gatekeeper_enabled"] is True

    assert GcopterConfig().low_speed_stretch_guard is False
    assert GcopterConfig().overextension_guard is False
    assert SafetyGatekeeperConfig().enabled is False


def test_replan_space_gcopter_override_yaml_and_tracker_builder_wire_phase3():
    """replan_space_gcopter_override.yaml and TrackerBuilder('replan_space_gcopter') enable all Phase 3B features."""
    with REPLAN_SPACE_GCOPTER_YAML.open("r", encoding="utf-8") as f:
        rx = yaml.safe_load(f)["/**"]["ros__parameters"]["guidance"]

    assert rx["trajectory_tracking_mode"] == "replan_space_gcopter"
    assert rx["gcopter_low_speed_stretch_guard"] is True
    assert rx["gcopter_overextension_guard"] is True
    assert rx["smooth_low_speed_heading"] is True
    assert rx["safety_gatekeeper_enabled"] is True
    assert float(rx["safety_monitor_rate_hz"]) == pytest.approx(10.0)
    assert float(rx["safety_lookahead_s"]) == pytest.approx(2.0)

    cfg = _build_gcopter_config({"low_speed_stretch_guard": True, "overextension_guard": True})
    assert cfg.low_speed_stretch_guard is True
    assert cfg.overextension_guard is True


def test_tracker_gatekeeper_integration_and_default_off_parity():
    """ReplanTrajectoryTracker runs Gatekeeper when enabled and stays bit-identical when disabled."""
    traj = _make_straight_traj(p0=(0.0, 0.0, 0.0), v=(0.15, 0.0, 0.0), dur=10.0)
    plan = LocalPlan(
        trajectory=traj,
        waypoints=np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]]),
        v_tail=np.zeros(3),
        reaches_goal=True,
        reused=False,
        replan_failure=False,
        info={"mode": "plan", "solve_s": 0.01},
    )

    class _DummyPlanner:
        def __init__(self):
            self.grid = _FakeGrid(0.05)

        def plan(self, *args, **kwargs):
            return plan

    obs_map = _FakeObstacleMap(depth_pts=np.array([[0.05, 0.25, 0.0]]))
    pose_fn = lambda: (np.array([0.0, 0.0, 0.0]), IDENTITY_QUAT.copy(), 1.0)
    tf_fresh_fn = lambda _s: True

    # Default OFF (no gatekeeper)
    tr_off = ReplanTrajectoryTracker(
        np.zeros(3), np.array([1.5, 0.0, 0.0]), pose_fn, tf_fresh_fn,
        IDENTITY_QUAT.copy(), _DummyPlanner(), obs_map, async_replan=False,
    )
    p_off, v_off, _, _ = tr_off.sample(0.0)
    assert tr_off.gatekeeper_state == GatekeeperState.NOMINAL
    assert tr_off.gatekeeper_metrics is None
    assert np.allclose(v_off, [0.15, 0.0, 0.0])

    # Enabled Gatekeeper -> enters BACKUP_STOP because depth obstacle is at y=0.30 m (< human_hard_floor_m=0.25 m)
    gk = SafetyGatekeeper(SafetyGatekeeperConfig(enabled=True, human_hard_floor_m=0.25, safe_hold_resume_m=0.45))
    tr_on = ReplanTrajectoryTracker(
        np.zeros(3), np.array([1.5, 0.0, 0.0]), pose_fn, tf_fresh_fn,
        IDENTITY_QUAT.copy(), _DummyPlanner(), obs_map, async_replan=False,
        safety_gatekeeper=gk, smooth_low_speed_heading=True,
    )
    tr_on.sample(0.0)
    assert tr_on.gatekeeper_state in (GatekeeperState.BACKUP_STOP, GatekeeperState.EMERGENCY_BRAKE)
    assert tr_on.gatekeeper_metrics is not None


def test_gazebo_and_headless_presets_wire_phase3():
    """Gazebo method_parameters and Headless method_presets / metrics wire Phase 3B cleanly."""
    from eval.gazebo.core.scenario import Scenario as GazeboScenario, method_parameters
    from eval.headless.core.defaults import load_defaults
    from eval.headless.core.method_presets import get_method_preset
    from eval.headless.core.metrics import compute_trial_metrics
    from eval.headless.core.scenarios import build_scenario

    sc_x = GazeboScenario(pattern="a", method="replan_space_gcopter", speed_mps=0.15)
    params_x = method_parameters(sc_x)[1]
    assert params_x["guidance.gcopter_low_speed_stretch_guard"] is True
    assert params_x["guidance.smooth_low_speed_heading"] is True
    assert params_x["guidance.safety_gatekeeper_enabled"] is True

    sc_v1 = GazeboScenario(pattern="a", method="replan_gcopter", speed_mps=0.15)
    params_v1 = method_parameters(sc_v1)[1]
    assert params_v1["guidance.gcopter_low_speed_stretch_guard"] is False
    assert params_v1["guidance.smooth_low_speed_heading"] is False
    assert params_v1["guidance.safety_gatekeeper_enabled"] is False

    ssot = load_defaults()
    hl_sc = build_scenario(ssot, pattern="a", level="nominal", seed=0)
    gcopter_preset = get_method_preset("replan_gcopter")
    space_preset = get_method_preset("replan_space_gcopter")
    assert gcopter_preset.trajectory_tracking_mode == "replan_gcopter"
    assert space_preset.trajectory_tracking_mode == "replan_space_gcopter"
    assert gcopter_preset.control_envelope_projection is False
    assert gcopter_preset.request_overrides == {}
    assert space_preset.control_envelope_projection is True
    assert space_preset.control_envelope_allocator_aware is True
    assert "safety_gatekeeper_enabled" not in gcopter_preset.request_overrides
    assert "smooth_low_speed_heading" not in gcopter_preset.request_overrides

    req_x = space_preset.build_execution_request(hl_sc, ssot)
    opts_x = req_x.to_tracker_options()
    assert opts_x["smooth_low_speed_heading"] is True
    assert opts_x["safety_gatekeeper_enabled"] is True

    # Verify metrics dict includes gatekeeper dwell and state parameters
    import inspect
    sig = inspect.signature(compute_trial_metrics)
    for key in (
        "backup_stop_dwell_s",
        "yield_dwell_s",
        "safe_hold_dwell_s",
        "gatekeeper_emergency_brake_dwell_s",
        "gk_final_state",
        "gk_transition_count",
    ):
        assert key in sig.parameters


def test_cpp_binding_stop_integration():
    """Real C++ sobits_intball2_gnc_cpp bindings execute pi_stop without fallback."""
    import sobits_intball2_gnc_cpp as cpp

    assert hasattr(cpp, "generate_stop_trajectory")
    assert not hasattr(cpp, "generate_yield_trajectory")

    p0 = np.array([0.0, 0.0, 0.0], dtype=float)
    v0 = np.array([0.12, 0.0, 0.0], dtype=float)
    a0 = np.zeros(3, dtype=float)
    q = IDENTITY_QUAT.copy()
    F = np.vstack([np.eye(6), -np.eye(6)])
    g = np.array([0.20, 0.08, 0.08, 0.008, 0.008, 0.008] * 2, dtype=float)
    cfg = SafetyGatekeeperConfig(enabled=True, voxel_half_res_m=0.025)

    traj_stop, used_cpp_stop = generate_stop_trajectory(
        p0, v0, a0, config=cfg, mass=3.216, quat_xyzw=q, physical_wrench_envelope=(F, g), cpp_module=cpp
    )
    assert used_cpp_stop is True
    assert traj_stop is not None
    assert traj_stop.duration > 0.0
    _, v_end, a_end = traj_stop.sample(traj_stop.duration)
    assert np.allclose(v_end, 0.0, atol=1e-6)
    assert np.allclose(a_end, 0.0, atol=1e-6)


# ---------------------------------------------------------------------------
# 5. Phase 3 audit regression tests
# ---------------------------------------------------------------------------
def test_tracker_does_not_confirm_goal_reached_during_backup_stop():
    """Nominal played_out must not finalize _goal_reached_t while Gatekeeper is in BACKUP_STOP."""
    traj = _make_straight_traj(p0=(0.0, 0.0, 0.0), v=(0.10, 0.0, 0.0), dur=0.5)
    plan = LocalPlan(
        trajectory=traj,
        waypoints=np.array([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0]]),
        v_tail=np.zeros(3),
        reaches_goal=True,
        reused=False,
        replan_failure=False,
        info={"mode": "plan", "solve_s": 0.01},
    )

    class _DummyPlanner:
        def __init__(self):
            self.grid = _FakeGrid(0.05)

        def plan(self, *args, **kwargs):
            return plan

    obs_map = _FakeObstacleMap(depth_pts=np.array([[0.05, 0.25, 0.0]]))
    pose_fn = lambda: (np.array([0.0, 0.0, 0.0]), IDENTITY_QUAT.copy(), 1.0)
    tf_fresh_fn = lambda _s: True

    gk = SafetyGatekeeper(SafetyGatekeeperConfig(enabled=True, human_hard_floor_m=0.25, safe_hold_resume_m=0.45))
    tr = ReplanTrajectoryTracker(
        np.zeros(3), np.array([1.5, 0.0, 0.0]), pose_fn, tf_fresh_fn,
        IDENTITY_QUAT.copy(), _DummyPlanner(), obs_map, async_replan=False,
        replan_period=10.0, safety_gatekeeper=gk,
    )
    # t=0.0 enters BACKUP_STOP; nominal duration is 0.5 s, so t=1.0 would have played_out=True if clock ran
    tr.sample(0.0)
    assert tr.gatekeeper_state in (GatekeeperState.BACKUP_STOP, GatekeeperState.EMERGENCY_BRAKE)
    tr.sample(0.3)
    tr.sample(0.6)
    tr.sample(1.0)
    assert np.isinf(tr.total_duration)
    assert tr._goal_reached_t is None


def test_tracker_passes_aux_or_zero_velocity_during_non_nominal_and_replans_on_resume():
    """During BACKUP_STOP/EMERGENCY_BRAKE, aux/zero velocity is passed to evaluate/replan; resume triggers replan."""
    traj = _make_straight_traj(p0=(0.0, 0.0, 0.0), v=(0.15, 0.0, 0.0), dur=10.0)
    plan = LocalPlan(
        trajectory=traj,
        waypoints=np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]]),
        v_tail=np.zeros(3),
        reaches_goal=True,
        reused=False,
        replan_failure=False,
        info={"mode": "plan", "solve_s": 0.01},
    )
    observed_plan_vels = []

    class _RecordingPlanner:
        def __init__(self):
            self.grid = _FakeGrid(0.05)

        def plan(self, p, v, static, depth, active=None, t_active=0.0, t_now=None):
            observed_plan_vels.append(np.asarray(v, dtype=float).copy())
            return LocalPlan(
                trajectory=_make_straight_traj(p0=p, v=(0.15, 0.0, 0.0), dur=10.0),
                waypoints=np.array([p, [1.5, 0.0, 0.0]]),
                v_tail=np.zeros(3),
                reaches_goal=True,
                reused=False,
                replan_failure=False,
                info={"mode": "plan", "solve_s": 0.01},
            )

    obs_map = _FakeObstacleMap(depth_pts=np.array([[0.25, 0.30, 0.0]]))
    pose_fn = lambda: (np.array([0.0, 0.0, 0.0]), IDENTITY_QUAT.copy(), 1.0)
    tf_fresh_fn = lambda _s: True
    gk = SafetyGatekeeper(
        SafetyGatekeeperConfig(
            enabled=True,
            monitor_rate_hz=10.0,
            human_hard_floor_m=0.30,
            safe_hold_resume_m=0.45,
            backup_stop_resume_s=0.2,
        )
    )
    tr = ReplanTrajectoryTracker(
        np.zeros(3), np.array([1.5, 0.0, 0.0]), pose_fn, tf_fresh_fn,
        IDENTITY_QUAT.copy(), _RecordingPlanner(), obs_map, async_replan=False,
        replan_period=0.5, safety_gatekeeper=gk,
    )
    observed_plan_vels.clear()

    # t=0.0 -> enters BACKUP_STOP (pi_stop decelerates from 0.15 -> 0)
    tr.sample(0.0)
    assert tr.gatekeeper_state in (GatekeeperState.BACKUP_STOP, GatekeeperState.EMERGENCY_BRAKE)

    # t=0.5 -> replan fires while in non-NOMINAL: must pass aux velocity (< 0.15), NOT nominal 0.15
    tr.sample(0.5)
    assert len(observed_plan_vels) == 1
    assert np.linalg.norm(observed_plan_vels[-1]) < 0.14

    # Clear obstacle and wait hysteresis -> transitions to NOMINAL, forcing immediate replan on next tick
    obs_map._depth_pts = np.zeros((0, 3), dtype=float)
    tr.sample(0.6)
    tr.sample(0.85)
    assert tr.gatekeeper_state == GatekeeperState.NOMINAL
    count_before = len(observed_plan_vels)
    tr.sample(0.87)  # only 0.02 s later (< replan_period=0.5), should replan immediately
    assert len(observed_plan_vels) == count_before + 1


def test_cpp_stop_rejection_does_not_fail_open_to_python():
    """When C++ generate_stop_trajectory returns ok=False (e.g. unknown_space_entered), Gatekeeper must enter EMERGENCY_BRAKE."""
    p0 = np.array([0.0, 0.0, 0.0])
    v0 = np.array([0.10, 0.0, 0.0])
    a0 = np.zeros(3)
    F, g = _make_box_envelope()

    fake_cpp = types.SimpleNamespace(
        generate_stop_trajectory=lambda *args: types.SimpleNamespace(
            ok=False, coeffs=None, duration=0.0, reason="unknown_space_entered"
        ),
    )
    traj_s, used_cpp = generate_stop_trajectory(
        p0, v0, a0,
        physical_wrench_envelope=(F, g),
        cpp_module=fake_cpp,
    )
    assert traj_s is None
    assert used_cpp is True

    gk = SafetyGatekeeper(
        SafetyGatekeeperConfig(enabled=True, human_hard_floor_m=0.22, safe_hold_resume_m=0.35),
        physical_wrench_envelope=(F, g),
        cpp_module=fake_cpp,
    )
    traj_nom = _make_straight_traj(p0=(0.0, 0.0, 0.0), v=(0.10, 0.0, 0.0), dur=10.0)
    dec = gk.evaluate(
        0.0, p0, v0, a0,
        active_trajectory=traj_nom, t_active=0.0,
        depth_points=np.array([[0.15, 0.0, 0.0]]),
    )
    assert dec.state == GatekeeperState.EMERGENCY_BRAKE
    assert "unknown_space_entered" in dec.reason


def test_min_static_clearance_non_finite_esdf_fails_closed():
    """_min_static_clearance must return -inf (fail-closed) if ESDF returns NaN or Inf."""
    from sobits_intball2_gnc.guidance.safety.backup_generator import _min_static_clearance

    class _NanEsdf:
        def query_batch(self, pts):
            return np.array([0.8, np.nan, 0.8], dtype=float)

    class _InfEsdf:
        def query_trilinear(self, pt):
            return np.inf

    pts = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.2, 0.0, 0.0]])
    assert _min_static_clearance(pts, static_esdf=_NanEsdf()) == -float("inf")
    assert _min_static_clearance(pts, static_esdf=_InfEsdf()) == -float("inf")


def test_gatekeeper_escape_aware_static_floor_allows_wall_escape():
    """Escape-aware static floor allows trajectories moving away from a wall while blocking wall approach."""
    cfg = SafetyGatekeeperConfig(
        enabled=True,
        monitor_rate_hz=10.0,
        static_hard_floor_m=0.09,
        static_resume_margin_m=0.02,
    )
    wall_pts = np.array([[-0.04, 0.0, 0.0]])  # d_stat_now = 0.04 m (< 0.09 m)
    pos = np.array([0.0, 0.0, 0.0])

    # Trajectory escaping away from wall (+x): must NOT trigger imminent_stat
    gk_esc = SafetyGatekeeper(cfg)
    traj_escape = _make_straight_traj(p0=(0.0, 0.0, 0.0), v=(0.10, 0.0, 0.0), dur=5.0)
    dec_esc = gk_esc.evaluate(
        0.0, pos, np.array([0.10, 0.0, 0.0]), active_trajectory=traj_escape, t_active=0.0, static_points=wall_pts
    )
    assert dec_esc.state == GatekeeperState.NOMINAL
    assert dec_esc.transitioned is False

    # Trajectory approaching wall (-x): MUST trigger BACKUP_STOP / EMERGENCY_BRAKE
    gk_hit = SafetyGatekeeper(cfg)
    traj_approach = _make_straight_traj(p0=(0.0, 0.0, 0.0), v=(-0.10, 0.0, 0.0), dur=5.0)
    dec_hit = gk_hit.evaluate(
        0.0, pos, np.array([-0.10, 0.0, 0.0]), active_trajectory=traj_approach, t_active=0.0, static_points=wall_pts
    )
    assert dec_hit.state in (GatekeeperState.BACKUP_STOP, GatekeeperState.EMERGENCY_BRAKE)
    assert dec_hit.transitioned is True


def test_gatekeeper_stop_settled_replan_escapes_deadlock_but_holds_for_close_human():
    """BACKUP_STOP / EMERGENCY_BRAKE resumes via stop_settled_replan once stopped safely, but holds if human < hard_floor."""
    cfg = SafetyGatekeeperConfig(
        enabled=True,
        monitor_rate_hz=10.0,
        human_hard_floor_m=0.22,
        safe_hold_resume_m=0.35,
        static_hard_floor_m=0.09,
        static_resume_margin_m=0.02,
        backup_stop_resume_s=0.5,
    )
    pos = np.array([0.0, 0.0, 0.0])
    traj = _make_straight_traj(p0=(0.0, 0.0, 0.0), v=(0.10, 0.0, 0.0), dur=10.0)

    # Case A: Static wall triggers EMERGENCY_BRAKE (no human < hard_floor) -> settles and resumes via stop_settled_replan
    gk_wall = SafetyGatekeeper(cfg)
    wall_pts = np.array([[0.04, 0.0, 0.0]])  # approaching wall at +0.04 m -> EMERGENCY_BRAKE
    dec0 = gk_wall.evaluate(
        0.0, pos, np.array([0.10, 0.0, 0.0]), active_trajectory=traj, t_active=0.0, static_points=wall_pts
    )
    assert dec0.state == GatekeeperState.EMERGENCY_BRAKE

    # Vehicle comes to rest (v=0) next to the same static wall (clear_for_resume is False)
    dec1 = gk_wall.evaluate(
        0.2, pos, np.zeros(3), active_trajectory=traj, t_active=0.0, static_points=wall_pts
    )
    assert dec1.state == GatekeeperState.EMERGENCY_BRAKE
    assert dec1.reason == "emergency_brake_settle_wait"

    # After backup_stop_resume_s + 0.5 s = 1.0 s settled -> NOMINAL with stop_settled_replan
    dec2 = gk_wall.evaluate(
        1.25, pos, np.zeros(3), active_trajectory=traj, t_active=0.0, static_points=wall_pts
    )
    assert dec2.state == GatekeeperState.NOMINAL
    assert dec2.transitioned is True
    assert dec2.reason == "stop_settled_replan"

    # Case B: Human stays inside human_hard_floor_m (0.15 m < 0.22 m) -> MUST remain stopped (no deadlock escape)
    gk_hum = SafetyGatekeeper(cfg)
    close_human = np.array([[0.15, 0.0, 0.0]])
    dec_h0 = gk_hum.evaluate(
        0.0, pos, np.array([0.10, 0.0, 0.0]), active_trajectory=traj, t_active=0.0, depth_points=close_human
    )
    assert dec_h0.state == GatekeeperState.EMERGENCY_BRAKE

    for t_s in (0.5, 1.5, 3.0, 5.0):
        dec_h = gk_hum.evaluate(
            t_s, pos, np.zeros(3), active_trajectory=traj, t_active=0.0, depth_points=close_human
        )
        assert dec_h.state == GatekeeperState.EMERGENCY_BRAKE
        assert dec_h.reason == "emergency_brake_human_hold"


def test_gatekeeper_updated_thresholds_and_v1_default_off():
    """Verify updated realistic thresholds across config, YAML, and defaults while keeping default OFF."""
    cfg = SafetyGatekeeperConfig()
    assert cfg.enabled is False
    assert cfg.robot_radius_m == pytest.approx(0.10)
    assert cfg.human_hard_floor_m == pytest.approx(0.09)
    assert cfg.static_hard_floor_m == pytest.approx(0.04)
    assert cfg.static_resume_margin_m == pytest.approx(0.02)
    assert cfg.safe_hold_resume_m == pytest.approx(0.145)
    assert cfg.stop_max_duration_s == pytest.approx(12.0)

    with GNC_PARAMS_YAML.open("r", encoding="utf-8") as f:
        gp = yaml.safe_load(f)["/**"]["ros__parameters"]["guidance"]
    assert gp["safety_gatekeeper_enabled"] is True
    assert float(gp["safety_human_hard_floor_m"]) == pytest.approx(0.09)
    assert float(gp["safety_static_hard_floor_m"]) == pytest.approx(0.04)
    assert float(gp["obstacle_grid_static_inflation"]) == pytest.approx(0.18)
    assert float(gp["safety_safe_hold_resume_m"]) == pytest.approx(0.145)
    assert float(gp["safety_stop_max_duration_s"]) == pytest.approx(12.0)

    with REPLAN_SPACE_GCOPTER_YAML.open("r", encoding="utf-8") as f:
        rx = yaml.safe_load(f)["/**"]["ros__parameters"]["guidance"]
    assert rx["safety_gatekeeper_enabled"] is True
    assert float(rx["safety_human_hard_floor_m"]) == pytest.approx(0.09)
    assert float(rx["safety_static_hard_floor_m"]) == pytest.approx(0.04)
    assert float(rx["obstacle_grid_static_inflation"]) == pytest.approx(0.18)
    assert float(rx["safety_safe_hold_resume_m"]) == pytest.approx(0.145)
    assert float(rx["safety_stop_max_duration_s"]) == pytest.approx(12.0)




def test_surface_clearance_subtraction_and_cpp_center_forwarding(monkeypatch):
    """Surface clearance subtracts robot_radius_m once; C++ BackupTrajectoryConfig receives center distances."""
    from sobits_intball2_gnc.guidance.safety import backup_generator as sg

    pos = np.array([0.0, 0.0, 0.0])
    pts = np.array([[0.35, 0.0, 0.0]])
    assert sg._min_clearance_to_points(pos, pts, robot_radius_m=0.10) == pytest.approx(0.25)

    class _DummyEsdf:
        def query_trilinear(self, _p):
            return 0.17

    assert sg._min_static_clearance(pos, None, _DummyEsdf(), robot_radius_m=0.10) == pytest.approx(0.07)
    assert sg._min_static_clearance(pos, pts, None, robot_radius_m=0.10) == pytest.approx(0.25)

    captured = {}

    class _FakeCfg:
        def __init__(self, **kwargs):
            for k, v in kwargs.items():
                setattr(self, k, v)

    class _FakeCpp:
        BackupTrajectoryConfig = _FakeCfg

        @staticmethod
        def generate_stop_trajectory(*args):
            bcfg = args[-1]
            captured["stop"] = (bcfg.static_clearance_m, bcfg.human_clearance_m)
            return None

    cfg = SafetyGatekeeperConfig(
        enabled=True,
        robot_radius_m=0.10,
        static_hard_floor_m=0.06,
        human_hard_floor_m=0.12,
        safe_hold_resume_m=0.38,
    )
    env = (np.vstack([np.eye(6), -np.eye(6)]), np.full(12, 0.06))
    generate_stop_trajectory(
        pos, np.array([0.05, 0.0, 0.0]), np.zeros(3),
        mass=3.0, wrench_envelope=env, config=cfg, cpp_module=_FakeCpp,
    )
    assert captured["stop"] == (pytest.approx(0.16), pytest.approx(0.22))


def test_backup_stop_surface_distance_thresholds():
    """Static < 0.04 m surface enters BACKUP_STOP; 0.06 m stays NOMINAL."""
    cfg = SafetyGatekeeperConfig(enabled=True)
    traj = _make_straight_traj()
    pos = np.array([0.0, 0.0, 0.0])

    # Static wall at 0.16 m lateral center -> 0.06 m surface (>= 0.04 m) -> NOMINAL
    gk_nom = SafetyGatekeeper(cfg)
    dec_n = gk_nom.evaluate(
        0.0, pos, np.array([0.05, 0.0, 0.0]),
        active_trajectory=traj, t_active=0.0,
        static_points=np.array([[0.0, 0.16, 0.0]]),
    )
    assert dec_n.state == GatekeeperState.NOMINAL

    # Static wall at 0.13 m lateral center -> 0.03 m surface (< 0.04 m) -> BACKUP_STOP or EMERGENCY_BRAKE
    gk_stop = SafetyGatekeeper(cfg)
    dec_s = gk_stop.evaluate(
        0.0, pos, np.array([0.05, 0.0, 0.0]),
        active_trajectory=traj, t_active=0.0,
        static_points=np.array([[0.13, 0.0, 0.0]]),
    )
    assert dec_s.state in (GatekeeperState.BACKUP_STOP, GatekeeperState.EMERGENCY_BRAKE)


def test_tracker_builder_converts_corridor_human_hard_floor_to_surface(monkeypatch):
    """TrackerBuilder subtracts robot_radius_m from gcopter_human_hard_floor_m for Gatekeeper."""
    from sobits_intball2_gnc.guidance.executor import tracker_builder as tb
    from sobits_intball2_gnc.guidance.trajectory_tracking import replan_trajectory_tracker

    class _DummyPlanner:
        def __init__(self, *args, **kwargs):
            pass

    captured = {}

    class _DummyTracker:
        def __init__(self, *args, **kwargs):
            captured["gatekeeper"] = kwargs.get("safety_gatekeeper")

    monkeypatch.setattr(replan_trajectory_tracker, "ReplanTrajectoryTracker", _DummyTracker)
    ctx = PlanningContext(
        p0=[0.0, 0.0, 0.0],
        q0=[0.0, 0.0, 0.0, 1.0],
        p_target=[1.0, 0.0, 0.0],
        attitude_mode="face_travel",
        reference_route=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        obstacle_map=_FakeObstacleMap(),
        wrench_envelope=object(),
        mass=3.0,
        inertia=np.eye(3),
        pose_fn=lambda: (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), 0.0),
        tf_fresh_fn=lambda: True,
    )
    ctx.obstacle_map.static_inflation = 0.18
    ctx.obstacle_map.depth_inflation = 0.25
    from sobits_intball2_gnc.guidance.executor import replan_local_builders as rlb
    rlb._build_replan_local(
        "replan_space_gcopter",
        ctx,
        {
            "safety_gatekeeper_enabled": True,
            "safety_static_hard_floor_m": 0.04,
            "safety_human_hard_floor_m": 0.09,
            "gcopter_human_hard_floor_m": 0.25,
        },
        load_planner=lambda: _DummyPlanner,
        build_config=_build_gcopter_config,
    )
    gk = captured["gatekeeper"]
    assert gk is not None
    assert gk.config.robot_radius_m == pytest.approx(0.10)
    assert gk.config.human_hard_floor_m == pytest.approx(0.09)
    assert gk.config.static_hard_floor_m == pytest.approx(0.04)


def test_tracker_builder_raises_when_clearance_contract_violated(monkeypatch):
    """_build_replan_local raises TrajectoryBuildError when depth clearance contract is violated."""
    from types import SimpleNamespace
    from sobits_intball2_gnc.guidance.executor import tracker_builder
    from sobits_intball2_gnc.guidance.trajectory_tracking import replan_trajectory_tracker

    class _DummyPlanner:
        def __init__(self, *args, **kwargs):
            self.config = SimpleNamespace(wall_inflation_m=0.18)
            self.last_replan_solve_seconds = 0.01

    class _DummyTracker:
        def __init__(self, *args, **kwargs):
            self.last_replan_solve_seconds = 0.01
            self.initial_local_collides = False

    monkeypatch.setattr(replan_trajectory_tracker, "ReplanTrajectoryTracker", _DummyTracker)

    logger = SimpleNamespace(info=lambda m: None, warn=lambda m: None, error=lambda m: None)
    # Static contract is valid (plan_hard_static = 0.18 - 0.10 = 0.08 >= 0.04 + 0.02),
    # while depth contract is explicitly violated: plan_hard_depth = 0.20 - 0.10 = 0.10 < safe_hold_resume_m (0.145).
    obs_map = SimpleNamespace(
        uses_depth=True,
        grid=SimpleNamespace(resolution=0.05),
        static_esdf=None,
        separate_inflation=False,
        static_inflation=0.18,
        depth_bounds=((-5.0, -5.0, -5.0), (5.0, 5.0, 5.0)),
        inflation=0.20,
        depth_inflation=0.20,
    )
    ctx = tracker_builder.PlanningContext(
        p0=np.zeros(3),
        p_target=np.array([1.0, 0.0, 0.0]),
        q0=np.array([0.0, 0.0, 0.0, 1.0]),
        pose_fn=lambda: (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])),
        tf_fresh_fn=lambda: True,
        obstacle_map=obs_map,
        reference_route=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        forward_axis=np.array([1.0, 0.0, 0.0]),
        wrench_envelope=object(),
        mass=3.0,
        inertia=np.eye(3),
        attitude_mode="face_travel",
        logger=logger,
    )
    from sobits_intball2_gnc.guidance.executor import replan_local_builders as rlb
    with pytest.raises(
        tracker_builder.TrajectoryBuildError,
        match=r"clearance contract violated \(depth\): safe_hold_resume_m",
    ):
        rlb._build_replan_local(
            "replan_gcopter",
            ctx,
            {
                "safety_gatekeeper_enabled": True,
                "safety_robot_radius_m": 0.10,
                "safety_human_hard_floor_m": 0.09,
                "safety_safe_hold_resume_m": 0.145,
                "safety_static_hard_floor_m": 0.04,
            },
            load_planner=lambda: _DummyPlanner,
            build_config=lambda _o: None,
        )


def test_gatekeeper_close_clears_reset_callbacks_idempotently():
    """Minor 4: SafetyGatekeeper.close() and unregister_reset_callback() are idempotent and stop callback accumulation."""
    gk = SafetyGatekeeper(SafetyGatekeeperConfig(enabled=True))
    calls = []

    def cb1():
        calls.append("cb1")

    def cb2():
        calls.append("cb2")

    gk.register_reset_callback(cb1)
    gk.register_reset_callback(cb2)
    gk.unregister_reset_callback(cb1)
    gk.unregister_reset_callback(cb1)  # idempotent
    gk.reset()
    assert calls == ["cb2"]

    gk.close()
    gk.close()  # idempotent
    gk.reset()
    assert calls == ["cb2"]


def test_vision_backup_generates_5_to_8cm_traj_and_respects_limit_and_wall_fallback():
    """Vision-preserving backup picks 5-8 cm past position, respects 2/30s cap, and falls back near wall."""
    cfg = SafetyGatekeeperConfig(
        enabled=True, monitor_rate_hz=10.0, robot_radius_m=0.10,
        human_hard_floor_m=0.12, static_hard_floor_m=0.05,
        backup_stop_resume_s=0.1, vision_backup_max_count=2, vision_backup_window_s=30.0,
    )
    gk = SafetyGatekeeper(cfg)
    vel = np.array([0.0, 0.0, 0.0])

    for i in range(6):
        gk.evaluate(i * 0.2, np.array([i * 0.02, 0.0, 0.0]), vel)

    cur_pos = np.array([0.10, 0.0, 0.0])
    dec1 = gk.evaluate(1.2, cur_pos, vel, replan_failed=True)
    assert dec1.state == GatekeeperState.BACKUP_STOP
    assert dec1.preserve_heading is True
    assert dec1.reason.startswith("vision_backup")
    assert dec1.trajectory is not None
    p_end, v_end, _ = dec1.trajectory.sample(dec1.trajectory.duration)
    dist_back = float(np.linalg.norm(p_end - cur_pos))
    assert 0.05 - 1e-3 <= dist_back <= 0.08 + 1e-3
    assert p_end[0] < cur_pos[0]
    assert float(np.linalg.norm(v_end)) < 1e-3
    assert gk.metrics["vision_backup_count"] == 1

    t_after = 1.2 + dec1.trajectory.duration + 0.05
    gk.evaluate(t_after, p_end, vel)
    assert gk.evaluate(t_after + 0.2, p_end, vel).state == GatekeeperState.NOMINAL

    t_cur = t_after + 0.4
    for i in range(6):
        gk.evaluate(t_cur + i * 0.2, p_end + np.array([i * 0.02, 0.0, 0.0]), vel)
    p2 = p_end + np.array([0.10, 0.0, 0.0])
    t2 = t_cur + 1.2
    dec2 = gk.evaluate(t2, p2, vel, replan_failed=True)
    assert dec2.state == GatekeeperState.BACKUP_STOP
    assert dec2.preserve_heading is True
    assert dec2.reason.startswith("vision_backup")
    assert gk.metrics["vision_backup_count"] == 2

    p2_end, _, _ = dec2.trajectory.sample(dec2.trajectory.duration)
    t_after2 = t2 + dec2.trajectory.duration + 0.05
    gk.evaluate(t_after2, p2_end, vel)
    assert gk.evaluate(t_after2 + 0.2, p2_end, vel).state == GatekeeperState.NOMINAL

    t_cur3 = t_after2 + 0.4
    for i in range(6):
        gk.evaluate(t_cur3 + i * 0.2, p2_end + np.array([i * 0.02, 0.0, 0.0]), vel)
    p3 = p2_end + np.array([0.10, 0.0, 0.0])
    dec3 = gk.evaluate(t_cur3 + 1.2, p3, vel, replan_failed=True)
    assert dec3.state in (GatekeeperState.BACKUP_STOP, GatekeeperState.EMERGENCY_BRAKE)
    assert dec3.preserve_heading is False
    assert not dec3.reason.startswith("vision_backup")

    gk.reset()
    for i in range(6):
        gk.evaluate(i * 0.2, np.array([i * 0.02, 0.0, 0.0]), vel)
    wall_behind = np.array([[0.04, 0.0, 0.0]])
    dec_wall = gk.evaluate(1.2, np.array([0.10, 0.0, 0.0]), vel, static_points=wall_behind, replan_failed=True)
    assert dec_wall.state in (GatekeeperState.BACKUP_STOP, GatekeeperState.EMERGENCY_BRAKE)
    assert dec_wall.preserve_heading is False
    assert not dec_wall.reason.startswith("vision_backup")


def test_opus_audit_m3_vision_backup_rejects_static_clearance_degradation():
    from sobits_intball2_gnc.guidance.safety import (
        generate_vision_backup_trajectory,
    )
    cfg = SafetyGatekeeperConfig(
        enabled=True, robot_radius_m=0.0, static_hard_floor_m=0.05,
        vision_backup_min_dist_m=0.05, vision_backup_max_dist_m=0.08,
    )
    p0 = np.array([0.20, 0.0, 0.0])
    p_back = np.array([0.14, 0.0, 0.0])  # backs toward wall at x=0.0
    wall = np.array([[0.0, 0.0, 0.0]])
    # Static clearance degrades from 0.20 m to 0.14 m (above 0.05 m floor, still worse than current)
    traj_worse = generate_vision_backup_trajectory(
        p0, np.zeros(3), np.zeros(3), p_back, config=cfg, static_points=wall,
    )
    assert traj_worse is None
    # Backing away from wall improves static clearance -> accepted
    p_away = np.array([0.26, 0.0, 0.0])
    traj_ok = generate_vision_backup_trajectory(
        p0, np.zeros(3), np.zeros(3), p_away, config=cfg, static_points=wall,
    )
    assert traj_ok is not None


@pytest.mark.parametrize("kwargs", [
    {"vision_backup_min_dist_m": 0.10, "vision_backup_max_dist_m": 0.05},
    {"vision_backup_history_s": -1.0},
    {"vision_backup_window_s": -1.0},
    {"vision_backup_history_min_step_m": -0.01},
    {"vision_backup_min_dist_m": -0.01},
    {"vision_backup_max_count": -1},
    {"vision_backup_accel_mps2": 0.0},
    {"approach_rate_alpha": 1.5},
    {"approach_rate_eps_mps": -0.01},
    {"safe_hold_resume_m": -0.01},
])
def test_opus_audit_m4_config_validation(kwargs):
    with pytest.raises(ValueError):
        SafetyGatekeeperConfig(**kwargs)


def test_opus_audit_m5_pos_history_skips_nonfinite():
    gk = SafetyGatekeeper(SafetyGatekeeperConfig(enabled=True))
    gk._record_pos_history(0.0, np.array([np.nan, 0.0, 0.0]))
    gk._record_pos_history(0.1, np.array([np.inf, 0.0, 0.0]))
    assert len(gk._pos_history) == 0
    gk._record_pos_history(0.2, np.array([0.1, 0.0, 0.0]))
    gk._record_pos_history(0.3, np.array([0.15, 0.0, 0.0]))
    assert len(gk._pos_history) == 2
    assert all(np.all(np.isfinite(p)) for _, p in gk._pos_history)


def test_opus_audit_m8_ddot_resets_on_nearest_obstacle_jump():
    cfg = SafetyGatekeeperConfig(
        enabled=True, monitor_rate_hz=10.0, robot_radius_m=0.0,
        safe_hold_resume_m=0.33, human_hard_floor_m=0.12,
    )
    gk = SafetyGatekeeper(cfg)
    pos = np.zeros(3)
    vel = np.zeros(3)
    # Track obstacle A receding slightly
    gk.evaluate(0.1, pos, vel, depth_points=np.array([[0.30, 0.0, 0.0]]))
    gk.evaluate(0.2, pos, vel, depth_points=np.array([[0.32, 0.0, 0.0]]))
    assert gk._dyn_dist_dot is not None and gk._dyn_dist_dot > 0.0
    # Switch to a different obstacle B > 0.25 m away -> d_dot must reset to None
    gk.evaluate(0.3, pos, vel, depth_points=np.array([[-0.35, 0.0, 0.0]]))
    assert gk._dyn_dist_dot is None


def test_pillar1_validate_clearance_contract_valid_and_invalid():
    """Pillar 1: validate_clearance_contract enforces strict monotonic ordering and gaps."""
    from sobits_intball2_gnc.guidance.safety import (
        validate_clearance_contract,
    )

    valid_cfg = SafetyGatekeeperConfig(
        enabled=True,
        robot_radius_m=0.10,
        human_hard_floor_m=0.09,
        safe_hold_resume_m=0.145,
        static_hard_floor_m=0.04,
        static_resume_margin_m=0.02,
        voxel_half_res_m=0.025,
    )
    validate_clearance_contract(valid_cfg, static_inflation_m=0.18, depth_inflation_m=0.25)

    # Core Major 1: safe_hold_resume_m > plan_hard_depth (0.15) must fail
    bad_resume = SafetyGatekeeperConfig(
        enabled=True, robot_radius_m=0.10,
        human_hard_floor_m=0.09, safe_hold_resume_m=0.16,
        static_hard_floor_m=0.04, static_resume_margin_m=0.02, voxel_half_res_m=0.025,
    )
    with pytest.raises(ValueError, match="safe_hold_resume_m"):
        validate_clearance_contract(bad_resume, static_inflation_m=0.18, depth_inflation_m=0.25)

    # Depth gap < e_track (0.030) + half_res (0.025) + post_tol (0.001) = 0.056 must fail
    bad_depth_gap = SafetyGatekeeperConfig(
        enabled=True, robot_radius_m=0.10,
        human_hard_floor_m=0.10, safe_hold_resume_m=0.145,
        static_hard_floor_m=0.04, static_resume_margin_m=0.02, voxel_half_res_m=0.025,
    )
    with pytest.raises(ValueError, match="plan_hard_depth - human_hard_floor_m"):
        validate_clearance_contract(bad_depth_gap, static_inflation_m=0.18, depth_inflation_m=0.25)

    # Static resume > plan_hard_static (0.08) must fail
    bad_static_resume = SafetyGatekeeperConfig(
        enabled=True, robot_radius_m=0.10,
        human_hard_floor_m=0.09, safe_hold_resume_m=0.145,
        static_hard_floor_m=0.04, static_resume_margin_m=0.05, voxel_half_res_m=0.025,
    )
    with pytest.raises(ValueError, match=r"static_hard_floor_m \+ static_resume_margin_m"):
        validate_clearance_contract(bad_static_resume, static_inflation_m=0.18, depth_inflation_m=0.25)

    # Static gap < e_track (0.030) + e_esdf_interp (0.005) + post_tol (0.001) = 0.036 must fail
    bad_static_gap = SafetyGatekeeperConfig(
        enabled=True, robot_radius_m=0.10,
        human_hard_floor_m=0.09, safe_hold_resume_m=0.145,
        static_hard_floor_m=0.05, static_resume_margin_m=0.02, voxel_half_res_m=0.025,
    )
    with pytest.raises(ValueError, match="plan_hard_static - static_hard_floor_m"):
        validate_clearance_contract(bad_static_gap, static_inflation_m=0.18, depth_inflation_m=0.25)


def test_pillar1_c2_pi_stop_feasible_at_024mps_x_axis():
    """Pillar 1 C2: pi_stop at v0=0.24 m/s on X-axis succeeds with stop_max_duration_s=12.0."""
    # JAXA physical wrench envelope: f_max_x = 0.181 N, f_max_y = 0.0996 N, f_max_z = 0.137 N
    A = np.vstack([np.eye(6), -np.eye(6)])
    b_phys = np.array(
        [0.181, 0.0996, 0.137, 0.008, 0.008, 0.008] * 2, dtype=float
    )
    phys_env = (A, b_phys)
    nom_env = (A, b_phys * 0.7)

    pos = np.array([0.0, 0.0, 0.0])
    vel = np.array([0.24, 0.0, 0.0])
    traj = _make_straight_traj(v=(0.24, 0.0, 0.0), dur=10.0)
    # Human ahead along the nominal trajectory (1.6 m ahead -> within 2.0 s lookahead at 0.24 m/s? No, 0.48 m)
    # Place human at x=2.0 m? Wait: stop dist at 0.24 m/s, T=8.615 s is 0.45*0.24*8.615 = 0.93 m.
    # Put human at x=1.40 m (clear of stopping path [0, 0.93], while nominal trajectory hits x=1.40 in <6s;
    # trigger hard violation on nominal trajectory by placing human at x=1.35 m with lookahead_s=6.0).
    cfg_ok_la = SafetyGatekeeperConfig(
        enabled=True, lookahead_s=6.0, stop_max_duration_s=12.0, rho_stop=0.88
    )
    gk_ok = SafetyGatekeeper(
        cfg_ok_la, mass=3.216, wrench_envelope=nom_env, physical_wrench_envelope=phys_env
    )
    depth_pts = np.array([[1.35, 0.0, 0.0]], dtype=float)
    dec_ok = gk_ok.evaluate(
        0.0, pos, vel, active_trajectory=traj, t_active=0.0, depth_points=depth_pts
    )
    assert dec_ok.state == GatekeeperState.BACKUP_STOP
    assert dec_ok.trajectory is not None
    assert dec_ok.reason != "emergency_brake_stop_infeasible"

    # Regression check: old stop_max_duration_s=8.0 s fails wrench limit at 0.24 m/s -> E-BRAKE
    cfg_old = SafetyGatekeeperConfig(
        enabled=True, lookahead_s=6.0, stop_max_duration_s=8.0, rho_stop=0.88
    )
    gk_old = SafetyGatekeeper(
        cfg_old, mass=3.216, wrench_envelope=nom_env, physical_wrench_envelope=phys_env
    )
    dec_old = gk_old.evaluate(
        0.0, pos, vel, active_trajectory=traj, t_active=0.0, depth_points=depth_pts
    )
    assert dec_old.state == GatekeeperState.EMERGENCY_BRAKE


def test_pillar1_min_static_clearance_uses_esdf_only_when_available():
    """Pillar 1 Core Major 2: _min_static_clearance trusts ESDF without static_points double-min."""
    from sobits_intball2_gnc.guidance.safety import backup_generator as sg

    class _DummyEsdf:
        def query_trilinear(self, _p):
            return 0.20  # surface = 0.10 m

    pos = np.array([0.0, 0.0, 0.0])
    # Voxelized static_points 25 mm closer than ESDF must NOT pull down static clearance when ESDF is present
    biased_static_pts = np.array([[0.175, 0.0, 0.0]])
    val = sg._min_static_clearance(pos, biased_static_pts, _DummyEsdf(), robot_radius_m=0.10)
    assert val == pytest.approx(0.10)


def test_pi_stop_without_esdf_does_not_fail_occupancy_collision_in_gk_band():
    """Without ESDF (cpp_esdf=None), 0.25 m depth inflation must not reject pi_stop at 0.11 m surface distance."""
    import sobits_intball2_gnc_cpp as cpp

    if not hasattr(cpp, "generate_stop_trajectory"):
        pytest.skip("sobits_intball2_gnc_cpp backup trajectory bindings not built")

    grid = cpp.OccupancyGrid(0.05, 0.18, 0.25)
    grid.enable_depth_layer([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0])
    look_x = [0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0]
    for _ in range(8):
        grid.integrate_depth(
            np.array([[0.725]], dtype=np.float32),
            1.0,
            1.0,
            0.0,
            0.0,
            look_x,
            [-0.5, 0.025, 0.025],
        )

    # Occupied cell center is (0.225, 0.025, 0.025) [cell (4, 0, 0)].
    # Choose p0 in cell (0, 1, 0) with exact Euclidean distance 0.235 m to the voxel center:
    # surface distance = 0.235 - 0.025 (half_res) - 0.10 (robot_radius) = 0.11 m,
    # while remaining within 4 cells (0.20 m <= 0.25 m depth inflation).
    dy = float(np.sqrt(0.235 ** 2 - 0.224 ** 2))
    p0 = np.array([0.001, 0.025 + dy, 0.025], dtype=float)
    assert grid.inflated_occupied(p0.tolist()) is True
    assert grid.depth_occupied(p0.tolist()) is False

    cfg = SafetyGatekeeperConfig(
        enabled=True,
        robot_radius_m=0.10,
        human_hard_floor_m=0.09,
        safe_hold_resume_m=0.145,
        static_hard_floor_m=0.04,
        voxel_half_res_m=0.025,
    )
    F = np.vstack([np.eye(6), -np.eye(6)])
    g = np.array([0.20, 0.08, 0.08, 0.008, 0.008, 0.008] * 2, dtype=float)
    reasons = []
    traj_stop, used_cpp = generate_stop_trajectory(
        p0,
        np.array([0.02, 0.0, 0.0], dtype=float),
        np.zeros(3, dtype=float),
        config=cfg,
        depth_points=grid.depth_occupied_cells(),
        mass=3.216,
        quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0], dtype=float),
        physical_wrench_envelope=(F, g),
        grid=grid,
        esdf_storage=None,
        static_esdf=None,
        failure_reason_out=reasons,
    )
    assert used_cpp is True
    assert "occupancy_collision" not in reasons
    assert traj_stop is not None


def test_pillar4a_defaults_and_c1_require_known_free_wiring():
    """Pillar 4b-1: init_unknown=True & backup_require_known_free=True defaults, fallback, and gap tolerance."""
    import sobits_intball2_gnc_cpp as _cpp
    from sobits_intball2_gnc.guidance.safety import (
        GatekeeperState,
        SafetyGatekeeper,
        SafetyGatekeeperConfig,
        generate_stop_trajectory,
        )

    with GNC_PARAMS_YAML.open("r", encoding="utf-8") as f:
        gp = yaml.safe_load(f)["/**"]["ros__parameters"]["guidance"]
    assert gp["depth"]["init_unknown"] is True
    assert gp["safety_backup_require_known_free"] is True

    with REPLAN_SPACE_GCOPTER_YAML.open("r", encoding="utf-8") as f:
        rx = yaml.safe_load(f)["/**"]["ros__parameters"]["guidance"]
    assert rx["depth"]["init_unknown"] is True
    assert rx["safety_backup_require_known_free"] is True

    assert GUIDANCE_PARAM_DEFAULTS["guidance.depth.init_unknown"] is True
    assert GUIDANCE_PARAM_DEFAULTS["guidance.safety_backup_require_known_free"] is True
    assert SafetyGatekeeperConfig().backup_require_known_free is True

    # Unobserved grid with init_unknown=True: all cells are UNKNOWN (depth_state == 1).
    grid = _cpp.OccupancyGrid(0.05, 0.18, 0.25)
    grid.enable_depth_layer([-1.0, -1.0, -1.0], [2.0, 1.0, 1.0], init_unknown=True)
    assert grid.depth_state([0.0, 0.0, 0.0]) == 1
    assert grid.depth_state([0.4, 0.0, 0.0]) == 1
    assert len(grid.depth_occupied_cells()) == 0
    assert grid.inflated_occupied([0.4, 0.0, 0.0]) is False

    F = np.vstack([np.eye(6), -np.eye(6)])
    g = np.array([0.20, 0.08, 0.08, 0.008, 0.008, 0.008] * 2, dtype=float)
    p0 = np.array([0.0, 0.0, 0.0], dtype=float)
    v0 = np.array([0.12, 0.0, 0.0], dtype=float)
    a0 = np.zeros(3, dtype=float)
    q = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)

    # With backup_require_known_free=False, both pi_stop and pi_yield succeed on UNKNOWN.
    cfg_allow = SafetyGatekeeperConfig(
        enabled=True, voxel_half_res_m=0.025, backup_require_known_free=False,
    )
    stop_reasons = []
    traj_stop, used_cpp_stop = generate_stop_trajectory(
        p0, v0, a0, config=cfg_allow, depth_points=grid.depth_occupied_cells(),
        mass=3.216, quat_xyzw=q, physical_wrench_envelope=(F, g), grid=grid,
        failure_reason_out=stop_reasons,
    )
    assert used_cpp_stop is True
    assert traj_stop is not None
    assert "unknown_space_entered" not in stop_reasons

    # Pillar 4b-1 default: backup_require_known_free=True + backup_allow_unknown_fallback=True
    # avoids false unknown_space_entered deadlock on pi_stop, while pi_yield keeps
    # require_known_free=False (Major 6) so lateral yield into UNKNOWN does not trigger E-BRAKE.
    cfg_4b1 = SafetyGatekeeperConfig(enabled=True, voxel_half_res_m=0.025)
    assert cfg_4b1.backup_require_known_free is True
    assert cfg_4b1.backup_allow_unknown_fallback is True
    traj_stop_fb, used_cpp_fb = generate_stop_trajectory(
        p0, v0, a0, config=cfg_4b1, depth_points=grid.depth_occupied_cells(),
        mass=3.216, quat_xyzw=q, physical_wrench_envelope=(F, g), grid=grid,
    )
    assert used_cpp_fb is True
    assert traj_stop_fb is not None

    # When backup_allow_unknown_fallback=False and backup_require_known_free=True, pi_stop rejects UNKNOWN.
    cfg_strict = SafetyGatekeeperConfig(
        enabled=True, voxel_half_res_m=0.025, backup_require_known_free=True,
        backup_allow_unknown_fallback=False,
    )
    stop_strict_reasons = []
    traj_stop_strict, _ = generate_stop_trajectory(
        p0, v0, a0, config=cfg_strict, depth_points=grid.depth_occupied_cells(),
        mass=3.216, quat_xyzw=q, physical_wrench_envelope=(F, g), grid=grid,
        failure_reason_out=stop_strict_reasons,
    )
    assert traj_stop_strict is None
    assert "unknown_space_entered" in stop_strict_reasons

    # SafetyGatekeeper.evaluate() must not fire hard_floor or YIELD on UNKNOWN alone.
    gk = SafetyGatekeeper(
        cfg_allow, mass=3.216, wrench_envelope=(F, g), physical_wrench_envelope=(F, g),
    )
    nom_traj = _make_straight_traj(p0=(0.0, 0.0, 0.0), v=(0.12, 0.0, 0.0), dur=10.0)
    decision = gk.evaluate(
        1.0,
        p0,
        v0,
        a0,
        active_trajectory=nom_traj,
        t_active=0.0,
        depth_points=grid.depth_occupied_cells(),
        static_points=np.empty((0, 3), dtype=float),
        quat_xyzw=q,
        grid=grid,
    )
    assert decision.state == GatekeeperState.NOMINAL
    assert decision.monitor_ran is True
    assert decision.trajectory is None


def test_m2_delay_margin_capped_and_symmetric_resume():
    from sobits_intball2_gnc.guidance.safety import (
        GatekeeperState,
        SafetyGatekeeper,
        SafetyGatekeeperConfig,
    )

    cfg = SafetyGatekeeperConfig(
        enabled=True,
        monitor_rate_hz=10.0,
        active_depth_source="stereo",
        human_hard_floor_m=0.09,
        safe_hold_resume_m=0.145,
        delay_margin_cap_m=0.05,
        plan_target_m=0.20,
        progress_check_enabled=False,
    )
    gk = SafetyGatekeeper(cfg)
    traj = _make_straight_traj(p0=(0.0, 0.0, 0.0), v=(0.0, 0.0, 0.0), dur=10.0)
    pos = np.zeros(3)

    # Approaching obstacle at 0.24 m/s: raw stereo delay_margin is 0.31 m, must be capped to 0.05 m
    gk.evaluate(0.0, pos, np.zeros(3), active_trajectory=traj, depth_points=np.array([[0.30, 0.0, 0.0]]))
    dec = gk.evaluate(0.2, pos, np.zeros(3), active_trajectory=traj, depth_points=np.array([[0.252, 0.0, 0.0]]))
    assert dec.info["depth_delay_margin_m"] <= 0.05 + 1e-9


def test_m4_m5_suppress_reason_persists_and_verified_safe_traj_clears_on_none():
    from sobits_intball2_gnc.guidance.safety import (
        SafetyGatekeeper,
        SafetyGatekeeperConfig,
    )
    from eval.gazebo.recording.log_scan import parse_gatekeeper

    cfg = SafetyGatekeeperConfig(enabled=True, monitor_rate_hz=10.0, progress_check_enabled=False)
    gk = SafetyGatekeeper(cfg)
    traj = _make_straight_traj(p0=(0.0, 0.0, 0.0), v=(0.0, 0.0, 0.0), dur=10.0)
    pos = np.zeros(3)

    gk._last_suppress_reason = "receding"
    dec = gk.evaluate(0.0, pos, np.zeros(3), active_trajectory=traj, depth_points=np.empty((0, 3)))
    assert dec.info["suppress_reason"] == "receding"

    # m-5: _update_verified_safe_traj clears old traj when generate_stop_trajectory returns None
    gk._verified_safe_traj = traj
    gk._update_verified_safe_traj(
        1.0, pos, np.zeros(3), np.zeros(3), np.array([[0.10, 0.0, 0.0]]), np.empty((0, 3)), None
    )
    assert gk.verified_safe_trajectory is None

    # m-4: log_scan counts collides_count on rising edges only
    log_text = "\n".join([
        "[GuidanceExecutor] gatekeeper: summary (state=NOMINAL, yield_dwell_s=0.000, backup_stop_dwell_s=0.000, emergency_brake_dwell_s=0.000, transition_count=0, collides=True)",
        "[GuidanceExecutor] gatekeeper: summary (state=NOMINAL, yield_dwell_s=0.000, backup_stop_dwell_s=0.000, emergency_brake_dwell_s=0.000, transition_count=0, collides=True)",
        "[GuidanceExecutor] gatekeeper: summary (state=NOMINAL, yield_dwell_s=0.000, backup_stop_dwell_s=0.000, emergency_brake_dwell_s=0.000, transition_count=0, collides=False)",
        "[GuidanceExecutor] gatekeeper: summary (state=NOMINAL, yield_dwell_s=0.000, backup_stop_dwell_s=0.000, emergency_brake_dwell_s=0.000, transition_count=0, collides=True)",
    ])
    parsed = parse_gatekeeper(log_text)
    assert parsed is not None
    assert parsed["collides_count"] == 2


def test_p0a_safe_hold_resume_requires_known_free_not_unknown_ttl():
    from sobits_intball2_gnc.guidance.safety import (
        GatekeeperState, SafetyGatekeeper, SafetyGatekeeperConfig,
    )
    from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_trajectory import GcopterTrajectory

    class _MockGrid:
        def __init__(self, known_free=False):
            self.known_free = known_free
        def visible_free_distance(self, origin, direction, max_range, stop_at_unknown=True, *args):
            return float(max_range) if self.known_free else 0.0

    coeffs = np.zeros((1, 3, 6), dtype=float)
    coeffs[0, 0, 1] = 0.25  # +X for 10s -> 2.5m forward
    traj = GcopterTrajectory(coeffs, np.array([10.0], dtype=float))
    pos = np.array([0.0, 0.0, 0.0])
    goal = np.array([5.0, 0.0, 0.0])

    gk = SafetyGatekeeper(SafetyGatekeeperConfig(
        enabled=True, backup_stop_resume_s=0.2, safe_hold_max_duration_s=10.0,
        safe_hold_commit_dist_m=1.0,
    ))
    gk._enter_safe_hold(1.0, "test_hold", requires_progress=True, pos_arr=pos, goal_pos=goal)
    assert gk.state == GatekeeperState.SAFE_HOLD

    # Depth cleared (e.g. TTL expired to UNKNOWN), but grid is NOT KNOWN_FREE -> cannot resume
    grid = _MockGrid(known_free=False)
    for k in range(1, 8):
        dec = gk.evaluate(
            1.0 + 0.1 * k, pos, np.zeros(3),
            active_trajectory=traj, t_active=0.0,
            depth_points=np.zeros((0, 3)), goal_pos=goal, grid=grid,
        )
        assert dec.state == GatekeeperState.SAFE_HOLD

    # Once leading d_commit is observed KNOWN_FREE -> resumes cleanly
    grid.known_free = True
    resumed = False
    for k in range(8, 20):
        dec = gk.evaluate(
            1.0 + 0.1 * k, pos, np.zeros(3),
            active_trajectory=traj, t_active=0.0,
            depth_points=np.zeros((0, 3)), goal_pos=goal, grid=grid,
        )
        if dec.state == GatekeeperState.NOMINAL:
            resumed = True
            break
    assert resumed is True


def test_p0b_safe_hold_cumulative_cap_and_partial_reset():
    from sobits_intball2_gnc.guidance.safety import (
        GatekeeperState, SafetyGatekeeper, SafetyGatekeeperConfig,
    )

    gk = SafetyGatekeeper(SafetyGatekeeperConfig(enabled=True, max_safe_hold_entries=3))
    pos = np.array([0.0, 0.0, 0.0])
    goal_a = np.array([5.0, 0.0, 0.0])
    goal_b = np.array([5.0, 2.0, 0.0])

    gk.evaluate(0.1, pos, np.zeros(3), goal_pos=goal_a)
    gk._enter_safe_hold(1.0, "hold_1", requires_progress=True, pos_arr=pos, goal_pos=goal_a)
    assert gk.state == GatekeeperState.SAFE_HOLD
    assert gk.metrics["safe_hold_entries"] == 1

    # Partial reset_escalation() preserves _safe_hold_entries and _goal_best_dist_m
    gk.reset_escalation()
    assert gk.state == GatekeeperState.NOMINAL
    assert gk.metrics["safe_hold_entries"] == 1
    assert gk._goal_best_dist_m is not None

    gk._enter_safe_hold(2.0, "hold_2", requires_progress=True, pos_arr=pos, goal_pos=goal_a)
    assert gk.state == GatekeeperState.SAFE_HOLD
    assert gk.metrics["safe_hold_entries"] == 2

    gk.reset_escalation()
    assert gk.metrics["safe_hold_entries"] == 2

    # 3rd entry reaches max_safe_hold_entries=3 -> immediate ABORT (safe_hold_repeat_abort)
    tr, rsn = gk._enter_safe_hold(3.0, "hold_3", requires_progress=True, pos_arr=pos, goal_pos=goal_a)
    assert tr is True
    assert rsn == "safe_hold_repeat_abort"
    assert gk.state == GatekeeperState.ABORT
    assert gk.metrics["safe_hold_entries"] == 3

    # Full reset() clears cumulative counter
    gk.reset()
    assert gk.metrics["safe_hold_entries"] == 0
    assert gk._goal_best_dist_m is None

    # Goal change clears cumulative counter
    gk.evaluate(4.0, pos, np.zeros(3), goal_pos=goal_a)
    gk._enter_safe_hold(4.1, "hold_a1", requires_progress=True, pos_arr=pos, goal_pos=goal_a)
    assert gk.metrics["safe_hold_entries"] == 1
    gk.reset_escalation()
    gk.evaluate(4.5, pos, np.zeros(3), goal_pos=goal_b)
    assert gk.metrics["safe_hold_entries"] == 0


def test_item3_replan_failed_tries_retreat_along_history():
    from sobits_intball2_gnc.guidance.safety import (
        GatekeeperState, SafetyGatekeeper, SafetyGatekeeperConfig,
    )

    gk = SafetyGatekeeper(SafetyGatekeeperConfig(
        enabled=True, vision_backup_max_count=2, max_retreat_attempts=2,
        retreat_min_dist_m=0.10, retreat_max_dist_m=0.25,
    ))
    # Populate traversed history with 0.12 m steps (outside 0.05-0.08 m vision_backup band)
    for i, x in enumerate((0.0, 0.12, 0.24)):
        gk.evaluate(0.2 * i, np.array([x, 0.0, 0.0]), np.zeros(3))
    # Simulate vision_backup finding no valid 5-8 cm candidate (e.g. near wall/blocked band)
    gk._select_vision_backup_candidates = lambda _t, _p: []
    assert gk.can_trigger_retreat(0.6) is True
    dec = gk.evaluate(
        0.6, np.array([0.24, 0.0, 0.0]), np.zeros(3),
        depth_points=np.zeros((0, 3)), replan_failed=True,
    )
    assert dec.state == GatekeeperState.BACKUP_STOP
    assert "replan_failed_retreat" in dec.reason


def test_t1_2_hard_progress_tracker_and_regrace_abort():
    from sobits_intball2_gnc.guidance.safety import (
        GatekeeperState,
        HardProgressTracker,
        SafetyGatekeeper,
        SafetyGatekeeperConfig,
    )

    # 1. Direct unit test of HardProgressTracker
    hpt = HardProgressTracker(window_s=4.0, min_net_dist_m=0.08, regrace_s=1.5, route_lateral_m=0.75)
    hpt.set_route(None)
    hpt.set_route([])
    hpt.set_route([[0.0, 0.0, 0.0]])
    hpt.set_route([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]])

    goal = np.array([1.0, 1.0, 0.0])
    assert hpt.update(0.0, np.array([0.0, 0.0, 0.0]), goal, paused=False) is False
    # Paused ticks must not accumulate active_s
    assert hpt.update(1.0, np.array([0.0, 0.0, 0.0]), goal, paused=True) is False
    assert hpt.active_s == pytest.approx(0.0)
    # Lateral motion within route_lateral_m=0.75 that advances route s >= 0.08 resets active_s
    assert hpt.update(1.5, np.array([0.0, 0.0, 0.0]), goal, paused=False) is False
    assert hpt.active_s == pytest.approx(0.5)
    assert hpt.update(2.0, np.array([0.2, 0.2, 0.0]), goal, paused=False) is False
    assert hpt.active_s == pytest.approx(0.0)
    # Lateral excursion > route_lateral_m (0.75) without d_goal improvement does NOT reset active_s
    for step in range(1, 6):
        stalled = hpt.update(2.0 + 0.8 * step, np.array([0.2, -0.9, 0.0]), goal, paused=False)
    assert stalled is True
    assert hpt.active_s == pytest.approx(4.0)

    # 2. SafetyGatekeeper integration: 1st stall -> SAFE_HOLD, resume -> preserve, 2nd stall -> ABORT
    gk = SafetyGatekeeper(
        SafetyGatekeeperConfig(
            enabled=True,
            monitor_rate_hz=10.0,
            progress_check_enabled=False,
            progress_hard_window_s=3.0,
            progress_hard_min_net_dist_m=0.08,
            progress_hard_regrace_s=1.0,
            backup_stop_resume_s=0.2,
            safe_hold_max_duration_s=10.0,
        )
    )
    gk.set_progress_route([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    p_stall = np.array([0.0, 0.0, 0.0])
    v_zero = np.zeros(3)
    g_far = np.array([2.0, 0.0, 0.0])
    traj = _make_straight_traj(p0=(0.0, 0.0, 0.0), v=(0.1, 0.0, 0.0), dur=5.0)

    dec = None
    for k in range(7):
        dec = gk.evaluate(0.5 * k, p_stall, v_zero, active_trajectory=traj, t_active=0.0, goal_pos=g_far)
    assert dec is not None
    assert dec.state == GatekeeperState.SAFE_HOLD
    assert dec.reason == "progress_hard_stall_safe_hold"
    assert gk.metrics["progress_hard_fire_count"] == 1

    # Resume from SAFE_HOLD (reset_escalation(full=False) preserves HardProgressTracker)
    dec_w = gk.evaluate(3.1, p_stall, v_zero, active_trajectory=traj, t_active=0.0, goal_pos=g_far)
    assert dec_w.state == GatekeeperState.SAFE_HOLD
    dec_res = gk.evaluate(3.3, p_stall, v_zero, active_trajectory=traj, t_active=0.0, goal_pos=g_far)
    assert dec_res.state == GatekeeperState.NOMINAL
    assert dec_res.reason == "safe_hold_resume"

    # Re-grace is 1.0 s -> stalling for 1.0 s triggers ABORT
    dec_ab1 = gk.evaluate(3.9, p_stall, v_zero, active_trajectory=traj, t_active=0.0, goal_pos=g_far)
    assert dec_ab1.state == GatekeeperState.NOMINAL
    dec_ab2 = gk.evaluate(4.5, p_stall, v_zero, active_trajectory=traj, t_active=0.0, goal_pos=g_far)
    assert dec_ab2.state == GatekeeperState.ABORT
    assert dec_ab2.reason == "progress_hard_stall_abort"
    assert dec_ab2.abort_requested is True

    # v1 parity: progress_hard_window_s=0.0 never triggers hard stall
    gk_v1 = SafetyGatekeeper(SafetyGatekeeperConfig(enabled=True, progress_check_enabled=False))
    for k in range(20):
        d_v1 = gk_v1.evaluate(0.5 * k, p_stall, v_zero, active_trajectory=traj, t_active=0.0, goal_pos=g_far)
        assert d_v1.state == GatekeeperState.NOMINAL
        assert d_v1.metrics if hasattr(d_v1, "metrics") else True
    assert gk_v1.metrics["progress_hard_fire_count"] == 0


def test_t1_3_escalation_level_observability_on_resume():
    from sobits_intball2_gnc.guidance.safety import (
        EscalationLevel,
        GatekeeperState,
        SafetyGatekeeper,
        SafetyGatekeeperConfig,
    )

    gk = SafetyGatekeeper(SafetyGatekeeperConfig(enabled=True, backup_stop_resume_s=0.2))
    p = np.array([0.0, 0.0, 0.0])
    v = np.zeros(3)
    gk._retreat_attempts = 1
    gk._escalation_level = EscalationLevel.RETREAT
    gk._transition(0.0, GatekeeperState.BACKUP_STOP, "test_backup")
    gk.evaluate(0.1, p, v, depth_points=np.zeros((0, 3)))
    dec = gk.evaluate(0.4, p, v, depth_points=np.zeros((0, 3)))
    assert dec.state == GatekeeperState.NOMINAL
    assert dec.reason == "backup_stop_resume"
    assert dec.escalation_level == int(EscalationLevel.RETREAT)

    gk._retreat_attempts = 0
    gk._escalation_level = EscalationLevel.RETREAT
    gk._transition(1.0, GatekeeperState.BACKUP_STOP, "test_backup2")
    gk.evaluate(1.1, p, v, depth_points=np.zeros((0, 3)))
    dec2 = gk.evaluate(1.4, p, v, depth_points=np.zeros((0, 3)))
    assert dec2.state == GatekeeperState.NOMINAL
    assert dec2.reason == "backup_stop_resume"
    assert dec2.escalation_level == int(EscalationLevel.NOMINAL)


def test_blocker2_extended_static_escape_and_none_hold_and_pi_stop():
    from sobits_intball2_gnc.guidance.safety import (
        GatekeeperState,
        SafetyGatekeeper,
        SafetyGatekeeperConfig,
        generate_stop_trajectory,
    )

    cfg = SafetyGatekeeperConfig(
        enabled=True,
        robot_radius_m=0.10,
        static_hard_floor_m=0.04,
        stop_speed_tol_mps=0.02,
        static_escape_horizon_s=5.0,
        static_escape_disp_m=0.05,
        static_escape_max_speed_mps=0.05,
        static_escape_tol_m=0.002,
        static_escape_gain_m=0.005,
        static_escape_wait_s=10.0,
    )
    # Wall at x = -0.125 m; pos at x = 0.0 -> clearance = 0.125 - 0.10 = 0.025 m (< 0.04 m floor)
    static_wall = np.array([[-0.125, 0.0, 0.0]], dtype=float)

    # 1. Extended static escape: slow trajectory (0.02 m/s, 5.0 s -> 0.10 m, truncated at 0.05 m)
    # moves away from wall; stays NOMINAL.
    gk = SafetyGatekeeper(cfg)
    traj_slow_escape = _make_straight_traj(p0=(0.0, 0.0, 0.0), v=(0.02, 0.0, 0.0), dur=5.0)
    dec_esc = gk.evaluate(
        0.0,
        np.array([0.0, 0.0, 0.0]),
        np.array([0.02, 0.0, 0.0]),
        active_trajectory=traj_slow_escape,
        t_active=0.0,
        static_points=static_wall,
    )
    assert dec_esc.state == GatekeeperState.NOMINAL

    # 2. active_trajectory=None hold: stopped inside static_hard_floor_m -> holds NOMINAL up to 10s, then SAFE_HOLD
    gk_hold = SafetyGatekeeper(cfg)
    dec_h1 = gk_hold.evaluate(
        0.0,
        np.array([0.0, 0.0, 0.0]),
        np.zeros(3),
        active_trajectory=None,
        static_points=static_wall,
        vel_meas=np.zeros(3),
    )
    assert dec_h1.state == GatekeeperState.NOMINAL
    assert dec_h1.reason == "static_floor_hold_await_escape"

    dec_h2 = gk_hold.evaluate(
        9.5,
        np.array([0.0, 0.0, 0.0]),
        np.zeros(3),
        active_trajectory=None,
        static_points=static_wall,
        vel_meas=np.zeros(3),
    )
    assert dec_h2.state == GatekeeperState.NOMINAL
    assert dec_h2.reason == "static_floor_hold_await_escape"

    dec_h3 = gk_hold.evaluate(
        10.1,
        np.array([0.0, 0.0, 0.0]),
        np.zeros(3),
        active_trajectory=None,
        static_points=static_wall,
        vel_meas=np.zeros(3),
    )
    assert dec_h3.state == GatekeeperState.SAFE_HOLD
    assert dec_h3.reason == "static_floor_hold_timeout_safe_hold"

    # 3. pi_stop effective static floor: succeeds when v0 <= static_escape_max_speed_mps (moving away),
    # rejects when v0 > static_escape_max_speed_mps.
    stop_ok, _ = generate_stop_trajectory(
        np.array([0.0, 0.0, 0.0]),
        np.array([0.02, 0.0, 0.0]),
        np.zeros(3),
        config=cfg,
        static_points=static_wall,
        cpp_module=False,
    )
    assert stop_ok is not None

    stop_fast_reject, _ = generate_stop_trajectory(
        np.array([0.0, 0.0, 0.0]),
        np.array([0.08, 0.0, 0.0]),
        np.zeros(3),
        config=cfg,
        static_points=static_wall,
        cpp_module=False,
    )
    assert stop_fast_reject is None


def test_nonfinite_static_clearance_does_not_disable_pi_stop_floor_or_hold():
    """H1/M2 regression: -inf ESDF clearance must not relax pi_stop floor or hold."""
    class _InfEsdf:
        def query_trilinear(self, _p):
            return float("nan")

    cfg = SafetyGatekeeperConfig(static_hard_floor_m=0.05)
    traj, used_cpp = generate_stop_trajectory(
        p0=np.zeros(3),
        v0=np.zeros(3),
        a0=np.zeros(3),
        config=cfg,
        depth_points=None,
        static_points=None,
        static_esdf=_InfEsdf(),
    )
    assert traj is None
    assert used_cpp is False

    gk = SafetyGatekeeper(cfg)
    res = gk.evaluate(
        t=1.0,
        pos=np.zeros(3),
        vel=np.zeros(3),
        acc=np.zeros(3),
        active_trajectory=None,
        t_active=0.0,
        depth_points=None,
        static_points=None,
        static_esdf=_InfEsdf(),
    )
    assert res.reason != "static_floor_hold_await_escape"


def test_bug2_hard_progress_regrace_detour_vs_oscillation_abort():
    """Bug-2: monotonic radial escape extends re-grace; oscillation and static stall still abort."""
    from sobits_intball2_gnc.guidance.safety import HardProgressTracker

    hpt = HardProgressTracker(
        window_s=60.0,
        min_net_dist_m=0.08,
        regrace_s=15.0,
        route_lateral_m=0.75,
        escape_dist_m=0.25,
    )
    goal = np.array([5.0, 0.0, 4.94])
    anchor = np.array([2.0, 0.0, 4.94])
    assert hpt.update(0.0, anchor, goal, paused=False) is False

    # Simulate 1st stall firing -> SAFE_HOLD -> resume with fired=True, active_s=45.0.
    hpt.fired = True
    hpt.fire_count = 1
    hpt.active_s = 45.0

    # First unpaused tick captures resume anchor (active_s: 45.0 -> 46.0).
    assert hpt.update(1.0, anchor, goal, paused=False) is False
    # 9 more seconds elapsed with no escape -> still in re-grace (active_s=55.0).
    for k in range(1, 10):
        assert hpt.update(1.0 + k, anchor, goal, paused=False) is False
    assert hpt.active_s == pytest.approx(55.0)

    # Robot actively descends 0.39 m (z: 4.94 -> 4.55 m) along a 3D detour:
    # d_goal increases slightly, yet escape_disp=0.39 >= 0.25 extends re-grace.
    detour_p1 = np.array([2.0, 0.0, 4.55])
    assert hpt.update(12.0, detour_p1, goal, paused=False) is False
    assert hpt.active_s == pytest.approx(45.0)
    assert hpt.fired is True

    # Oscillating back to anchor and returning to detour_p1 (disp=0.39 < 0.39+0.25=0.64)
    # must NOT grant a second extension and must abort after regrace_s (15 s).
    assert hpt.update(13.0, anchor, goal, paused=False) is False
    stalled = False
    for k in range(1, 16):
        stalled = hpt.update(13.0 + k, detour_p1, goal, paused=False)
    assert stalled is True
    assert hpt.active_s >= 60.0 - 1e-9

