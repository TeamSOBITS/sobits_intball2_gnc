"""Unit and integration tests for InMemoryGncHarness (PR-H1)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from sobits_intball2_gnc.guidance.align.attitude_aligner import AttitudeAligner
from sobits_intball2_gnc.guidance.executor.guidance_executor import STATUS_SUCCESS

from eval.headless.core.defaults import JaxaControlChain, load_defaults
from eval.headless.core.esdf import JemEsdf
from eval.headless.core.executor_harness import (
    CapturingLogger,
    FakeCheckpointPublisher,
    FakeClock,
    FakeSetpointPublisher,
    FakeTfClient,
    InMemoryGncHarness,
    NavBus,
    _ClockStamp,
)
from eval.headless.core.method_presets import (
    get_method_preset,
    list_methods,
    validate_attitude_compatibility,
)
from eval.headless.core.scenarios import build_scenario


def _advance_clock(clock: FakeClock, seconds: float, count: int) -> None:
    for _ in range(count):
        n = clock.consume_ticks(seconds)
        assert n >= 1
        for _ in range(n):
            clock.step_one_tick()


def test_fake_clock_precision_and_residual_accumulation() -> None:
    c1 = FakeClock(base_dt=0.01, t0=1.0)
    _advance_clock(c1, 0.02, 1000)
    assert abs((c1.now_seconds() - c1.t0) - 20.0) < 1e-9

    c2 = FakeClock(base_dt=0.01, t0=1.0)
    _advance_clock(c2, 0.05, 20)
    assert abs((c2.now_seconds() - c2.t0) - 1.0) < 1e-9

    c3 = FakeClock(base_dt=0.01, t0=1.0)
    ticks_seen = []
    for _ in range(100):
        n = c3.consume_ticks(0.001)
        assert n >= 1, "sub-half-tick call must not stall at 0 ticks"
        ticks_seen.append(n)
        for _ in range(n):
            c3.step_one_tick()
    assert c3.tick_index == sum(ticks_seen) == 100
    assert abs((c3.now_seconds() - c3.t0) - 1.0) < 1e-9

    c4 = FakeClock(base_dt=0.01, t0=1.0)
    _advance_clock(c4, 0.025, 40)
    assert abs((c4.now_seconds() - c4.t0) - 1.0) < 1e-9


def test_attitude_aligner_ramp_publishes_at_20hz_5_tick_intervals() -> None:
    clock = FakeClock(base_dt=0.01, t0=1.0)
    bus = NavBus(delay_ticks=0)
    q_cur = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    q_tgt = np.array([0.0, 0.0, math.sin(math.pi / 4.0), math.cos(math.pi / 4.0)], dtype=np.float64)
    pos = np.array([10.9, -3.0, 5.0], dtype=np.float64)
    bus.push(pos, np.zeros(3), q_cur, np.zeros(3), clock.now_seconds())

    def spin(sec: float) -> None:
        nonlocal q_cur
        n = clock.consume_ticks(sec)
        for _ in range(n):
            clock.step_one_tick()
            if cp_pub.publish_ticks:
                q_cur = last_quat.copy()
            bus.push(pos, np.zeros(3), q_cur, np.zeros(3), clock.now_seconds())

    last_quat = q_cur.copy()

    def on_cp(_p: np.ndarray, q: np.ndarray) -> None:
        nonlocal last_quat
        last_quat = q.copy()

    cp_pub = FakeCheckpointPublisher(clock, on_cp)
    tf_client = FakeTfClient(bus)
    logger = CapturingLogger(clock)

    aligner = AttitudeAligner(
        tf_client,
        cp_pub,
        spin,
        clock.now_seconds,
        logger,
        tf_fresh_fn=lambda _s: True,
        dt=0.02,
        align_tolerance_deg=3.0,
        align_timeout=20.0,
        align_settle_time=0.2,
        align_angular_speed_deg=20.0,
        align_angular_accel_deg=20.0,
        align_traj_publish_rate_hz=20.0,
    )
    status = aligner.align_to(pos.tolist(), q_tgt.tolist(), lambda: False)
    assert status == STATUS_SUCCESS
    assert len(cp_pub.publish_ticks) >= 4
    # Compare consecutive ramp ticks (excluding the final hold checkpoint).
    diffs = np.diff(cp_pub.publish_ticks[:-1])
    assert np.all(diffs == 5), f"expected strict 5-tick (20 Hz) spacing, got {diffs}"


def test_stubs_and_control_chain_omega_des_and_checkpoint_reset() -> None:
    ssot = load_defaults()
    chain = JaxaControlChain(ssot, dt=0.02, delay_compensation_s=0.10)
    pos = np.array([10.9, -3.0, 5.0])
    vel = np.zeros(3)
    quat = np.array([0.0, 0.0, 0.0, 1.0])
    omega = np.zeros(3)

    out_zero = chain.step(1.0, pos, vel, quat, omega, pos, vel, quat, omega_des=np.zeros(3))
    out_spin = chain.step(
        1.02, pos, vel, quat, omega, pos, vel, quat,
        omega_des=np.array([0.0, 0.0, 0.3]), alpha_des=np.zeros(3),
    )
    assert not np.allclose(out_zero["torque_body_cmd"], out_spin["torque_body_cmd"])

    out_df_zero = chain.step(
        1.04, pos, vel, quat, omega, pos, vel, quat,
        direct_force_world=np.array([0.01, 0.0, 0.0]), omega_des=np.zeros(3),
    )
    out_df_spin = chain.step(
        1.06, pos, vel, quat, omega, pos, vel, quat,
        direct_force_world=np.array([0.01, 0.0, 0.0]), omega_des=np.array([0.0, 0.0, 0.3]),
    )
    assert not np.allclose(out_df_zero["torque_body_cmd"], out_df_spin["torque_body_cmd"])

    sentinel_accel = np.array([0.01, -0.02, 0.03], dtype=np.float64)
    chain._prev_applied_accel_world = sentinel_accel.copy()
    chain.reset_for_checkpoint()
    assert np.allclose(chain._prev_applied_accel_world, sentinel_accel)

    captured: list[dict] = []
    sp = FakeSetpointPublisher(captured.append)
    z = np.zeros(3)
    sp.publish(pos, z, z, quat, z, z, stamp=_ClockStamp(2.5))
    assert sp.count == 1
    assert sp.last_stamp == pytest.approx(2.5)
    with pytest.raises(TypeError):
        sp.publish(pos, z, z, quat, z, z, stamp="invalid")  # type: ignore[arg-type]

    clock = FakeClock()
    cp = FakeCheckpointPublisher(clock, lambda _p, _q: None)
    assert cp.wait_for_subscriber() is True
    assert cp.wait_for_subscriber(1.0, lambda _s: None) is True

    log = CapturingLogger(clock)
    log.info("i")
    log.warn("w")
    log.warning("w2")
    log.debug("d")
    log.error("e")
    assert [lvl for _, lvl, _ in log.records] == ["INFO", "WARN", "WARN", "DEBUG", "ERROR"]


def test_method_presets_ssot() -> None:
    methods = list_methods()
    assert "replan_space_gcopter" in methods
    assert "replan_space_gcopter_wls" in methods
    assert "replan_space_gcopter_wls_so3" in methods

    gcop = get_method_preset("replan_space_gcopter")
    assert gcop.control_envelope_projection is True
    assert gcop.control_envelope_rho == pytest.approx(0.98)
    assert gcop.control_envelope_torque_rho == pytest.approx(0.72)
    assert gcop.control_envelope_allocator_aware is True

    wls = get_method_preset("replan_space_gcopter_wls")
    assert wls.trajectory_tracking_mode == "replan_space_gcopter"
    assert wls.optimal_thrust_allocation is True
    assert wls.so3_attitude_enabled is False
    assert wls.control_envelope_projection is True
    assert wls.control_envelope_rho == pytest.approx(0.98)
    assert wls.control_envelope_torque_rho == pytest.approx(0.72)
    assert wls.control_envelope_allocator_aware is False

    so3 = get_method_preset("replan_space_gcopter_wls_so3")
    assert so3.so3_attitude_enabled is True
    assert so3.optimal_thrust_allocation is True
    assert so3.control_envelope_projection is True
    assert so3.control_envelope_rho == pytest.approx(0.98)
    assert so3.control_envelope_torque_rho == pytest.approx(0.72)
    assert so3.control_envelope_allocator_aware is False

    validate_attitude_compatibility("replan_space_gcopter_wls", "face_travel")
    validate_attitude_compatibility("replan_rrt_star", "look_at")
    with pytest.raises(ValueError):
        validate_attitude_compatibility("replan_space_gcopter_wls", "look_at")


def test_no_perf_counter_in_executor_harness() -> None:
    src = Path(__file__).resolve().parents[1] / "core" / "executor_harness.py"
    text = src.read_text(encoding="utf-8")
    assert "perf_counter" not in text


def test_level3_injects_zero_latency_scheduler_and_no_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    from sobits_intball2_gnc.guidance.trajectory_tracking.replan_scheduler import (
        SimulatedLatencyScheduler,
    )

    from eval.headless.core import executor_harness

    ssot = load_defaults()
    esdf = JemEsdf(ssot.maps_dir)
    scenario = build_scenario(ssot, pattern="a", level="nominal", seed=11, max_time_s=0.5)
    assert scenario.level_spec.enable_compute_latency is False

    captured_factories = []
    real_executor = executor_harness.GuidanceExecutor

    def _capturing_executor(*args, **kwargs):
        captured_factories.append(kwargs.get("replan_scheduler_factory"))
        return real_executor(*args, **kwargs)

    class _ForbidThread:
        def __init__(self, *args, **kwargs) -> None:
            raise AssertionError("Real threading.Thread must not be spawned on nominal")

    monkeypatch.setattr(executor_harness, "GuidanceExecutor", _capturing_executor)
    monkeypatch.setattr(threading, "Thread", _ForbidThread)

    h1 = InMemoryGncHarness(scenario, ssot, esdf, method="replan_space_gcopter_wls")
    assert h1.compute_latency_ms is None
    r1 = h1.run(async_replan=True)

    h2 = InMemoryGncHarness(scenario, ssot, esdf, method="replan_space_gcopter_wls")
    assert h2.compute_latency_ms is None
    r2 = h2.run(async_replan=True)

    assert len(captured_factories) == 2
    for factory in captured_factories:
        assert callable(factory)
        sched = factory()
        assert isinstance(sched, SimulatedLatencyScheduler)
        assert sched._fixed_latency_s == pytest.approx(0.0)
        sched.close(join_timeout_s=0.0)

    assert r1.executor_status == r2.executor_status
    assert r1.replan_count == r2.replan_count
    assert np.array_equal(r1.trajectory["t"], r2.trajectory["t"])
    assert np.allclose(r1.trajectory["pos"], r2.trajectory["pos"], atol=1e-12, rtol=0.0)
    assert np.allclose(r1.trajectory["quat"], r2.trajectory["quat"], atol=1e-12, rtol=0.0)


def test_gate1_telemetry_wiring_and_parity_normalization() -> None:
    from eval.headless import compare_gazebo_parity as cgp
    from eval.headless.core.executor_harness import HarnessEventLogger, summarize_harness_events
    from eval.headless.core.metrics import compute_trial_metrics

    clock = FakeClock(base_dt=0.01, t0=1.0)
    ev_log = HarnessEventLogger(clock)
    ev_log.set_goal_id("g1")
    ev_log.emit("replan", sim_t=1.5, solve_s=0.12, lag_s=0.09)
    ev_log.emit("replan", sim_t=2.5, solve_s=0.20, lag_s=0.15)
    ev_log.emit("gatekeeper_transition", sim_t=1.2, from_state="NOMINAL", to_state="BACKUP_STOP")
    ev_log.emit("gatekeeper_transition", sim_t=1.7, from_state="BACKUP_STOP", to_state="SAFE_HOLD")
    ev_log.emit("gatekeeper_transition", sim_t=2.2, from_state="SAFE_HOLD", to_state="YIELD")
    ev_log.emit("gatekeeper_transition", sim_t=2.6, from_state="YIELD", to_state="EMERGENCY_BRAKE")

    ev_sum = summarize_harness_events(ev_log.events, sim_t_end=3.0)
    assert ev_sum["replan_count"] == 2
    assert ev_sum["plan_lags_ms"] == pytest.approx([90.0, 150.0])
    assert ev_sum["gk_final_state"] == "EMERGENCY_BRAKE"
    assert ev_sum["gk_transition_count"] == 4
    assert ev_sum["backup_stop_dwell_s"] == pytest.approx(0.5)
    assert ev_sum["safe_hold_dwell_s"] == pytest.approx(0.5)
    assert ev_sum["yield_dwell_s"] == pytest.approx(0.4)
    assert ev_sum["gatekeeper_emergency_brake_dwell_s"] == pytest.approx(0.4)

    ssot = load_defaults()
    esdf = JemEsdf(ssot.maps_dir)
    n = 4
    duties = np.zeros((n, ssot.n_fans), dtype=np.float64)
    duties[1, :] = 0.25
    duties[2, :] = 0.0  # mid-flight zero dropout (row 0 at t=0 is excluded init sample)
    duties[3, :] = 0.50  # mean = (0 + 0.25 + 0 + 0.50) / 4 = 0.1875
    m = compute_trial_metrics(
        t=np.array([0.0, 0.5, 1.0, 1.5]),
        pos=np.zeros((n, 3)),
        vel=np.zeros((n, 3)),
        quat=np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (n, 1)),
        omega=np.zeros((n, 3)),
        pos_des=np.zeros((n, 3)),
        q_des=np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (n, 1)),
        force_body_cmd=np.zeros((n, 3)),
        torque_body_cmd=np.zeros((n, 3)),
        duties=duties,
        goal=np.zeros(3),
        ssot=ssot,
        esdf=esdf,
        obstacles=(),
        solve_times_ms=ev_sum["solve_times_ms"],
        plan_lags_ms=ev_sum["plan_lags_ms"],
        replan_count=ev_sum["replan_count"],
        replan_failures=ev_sum["replan_failures"],
        emergency_brake_dwell_s=ev_sum["emergency_brake_dwell_s"],
        gatekeeper_emergency_brake_dwell_s=ev_sum["gatekeeper_emergency_brake_dwell_s"],
        backup_stop_dwell_s=ev_sum["backup_stop_dwell_s"],
        yield_dwell_s=ev_sum["yield_dwell_s"],
        safe_hold_dwell_s=ev_sum["safe_hold_dwell_s"],
        gk_final_state=ev_sum["gk_final_state"],
        gk_transition_count=ev_sum["gk_transition_count"],
    )
    rec = cgp.normalize_headless_record({"pattern": "gz_narrow_2h", "metrics": m}, source="unit:test")
    assert rec["fan_duty_mean"] == pytest.approx(0.1875)
    assert rec["zero_dropouts"] == 1
    assert rec["replan_lag_max_ms"] == pytest.approx(150.0)
    assert rec["gk_final_state"] == "EMERGENCY_BRAKE"
    assert rec["gk_transition_count"] == pytest.approx(4.0)
    assert rec["gk_backup_stop_dwell_s"] == pytest.approx(0.5)
    assert rec["gk_safe_hold_dwell_s"] == pytest.approx(0.5)
    assert rec["gk_yield_dwell_s"] == pytest.approx(0.4)
    assert rec["gk_emergency_brake_dwell_s"] == pytest.approx(0.4)


def test_predeparture_obstacle_signed_dist_evaluates_initial_pose() -> None:
    from eval.headless.core.human_mesh import build_box_obstacle
    from eval.headless.core.motion import MotionSpec, MotionTriggerSpec

    ssot = load_defaults()
    esdf = JemEsdf(ssot.maps_dir)
    motion = MotionSpec(
        mode="kinematic",
        trigger=MotionTriggerSpec(type="time", after_departure_s=2.0),
        profile="linear",
        velocity=(0.5, 0.0, 0.0),
    )
    obs = build_box_obstacle(
        "delayed_box",
        np.array([10.936, -5.000, 5.000], dtype=np.float64),
        (0.3, 0.3, 0.3),
        motion=motion,
    )
    scenario = build_scenario(ssot, pattern="none", level="nominal", seed=1, max_time_s=0.5)
    scenario.obstacles = [obs]
    harness = InMemoryGncHarness(scenario, ssot, esdf, method="replan_space_gcopter_wls")
    assert harness._obs_time_s(obs, harness.clock.t0) == pytest.approx(0.0)
    p_init = obs.center_at(0.0, robot_pos=harness.pos)
    d_pre = harness._signed_dist(p_init, harness.clock.t0)
    d_static = float(esdf.query(p_init))
    assert d_pre <= d_static
    assert d_pre == pytest.approx(0.15, abs=1e-6)
    assert d_pre < d_static


@pytest.mark.slow
@pytest.mark.parametrize("pattern", ["a", "b"])
def test_replan_space_gcopter_wls_patterns_a_b_level3(pattern: str) -> None:
    ssot = load_defaults()
    esdf = JemEsdf(ssot.maps_dir)
    scenario = build_scenario(ssot, pattern=pattern, level="nominal", seed=42, max_time_s=120.0)
    harness = InMemoryGncHarness(scenario, ssot, esdf, method="replan_space_gcopter_wls")
    result = harness.run(async_replan=False)
    assert result.executor_status == STATUS_SUCCESS, (
        f"pattern={pattern} ended with {result.executor_status}, "
        f"final_pos_error_m={result.final_pos_error_m:.3f}, "
        f"final_speed_mps={result.final_speed_mps:.3f}"
    )
    assert result.success is True
    assert result.global_route is not None and len(result.global_route) >= 2
    assert result.metrics["success"] == (result.executor_status == STATUS_SUCCESS)
    assert result.final_pos_error_m < 0.25


@pytest.mark.slow
def test_cross_process_determinism_same_seed() -> None:
    import os

    script = (
        "import json\n"
        "from eval.headless.core.defaults import load_defaults\n"
        "from eval.headless.core.esdf import JemEsdf\n"
        "from eval.headless.core.scenarios import build_scenario\n"
        "from eval.headless.core.executor_harness import InMemoryGncHarness\n"
        "ssot = load_defaults()\n"
        "esdf = JemEsdf(ssot.maps_dir)\n"
        "sc = build_scenario(ssot, pattern='a', level='nominal', seed=7, max_time_s=120.0)\n"
        "res = InMemoryGncHarness(sc, ssot, esdf, method='replan_space_gcopter_wls').run(async_replan=False)\n"
        "print(json.dumps({\n"
        "  'status': res.executor_status,\n"
        "  'pos': res.final_pos.tolist(),\n"
        "  'quat': res.final_quat.tolist(),\n"
        "  'replan_count': res.replan_count,\n"
        "}))\n"
    )
    repo_root = Path(__file__).resolve().parents[3]
    env = dict(os.environ)
    env.update({"PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    out1 = json.loads(
        subprocess.check_output([sys.executable, "-c", script], cwd=repo_root, env=env, text=True)
        .strip().splitlines()[-1]
    )
    out2 = json.loads(
        subprocess.check_output([sys.executable, "-c", script], cwd=repo_root, env=env, text=True)
        .strip().splitlines()[-1]
    )
    assert out1["status"] == STATUS_SUCCESS
    assert out1["status"] == out2["status"]
    assert out1["replan_count"] == out2["replan_count"]
    assert np.allclose(out1["pos"], out2["pos"], atol=1e-9, rtol=0.0)
    assert np.allclose(out1["quat"], out2["quat"], atol=1e-8, rtol=0.0)
