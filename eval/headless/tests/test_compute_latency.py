"""Unit tests for deterministic compute-latency scheduling in eval.headless."""

from __future__ import annotations

import os

import numpy as np
import pytest

from sobits_intball2_gnc.guidance.planners.common.local_plan import LocalPlanError
from sobits_intball2_gnc.guidance.trajectory_tracking.replan_scheduler import (
    SimulatedLatencyScheduler,
)

from eval.headless.core.defaults import load_defaults
from eval.headless.core.esdf import JemEsdf
from eval.headless.core.metrics import compute_trial_metrics
from eval.headless.core.scenarios import LEVEL_SPECS, build_scenario


@pytest.fixture(scope="module")
def shared_env():
    ssot = load_defaults()
    esdf = JemEsdf(ssot.maps_dir)
    return ssot, esdf


def test_level_spec_compute_latency_defaults_and_override(shared_env):
    ssot, _ = shared_env
    assert LEVEL_SPECS["nominal"].enable_compute_latency is False
    assert LEVEL_SPECS["realistic"].enable_compute_latency is True
    assert LEVEL_SPECS["realistic"].default_compute_latency_ms == pytest.approx(50.0)

    sc3 = build_scenario(ssot, pattern="a", level="nominal")
    assert sc3.level_spec.enable_compute_latency is False

    sc4 = build_scenario(ssot, pattern="a", level="realistic")
    assert sc4.level_spec.enable_compute_latency is True
    assert sc4.level_spec.default_compute_latency_ms == pytest.approx(50.0)

    # Explicit overrides
    sc4_off = build_scenario(ssot, pattern="a", level="realistic", enable_compute_latency=False)
    assert sc4_off.level_spec.enable_compute_latency is False
    sc3_on = build_scenario(ssot, pattern="a", level="nominal", enable_compute_latency=True)
    assert sc3_on.level_spec.enable_compute_latency is True


def test_simulated_latency_scheduler_zero_latency_immediate():
    sim_t = [1.0]
    sched = SimulatedLatencyScheduler(fixed_latency_s=0.0, clock_seconds_fn=lambda: sim_t[0])
    assert sched.is_busy is False
    assert sched.is_async_like is True
    assert sched.poll(0.02) is None

    assert sched.submit(lambda: "plan_1", meta={"id": 1}) is True
    assert sched.is_busy is True
    # Single in-flight limit rejects concurrent submit
    assert sched.submit(lambda: "plan_2", meta={"id": 2}) is False

    job = sched.poll(0.0)
    assert job is not None
    assert job.result == "plan_1"
    assert job.meta == {"id": 1}
    assert job.lag_s == pytest.approx(0.0)
    assert sched.is_busy is False
    sched.close()


def test_simulated_latency_scheduler_50ms_deterministic_and_50hz_quantization():
    sim_t = [1.0]
    sched = SimulatedLatencyScheduler(fixed_latency_s=0.050, clock_seconds_fn=lambda: sim_t[0])

    assert sched.submit(lambda: "plan_50ms", meta={"seq": 1}) is True
    assert sched.is_busy is True

    # t=1.02 (dt=0.02): still pending (20 ms < 50 ms)
    sim_t[0] += 0.02
    assert sched.poll(0.02) is None
    assert sched.submit(lambda: "rejected", meta={"seq": 2}) is False

    # t=1.04 (dt=0.02): still pending (40 ms < 50 ms)
    sim_t[0] += 0.02
    assert sched.poll(0.02) is None

    # t=1.06 (dt=0.02): 60 ms >= 50 ms -> adopted exactly once at 50 Hz tick boundary
    sim_t[0] += 0.02
    job = sched.poll(0.02)
    assert job is not None
    assert job.result == "plan_50ms"
    assert job.meta == {"seq": 1}
    assert job.lag_s == pytest.approx(0.06, abs=1e-9)
    assert sched.is_busy is False
    assert sched.poll(0.02) is None
    sched.close()


def test_simulated_latency_scheduler_captures_solver_exception_and_closes_cleanly():
    sim_t = [1.0]
    sched = SimulatedLatencyScheduler(fixed_latency_s=0.050, clock_seconds_fn=lambda: sim_t[0])

    def _boom():
        raise LocalPlanError("forced solver failure")

    assert sched.submit(_boom, meta={"attempt": 1}) is True
    sim_t[0] += 0.05
    job = sched.poll(0.05)
    assert job is not None
    assert isinstance(job.result, LocalPlanError)
    assert job.meta == {"attempt": 1}

    # Closing clears pending job and rejects future submissions
    assert sched.submit(lambda: "late", meta={"attempt": 2}) is True
    sched.close()
    assert sched.is_busy is False
    assert sched.poll(0.10) is None
    assert sched.submit(lambda: "after_close", meta={"attempt": 3}) is False


def test_metrics_records_plan_lag_stats(shared_env):
    ssot, esdf = shared_env
    n = 10
    t = np.linspace(0.0, 0.9, n)
    pos = np.tile(np.array([10.936, -3.03, 5.0]), (n, 1))
    vel = np.zeros((n, 3))
    quat = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (n, 1))
    omega = np.zeros((n, 3))
    force = np.zeros((n, 3))
    torque = np.zeros((n, 3))
    duties = np.zeros((n, ssot.n_fans))

    m = compute_trial_metrics(
        t=t,
        pos=pos,
        vel=vel,
        quat=quat,
        omega=omega,
        pos_des=pos,
        q_des=quat,
        force_body_cmd=force,
        torque_body_cmd=torque,
        duties=duties,
        goal=np.array([10.936, -8.33, 5.0]),
        ssot=ssot,
        esdf=esdf,
        obstacles=(),
        plan_lags_ms=[20.0, 40.0, 60.0, 100.0],
    )
    assert m["plan_lag_mean_ms"] == pytest.approx(55.0)
    assert m["plan_lag_p95_ms"] == pytest.approx(float(np.percentile([20.0, 40.0, 60.0, 100.0], 95)))
    assert m["plan_lag_max_ms"] == pytest.approx(100.0)

    # Empty lag list stays cleanly 0.0
    m_empty = compute_trial_metrics(
        t=t,
        pos=pos,
        vel=vel,
        quat=quat,
        omega=omega,
        pos_des=pos,
        q_des=quat,
        force_body_cmd=force,
        torque_body_cmd=torque,
        duties=duties,
        goal=np.array([10.936, -8.33, 5.0]),
        ssot=ssot,
        esdf=esdf,
        obstacles=(),
        plan_lags_ms=[],
    )
    assert m_empty["plan_lag_mean_ms"] == pytest.approx(0.0)
    assert m_empty["plan_lag_p95_ms"] == pytest.approx(0.0)
    assert m_empty["plan_lag_max_ms"] == pytest.approx(0.0)


def test_trial_id_suffixing_cli_validation_and_error_fallback():
    from eval.headless.executors.common import TrialSpec
    from eval.headless.executors.local import _make_error_metrics
    from eval.headless.run_benchmark import _parse_args

    s_default = TrialSpec(method="replan_space_gcopter_wls", pattern="a", level="realistic", seed=0)
    s_on = TrialSpec(
        method="replan_space_gcopter_wls",
        pattern="a",
        level="realistic",
        seed=0,
        enable_compute_latency=True,
        max_vel_mps=0.24,
    )
    s_off = TrialSpec(
        method="replan_space_gcopter_wls",
        pattern="a",
        level="realistic",
        seed=0,
        enable_compute_latency=False,
        max_vel_mps=0.24,
    )
    s_ov = TrialSpec(
        method="replan_space_gcopter_wls",
        pattern="a",
        level="realistic",
        seed=0,
        enable_compute_latency=True,
        latency_override_ms=50.0,
    )
    assert s_on.trial_id == "replan_space_gcopter_wls__pat_a__realistic__s0__lat_on__vmax_0.24"
    assert s_off.trial_id == "replan_space_gcopter_wls__pat_a__realistic__s0__lat_off__vmax_0.24"
    assert s_ov.trial_id == "replan_space_gcopter_wls__pat_a__realistic__s0__lat_on__lat_50ms"
    assert len({s_default.trial_id, s_on.trial_id, s_off.trial_id, s_ov.trial_id}) == 4

    # CLI validation rejects invalid --max-vel and --latency-override-ms
    with pytest.raises(SystemExit):
        _parse_args(["--method", "replan_space_gcopter_wls", "--max-vel", "0"])
    with pytest.raises(SystemExit):
        _parse_args(["--method", "replan_space_gcopter_wls", "--max-vel", "-0.2"])
    with pytest.raises(SystemExit):
        _parse_args(["--method", "replan_space_gcopter_wls", "--latency-override-ms", "-5.0"])

    # Valid edge values pass
    parsed = _parse_args(
        ["--method", "replan_space_gcopter_wls", "--max-vel", "0.24", "--latency-override-ms", "0.0"]
    )
    assert parsed.max_vel == pytest.approx(0.24)
    assert parsed.latency_override_ms == pytest.approx(0.0)

    # Error fallback dict propagates override fields
    err = _make_error_metrics(s_ov, "boom")
    assert err["enable_compute_latency"] is True
    assert err["latency_override_ms"] == pytest.approx(50.0)
    assert "max_vel_mps" not in err
    err_v = _make_error_metrics(s_on, "timeout")
    assert err_v["max_vel_mps"] == pytest.approx(0.24)


def test_latency_source_and_env_metadata_in_error_and_summary():
    """Error fallback and summary payload record non-PII env metadata and deterministic latency_source."""
    from eval.headless.executors.common import TrialSpec
    from eval.headless.executors.local import _make_error_metrics
    from eval.headless.run_benchmark import build_summary_payload

    pii_keys = {"hostname", "host", "username", "user", "node", "fqdn"}

    # realistic without explicit override defaults to deterministic 50.0 ms ("fixed")
    spec_fixed = TrialSpec(method="replan_space_gcopter_wls", pattern="a", level="realistic", seed=0)
    err_fixed = _make_error_metrics(spec_fixed, "boom", eval_workers=3)
    assert err_fixed["latency_source"] == "fixed"
    assert err_fixed["latency_override_ms"] is None
    assert err_fixed["eval_workers"] == 3
    assert err_fixed["host_cpu_count"] == os.cpu_count()
    assert pii_keys.isdisjoint(err_fixed.keys())

    spec_off = TrialSpec(
        method="replan_space_gcopter_wls",
        pattern="a",
        level="realistic",
        seed=0,
        enable_compute_latency=False,
        latency_override_ms=50.0,
    )
    err_off = _make_error_metrics(spec_off, "boom")
    assert err_off["latency_source"] == "disabled"
    assert err_off["eval_workers"] is None

    summary = build_summary_payload(
        [],
        requested_methods=[],
        requested_trial_count=0,
        eval_workers=2,
    )
    assert summary["metadata"]["eval_workers"] == 2
    assert summary["metadata"]["host_cpu_count"] == os.cpu_count()
    assert pii_keys.isdisjoint(summary["metadata"].keys())
