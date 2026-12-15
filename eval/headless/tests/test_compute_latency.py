"""Unit tests for the asynchronous compute-latency model in eval.headless."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from sobits_intball2_gnc.guidance.planners.common.local_plan import LocalPlanError

from eval.headless.adapters.direct_force import _DirectForceAdapter
from eval.headless.adapters.replan import _LocalPlanReplanAdapter
from eval.headless.core.esdf import JemEsdf
from eval.headless.core.metrics import compute_trial_metrics
from eval.headless.core.occupancy import OccupancySnapshot
from eval.headless.core.scenarios import LEVEL_SPECS, build_scenario
from eval.headless.core.defaults import load_defaults


@pytest.fixture(scope="module")
def shared_env():
    ssot = load_defaults()
    esdf = JemEsdf(ssot.maps_dir)
    return ssot, esdf


def _dummy_snapshot() -> OccupancySnapshot:
    return OccupancySnapshot(
        timestamp=0.0,
        grid=None,
        bounds=None,
        static_points=np.zeros((0, 3), dtype=np.float64),
        depth_points=np.zeros((0, 3), dtype=np.float64),
    )


@dataclass
class _FakeDirectPlan:
    plan_id: int
    dt: float
    p_seq: np.ndarray
    v_seq: np.ndarray
    a_seq: np.ndarray


class _FakeDirectPlanner:
    """Deterministic stub planner whose plans encode (plan_id, step_idx) in p_seq/v_seq/a_seq."""

    def __init__(self, *, dt: float = 0.05, horizon: int = 20, fail_on_calls: set[int] | None = None):
        self.dt = float(dt)
        self.horizon = int(horizon)
        self.fail_on_calls = set(fail_on_calls or ())
        self.calls: list[dict[str, Any]] = []

    def solve(self, pos, vel, quat, a_prev, *, obs_snapshot=None, shift_s=0.0, t_now=0.0, initial=False):
        call_idx = len(self.calls) + 1
        self.calls.append({"call_idx": call_idx, "t_now": float(t_now), "initial": bool(initial)})
        if call_idx in self.fail_on_calls:
            raise LocalPlanError(f"forced failure on call {call_idx}")
        # Encode plan_id in x, step index in y so tests can verify exact plan & phase
        idx_a = np.arange(self.horizon, dtype=np.float64)
        idx_pv = np.arange(self.horizon + 1, dtype=np.float64)
        a_seq = np.column_stack([np.full(self.horizon, float(call_idx)), idx_a, np.zeros(self.horizon)])
        p_seq = np.column_stack([np.full(self.horizon + 1, float(call_idx)), idx_pv, np.zeros(self.horizon + 1)])
        v_seq = np.column_stack([np.full(self.horizon + 1, 0.1 * float(call_idx)), 0.01 * idx_pv, np.zeros(self.horizon + 1)])
        return _FakeDirectPlan(plan_id=call_idx, dt=self.dt, p_seq=p_seq, v_seq=v_seq, a_seq=a_seq)


class _StubDirectForceAdapter(_DirectForceAdapter):
    def __init__(self, ssot, esdf, scenario, planner, **kwargs):
        self._stub_planner = planner
        super().__init__("stub_direct", ssot, esdf, scenario, **kwargs)
        self._planner = planner

    def _make_planner(self, snapshot=None):
        return self._stub_planner


class _FakeTraj:
    """Linear trajectory encoding (plan_id, tau) directly in position."""

    def __init__(self, plan_id: int, duration: float = 5.0):
        self.plan_id = int(plan_id)
        self.duration = float(duration)

    def sample(self, tau: float):
        t_c = min(max(0.0, float(tau)), self.duration)
        p = np.array([float(self.plan_id), t_c, 0.0], dtype=np.float64)
        v = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        a = np.zeros(3, dtype=np.float64)
        return p, v, a


class _FakeReplanPlanner:
    def __init__(
        self,
        *,
        fail_exc_calls: set[int] | None = None,
        fail_flag_calls: set[int] | None = None,
        duration: float = 5.0,
    ):
        self.fail_exc_calls = set(fail_exc_calls or ())
        self.fail_flag_calls = set(fail_flag_calls or ())
        self.duration = float(duration)
        self.calls: list[dict[str, Any]] = []

    def plan(self, pos, vel, static_points, depth_points, *, active=None, t_active=0.0):
        call_idx = len(self.calls) + 1
        self.calls.append({"call_idx": call_idx, "t_active": float(t_active)})
        if call_idx in self.fail_exc_calls:
            raise LocalPlanError(f"forced replan exception on call {call_idx}")
        if call_idx in self.fail_flag_calls:
            # Simulates planner reusing active tail while flagging replan_failure=True
            return SimpleNamespace(
                trajectory=active.trajectory if active is not None else None,
                waypoints=None,
                reused=True,
                replan_failure=True,
            )
        traj = _FakeTraj(plan_id=call_idx, duration=self.duration)
        wps = np.array([[float(call_idx), 0.0, 0.0], [float(call_idx), self.duration, 0.0]])
        return SimpleNamespace(
            trajectory=traj,
            waypoints=wps,
            reused=False,
            replan_failure=False,
        )


class _StubReplanAdapter(_LocalPlanReplanAdapter):
    def __init__(self, ssot, esdf, scenario, planner, **kwargs):
        self._stub_planner = planner
        super().__init__("stub_replan", ssot, esdf, scenario, **kwargs)
        self._planner = planner

    def _make_planner(self, snapshot=None):
        return self._stub_planner


def test_level_spec_compute_latency_defaults_and_override(shared_env):
    ssot, _ = shared_env
    assert LEVEL_SPECS[1].enable_compute_latency is False
    assert LEVEL_SPECS[2].enable_compute_latency is False
    assert LEVEL_SPECS[3].enable_compute_latency is False
    assert LEVEL_SPECS[4].enable_compute_latency is True

    sc3 = build_scenario(ssot, pattern="a", level=3)
    assert sc3.level_spec.enable_compute_latency is False

    sc4 = build_scenario(ssot, pattern="a", level=4)
    assert sc4.level_spec.enable_compute_latency is True

    # Explicit overrides
    sc4_off = build_scenario(ssot, pattern="a", level=4, enable_compute_latency=False)
    assert sc4_off.level_spec.enable_compute_latency is False
    sc3_on = build_scenario(ssot, pattern="a", level=3, enable_compute_latency=True)
    assert sc3_on.level_spec.enable_compute_latency is True


def test_direct_force_latency_off_matches_immediate_sync(shared_env):
    ssot, esdf = shared_env
    sc = build_scenario(ssot, pattern="a", level=3)  # enable_compute_latency=False
    planner = _FakeDirectPlanner(dt=0.05, horizon=20)
    adapter = _StubDirectForceAdapter(
        ssot, esdf, sc, planner, solve_period_s=0.10, latency_override_ms=200.0
    )
    snap = _dummy_snapshot()
    pos = np.array([10.9, -3.0, 5.0])
    vel = np.zeros(3)
    quat = np.array([0.0, 0.0, 0.0, 1.0])

    # At t=0.0: immediate adoption (latency_override_ms ignored when enable_compute_latency=False)
    cmd0 = adapter.step(0.0, pos, vel, quat, snap)
    assert cmd0.replanned is True
    assert cmd0.plan_lag_ms == pytest.approx(0.0)
    assert cmd0.acc_des[0] == pytest.approx(1.0)
    assert cmd0.acc_des[1] == pytest.approx(0.0)
    assert cmd0.direct_force_world is not None

    # At t=0.10: immediate second solve
    cmd1 = adapter.step(0.10, pos, vel, quat, snap)
    assert cmd1.replanned is True
    assert cmd1.plan_lag_ms == pytest.approx(0.0)
    assert cmd1.acc_des[0] == pytest.approx(2.0)
    assert cmd1.acc_des[1] == pytest.approx(0.0)
    assert len(planner.calls) == 2


def test_direct_force_latency_hover_phase_and_single_worker(shared_env):
    ssot, esdf = shared_env
    sc = build_scenario(ssot, pattern="a", level=4)  # enable_compute_latency=True
    planner = _FakeDirectPlanner(dt=0.05, horizon=20)
    adapter = _StubDirectForceAdapter(
        ssot,
        esdf,
        sc,
        planner,
        solve_period_s=0.10,
        stale_timeout_s=0.30,
        latency_override_ms=200.0,
    )
    snap = _dummy_snapshot()
    pos = np.array([10.9, -3.0, 5.0])
    vel = np.zeros(3)
    quat = np.array([0.0, 0.0, 0.0, 1.0])

    # t=0.00..0.18: initial solve dispatched at t=0.00, pending until t=0.20 -> hover & no duplicate solve
    for k in range(10):
        t = k * 0.02
        cmd = adapter.step(t, pos, vel, quat, snap)
        assert cmd.replanned is False
        assert cmd.replan_failed is False
        assert cmd.direct_force_world is None
        assert np.allclose(cmd.pos_des, pos)
        assert np.allclose(cmd.vel_des, 0.0)
        assert len(planner.calls) == 1, f"duplicate solve launched at t={t}"

    # t=0.20: plan #1 (t_start=0.00) is adopted with elapsed = 0.20 - 0.00 = 0.20 -> idx = 4 (0.20 / 0.05)
    # Also dispatches plan #2 at t=0.20 (pending until t=0.40)
    cmd_20 = adapter.step(0.20, pos, vel, quat, snap)
    assert cmd_20.replanned is True
    assert cmd_20.plan_lag_ms == pytest.approx(200.0)
    assert cmd_20.acc_des[0] == pytest.approx(1.0)  # plan #1
    assert cmd_20.acc_des[1] == pytest.approx(4.0)  # phase advanced by 0.20s -> idx=4
    assert cmd_20.direct_force_world is not None
    assert len(planner.calls) == 2

    # t=0.26: plan #2 still pending (t_ready=0.40); plan #1 continues at elapsed=0.26 -> idx=5
    cmd_26 = adapter.step(0.26, pos, vel, quat, snap)
    assert cmd_26.replanned is False
    assert cmd_26.acc_des[0] == pytest.approx(1.0)
    assert cmd_26.acc_des[1] == pytest.approx(5.0)
    assert cmd_26.direct_force_world is not None
    assert len(planner.calls) == 2  # single-worker mutual exclusion

    # t=0.40: plan #2 (t_start=0.20) adopted with elapsed = 0.40 - 0.20 = 0.20 -> idx = 4
    cmd_40 = adapter.step(0.40, pos, vel, quat, snap)
    assert cmd_40.replanned is True
    assert cmd_40.plan_lag_ms == pytest.approx(200.0)
    assert cmd_40.acc_des[0] == pytest.approx(2.0)  # plan #2
    assert cmd_40.acc_des[1] == pytest.approx(4.0)  # phase = 0.20s -> idx=4
    assert cmd_40.direct_force_world is not None


def test_direct_force_stale_timeout_exceeded_by_compute_latency(shared_env):
    ssot, esdf = shared_env
    sc = build_scenario(ssot, pattern="a", level=4)
    planner = _FakeDirectPlanner(dt=0.05, horizon=30)
    # 400 ms latency > 300 ms stale_timeout_s
    adapter = _StubDirectForceAdapter(
        ssot,
        esdf,
        sc,
        planner,
        solve_period_s=0.10,
        stale_timeout_s=0.30,
        latency_override_ms=400.0,
    )
    snap = _dummy_snapshot()
    pos = np.array([10.9, -3.0, 5.0])
    vel = np.zeros(3)
    quat = np.array([0.0, 0.0, 0.0, 1.0])

    # Dispatch at t=0.0, hover until t=0.38
    for k in range(20):
        cmd = adapter.step(k * 0.02, pos, vel, quat, snap)
        assert cmd.direct_force_world is None
        assert cmd.replanned is False

    # At t=0.40: plan #1 adopted with t_start=0.0 -> elapsed=0.40 > stale_timeout_s=0.30 -> stale!
    cmd_40 = adapter.step(0.40, pos, vel, quat, snap)
    assert cmd_40.replanned is True
    assert cmd_40.plan_lag_ms == pytest.approx(400.0)
    assert cmd_40.direct_force_world is None
    assert np.allclose(cmd_40.vel_des, 0.0)
    assert np.allclose(cmd_40.acc_des, 0.0)


def test_direct_force_delayed_failure_preserves_previous_valid_plan(shared_env):
    ssot, esdf = shared_env
    sc = build_scenario(ssot, pattern="a", level=4)
    # Call #1 succeeds, call #2 fails
    planner = _FakeDirectPlanner(dt=0.05, horizon=20, fail_on_calls={2})
    adapter = _StubDirectForceAdapter(
        ssot,
        esdf,
        sc,
        planner,
        solve_period_s=0.10,
        stale_timeout_s=0.50,
        latency_override_ms=100.0,
    )
    snap = _dummy_snapshot()
    pos = np.array([10.9, -3.0, 5.0])
    vel = np.zeros(3)
    quat = np.array([0.0, 0.0, 0.0, 1.0])

    # t=0.00 dispatch #1 -> t=0.10 adopt #1 and dispatch #2 (which fails, ready at t=0.20)
    adapter.step(0.00, pos, vel, quat, snap)
    cmd_10 = adapter.step(0.10, pos, vel, quat, snap)
    assert cmd_10.replanned is True
    assert cmd_10.replan_failed is False
    assert cmd_10.acc_des[0] == pytest.approx(1.0)

    # t=0.14: call #2 failure is still pending; replan_failed is False and plan #1 continues
    cmd_14 = adapter.step(0.14, pos, vel, quat, snap)
    assert cmd_14.replan_failed is False
    assert cmd_14.acc_des[0] == pytest.approx(1.0)
    assert cmd_14.direct_force_world is not None

    # t=0.20: call #2 failure arrives -> replan_failed=True, but plan #1 is NOT destroyed!
    cmd_20 = adapter.step(0.20, pos, vel, quat, snap)
    assert cmd_20.replan_failed is True
    assert cmd_20.replanned is False
    assert cmd_20.acc_des[0] == pytest.approx(1.0)
    assert cmd_20.acc_des[1] == pytest.approx(4.0)  # elapsed = 0.20 / 0.05 = 4
    assert cmd_20.direct_force_world is not None


def test_replan_adapter_latency_off_vs_on_and_phase_origin(shared_env):
    ssot, esdf = shared_env
    snap = _dummy_snapshot()
    pos = np.array([10.9, -3.0, 5.0])
    vel = np.zeros(3)
    quat = np.array([0.0, 0.0, 0.0, 1.0])

    # Latency OFF (Level 3): immediate adoption at t=0.0 with tau=0.0
    sc_off = build_scenario(ssot, pattern="a", level=3)
    p_off = _FakeReplanPlanner()
    ad_off = _StubReplanAdapter(
        ssot, esdf, sc_off, p_off, replan_period_s=0.50, latency_override_ms=200.0
    )
    c0 = ad_off.step(0.0, pos, vel, quat, snap)
    assert c0.replanned is True
    assert c0.plan_lag_ms == pytest.approx(0.0)
    assert np.allclose(c0.pos_des, [1.0, 0.0, 0.0])

    # Latency ON (Level 4) with 200 ms fixed latency
    sc_on = build_scenario(ssot, pattern="a", level=4)
    p_on = _FakeReplanPlanner()
    ad_on = _StubReplanAdapter(
        ssot, esdf, sc_on, p_on, replan_period_s=0.50, latency_override_ms=200.0
    )

    # [0.00, 0.20): hover before initial plan ready, single dispatch only
    for k in range(10):
        t = k * 0.02
        cmd = ad_on.step(t, pos, vel, quat, snap)
        assert cmd.replanned is False
        assert np.allclose(cmd.pos_des, pos)
        assert np.allclose(cmd.vel_des, 0.0)
        assert len(p_on.calls) == 1

    # t=0.20: plan #1 (t_start=0.00) adopted -> tau = 0.20 - 0.00 = 0.20
    c_20 = ad_on.step(0.20, pos, vel, quat, snap)
    assert c_20.replanned is True
    assert c_20.plan_lag_ms == pytest.approx(200.0)
    assert np.allclose(c_20.pos_des, [1.0, 0.20, 0.0])

    # t=0.50: dispatches plan #2 (t_ready=0.70); plan #1 continues at tau=0.50
    c_50 = ad_on.step(0.50, pos, vel, quat, snap)
    assert c_50.replanned is False
    assert len(p_on.calls) == 2
    assert np.allclose(c_50.pos_des, [1.0, 0.50, 0.0])

    # t=0.60: still waiting on plan #2; no duplicate dispatch; plan #1 continues at tau=0.60
    c_60 = ad_on.step(0.60, pos, vel, quat, snap)
    assert c_60.replanned is False
    assert len(p_on.calls) == 2
    assert np.allclose(c_60.pos_des, [1.0, 0.60, 0.0])

    # t=0.70: plan #2 (t_start=0.50) adopted -> tau = 0.70 - 0.50 = 0.20
    c_70 = ad_on.step(0.70, pos, vel, quat, snap)
    assert c_70.replanned is True
    assert c_70.plan_lag_ms == pytest.approx(200.0)
    assert np.allclose(c_70.pos_des, [2.0, 0.20, 0.0])


def test_replan_adapter_delayed_failure_and_initial_failure(shared_env):
    ssot, esdf = shared_env
    sc = build_scenario(ssot, pattern="a", level=4)
    snap = _dummy_snapshot()
    pos = np.array([10.9, -3.0, 5.0])
    vel = np.zeros(3)
    quat = np.array([0.0, 0.0, 0.0, 1.0])

    # Call #1 succeeds, call #2 raises LocalPlanError, call #3 returns reused+replan_failure
    planner = _FakeReplanPlanner(fail_exc_calls={2}, fail_flag_calls={3})
    ad = _StubReplanAdapter(
        ssot, esdf, sc, planner, replan_period_s=0.50, latency_override_ms=200.0
    )

    ad.step(0.00, pos, vel, quat, snap)
    c_20 = ad.step(0.20, pos, vel, quat, snap)
    assert c_20.replanned is True
    assert np.allclose(c_20.pos_des, [1.0, 0.20, 0.0])

    # t=0.50 dispatches call #2 (exception, ready at 0.70)
    c_50 = ad.step(0.50, pos, vel, quat, snap)
    assert c_50.replan_failed is False
    assert np.allclose(c_50.pos_des, [1.0, 0.50, 0.0])

    # t=0.70 call #2 failure arrives -> replan_failed=True, plan #1 preserved!
    c_70 = ad.step(0.70, pos, vel, quat, snap)
    assert c_70.replan_failed is True
    assert c_70.replanned is False
    assert np.allclose(c_70.pos_des, [1.0, 0.70, 0.0])

    # t=1.00 dispatches call #3 (replan_failure=True, reused=True, ready at 1.20)
    c_100 = ad.step(1.00, pos, vel, quat, snap)
    assert c_100.replan_failed is False
    assert np.allclose(c_100.pos_des, [1.0, 1.00, 0.0])

    c_120 = ad.step(1.20, pos, vel, quat, snap)
    assert c_120.replan_failed is True
    assert c_120.replanned is False
    assert np.allclose(c_120.pos_des, [1.0, 1.20, 0.0])

    # Initial plan failure keeps hover safely
    planner_fail0 = _FakeReplanPlanner(fail_exc_calls={1})
    ad_fail0 = _StubReplanAdapter(
        ssot, esdf, sc, planner_fail0, replan_period_s=0.50, latency_override_ms=100.0
    )
    c0 = ad_fail0.step(0.00, pos, vel, quat, snap)
    assert c0.replan_failed is False
    assert np.allclose(c0.pos_des, pos)
    c1 = ad_fail0.step(0.10, pos, vel, quat, snap)
    assert c1.replan_failed is True
    assert np.allclose(c1.pos_des, pos)
    assert np.allclose(c1.vel_des, 0.0)


def test_metrics_records_plan_lag_stats(shared_env):
    ssot, esdf = shared_env
    n = 10
    t = np.linspace(0.0, 0.18, n)
    pos = np.tile(np.array([10.936, -3.030, 5.0]), (n, 1))
    vel = np.zeros((n, 3))
    quat = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (n, 1))
    omega = np.zeros((n, 3))
    f_cmd = np.zeros((n, 3))
    tau_cmd = np.zeros((n, 3))
    duties = np.zeros((n, ssot.n_fans))

    m = compute_trial_metrics(
        t=t,
        pos=pos,
        vel=vel,
        quat=quat,
        omega=omega,
        pos_des=pos,
        q_des=quat,
        force_body_cmd=f_cmd,
        torque_body_cmd=tau_cmd,
        duties=duties,
        goal=pos[-1],
        ssot=ssot,
        esdf=esdf,
        obstacles=[],
        solve_times_ms=[10.0, 20.0, 30.0],
        plan_lags_ms=[20.0, 40.0, 60.0],
        replan_count=3,
    )
    assert m["plan_lag_mean_ms"] == pytest.approx(40.0)
    assert m["plan_lag_p95_ms"] == pytest.approx(58.0)
    assert m["plan_lag_max_ms"] == pytest.approx(60.0)


# ---------------------------------------------------------------------------
# F1-F9 regression & edge-case tests
# ---------------------------------------------------------------------------


def test_direct_force_ieee754_raw_idx_boundary(shared_env):
    """F3: (0.30 - 0.20) / 0.05 == 1.9999999999999996 must resolve to idx=2, not 1."""
    ssot, esdf = shared_env
    sc = build_scenario(ssot, pattern="a", level=4)
    planner = _FakeDirectPlanner(dt=0.05, horizon=20)
    adapter = _StubDirectForceAdapter(
        ssot,
        esdf,
        sc,
        planner,
        solve_period_s=0.20,
        stale_timeout_s=0.35,
        latency_override_ms=100.0,
    )
    snap = _dummy_snapshot()
    pos = sc.start.copy()
    vel = np.zeros(3)
    quat = np.array([0.0, 0.0, 0.0, 1.0])

    # Dispatch #1 at t=0.00 -> adopt at t=0.10 (t_start=0.00, idx=2)
    adapter.step(0.00, pos, vel, quat, snap)
    c10 = adapter.step(0.10, pos, vel, quat, snap)
    assert c10.replanned is True
    assert c10.acc_des[0] == pytest.approx(1.0)
    assert c10.acc_des[1] == pytest.approx(2.0)

    # Dispatch #2 at t=0.20 (t_start=0.20, t_ready=0.30)
    adapter.step(0.20, pos, vel, quat, snap)
    # Adopt #2 at t=0.30: elapsed = 0.30 - 0.20 = 0.09999999999999998 -> must be idx=2
    c30 = adapter.step(0.30, pos, vel, quat, snap)
    assert c30.replanned is True
    assert c30.acc_des[0] == pytest.approx(2.0)
    assert c30.acc_des[1] == pytest.approx(2.0)

    # Also verify 0.30 / 0.05 == 5.999999999999999 -> idx=6 at t=0.50 (elapsed=0.30)
    c50 = adapter.step(0.50, pos, vel, quat, snap)
    assert c50.acc_des[0] == pytest.approx(2.0)
    assert c50.acc_des[1] == pytest.approx(6.0)


def test_50hz_quantization_and_zero_latency_override(shared_env):
    """F9: 50 ms latency quantizes to 60 ms at 50 Hz; latency_override_ms=0.0 adopts immediately."""
    ssot, esdf = shared_env
    sc = build_scenario(ssot, pattern="a", level=4)
    snap = _dummy_snapshot()
    pos = sc.start.copy()
    vel = np.zeros(3)
    quat = np.array([0.0, 0.0, 0.0, 1.0])

    # 50 ms override on 50 Hz (20 ms) ticks -> ready at t=0.05 -> adopted at t=0.06 (60 ms)
    planner_q = _FakeDirectPlanner(dt=0.05, horizon=20)
    ad_q = _StubDirectForceAdapter(
        ssot, esdf, sc, planner_q, solve_period_s=0.20, latency_override_ms=50.0
    )
    for k in range(3):  # t = 0.00, 0.02, 0.04
        c = ad_q.step(k * 0.02, pos, vel, quat, snap)
        assert c.replanned is False
        assert c.plan_lag_ms is None
    c_06 = ad_q.step(0.06, pos, vel, quat, snap)
    assert c_06.replanned is True
    assert c_06.plan_lag_ms == pytest.approx(60.0)

    # 0.0 ms override with enable_compute_latency=True -> immediate sync adoption at t=0.00
    planner_0 = _FakeDirectPlanner(dt=0.05, horizon=20)
    ad_0 = _StubDirectForceAdapter(
        ssot, esdf, sc, planner_0, solve_period_s=0.20, latency_override_ms=0.0
    )
    c_00 = ad_0.step(0.00, pos, vel, quat, snap)
    assert c_00.replanned is True
    assert c_00.plan_lag_ms == pytest.approx(0.0)
    assert c_00.adopted_solve_time_ms is not None
    assert c_00.direct_force_world is not None


class _NonZeroTerminalTraj:
    """Trajectory with non-zero velocity and acceleration even at t == duration."""

    def __init__(self, duration: float = 0.40):
        self.duration = float(duration)

    def sample(self, tau: float):
        t_c = min(max(0.0, float(tau)), self.duration)
        p = np.array([1.0, t_c, 0.0], dtype=np.float64)
        v = np.array([0.0, 0.25, 0.0], dtype=np.float64)
        a = np.array([0.0, 0.10, -0.05], dtype=np.float64)
        return p, v, a


def test_replan_adapter_played_out_zeros_vel_and_acc(shared_env):
    """F1: On trajectory expiry (t_now - _plan_start_t >= dur), zero v_des and a_des."""
    ssot, esdf = shared_env
    sc = build_scenario(ssot, pattern="a", level=4)
    snap = _dummy_snapshot()
    pos = sc.start.copy()
    vel = np.zeros(3)
    quat = np.array([0.0, 0.0, 0.0, 1.0])

    class _ShortTrajPlanner:
        def __init__(self):
            self.calls = 0

        def plan(self, pos, vel, static_points, depth_points, *, active=None, t_active=0.0):
            self.calls += 1
            if self.calls == 1:
                return SimpleNamespace(
                    trajectory=_NonZeroTerminalTraj(duration=0.40),
                    waypoints=None,
                    reused=False,
                    replan_failure=False,
                )
            raise LocalPlanError("replan failed after expiry")

    ad = _StubReplanAdapter(
        ssot,
        esdf,
        sc,
        _ShortTrajPlanner(),
        replan_period_s=1.0,
        latency_override_ms=100.0,
    )
    ad.step(0.00, pos, vel, quat, snap)
    # Before expiry: t=0.20 (elapsed=0.20 < 0.40) -> non-zero v_des and a_des
    c_mid = ad.step(0.20, pos, vel, quat, snap)
    assert c_mid.replanned is True
    assert np.allclose(c_mid.pos_des, [1.0, 0.20, 0.0])
    assert np.allclose(c_mid.vel_des, [0.0, 0.25, 0.0])
    assert np.allclose(c_mid.acc_des, [0.0, 0.10, -0.05])

    # At/after expiry: t=0.40 and t=0.50 -> p_des clamped to dur=0.40, v_des=0, a_des=0
    for t_exp in (0.40, 0.50):
        c_exp = ad.step(t_exp, pos, vel, quat, snap)
        assert np.allclose(c_exp.pos_des, [1.0, 0.40, 0.0])
        assert np.allclose(c_exp.vel_des, 0.0)
        assert np.allclose(c_exp.acc_des, 0.0)


def test_replan_adapter_initial_reused_none_trajectory_guard(shared_env):
    """F6: Initial reused=True + trajectory=None must NOT be adopted as _active_plan."""
    ssot, esdf = shared_env
    sc = build_scenario(ssot, pattern="a", level=4)
    snap = _dummy_snapshot()
    pos = sc.start.copy()
    vel = np.zeros(3)
    quat = np.array([0.0, 0.0, 0.0, 1.0])

    # Call #1 returns reused=True, replan_failure=True, trajectory=None; Call #2 succeeds
    planner = _FakeReplanPlanner(fail_flag_calls={1})
    ad = _StubReplanAdapter(
        ssot, esdf, sc, planner, replan_period_s=0.50, latency_override_ms=100.0
    )
    ad.step(0.00, pos, vel, quat, snap)
    c10 = ad.step(0.10, pos, vel, quat, snap)
    assert c10.replan_failed is True
    assert c10.replanned is False
    assert c10.plan_lag_ms is None
    assert c10.adopted_solve_time_ms is None
    assert ad._active_plan is None
    assert np.allclose(c10.pos_des, sc.start)

    # Next period (t=0.50) dispatches call #2 -> adopted at t=0.60
    ad.step(0.50, pos, vel, quat, snap)
    c60 = ad.step(0.60, pos, vel, quat, snap)
    assert c60.replanned is True
    assert c60.replan_failed is False
    assert c60.plan_lag_ms == pytest.approx(100.0)
    assert c60.adopted_solve_time_ms is not None
    assert np.allclose(c60.pos_des, [2.0, 0.10, 0.0])


def test_rrt_star_initial_failure_cooldown_and_delayed_adoption(shared_env, monkeypatch):
    """F2: ReplanRrtStarAdapter respects _replan_period_s on initial failure (no 50 Hz spin) and delays adoption."""
    import eval.headless.adapters.replan as replan_mod

    ssot, esdf = shared_env
    sc = build_scenario(ssot, pattern="a", level=4)
    snap = _dummy_snapshot()
    pos = sc.start.copy()
    vel = np.zeros(3)
    quat = np.array([0.0, 0.0, 0.0, 1.0])

    calls: list[float] = []

    def _fake_plan_local_path(p_now, goal, grid, bounds, seed, cfg):
        calls.append(float(seed))
        if len(calls) == 1:
            raise RuntimeError("initial RRT* failure")
        return np.vstack([sc.start, sc.goal])

    monkeypatch.setattr(replan_mod, "_RRT_STAR_IMPORT_ERROR", None)
    monkeypatch.setattr(replan_mod, "RrtStarPlannerConfig", lambda: SimpleNamespace())
    monkeypatch.setattr(replan_mod, "plan_local_path", _fake_plan_local_path)
    monkeypatch.setattr(replan_mod, "path_is_free", lambda path, grid, bounds: True)
    monkeypatch.setattr(replan_mod, "tracking_point", lambda path, p, la: sc.goal.copy())

    ad = replan_mod.ReplanRrtStarAdapter(
        ssot, esdf, sc, enable_compute_latency=True, latency_override_ms=10.0
    )
    # t=0.00 dispatches call #1 (fails quickly, ready at 0.01)
    ad.step(0.00, pos, vel, quat, snap)
    # t=0.02..0.98: call #1 failure arrives at t=0.02; must NOT spin-loop before 1.0 s cooldown!
    failed_ticks = 0
    for k in range(1, 50):
        c = ad.step(k * 0.02, pos, vel, quat, snap)
        if c.replan_failed:
            failed_ticks += 1
        assert np.allclose(c.pos_des, sc.start)
        assert np.allclose(c.vel_des, 0.0)
    assert len(calls) == 1
    assert failed_ticks == 1

    # t=1.00: cooldown expired -> dispatches call #2 (succeeds, latency=10 ms -> adopted at t=1.02)
    c100 = ad.step(1.00, pos, vel, quat, snap)
    assert len(calls) == 2
    assert c100.replanned is False
    c102 = ad.step(1.02, pos, vel, quat, snap)
    assert c102.replanned is True
    assert c102.plan_lag_ms == pytest.approx(20.0)
    assert c102.adopted_solve_time_ms is not None
    assert np.allclose(c102.pos_des, sc.goal)


def test_adopted_solve_vs_plan_lag_population_consistency(shared_env):
    """F4: adopted_solve_time_ms is emitted iff plan_lag_ms is emitted (excluding reused=True checks)."""
    ssot, esdf = shared_env
    sc = build_scenario(ssot, pattern="a", level=4)
    snap = _dummy_snapshot()
    pos = sc.start.copy()
    vel = np.zeros(3)
    quat = np.array([0.0, 0.0, 0.0, 1.0])

    class _MixedReusePlanner:
        def __init__(self):
            self.calls = 0

        def plan(self, pos, vel, static_points, depth_points, *, active=None, t_active=0.0):
            self.calls += 1
            if self.calls in (1, 3):
                return SimpleNamespace(
                    trajectory=_FakeTraj(plan_id=self.calls, duration=5.0),
                    waypoints=None,
                    reused=False,
                    replan_failure=False,
                )
            # Call #2: fast reused=True check
            return SimpleNamespace(
                trajectory=active.trajectory,
                waypoints=None,
                reused=True,
                replan_failure=False,
            )

    ad = _StubReplanAdapter(
        ssot,
        esdf,
        sc,
        _MixedReusePlanner(),
        replan_period_s=0.50,
        latency_override_ms=100.0,
    )
    all_solves = []
    adopted_solves = []
    plan_lags = []
    for k in range(65):  # t = 0.00 .. 1.28
        cmd = ad.step(k * 0.02, pos, vel, quat, snap)
        if cmd.solve_time_ms > 0.0:
            all_solves.append(cmd.solve_time_ms)
        if cmd.adopted_solve_time_ms is not None:
            adopted_solves.append(cmd.adopted_solve_time_ms)
        if cmd.plan_lag_ms is not None:
            plan_lags.append(cmd.plan_lag_ms)
        assert (cmd.adopted_solve_time_ms is not None) == (cmd.plan_lag_ms is not None)

    assert len(all_solves) == 3
    assert len(adopted_solves) == 2
    assert len(plan_lags) == 2

    # Verify compute_trial_metrics reports adopted_solve_* alongside backward-compatible solve_*
    n = 5
    t = np.linspace(0.0, 0.08, n)
    p_arr = np.tile(sc.start, (n, 1))
    m = compute_trial_metrics(
        t=t,
        pos=p_arr,
        vel=np.zeros((n, 3)),
        quat=np.tile(quat, (n, 1)),
        omega=np.zeros((n, 3)),
        pos_des=p_arr,
        q_des=np.tile(quat, (n, 1)),
        force_body_cmd=np.zeros((n, 3)),
        torque_body_cmd=np.zeros((n, 3)),
        duties=np.zeros((n, ssot.n_fans)),
        goal=sc.start,
        ssot=ssot,
        esdf=esdf,
        obstacles=[],
        solve_times_ms=[2.0, 2.0, 120.0],
        adopted_solve_times_ms=[120.0, 125.0],
        plan_lags_ms=[140.0, 140.0],
        replan_count=2,
    )
    assert m["solve_mean_ms"] == pytest.approx((2.0 + 2.0 + 120.0) / 3.0)
    assert m["adopted_solve_mean_ms"] == pytest.approx(122.5)
    assert m["adopted_solve_p95_ms"] == pytest.approx(np.percentile([120.0, 125.0], 95))
    assert m["adopted_solve_max_ms"] == pytest.approx(125.0)
    assert m["plan_lag_p95_ms"] == pytest.approx(140.0)


def test_trial_id_suffixing_cli_validation_and_error_fallback():
    """F5 & F7: TrialSpec.trial_id suffixes, CLI validation, and local.py error fallback metadata."""
    from eval.headless.executors.common import TrialSpec
    from eval.headless.executors.local import _make_error_metrics
    from eval.headless.run_benchmark import _parse_args

    # Default (no overrides) preserves exact legacy trial_id
    s_default = TrialSpec(method="direct_dial_mpc", pattern="a", level=4, seed=0)
    assert s_default.trial_id == "direct_dial_mpc__pat_a__L4__s0"

    s_sfc = TrialSpec(method="replan_gcopter", pattern="a", level=4, seed=0, sfc_backend="firi")
    assert s_sfc.trial_id == "replan_gcopter__pat_a__L4__s0__sfc_firi"

    # Explicit overrides append distinct compact suffixes
    s_on = TrialSpec(
        method="direct_dial_mpc",
        pattern="a",
        level=4,
        seed=0,
        enable_compute_latency=True,
        max_vel_mps=0.24,
    )
    s_off = TrialSpec(
        method="direct_dial_mpc",
        pattern="a",
        level=4,
        seed=0,
        enable_compute_latency=False,
        max_vel_mps=0.24,
    )
    s_ov = TrialSpec(
        method="direct_dial_mpc",
        pattern="a",
        level=4,
        seed=0,
        enable_compute_latency=True,
        latency_override_ms=50.0,
    )
    assert s_on.trial_id == "direct_dial_mpc__pat_a__L4__s0__lat_on__vmax_0.24"
    assert s_off.trial_id == "direct_dial_mpc__pat_a__L4__s0__lat_off__vmax_0.24"
    assert s_ov.trial_id == "direct_dial_mpc__pat_a__L4__s0__lat_on__lat_50ms"
    assert len({s_default.trial_id, s_on.trial_id, s_off.trial_id, s_ov.trial_id}) == 4

    # CLI validation rejects invalid --max-vel and --latency-override-ms
    with pytest.raises(SystemExit):
        _parse_args(["--method", "direct_dial_mpc", "--max-vel", "0"])
    with pytest.raises(SystemExit):
        _parse_args(["--method", "direct_dial_mpc", "--max-vel", "-0.2"])
    with pytest.raises(SystemExit):
        _parse_args(["--method", "direct_dial_mpc", "--latency-override-ms", "-5.0"])

    # Valid edge values pass
    parsed = _parse_args(
        ["--method", "direct_dial_mpc", "--max-vel", "0.24", "--latency-override-ms", "0.0"]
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


def test_latched_hover_position_under_measurement_noise(shared_env, monkeypatch):
    """F8: Initial hover target is latched on the first hover tick and ignores subsequent measurement noise."""
    import eval.headless.adapters.replan as replan_mod

    ssot, esdf = shared_env
    sc = build_scenario(ssot, pattern="a", level=4)
    snap = _dummy_snapshot()
    vel = np.zeros(3)
    quat = np.array([0.0, 0.0, 0.0, 1.0])

    monkeypatch.setattr(replan_mod, "_RRT_STAR_IMPORT_ERROR", None)
    monkeypatch.setattr(replan_mod, "RrtStarPlannerConfig", lambda: SimpleNamespace())
    monkeypatch.setattr(
        replan_mod, "plan_local_path", lambda *a, **kw: np.vstack([sc.start, sc.goal])
    )

    ad_df = _StubDirectForceAdapter(
        ssot, esdf, sc, _FakeDirectPlanner(), solve_period_s=0.10, latency_override_ms=200.0
    )
    ad_rp = _StubReplanAdapter(
        ssot, esdf, sc, _FakeReplanPlanner(), replan_period_s=0.50, latency_override_ms=200.0
    )
    ad_rrt = replan_mod.ReplanRrtStarAdapter(
        ssot, esdf, sc, enable_compute_latency=True, latency_override_ms=200.0
    )

    noisy_positions = [
        sc.start + np.array([0.015, -0.020, 0.010]),
        sc.start + np.array([-0.030, 0.025, -0.012]),
        sc.start + np.array([0.040, 0.018, 0.022]),
    ]
    first_pos = noisy_positions[0]
    for k, p_noisy in enumerate(noisy_positions):
        t = k * 0.02
        c_df = ad_df.step(t, p_noisy, vel, quat, snap)
        c_rp = ad_rp.step(t, p_noisy, vel, quat, snap)
        c_rrt = ad_rrt.step(t, p_noisy, vel, quat, snap)
        assert np.allclose(c_df.pos_des, first_pos)
        assert np.allclose(c_rp.pos_des, first_pos)
        assert np.allclose(c_rrt.pos_des, first_pos)


def test_latency_source_and_env_metadata_in_metrics_json(shared_env, tmp_path):
    """H-1 (B-4): metrics.json records latency_source (disabled/override/wall_clock) and non-PII env metadata."""
    import json
    import os

    from eval.headless.core.runner import resolve_latency_source, run_trial
    from eval.headless.executors.common import TrialSpec
    from eval.headless.executors.local import _make_error_metrics
    from eval.headless.run_benchmark import build_summary_payload

    # Direct unit check of resolve_latency_source
    assert resolve_latency_source(False, None) == "disabled"
    assert resolve_latency_source(False, 50.0) == "disabled"
    assert resolve_latency_source(True, 50.0) == "override"
    assert resolve_latency_source(True, 0.0) == "override"
    assert resolve_latency_source(True, None) == "wall_clock"

    ssot, esdf = shared_env
    cases = [
        ("disabled", False, None, "disabled", None, None),
        ("disabled_with_ov", False, 40.0, "disabled", 40.0, 2),
        ("override", True, 50.0, "override", 50.0, 1),
        ("wall_clock", True, None, "wall_clock", None, 4),
    ]
    pii_keys = {"hostname", "host", "username", "user", "node", "fqdn"}

    for name, enable_lat, override_ms, exp_source, exp_ov, workers in cases:
        sc = build_scenario(
            ssot,
            pattern="none",
            level=4,
            max_time_s=0.06,
            seed=0,
            enable_compute_latency=enable_lat,
        )
        out_dir = tmp_path / name
        m = run_trial(
            "static_min_snap",
            sc,
            ssot,
            esdf,
            out_dir=out_dir,
            save_trajectory=False,
            latency_override_ms=override_ms,
            eval_workers=workers,
        )
        saved = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
        for rec in (m, saved):
            assert rec["enable_compute_latency"] is enable_lat
            assert rec["latency_source"] == exp_source
            if exp_ov is None:
                assert rec["latency_override_ms"] is None
            else:
                assert rec["latency_override_ms"] == pytest.approx(exp_ov)
            assert rec["eval_workers"] == workers
            assert rec["host_cpu_count"] == os.cpu_count()
            assert pii_keys.isdisjoint(rec.keys())

    # Error fallback and summary payload also preserve metadata without PII
    spec_wc = TrialSpec(method="direct_dial_mpc", pattern="a", level=4, seed=0)
    err_wc = _make_error_metrics(spec_wc, "boom", eval_workers=3)
    assert err_wc["latency_source"] == "wall_clock"
    assert err_wc["latency_override_ms"] is None
    assert err_wc["eval_workers"] == 3
    assert err_wc["host_cpu_count"] == os.cpu_count()
    assert pii_keys.isdisjoint(err_wc.keys())

    spec_off = TrialSpec(
        method="direct_dial_mpc",
        pattern="a",
        level=4,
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
