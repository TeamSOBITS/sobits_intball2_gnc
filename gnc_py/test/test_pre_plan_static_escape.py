"""PR-6 verification tests: Phase 0 deprecation, unified StaticEscapeEngine,
RecoverySupervisor, owner-based TtlLease, close() idempotency, and 3-axis time separation.
"""

import importlib.util
import inspect
import numpy as np
import pytest

from sobits_intball2_gnc.guidance.safety import (
    FreezeTimeoutReason,
    GatekeeperState,
    RecoverySupervisor,
    ReplanFailureReason,
    SafetyGatekeeper,
    StaticEscapeEngine,
)
from sobits_intball2_gnc.guidance.safety.types import GatekeeperDecision
from sobits_intball2_gnc.guidance.search.obstacle_map import ObstacleMap
from sobits_intball2_gnc.guidance.search.obstacle_types import TtlLease
from sobits_intball2_gnc.guidance.trajectory_tracking.replan_trajectory_tracker import (
    ReplanTrajectoryTracker,
)


class _PlaneEsdf:
    def __init__(self, axis=0, wall_coord=-0.10, normal_sign=1.0):
        self._axis = int(axis)
        self._wall = float(wall_coord)
        self._sign = float(normal_sign)

    def distance(self, pt):
        return (float(pt[self._axis]) - self._wall) * self._sign


class _MockGrid:
    def __init__(self, resolution=0.05, static_inflation=0.16, static_occ_fn=None):
        self.resolution = float(resolution)
        self.static_inflation = float(static_inflation)
        self._static_occ_fn = static_occ_fn or (lambda _pt: False)

    def static_occupied(self, pt):
        return bool(self._static_occ_fn(pt))

    def depth_layer_enabled(self):
        return False

    def depth_state(self, _pt):
        return 0

    def depth_last_seen_s(self, _pt):
        return 0.0

    def depth_update_count(self):
        return 0


class _MockMap:
    def __init__(self, static_esdf=None, grid=None, uses_depth=False):
        self.static_esdf = static_esdf
        self.static_points = np.zeros((0, 3), dtype=float)
        self.grid = grid
        self.uses_depth = bool(uses_depth)
        self.last_depth_stamp = 0.0
        self.clear_epoch = 0
        self.depth_obs_seq = 0
        self._last_clear_obs_seq = 0
        self._leases = set()

    def depth_occupied_cells(self):
        return np.zeros((0, 3), dtype=float)

    def depth_source_frame_count(self):
        return 0

    def acquire_depth_ttl_lease(self, owner, now_s=None):
        owner = str(owner)
        existed = owner in self._leases
        self._leases.add(owner)
        return not existed

    def release_depth_ttl_lease(self, owner, now_s=None, refresh_timestamps=True):
        owner = str(owner)
        if owner in self._leases:
            self._leases.remove(owner)
            return True
        return False

    def has_depth_ttl_lease(self, owner):
        return str(owner) in self._leases

    def active_depth_ttl_leases(self):
        return frozenset(self._leases)

    def has_fresh_observations_since(self, epoch, min_obs_delta=1):
        if int(epoch) != int(self.clear_epoch):
            return False
        return (int(self.depth_obs_seq) - int(self._last_clear_obs_seq)) >= int(min_obs_delta)


class _DummyPlanner:
    def __init__(self, fail=False):
        self.fail = fail
        self.calls = 0

    def plan(self, *args, **kwargs):
        self.calls += 1
        if self.fail:
            from sobits_intball2_gnc.guidance.planners.common.local_plan import LocalPlanError

            raise LocalPlanError("simulated initial failure")
        from types import SimpleNamespace

        traj = SimpleNamespace(
            duration=2.0,
            sample=lambda _s: (np.zeros(3), np.zeros(3), np.zeros(3)),
            sample_quat=lambda _s: np.array([0.0, 0.0, 0.0, 1.0]),
        )
        return SimpleNamespace(
            duration=2.0,
            trajectory=traj,
            sample=traj.sample,
            sample_quat=traj.sample_quat,
            info={"solve_s": 0.01, "ts_wt": 0.0},
            replan_failure=False,
            reused=False,
        )


class _CountingGK:
    def __init__(self, state=GatekeeperState.NOMINAL):
        self.state = state
        self.calls = []
        self.reset_calls = 0

    def reset(self):
        self.reset_calls += 1

    def is_monitor_due(self, _t, replan_failed=False):
        return True

    def evaluate(self, **kwargs):
        self.calls.append(kwargs)
        return GatekeeperDecision(
            state=self.state,
            reason="mock",
        )


def test_phase0_pre_plan_static_escape_module_removed():
    """Phase 0 physical escape driver module must be abolished."""
    spec = importlib.util.find_spec(
        "sobits_intball2_gnc.guidance.executor.pre_plan_static_escape"
    )
    assert spec is None


def test_gatekeeper_unidirectional_and_allow_retreat_removed():
    """SafetyGatekeeper must not accept allow_retreat_on_replan_failed."""
    sig = inspect.signature(SafetyGatekeeper.evaluate)
    assert "allow_retreat_on_replan_failed" not in sig.parameters


def test_active_none_keeps_total_duration_inf():
    """While _active is None during unified escape, total_duration is inf (no false STATUS_SUCCESS)."""
    pos = np.array([0.02, 0.0, 0.0])
    q0 = np.array([0.0, 0.0, 0.0, 1.0])
    grid = _MockGrid(static_occ_fn=lambda pt: float(pt[0]) < 0.06)
    omap = _MockMap(static_esdf=_PlaneEsdf(axis=0, wall_coord=-0.10, normal_sign=1.0), grid=grid)
    gk = _CountingGK()

    tracker = ReplanTrajectoryTracker(
        p0=pos,
        p_target=np.array([2.0, 0.0, 0.0]),
        pose_fn=lambda: (pos.copy(), q0.copy(), 1.0),
        tf_fresh_fn=lambda _s: True,
        q0=q0,
        planner=_DummyPlanner(fail=True),
        obstacle_map=omap,
        replan_period=1.0,
        async_replan=False,
        safety_gatekeeper=gk,
        static_escape_enabled=True,
    )
    assert tracker._active is None
    assert tracker.total_duration == float("inf")


def test_static_escape_look_to_push_single_gk_call_per_tick():
    """Transitioning LOOK -> PUSH inside _step_static_escape must call GK only once per tick."""
    class _DepthFreeGrid(_MockGrid):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._upd = 0
            self._state = 1  # unknown on tick 1 so FSM enters LOOK

        def depth_layer_enabled(self):
            return True

        def depth_state(self, _pt):
            return self._state

        def depth_last_seen_s(self, _pt):
            return 2.0 if self._state == 0 else 1.0

        def depth_update_count(self):
            return self._upd

    pos = np.array([0.02, 0.0, 0.0])
    # Point camera (+X) along escape normal (+X) so LOOK transitions to PUSH once new depth arrives.
    q0 = np.array([0.0, 0.0, 0.0, 1.0])
    grid = _DepthFreeGrid(static_occ_fn=lambda pt: float(pt[0]) < 0.06)
    omap = _MockMap(static_esdf=_PlaneEsdf(axis=0, wall_coord=-0.10, normal_sign=1.0), grid=grid, uses_depth=True)
    gk = _CountingGK()

    tracker = ReplanTrajectoryTracker(
        p0=pos,
        p_target=np.array([2.0, 0.0, 0.0]),
        pose_fn=lambda: (pos.copy(), q0.copy(), 1.0),
        tf_fresh_fn=lambda _s: True,
        q0=q0,
        planner=_DummyPlanner(fail=True),
        obstacle_map=omap,
        replan_period=1.0,
        async_replan=False,
        safety_gatekeeper=gk,
        static_escape_enabled=True,
    )
    assert tracker._static_escape.is_triggered(pos)
    # Tick 1: enters LOOK (unknown depth) and captures initial depth observation token.
    out1 = tracker._step_static_escape(0.1, 0.1, (pos, q0, 1.0), gk_enabled=True, gk_non_nominal=False)
    assert out1 is not None
    assert tracker.static_escape_state == "LOOK"

    # Tick 2: deliver a new KNOWN_FREE depth observation token so LOOK transitions to PUSH in this tick.
    grid._state = 0
    omap.last_depth_stamp = 2.0
    grid._upd = 1
    gk.calls.clear()
    out2 = tracker._step_static_escape(0.2, 0.1, (pos, q0, 2.0), gk_enabled=True, gk_non_nominal=False)
    assert out2 is not None
    assert tracker.static_escape_state == "PUSH"
    assert len(gk.calls) == 1, f"Expected single GK call on LOOK->PUSH tick, got {len(gk.calls)}"


def test_recovery_supervisor_protects_all_non_nominal_states_and_separates_reasons():
    """RecoverySupervisor protects BACKUP_STOP/EMERGENCY_BRAKE/SAFE_HOLD and separates reason enums."""
    for st in (
        GatekeeperState.BACKUP_STOP,
        GatekeeperState.EMERGENCY_BRAKE,
        GatekeeperState.SAFE_HOLD,
    ):
        assert RecoverySupervisor.is_non_nominal_protected(st) is True
    assert RecoverySupervisor.is_non_nominal_protected(GatekeeperState.NOMINAL) is False
    assert RecoverySupervisor.is_non_nominal_protected(GatekeeperState.ABORT) is False

    esc = StaticEscapeEngine(
        obstacle_map=_MockMap(),
        goal=np.array([2.0, 0.0, 0.0]),
        forward_axis=np.array([1.0, 0.0, 0.0]),
    )
    sup = RecoverySupervisor(static_escape=esc)
    sup.record_replan_failure(ReplanFailureReason.SOLVE_OVERRUN)
    sup.record_freeze_timeout(FreezeTimeoutReason.FOV_HOLD_TIMEOUT)
    assert sup.replan_failure_reason == ReplanFailureReason.SOLVE_OVERRUN
    assert sup.freeze_timeout_reason == FreezeTimeoutReason.FOV_HOLD_TIMEOUT
    sup.clear_replan_failure()
    assert sup.replan_failure_reason == ReplanFailureReason.NONE
    assert sup.freeze_timeout_reason == FreezeTimeoutReason.FOV_HOLD_TIMEOUT
    sup.reset()
    assert sup.replan_failure_reason == ReplanFailureReason.NONE
    assert sup.freeze_timeout_reason == FreezeTimeoutReason.NONE


def _make_real_depth_map():
    import os

    map_file = os.path.join(os.path.dirname(__file__), "..", "maps", "jem_octomap.bt")
    return ObstacleMap(
        0.1,
        0.2,
        map_file=map_file,
        depth_params=dict(
            p_hit=0.65,
            p_miss=0.35,
            p_min=0.12,
            p_max=0.90,
            p_occ=0.80,
            min_range=0.25,
            max_range=3.0,
            skip_pixel=1,
        ),
    )


def _integrate_empty_depth(omap, stamp: float) -> None:
    r_opt = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    origin = np.array([10.95, -8.0, 4.9])
    frame = np.full((41, 41), np.inf, np.float32)
    omap.integrate_depth(frame, 20.0, 20.0, 20.0, 20.0, r_opt, origin, stamp=float(stamp))


def test_recovery_supervisor_five_stage_ttl_release_sequence():
    """Verify 5-stage depth-TTL release progression on real ObstacleMap."""
    omap = _make_real_depth_map()
    # Pre-stale cumulative observation: must NOT satisfy Stage 4 on the same tick after recovery.
    _integrate_empty_depth(omap, stamp=1.0)
    assert omap.depth_obs_seq == 1
    assert omap.clear_epoch == 0

    esc = StaticEscapeEngine(
        obstacle_map=omap,
        goal=np.array([2.0, 0.0, 0.0]),
        forward_axis=np.array([1.0, 0.0, 0.0]),
    )
    sup = RecoverySupervisor(static_escape=esc, stop_speed_tol_mps=0.02)

    # Stage 1: stale detected while moving -> acquire lease, stage 1
    sup.on_sensor_stale_tick(
        acquire_lease_fn=omap.acquire_depth_ttl_lease,
        v_meas_vec=np.array([0.1, 0.0, 0.0]),
        v_meas_stale=False,
    )
    assert sup.sensor_stale_stage == 1
    assert omap.has_depth_ttl_lease("sensor_stale")

    # Stage 2: vehicle stopped -> stage 2
    sup.on_sensor_stale_tick(
        acquire_lease_fn=omap.acquire_depth_ttl_lease,
        v_meas_vec=np.array([0.005, 0.0, 0.0]),
        v_meas_stale=False,
    )
    assert sup.sensor_stale_stage == 2

    # Stage 3: sensor recovered without reset_depth_layer() -> captures clear_epoch & depth_obs_seq
    sup.on_sensor_recovered(release_lease_fn=omap.release_depth_ttl_lease, obstacle_map=omap)
    assert sup.sensor_stale_stage == 3
    assert sup.sensor_stale_clear_epoch == 0
    assert sup.sensor_stale_obs_seq == 1
    assert not omap.has_depth_ttl_lease("sensor_stale")

    # Stage 4 (a): pre-stale cumulative obs must NOT immediately return True on same tick.
    assert sup.check_epoch_reobserved(omap) is False
    assert sup.sensor_stale_stage == 3

    # Integrating a new post-recovery frame advances stage 3 -> 4.
    _integrate_empty_depth(omap, stamp=2.0)
    assert omap.depth_obs_seq == 2
    assert sup.check_epoch_reobserved(omap) is True
    assert sup.sensor_stale_stage == 4

    # Stage 5: forward replan adopted resets sequence
    sup.on_forward_replan_adopted()
    assert sup.sensor_stale_stage == 0
    assert sup.sensor_stale_clear_epoch is None
    assert sup.sensor_stale_obs_seq is None


def test_recovery_supervisor_stage3_handles_mid_recovery_depth_reset():
    """Calling reset_depth_layer() during Stage 3 must re-anchor and not permanently lock."""
    omap = _make_real_depth_map()
    _integrate_empty_depth(omap, stamp=1.0)
    esc = StaticEscapeEngine(
        obstacle_map=omap,
        goal=np.array([2.0, 0.0, 0.0]),
        forward_axis=np.array([1.0, 0.0, 0.0]),
    )
    sup = RecoverySupervisor(static_escape=esc, stop_speed_tol_mps=0.02)

    sup.on_sensor_stale_tick(
        acquire_lease_fn=omap.acquire_depth_ttl_lease,
        v_meas_vec=np.array([0.0, 0.0, 0.0]),
        v_meas_stale=False,
    )
    sup.on_sensor_recovered(release_lease_fn=omap.release_depth_ttl_lease, obstacle_map=omap)
    assert sup.sensor_stale_stage == 3
    assert sup.sensor_stale_clear_epoch == 0

    # Reset happens while waiting in Stage 3.
    res = omap.reset_depth_layer(reason="test_mid_stage3")
    assert res.clear_epoch == 1
    assert sup.check_epoch_reobserved(omap) is False
    assert sup.sensor_stale_stage == 3
    assert sup.sensor_stale_clear_epoch == 1

    # Fresh depth frame under the new epoch unlocks Stage 4 cleanly.
    _integrate_empty_depth(omap, stamp=3.0)
    assert sup.check_epoch_reobserved(omap) is True
    assert sup.sensor_stale_stage == 4


def test_obstacle_map_ttl_lease_owner_isolation_and_idempotency():
    """Owner-based TtlLease handles on real ObstacleMap must be idempotent,
    isolate owners and sibling handles, and stay consistent with direct acquire/release."""
    omap = _make_real_depth_map()
    lease_a1 = TtlLease(omap, "owner_a")
    lease_a2 = TtlLease(omap, "owner_a")
    lease_b = TtlLease(omap, "owner_b")

    # Owner & handle idempotency
    assert lease_a1.acquire() is True
    assert lease_a1.acquire() is False
    assert lease_a1.active is True
    assert lease_a2.active is False

    # Sibling handle for same owner does not interfere with lease_a1
    assert lease_a2.acquire() is True
    assert lease_a2.active is True
    assert lease_b.acquire() is True
    assert omap.active_depth_ttl_leases() == frozenset({"owner_a", "owner_b"})

    assert lease_a1.release() is True
    assert lease_a1.release() is False
    assert lease_a1.active is False
    assert lease_a2.active is True
    assert omap.has_depth_ttl_lease("owner_a") is True
    assert lease_b.active is True

    # Direct release_depth_ttl_lease(owner) invalidates handle state immediately & allows re-acquire
    assert omap.release_depth_ttl_lease("owner_a") is True
    assert lease_a2.active is False
    assert omap.has_depth_ttl_lease("owner_a") is False
    assert lease_a2.release() is False
    assert lease_a2.acquire() is True
    assert lease_a2.active is True

    assert lease_a2.release() is True
    assert lease_b.release() is True
    assert omap.active_depth_ttl_leases() == frozenset()

    # Mixed direct acquire + TtlLease on same owner must NOT drop direct lease on handle release.
    lease_mix = TtlLease(omap, "shared_owner")
    assert omap.acquire_depth_ttl_lease("shared_owner") is True
    assert omap.acquire_depth_ttl_lease("shared_owner") is False
    assert lease_mix.acquire() is True
    assert lease_mix.release() is True
    assert omap.has_depth_ttl_lease("shared_owner") is True
    assert omap.active_depth_ttl_leases() == frozenset({"shared_owner"})
    assert omap.release_depth_ttl_lease("shared_owner") is True
    assert omap.active_depth_ttl_leases() == frozenset()


def test_sensor_stale_does_not_advance_stage_with_stale_velocity_and_wires_stage4():
    """Real ObstacleMap end-to-end B3 checks:
    1. Stale vel_est must not advance stage 1 -> 2.
    2. Recovering freshness while moving (Stage 1) must keep 'sensor_stale' TTL lease held until Stage 2 stop.
    3. Pre-stale cumulative depth observations must not satisfy Stage 4 on the same tick.
    4. While in Stage 3, Stage 7 forward replanning and _adopt() are blocked until new depth arrives.
    """
    class _VelEst:
        def __init__(self, vel, stale):
            self.vel = np.asarray(vel, dtype=float)
            self._stale = bool(stale)

        def is_stale(self, _now_stamp, timeout=None):
            return self._stale

    pos = np.array([0.0, 0.0, 0.0])
    q0 = np.array([0.0, 0.0, 0.0, 1.0])
    omap = _make_real_depth_map()
    _integrate_empty_depth(omap, stamp=1.0)
    assert omap.depth_obs_seq == 1
    sensor_fresh = {"ok": False}
    omap.sensor_fresh_fn = lambda: sensor_fresh["ok"]
    vel_state = {"est": _VelEst([0.0, 0.0, 0.0], stale=True)}
    planner = _DummyPlanner(fail=False)

    tracker = ReplanTrajectoryTracker(
        p0=pos,
        p_target=np.array([2.0, 0.0, 0.0]),
        pose_fn=lambda: (pos.copy(), q0.copy(), 1.0),
        tf_fresh_fn=lambda _s: True,
        q0=q0,
        planner=planner,
        obstacle_map=omap,
        replan_period=0.05,
        async_replan=False,
        safety_gatekeeper=None,
        velocity_fn=lambda: vel_state["est"],
    )
    init_calls = planner.calls

    # Stale velocity estimate (even with norm 0) must stay at stage 1, NOT stage 2.
    tracker.sample(0.0)
    assert tracker._recovery_supervisor.sensor_stale_stage == 1
    assert omap.has_depth_ttl_lease("sensor_stale")

    # Sensor freshness recovers while still moving -> TTL lease MUST remain held (no drop before Stage 2).
    sensor_fresh["ok"] = True
    vel_state["est"] = _VelEst([0.10, 0.0, 0.0], stale=False)
    tracker.sample(0.1)
    assert tracker._recovery_supervisor.sensor_stale_stage == 1
    assert omap.has_depth_ttl_lease("sensor_stale")
    assert planner.calls == init_calls

    # Once stopped, advances Stage 1 -> 2 -> 3, releases lease, and blocks on pre-stale obs_seq=1.
    vel_state["est"] = _VelEst([0.005, 0.0, 0.0], stale=False)
    tracker.sample(0.2)
    assert tracker._recovery_supervisor.sensor_stale_stage == 3
    assert tracker._recovery_supervisor.sensor_stale_clear_epoch == 0
    assert tracker._recovery_supervisor.sensor_stale_obs_seq == 1
    assert not omap.has_depth_ttl_lease("sensor_stale")

    # Stage 3 blocks Stage 7 forward replanning and direct _adopt().
    tracker.sample(0.3)
    assert tracker._recovery_supervisor.sensor_stale_stage == 3
    assert planner.calls == init_calls
    prev_active = tracker._active
    direct_plan = planner.plan()
    calls_after_direct = planner.calls
    tracker._adopt(direct_plan, 0.3, 0.0, "test")
    assert tracker._active is prev_active
    assert tracker._recovery_supervisor.sensor_stale_stage == 3

    # Once a new depth frame is integrated, sample() advances Stage 3 -> 4 and allows replanning (Stage 5).
    _integrate_empty_depth(omap, stamp=2.0)
    tracker.sample(0.4)
    assert planner.calls == calls_after_direct + 1
    assert tracker._recovery_supervisor.sensor_stale_stage == 0


def test_tf_stale_abort_timeout_and_close_idempotency():
    """TF staleness exceeding tf_abort_timeout_s triggers explicit ABORT; close() is idempotent."""
    pos = np.array([0.0, 0.0, 0.0])
    q0 = np.array([0.0, 0.0, 0.0, 1.0])
    omap = _MockMap(static_esdf=_PlaneEsdf(axis=0, wall_coord=-2.0, normal_sign=1.0), grid=_MockGrid())
    gk = _CountingGK()

    tracker = ReplanTrajectoryTracker(
        p0=pos,
        p_target=np.array([2.0, 0.0, 0.0]),
        pose_fn=lambda: (pos.copy(), q0.copy(), 1.0),
        tf_fresh_fn=lambda _s: False,
        q0=q0,
        planner=_DummyPlanner(fail=False),
        obstacle_map=omap,
        replan_period=1.0,
        async_replan=False,
        safety_gatekeeper=gk,
        tf_abort_timeout_s=0.5,
    )
    tracker.sample(0.0)
    assert tracker.failed is None
    tracker.sample(0.6)
    assert tracker.failed is not None
    assert "tf_stale_timeout" in tracker.failed

    # close() idempotency and generation token discard
    g0 = tracker._goal_gen
    r0 = tracker._recovery_gen
    tracker.close()
    assert tracker._goal_gen == g0 + 1
    assert tracker._recovery_gen == r0 + 1
    tracker.close()
    assert tracker._goal_gen == g0 + 1
    assert tracker._recovery_gen == r0 + 1
