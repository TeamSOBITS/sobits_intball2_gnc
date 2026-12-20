"""Regression tests for Gap 1 (Pillar 3 SAFE_HOLD->ABORT, wall-creep, ABORT braking)
and Gap 2 (Pillar 5 GCOPTER allow_uninflated_start_escape prefix check).
"""

import threading
from types import SimpleNamespace
import numpy as np
from scipy.spatial import cKDTree

from sobits_intball2_gnc.guidance.executor.guidance_executor import STATUS_ABORTED
from sobits_intball2_gnc.guidance.safety import (
    EscalationLevel,
    GatekeeperState,
    SafetyGatekeeper,
    SafetyGatekeeperConfig,
)
from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_local_planner import (
    GcopterLocalPlanner,
    GcopterConfig,
)


class _LinearTraj:
    def __init__(self, p0, p1, duration: float = 4.0):
        self._p0 = np.asarray(p0, dtype=float).reshape(3)
        self._p1 = np.asarray(p1, dtype=float).reshape(3)
        self.duration = float(duration)

    def sample(self, t: float):
        u = float(np.clip(t / max(self.duration, 1e-9), 0.0, 1.0))
        pos = self._p0 + (self._p1 - self._p0) * u
        vel = (self._p1 - self._p0) / max(self.duration, 1e-9)
        return pos, vel, np.zeros(3)


def _make_stub_gcopter(cfg: GcopterConfig | None = None, resolution: float = 0.05):
    planner = GcopterLocalPlanner.__new__(GcopterLocalPlanner)
    planner.config = cfg or GcopterConfig()
    planner._solve_grid = SimpleNamespace(resolution=float(resolution))
    planner._guide = SimpleNamespace(grid=planner._solve_grid)
    planner.depth_inflation = 0.25
    return planner


def test_progress_stalled_safe_hold_converges_to_abort_despite_clear_for_resume():
    cfg = SafetyGatekeeperConfig(
        enabled=True,
        monitor_rate_hz=10.0,
        safe_hold_resume_m=0.145,
        human_hard_floor_m=0.09,
        backup_stop_resume_s=0.5,
        safe_hold_max_duration_s=10.0,
        progress_check_enabled=True,
        progress_window_s=2.0,
        progress_min_net_dist_m=0.05,
        max_retreat_attempts=0,
    )
    gk = SafetyGatekeeper(cfg)
    pos = np.array([0.0, 0.0, 0.0])
    goal = np.array([2.0, 0.0, 0.0])
    hold_traj = _LinearTraj(pos, pos, duration=5.0)
    empty = np.empty((0, 3))

    gk.evaluate(0.0, pos, np.zeros(3), active_trajectory=hold_traj, depth_points=empty, goal_pos=goal)
    d_enter = gk.evaluate(
        2.5, pos, np.zeros(3), active_trajectory=hold_traj, depth_points=empty, goal_pos=goal
    )
    assert d_enter.state == GatekeeperState.SAFE_HOLD
    assert d_enter.reason == "progress_stalled_safe_hold"

    for t in (3.0, 4.0, 6.0, 10.0):
        d = gk.evaluate(
            t, pos, np.zeros(3), active_trajectory=hold_traj, depth_points=empty, goal_pos=goal
        )
        assert d.state == GatekeeperState.SAFE_HOLD, f"Unexpectedly left SAFE_HOLD at t={t}: {d.reason}"
        assert d.escalation_level == EscalationLevel.SAFE_HOLD

    d_abort = gk.evaluate(
        12.6, pos, np.zeros(3), active_trajectory=hold_traj, depth_points=empty, goal_pos=goal
    )
    assert d_abort.state == GatekeeperState.ABORT
    assert d_abort.abort_requested is True
    assert d_abort.reason == "safe_hold_timeout_abort"


def test_progress_stalled_safe_hold_resumes_on_newly_opened_forward_path():
    cfg = SafetyGatekeeperConfig(
        enabled=True,
        monitor_rate_hz=10.0,
        safe_hold_resume_m=0.145,
        backup_stop_resume_s=0.5,
        safe_hold_max_duration_s=10.0,
        progress_check_enabled=True,
        progress_window_s=2.0,
        progress_min_net_dist_m=0.05,
        max_retreat_attempts=0,
    )
    gk = SafetyGatekeeper(cfg)
    pos = np.array([0.0, 0.0, 0.0])
    goal = np.array([2.0, 0.0, 0.0])
    hold_traj = _LinearTraj(pos, pos, duration=5.0)
    fwd_traj = _LinearTraj(pos, np.array([0.8, 0.0, 0.0]), duration=4.0)
    empty = np.empty((0, 3))

    gk.evaluate(0.0, pos, np.zeros(3), active_trajectory=hold_traj, depth_points=empty, goal_pos=goal)
    d0 = gk.evaluate(2.5, pos, np.zeros(3), active_trajectory=hold_traj, depth_points=empty, goal_pos=goal)
    assert d0.state == GatekeeperState.SAFE_HOLD

    d1 = gk.evaluate(3.0, pos, np.zeros(3), active_trajectory=fwd_traj, depth_points=empty, goal_pos=goal)
    assert d1.state == GatekeeperState.SAFE_HOLD
    assert d1.reason == "safe_hold_resume_wait"

    d2 = gk.evaluate(3.6, pos, np.zeros(3), active_trajectory=fwd_traj, depth_points=empty, goal_pos=goal)
    assert d2.state == GatekeeperState.NOMINAL
    assert d2.reason == "safe_hold_resume"
    assert d2.escalation_level == EscalationLevel.NOMINAL


def test_progress_stalled_safe_hold_resumes_on_goal_update():
    cfg = SafetyGatekeeperConfig(
        enabled=True,
        monitor_rate_hz=10.0,
        backup_stop_resume_s=0.5,
        safe_hold_max_duration_s=10.0,
        progress_check_enabled=True,
        progress_window_s=2.0,
        max_retreat_attempts=0,
    )
    gk = SafetyGatekeeper(cfg)
    pos = np.zeros(3)
    goal_old = np.array([2.0, 0.0, 0.0])
    goal_new = np.array([0.0, 2.0, 0.0])
    hold_traj = _LinearTraj(pos, pos, duration=5.0)
    empty = np.empty((0, 3))

    gk.evaluate(0.0, pos, np.zeros(3), active_trajectory=hold_traj, depth_points=empty, goal_pos=goal_old)
    d0 = gk.evaluate(2.5, pos, np.zeros(3), active_trajectory=hold_traj, depth_points=empty, goal_pos=goal_old)
    assert d0.state == GatekeeperState.SAFE_HOLD

    d1 = gk.evaluate(3.0, pos, np.zeros(3), active_trajectory=hold_traj, depth_points=empty, goal_pos=goal_new)
    assert d1.reason == "safe_hold_resume_wait"
    d2 = gk.evaluate(3.6, pos, np.zeros(3), active_trajectory=hold_traj, depth_points=empty, goal_pos=goal_new)
    assert d2.state == GatekeeperState.NOMINAL
    assert d2.reason == "safe_hold_resume"


def test_post_retreat_close_replan_below_human_hard_floor_blocks_immediately():
    cfg = SafetyGatekeeperConfig(
        enabled=True,
        monitor_rate_hz=10.0,
        lookahead_s=1.0,
        robot_radius_m=0.10,
        voxel_half_res_m=0.0,
        human_hard_floor_m=0.09,
        safe_hold_resume_m=0.145,
        max_retreat_attempts=2,
        progress_check_enabled=False,
    )
    gk = SafetyGatekeeper(cfg)
    pos = np.array([0.0, 0.0, 0.0])
    goal = np.array([1.0, 0.0, 0.0])
    depth_wall = np.array([[0.50, 0.0, 0.0]])
    creep_traj = _LinearTraj(pos, np.array([0.35, 0.0, 0.0]), duration=5.0)

    gk._retreat_attempts = 1
    d1 = gk.evaluate(
        1.0, pos, np.zeros(3), active_trajectory=creep_traj, depth_points=depth_wall, goal_pos=goal
    )
    assert d1.state == GatekeeperState.BACKUP_STOP

    gk2 = SafetyGatekeeper(cfg)
    gk2._retreat_attempts = 2
    d2 = gk2.evaluate(
        1.0, pos, np.zeros(3), active_trajectory=creep_traj, depth_points=depth_wall, goal_pos=goal
    )
    assert d2.state == GatekeeperState.SAFE_HOLD
    assert d2.reason == "post_retreat_hard_floor_safe_hold"


def test_guidance_node_starts_braking_on_status_aborted(monkeypatch):
    import sobits_intball2_gnc.guidance.guidance as guidance_mod

    monkeypatch.setattr(
        guidance_mod,
        "goal_motion_profile",
        lambda _node, _ov: ("nominal", "fixed", {}),
    )
    monkeypatch.setattr(guidance_mod, "goal_sfc_backends", lambda _node: {})

    node = guidance_mod.GuidanceNode.__new__(guidance_mod.GuidanceNode)
    braked = {"called": False}
    node._param_lock = threading.Lock()
    node._motion_profile_overrides = {}
    node._sfc_backends = {}
    node._obstacle_map = None
    node._executor_logic = SimpleNamespace(
        set_sfc_backends=lambda **_kw: None,
        _tracker_builder=SimpleNamespace(set_sfc_backends=lambda **_kw: None),
        execute=lambda *args, **kwargs: STATUS_ABORTED,
    )
    node.get_logger = lambda: SimpleNamespace(
        info=lambda *_a, **_k: None,
        warn=lambda *_a, **_k: None,
        error=lambda *_a, **_k: None,
    )
    node.get_parameter = lambda _name: SimpleNamespace(value=[])
    node._start_braking = lambda: braked.__setitem__("called", True)

    term = node._execute_goal([1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], lambda *_a: None, lambda: False)
    assert term == guidance_mod.TERMINATE_ABORTED
    assert braked["called"] is True


def test_gcopter_start_escape_allows_monotonic_exit_within_limit():
    planner = _make_stub_gcopter()
    wall_pts = np.array([[0.0, 0.0, 0.0]])
    trees = [(cKDTree(wall_pts), wall_pts, 0.18, "static")]

    pos = np.array([
        [0.13, 0.0, 0.0],
        [0.15, 0.0, 0.0],
        [0.17, 0.0, 0.0],
        [0.19, 0.0, 0.0],
        [0.25, 0.0, 0.0],
    ])
    assert planner._check_trees_clearance(pos, trees) is True


def test_gcopter_start_escape_rejects_wall_approach_regression():
    planner = _make_stub_gcopter()
    wall_pts = np.array([[0.0, 0.0, 0.0]])
    trees = [(cKDTree(wall_pts), wall_pts, 0.18, "static")]

    pos = np.array([
        [0.14, 0.0, 0.0],
        [0.12, 0.0, 0.0],
        [0.16, 0.0, 0.0],
        [0.22, 0.0, 0.0],
    ])
    assert planner._check_trees_clearance(pos, trees) is False


def test_gcopter_start_escape_rejects_hard_floor_violation_or_incomplete_escape():
    planner = _make_stub_gcopter()
    wall_pts = np.array([[0.0, 0.0, 0.0]])
    trees = [(cKDTree(wall_pts), wall_pts, 0.18, "static")]

    pos_too_close = np.array([
        [0.08, 0.0, 0.0],
        [0.14, 0.0, 0.0],
        [0.22, 0.0, 0.0],
    ])
    assert planner._check_trees_clearance(pos_too_close, trees) is False

    pos_no_exit = np.array([
        [0.13, 0.0, 0.0],
        [0.15, 0.0, 0.0],
        [0.17, 0.0, 0.0],
    ])
    assert planner._check_trees_clearance(pos_no_exit, trees) is False

    wall_line = np.array([[0.0, y, 0.0] for y in np.linspace(-1.0, 1.0, 41)])
    trees_line = [(cKDTree(wall_line), wall_line, 0.18, "static")]
    pos_too_long = np.array([
        [0.13, 0.00, 0.0],
        [0.14, 0.15, 0.0],
        [0.15, 0.30, 0.0],
        [0.22, 0.35, 0.0],
    ])
    assert planner._check_trees_clearance(pos_too_long, trees_line) is False


def test_gcopter_normal_start_preserves_strict_inflated_clearance():
    planner = _make_stub_gcopter()
    wall_pts = np.array([[0.0, 0.0, 0.0]])
    trees = [(cKDTree(wall_pts), wall_pts, 0.18, "static")]

    pos_dip = np.array([
        [0.25, 0.0, 0.0],
        [0.15, 0.0, 0.0],
        [0.25, 0.0, 0.0],
    ])
    assert planner._check_trees_clearance(pos_dip, trees) is False

    pos_ok = np.array([
        [0.25, 0.0, 0.0],
        [0.20, 0.0, 0.0],
        [0.30, 0.0, 0.0],
    ])
    assert planner._check_trees_clearance(pos_ok, trees) is True
