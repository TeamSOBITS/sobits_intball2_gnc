"""Tests for guidance/trajectory/min_snap_trajectory.py (static_min_snap)."""
import numpy as np
import pytest

from sobits_intball2_gnc.guidance.planners.min_snap.min_snap_trajectory import (
    MinSnapInfeasibleError,
    MinSnapTrajectory,
)

WAYPOINTS = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.5], [0.0, 2.0, 0.0]]
Q0 = np.array([0.0, 0.0, 0.3826834, 0.9238795])
V_MAX = 0.5
A_MAX = 0.031


def _sample_all(traj, n=2000):
    ts = np.linspace(0.0, traj.global_total_duration, n)
    samples = [traj.sample(t) for t in ts]
    return ts, samples


def test_passes_through_every_waypoint():
    traj = MinSnapTrajectory(WAYPOINTS, Q0, V_MAX, A_MAX)
    times = np.concatenate([[0.0], np.cumsum(traj.segment_times)])
    for t, wp in zip(times, WAYPOINTS):
        p, _v, _a, _q = traj.sample(t)
        assert np.allclose(p, wp, atol=1e-6)
    assert np.isclose(times[-1], traj.global_total_duration)


def test_starts_and_ends_at_rest():
    traj = MinSnapTrajectory(WAYPOINTS, Q0, V_MAX, A_MAX)
    for t in (0.0, traj.global_total_duration):
        _p, v, a, _q = traj.sample(t)
        assert np.allclose(v, 0.0, atol=1e-9)
        assert np.allclose(a, 0.0, atol=1e-9)


def test_holds_the_final_state_past_the_end():
    traj = MinSnapTrajectory(WAYPOINTS, Q0, V_MAX, A_MAX)
    p, v, a, _q = traj.sample(traj.global_total_duration + 5.0)
    assert np.allclose(p, WAYPOINTS[-1], atol=1e-6)
    assert np.allclose(v, 0.0, atol=1e-9)
    assert np.allclose(a, 0.0, atol=1e-9)


@pytest.mark.parametrize("order", [2, 3, 4])
@pytest.mark.parametrize("optimize", [True, False])
def test_respects_the_limits_and_reaches_one(order, optimize):
    traj = MinSnapTrajectory(WAYPOINTS, Q0, V_MAX, A_MAX, order=order,
                             optimize_segment_times=optimize)
    _ts, samples = _sample_all(traj)
    v_peak = max(np.linalg.norm(v) for _p, v, _a, _q in samples)
    a_peak = max(np.linalg.norm(a) for _p, _v, a, _q in samples)
    assert v_peak <= V_MAX * (1.0 + 1e-3)
    assert a_peak <= A_MAX * (1.0 + 1e-3)
    # time scaling makes one of the two limits active
    assert v_peak >= V_MAX * 0.99 or a_peak >= A_MAX * 0.99


def test_optimizing_segment_times_keeps_the_ratio_free_but_lowers_snap_cost():
    from sobits_intball2_gnc.guidance.planners.min_snap.min_snap_trajectory_generator import (
        solve_min_snap,
    )
    plain = MinSnapTrajectory(WAYPOINTS, Q0, V_MAX, A_MAX, optimize_segment_times=False)
    opt = MinSnapTrajectory(WAYPOINTS, Q0, V_MAX, A_MAX, optimize_segment_times=True)
    # compare the snap cost at the same total time (cost scales with T^-7)
    total = plain.global_total_duration
    plain_cost = solve_min_snap(WAYPOINTS, plain.segment_times).cost
    opt_times = opt.segment_times * total / opt.global_total_duration
    opt_cost = solve_min_snap(WAYPOINTS, opt_times).cost
    assert opt_cost < plain_cost


def test_attitude_is_fixed_at_q0():
    traj = MinSnapTrajectory(WAYPOINTS, Q0, V_MAX, A_MAX)
    _ts, samples = _sample_all(traj, n=50)
    for _p, _v, _a, q in samples:
        assert np.allclose(q, Q0)
    for t in (0.0, 0.5 * traj.global_total_duration, traj.global_total_duration + 1.0):
        omega, omega_dot = traj.sample_body_angular(t)
        assert np.allclose(omega, 0.0)
        assert np.allclose(omega_dot, 0.0)


def test_two_waypoints_is_a_straight_rest_to_rest_line():
    traj = MinSnapTrajectory([[0.0, 0.0, 0.0], [1.0, 0.5, 0.3]], Q0, V_MAX, A_MAX)
    direction = np.array([1.0, 0.5, 0.3]) / np.linalg.norm([1.0, 0.5, 0.3])
    _ts, samples = _sample_all(traj, n=100)
    for p, _v, _a, _q in samples:
        assert np.allclose(np.cross(p, direction), 0.0, atol=1e-9)


def test_coincident_waypoints_are_infeasible():
    with pytest.raises(MinSnapInfeasibleError):
        MinSnapTrajectory([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                          Q0, V_MAX, A_MAX)


@pytest.mark.parametrize("kwargs", [
    {"order": 5}, {"order": 1}, {"max_vel": 0.0}, {"max_accel": -1.0},
])
def test_rejects_bad_arguments(kwargs):
    args = {"max_vel": V_MAX, "max_accel": A_MAX}
    args.update(kwargs)
    with pytest.raises(ValueError):
        MinSnapTrajectory(WAYPOINTS, Q0, **args)


def test_rejects_a_single_waypoint():
    with pytest.raises(ValueError):
        MinSnapTrajectory([[0.0, 0.0, 0.0]], Q0, V_MAX, A_MAX)


# ---- wrench envelope (time scaling, plan A) ----
from sobits_intball2_gnc.common.dynamics.wrench_envelope import wrench_envelope_halfspaces  # noqa: E402
from sobits_intball2_gnc.guidance.evaluation.wrench_evaluation import (  # noqa: E402
    evaluate_trajectory_6dof_wrench_usage,
)

_MASS = 3.216
_INERTIA = 0.0136


def _envelope(scale=1.0):
    """A small synthetic box envelope: |F_i| <= scale*0.05 N-ish per axis, torque loose."""
    F = np.vstack([np.eye(6), -np.eye(6)])
    g = np.concatenate([np.full(3, 0.15), np.full(3, 1.0)] * 2) * scale
    return F, g


def test_envelope_keeps_peak_usage_at_or_below_one():
    env = _envelope()
    traj = MinSnapTrajectory(WAYPOINTS, Q0, V_MAX, A_MAX, wrench_envelope=env,
                             mass=_MASS, inertia=_INERTIA)
    u = evaluate_trajectory_6dof_wrench_usage(traj, *env, _MASS, _INERTIA, step_s=0.005)
    assert u <= 1.0 + 2e-3


def test_envelope_stretches_time_when_violated_and_lands_on_boundary():
    tight = _envelope(0.3)
    loose = _envelope(10.0)
    t_tight = MinSnapTrajectory(WAYPOINTS, Q0, V_MAX, A_MAX, wrench_envelope=tight,
                                mass=_MASS, inertia=_INERTIA)
    t_loose = MinSnapTrajectory(WAYPOINTS, Q0, V_MAX, A_MAX, wrench_envelope=loose,
                                mass=_MASS, inertia=_INERTIA)
    assert t_tight.wrench_time_stretch > 1.0
    assert t_loose.wrench_time_stretch == 1.0
    assert t_tight.global_total_duration > t_loose.global_total_duration
    assert 0.99 <= t_tight.wrench_usage_peak <= 1.0 + 1e-3


def test_envelope_does_not_use_max_accel():
    env = _envelope(10.0)
    a = MinSnapTrajectory(WAYPOINTS, Q0, V_MAX, 1e-3, wrench_envelope=env,
                          mass=_MASS, inertia=_INERTIA)
    b = MinSnapTrajectory(WAYPOINTS, Q0, V_MAX, 10.0, wrench_envelope=env,
                          mass=_MASS, inertia=_INERTIA)
    assert a.global_total_duration == pytest.approx(b.global_total_duration)


def test_without_envelope_is_unchanged():
    traj = MinSnapTrajectory(WAYPOINTS, Q0, V_MAX, A_MAX)
    assert traj.wrench_usage_peak is None
    assert traj.wrench_time_stretch == 1.0


def test_envelope_requires_mass_and_inertia():
    with pytest.raises(ValueError):
        MinSnapTrajectory(WAYPOINTS, Q0, V_MAX, A_MAX, wrench_envelope=_envelope())


# ---- look_at attitude (phase 1: a fixed point, one-shot planning) ----
from sobits_intball2_gnc.control.utils.quat_math import quat_rotate  # noqa: E402
from sobits_intball2_gnc.guidance.evaluation.wrench_evaluation import (  # noqa: E402
    angular_rates_from_quaternions,
)
from sobits_intball2_gnc.guidance.utils.attitude_reference import (  # noqa: E402
    compute_look_at_quat,
)

LINE = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
TARGET = np.array([0.5, 1.0, 0.2])
CAMERA = np.array([1.0, 0.0, 0.0])
# Pre-aligned start: the camera already looks at the target from LINE[0].
Q0_LOOK = compute_look_at_quat(LINE[0], TARGET, forward_axis=CAMERA)


def _look_at_traj(**kwargs):
    return MinSnapTrajectory(LINE, Q0_LOOK, V_MAX, A_MAX, look_at_target=TARGET,
                             forward_axis=CAMERA, **kwargs)


def test_look_at_keeps_the_camera_on_the_target():
    traj = _look_at_traj()
    for t in np.linspace(0.0, traj.global_total_duration, 200):
        p, _v, _a, q = traj.sample(t)
        cam = quat_rotate(q, CAMERA)
        to_target = (TARGET - p) / np.linalg.norm(TARGET - p)
        assert np.degrees(np.arccos(np.clip(np.dot(cam, to_target), -1, 1))) < 1e-4


def test_look_at_starts_at_q0_and_keeps_the_position_path():
    traj = _look_at_traj()
    plain = MinSnapTrajectory(LINE, Q0_LOOK, V_MAX, A_MAX)
    assert traj.look_at_initial_error_rad < 1e-6
    assert traj.global_total_duration == pytest.approx(plain.global_total_duration)
    for t in np.linspace(0.0, traj.global_total_duration, 20):
        assert np.allclose(traj.sample(t)[0], plain.sample(t)[0])


def test_look_at_angular_rates_match_the_sampled_attitude():
    traj = _look_at_traj()
    ts = np.linspace(0.0, traj.global_total_duration, 4000)
    quats = np.array([traj.sample(t)[3] for t in ts])
    ref_w, ref_wd = angular_rates_from_quaternions(ts, quats)
    w = np.array([traj.sample_body_angular(t)[0] for t in ts])
    wd = np.array([traj.sample_body_angular(t)[1] for t in ts])
    inner = slice(50, -50)  # the reference's own end effects
    assert np.max(np.abs(w[inner] - ref_w[inner])) < 1e-3 * np.max(np.abs(ref_w))
    assert np.max(np.abs(wd[inner] - ref_wd[inner])) < 2e-2 * np.max(np.abs(ref_wd))
    # at rest at both ends, and zero past the end
    assert np.allclose(traj.sample_body_angular(0.0)[0], 0.0, atol=1e-6)
    assert np.allclose(traj.sample_body_angular(traj.global_total_duration + 1.0), 0.0)


def test_look_at_envelope_counts_the_torque():
    # Loose forces, tight torques: only the rotation can make the envelope bind.
    F = np.vstack([np.eye(6), -np.eye(6)])
    g = np.concatenate([np.full(3, 10.0), np.full(3, 1e-5)] * 2)
    fixed = MinSnapTrajectory(LINE, Q0_LOOK, V_MAX, A_MAX, wrench_envelope=(F, g),
                              mass=_MASS, inertia=_INERTIA)
    look = _look_at_traj(wrench_envelope=(F, g), mass=_MASS, inertia=_INERTIA)
    assert fixed.wrench_time_stretch == 1.0
    assert look.wrench_time_stretch > 1.0
    assert 0.99 <= look.wrench_usage_peak <= 1.0 + 1e-3
    u = evaluate_trajectory_6dof_wrench_usage(look, F, g, _MASS, _INERTIA, step_s=0.005)
    assert u <= 1.0 + 5e-3


def test_look_at_rejects_a_path_through_the_target():
    with pytest.raises(MinSnapInfeasibleError, match="look-at target"):
        MinSnapTrajectory(LINE, Q0_LOOK, V_MAX, A_MAX, look_at_target=[0.5, 0.05, 0.0],
                          forward_axis=CAMERA)


@pytest.mark.parametrize("target", [[0.0, 1.0], [np.nan, 0.0, 0.0]])
def test_look_at_rejects_a_bad_target(target):
    with pytest.raises(ValueError):
        MinSnapTrajectory(LINE, Q0_LOOK, V_MAX, A_MAX, look_at_target=target)
