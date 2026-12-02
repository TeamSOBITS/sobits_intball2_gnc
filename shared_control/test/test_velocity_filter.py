import numpy as np
import pytest

from sobits_intball2_shared_control.cbf_filter.velocity_filter import (
    CbfParams, allowed_approach_speed, braking_acceleration, filter_linear, step)

I3 = np.eye(3)
# Body x -> iss y (rotation by +90 deg about z)
RZ90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


class WallX:
    """Flat wall at x = 0, free space x > 0.  d = x (within the grid), grid x in [0, 10]."""
    origin = np.array([0.0, -5.0, -5.0])
    res = 0.05
    shape = np.array([201, 201, 201])

    def distance(self, p):
        return float(p[0])

    def gradient(self, p):
        return np.array([1.0, 0.0, 0.0])


class NoGradient(WallX):
    def gradient(self, p):
        return np.zeros(3)


# radius 0.15 + margin 0.05: the boundary is at x = 0.2.  a = 0.5 * 0.05 = 0.025 m/s^2 at level 0.5.
P = CbfParams(alpha=0.5, robot_radius=0.15, margin=0.05, lag_time=0.0,
              axis_accel_max=(0.05, 0.05, 0.05))
W = WallX()
CAP = 0.05


def run(x, u, r=I3, cap=CAP, frac=0.5, params=P, esdf=W, y=0.0):
    return filter_linear(esdf, [x, y, 0.0], r, u, cap, frac, params)


# ---------------------------------------------------------------- the speed limit itself
def test_allowed_speed_matches_the_worked_table():
    a = 0.0155
    for h, want in [(0.5, 0.1245), (0.2, 0.0787), (0.1, 0.05), (0.05, 0.025), (0.0, 0.0),
                    (-0.05, -0.025)]:
        assert allowed_approach_speed(h, 0.5, a) == pytest.approx(want, abs=1e-4)


def test_allowed_speed_is_continuous_at_the_crossover():
    alpha, a = 0.5, 0.0155
    h_star = 2 * a / alpha ** 2
    assert allowed_approach_speed(h_star - 1e-9, alpha, a) == pytest.approx(
        allowed_approach_speed(h_star + 1e-9, alpha, a), abs=1e-6)


def test_allowed_speed_never_exceeds_either_term():
    for h in np.linspace(0.0, 2.0, 41):
        s = allowed_approach_speed(h, 0.5, 0.0155)
        assert s <= 0.5 * h + 1e-12
        assert s <= np.sqrt(2 * 0.0155 * h) + 1e-12


def test_braking_acceleration_is_the_weakest_axis():
    assert braking_acceleration(0.5, (0.0563, 0.0310, 0.0380)) == pytest.approx(0.0155)


# ---------------------------------------------------------------- when it must not intervene
def test_far_from_the_wall_nothing_changes():
    r = run(3.0, [-1.0, 0.0, 0.0])
    assert not r.intervened and r.assist == 0.0
    assert np.array_equal(r.linear, [-1.0, 0.0, 0.0])


def test_moving_away_is_untouched_even_inside_the_boundary():
    r = run(0.21, [1.0, 0.0, 0.0])
    assert not r.intervened
    assert np.array_equal(r.linear, [1.0, 0.0, 0.0])


def test_sliding_along_the_wall_is_untouched():
    r = run(0.21, [0.0, 1.0, 0.5])
    assert not r.intervened
    assert np.array_equal(r.linear, [0.0, 1.0, 0.5])


def test_slow_approach_below_the_limit_is_untouched():
    # h = 0.3, s_max = min(0.15, sqrt(2*0.025*0.3)=0.122) = 0.122 > 0.05
    r = run(0.5, [-1.0, 0.0, 0.0])
    assert not r.intervened


# ---------------------------------------------------------------- when it intervenes
def test_head_on_approach_is_limited_to_the_allowed_speed():
    # h = 0.05: s_max = min(0.025, sqrt(2*0.025*0.05)=0.05) = 0.025
    r = run(0.25, [-1.0, 0.0, 0.0])
    assert r.intervened
    assert r.h == pytest.approx(0.05)
    assert r.allowed_speed == pytest.approx(0.025)
    assert r.linear[0] == pytest.approx(-0.5)
    assert r.assist == pytest.approx(0.5)


def test_on_the_boundary_the_approach_is_stopped():
    r = run(0.2, [-1.0, 0.0, 0.0])
    assert r.linear[0] == pytest.approx(0.0, abs=1e-12)
    assert r.assist == pytest.approx(1.0)


def test_only_the_wall_component_is_cut_in_a_diagonal_move():
    r = run(0.22, [-0.7, 0.7, 0.3])
    assert r.intervened
    assert r.linear[0] > -0.7                    # cut
    assert r.linear[1] == pytest.approx(0.7)     # along the wall: kept
    assert r.linear[2] == pytest.approx(0.3)


def test_inside_the_boundary_an_approach_is_turned_away_from_the_wall():
    # h = -0.05: s_max = -0.025 -> commanded to leave at 0.025 m/s
    r = run(0.15, [-1.0, 0.0, 0.0])
    assert r.intervened
    assert r.linear[0] == pytest.approx(0.5)
    assert r.assist == 1.0


def test_a_neutral_stick_never_moves_the_vehicle():
    for x in (0.0, 0.05, 0.15, 0.2, 0.5):
        r = run(x, [0.0, 0.0, 0.0])
        assert not r.intervened and r.assist == 0.0 and not r.linear.any()


def test_the_wall_direction_follows_the_body_rotation():
    # With RZ90 body +y points to iss -x, i.e. at the wall: commanding +y must be cut.
    r = run(0.22, [0.0, 1.0, 0.0], r=RZ90)
    assert r.intervened and r.linear[1] < 1.0
    r = run(0.22, [1.0, 0.0, 0.0], r=RZ90)       # body +x = along the wall
    assert not r.intervened


def test_lag_time_makes_it_start_earlier():
    late = run(0.30, [-1.0, 0.0, 0.0])
    p2 = CbfParams(alpha=0.5, robot_radius=0.15, margin=0.05, lag_time=1.0,
                   axis_accel_max=(0.05, 0.05, 0.05))
    early = run(0.30, [-1.0, 0.0, 0.0], params=p2)
    assert early.h < late.h
    assert abs(early.linear[0]) <= abs(late.linear[0])


def test_larger_alpha_lets_the_vehicle_get_closer_before_it_slows_down():
    lo = run(0.22, [-1.0, 0.0, 0.0], params=CbfParams(alpha=0.2, axis_accel_max=(0.05,) * 3))
    hi = run(0.22, [-1.0, 0.0, 0.0], params=CbfParams(alpha=1.0, axis_accel_max=(0.05,) * 3))
    assert abs(hi.linear[0]) >= abs(lo.linear[0])


# ---------------------------------------------------------------- properties
def test_output_stays_in_range_and_meets_the_limit():
    rng = np.random.default_rng(0)
    for _ in range(2000):
        x = rng.uniform(0.0, 1.0)
        u = rng.uniform(-1.0, 1.0, 3)
        ang = rng.uniform(0, 2 * np.pi)
        c, s = np.cos(ang), np.sin(ang)
        r = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        res = run(x, u, r=r)
        assert np.all(np.abs(res.linear) <= 1.0 + 1e-9)
        n_body = r.T @ np.array([1.0, 0.0, 0.0])
        s_out = -float(n_body @ (res.linear * CAP))
        scaled = np.max(np.abs(res.linear)) > 1.0 - 1e-9
        if not scaled:
            assert s_out <= res.allowed_speed + 1e-9
        assert 0.0 <= res.assist <= 1.0


# ---------------------------------------------------------------- bad input: stop the translation
@pytest.mark.parametrize("kwargs", [
    dict(u=[np.nan, 0, 0]),
    dict(u=[0, 0, 0], cap=0.0),
    dict(u=[0, 0, 0], cap=np.nan),
    dict(u=[0, 0, 0], frac=0.0),
    dict(u=[0, 0, 0], frac=np.nan),
])
def test_invalid_input_stops_the_translation(kwargs):
    kw = dict(kwargs)
    u = kw.pop("u")
    r = run(1.0, u, **kw)
    assert r.reason == "invalid_input"
    assert np.array_equal(r.linear, [0.0, 0.0, 0.0])


def test_nan_position_is_invalid():
    r = filter_linear(W, [np.nan, 0, 0], I3, [1, 0, 0], CAP, 0.5, P)
    assert r.reason == "invalid_input" and not r.linear.any()


def test_outside_the_map_stops_the_translation():
    r = run(20.0, [1.0, 0.0, 0.0])
    assert r.reason == "out_of_map" and not r.linear.any()


def test_no_gradient_stops_the_translation():
    r = run(1.0, [1.0, 0.0, 0.0], esdf=NoGradient())
    assert r.reason == "no_gradient" and not r.linear.any()


# ---------------------------------------------------------------- what the node sends
POSE = (np.array([0.25, 0.0, 0.0]), I3)
LIMITS = (CAP, 0.5)
U = [-1.0, 0.3, 0.0]


def test_disabled_passes_everything_unchanged_but_still_reports_the_distance():
    out, assist, res = step(False, W, POSE, LIMITS, U, P)
    assert np.array_equal(out, U) and assist == 0.0
    assert res.distance == pytest.approx(0.25)


@pytest.mark.parametrize("pose,limits,reason", [
    (None, LIMITS, "no_pose"), (POSE, None, "no_state"), (None, None, "no_pose")])
def test_unknown_state_stops_only_when_enabled(pose, limits, reason):
    out, assist, res = step(True, W, pose, limits, U, P)
    assert not out.any() and assist == 0.0 and res.reason == reason
    out, assist, res = step(False, W, pose, limits, U, P)
    assert np.array_equal(out, U)


def test_enabled_sends_the_filtered_command():
    out, assist, res = step(True, W, POSE, LIMITS, U, P)
    assert out == pytest.approx([-0.5, 0.3, 0.0]) and assist == pytest.approx(0.5)


def test_simulated_approach_never_passes_the_boundary():
    # Ideal vehicle that follows the command with the acceleration the filter assumes.
    for cap in (0.05, 0.10, 0.15):
        x, v, dt, lo = 1.5, 0.0, 0.01, 1.5
        for _ in range(20000):
            out, _, _ = step(True, W, (np.array([x, 0.0, 0.0]), I3), (cap, 0.5), [-1.0, 0.0, 0.0], P)
            dv = np.clip(out[0] * cap - v, -0.025 * dt, 0.025 * dt)
            v += dv
            x += v * dt
            lo = min(lo, x)
        assert lo > 0.2 - 0.005
        assert x < 0.25
