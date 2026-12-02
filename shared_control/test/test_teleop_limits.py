import json

import pytest

from sobits_intball2_shared_control.cbf_filter.teleop_limits import parse_limits

GOOD = {"version": 1, "status": "tracking", "v_body": [0.01, 0, 0], "speed_level": 1, "accel_level": 2,
        "speed_values": [0.03, 0.05, 0.075, 0.1, 0.15], "accel_values": [0.3, 0.4, 0.5, 0.6, 0.7]}


def test_picks_the_current_levels():
    s = parse_limits(json.dumps(GOOD))
    assert (s.speed_cap, s.accel_frac, s.status) == (0.05, 0.5, "tracking")


@pytest.mark.parametrize("change", [
    {"version": 2}, {"speed_level": 5}, {"speed_level": -1}, {"accel_level": 9}, {"v_body": [0, 0]},
    {"speed_values": []}, {"speed_values": [0, 0, 0]}, {"accel_values": None}])
def test_malformed_is_none(change):
    assert parse_limits(json.dumps({**GOOD, **change})) is None


def test_not_json_is_none():
    assert parse_limits("x") is None and parse_limits("[]") is None
