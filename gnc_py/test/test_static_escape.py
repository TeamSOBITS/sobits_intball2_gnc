#!/usr/bin/env python3
"""Offline unit tests for Trial 2 static_escape pure-function utilities."""

from __future__ import annotations

import math

import numpy as np
import pytest

from sobits_intball2_gnc.control.utils.quat_math import geodesic_angle, quat_rotate
from sobits_intball2_gnc.guidance.utils.static_escape import (
    SINGLE_MAIN_CAMERA_AXES,
    SINGLE_STEREO_CAMERA_AXES,
    STEREO_DA3_CAMERA_AXES,
    is_camera_aligned,
    segment_known_free,
    select_escape_camera_axis,
    select_escape_direction,
)


def _quat_from_axis_angle(axis, angle_rad: float) -> np.ndarray:
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    half = 0.5 * angle_rad
    return np.array([a[0] * math.sin(half), a[1] * math.sin(half), a[2] * math.sin(half), math.cos(half)])


class _MockDepthGrid:
    """Minimal mock matching C++ OccupancyGrid depth-layer Python API."""

    def __init__(
        self,
        state_fn,
        *,
        resolution: float = 0.05,
        depth_enabled: bool = True,
        depth_ttl_s: float = 4.5,
        last_seen_fn=None,
    ):
        self._state_fn = state_fn
        self.resolution = resolution
        self._depth_enabled = depth_enabled
        self.depth_ttl_s = depth_ttl_s
        self._last_seen_fn = last_seen_fn

    def depth_layer_enabled(self) -> bool:
        return self._depth_enabled

    def depth_state(self, point) -> int:
        return int(self._state_fn(np.asarray(point, dtype=float)))

    def depth_last_seen_s(self, point):
        if self._last_seen_fn is None:
            return None
        return self._last_seen_fn(np.asarray(point, dtype=float))


# ---------------------------------------------------------------------------
# 1. select_escape_direction tests
# ---------------------------------------------------------------------------


def test_select_escape_direction_single_wall_normal():
    """Near a single flat wall at y = 0, selects +Y normal direction."""
    # Surface-to-surface clearance d(p) = p[1] (wall at y=0)
    def clearance_fn(p):
        return float(p[1])

    res = select_escape_direction(
        pos=[0.0, 0.02, 0.0],
        static_clearance_fn=clearance_fn,
        goal=[5.0, 0.02, 0.0],  # goal along +X, but wall normal +Y gives max clearance
        max_dist_m=0.25,
        target_clearance_m=0.08,
    )
    assert res is not None
    assert np.allclose(res.direction, [0.0, 1.0, 0.0], atol=1e-6)
    assert res.escape_dist_m == pytest.approx(0.06, abs=1e-6)
    assert res.end_clearance_m >= 0.08 - 1e-9
    assert res.max_clearance_m == pytest.approx(0.27, abs=1e-6)


def test_select_escape_direction_tilted_wall_uses_esdf_gradient():
    """Tilted wall whose normal is not in the 26 lattice directions uses ESDF gradient."""
    normal = np.array([0.6, 0.8, 0.0], dtype=float)

    def clearance_fn(p):
        return float(np.dot(p, normal))

    res = select_escape_direction(
        pos=0.02 * normal,
        static_clearance_fn=clearance_fn,
        goal=[0.0, 0.0, 5.0],
        max_dist_m=0.25,
        target_clearance_m=0.08,
    )
    assert res is not None
    assert np.allclose(res.direction, normal, atol=1e-4)
    assert res.end_clearance_m >= 0.08 - 1e-9


def test_select_escape_direction_narrow_corridor_no_opposite_wall_punch():
    """In a narrow corridor, escapes away from near wall without punching opposite wall."""
    # Corridor between y=0.0 and y=0.40; robot radius r=0.10 -> clearance = min(y, 0.40-y) - 0.10.
    # Centerline y=0.20 has clearance 0.10 >= target_clearance_m (0.08).
    # Robot starts at y=0.12 (d_now=0.02). max_dist_m=0.25 would overshoot y=0.40 if unchecked.
    def clearance_fn(p):
        return float(min(p[1], 0.40 - p[1]) - 0.10)

    pos = np.array([0.0, 0.12, 0.0])
    res = select_escape_direction(
        pos=pos,
        static_clearance_fn=clearance_fn,
        goal=[0.0, 0.20, 0.0],
        max_dist_m=0.25,
        target_clearance_m=0.08,
    )
    assert res is not None
    assert res.direction[1] > 0.5  # moves away from y=0 wall
    p_escape = pos + res.escape_dist_m * res.direction
    assert p_escape[1] < 0.25  # does not punch into opposite wall (y=0.40)
    assert clearance_fn(p_escape) >= 0.08 - 1e-9
    # Every sample along the escape segment stays >= d_now - tol_m
    for s in np.linspace(0.0, res.escape_dist_m, 10):
        assert clearance_fn(pos + s * res.direction) >= 0.02 - 0.002 - 1e-9


def test_select_escape_direction_corner_diagonal():
    """In an interior 2D corner (walls at x=0 and y=0), selects +X/+Y diagonal."""
    def clearance_fn(p):
        return float(min(p[0], p[1]))

    res = select_escape_direction(
        pos=[0.02, 0.02, 0.0],
        static_clearance_fn=clearance_fn,
        goal=[0.02, 0.02, 1.0],
        max_dist_m=0.25,
        target_clearance_m=0.08,
    )
    assert res is not None
    expected = np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0)
    assert np.allclose(res.direction, expected, atol=1e-4)
    assert res.end_clearance_m >= 0.08 - 1e-9


def test_select_escape_direction_no_exit_returns_none():
    """When enclosed in all directions with max clearance < target, returns None."""
    # Tiny pocket centered at origin: max clearance is 0.03 < target 0.08.
    def clearance_fn(p):
        return float(0.03 - np.linalg.norm(p))

    res = select_escape_direction(
        pos=[0.0, 0.0, 0.0],
        static_clearance_fn=clearance_fn,
        goal=[1.0, 0.0, 0.0],
        max_dist_m=0.25,
        target_clearance_m=0.08,
    )
    assert res is None


def test_select_escape_direction_tie_breaks_toward_goal():
    """When multiple directions achieve equal max clearance, prefers goal alignment."""
    # Radial escape from origin plateauing at clearance 0.10 beyond r >= 0.08.
    def clearance_fn(p):
        return float(min(0.10, 0.02 + np.linalg.norm(p)))

    goal = np.array([1.0, 1.0, 0.0])
    res = select_escape_direction(
        pos=[0.0, 0.0, 0.0],
        static_clearance_fn=clearance_fn,
        goal=goal,
        max_dist_m=0.20,
        target_clearance_m=0.08,
    )
    assert res is not None
    expected = goal / np.linalg.norm(goal)
    assert np.dot(res.direction, expected) > 0.99


# ---------------------------------------------------------------------------
# 2. segment_known_free tests
# ---------------------------------------------------------------------------


def test_segment_known_free_all_free_returns_true():
    """Returns True when every point in the swept capsule is depth KNOWN_FREE within TTL."""
    grid = _MockDepthGrid(
        state_fn=lambda p: 0,
        last_seen_fn=lambda p: 10.0,
        depth_ttl_s=4.5,
    )
    assert segment_known_free(
        grid,
        p0=[0.0, 0.0, 0.0],
        direction=[1.0, 0.0, 0.0],
        length_m=0.25,
        robot_radius_m=0.10,
        now_s=12.0,
    ) is True


def test_segment_known_free_partial_unknown_returns_false():
    """Returns False if any region of the swept segment is UNKNOWN (state=1)."""
    grid = _MockDepthGrid(
        state_fn=lambda p: 1 if p[0] > 0.15 else 0,
    )
    assert segment_known_free(
        grid,
        p0=[0.0, 0.0, 0.0],
        direction=[1.0, 0.0, 0.0],
        length_m=0.25,
        robot_radius_m=0.10,
    ) is False


def test_segment_known_free_occupied_returns_false():
    """Returns False if an OCCUPIED (state=2) cell lies on the segment."""
    grid = _MockDepthGrid(
        state_fn=lambda p: 2 if np.linalg.norm(p - np.array([0.12, 0.0, 0.0])) < 0.03 else 0,
    )
    assert segment_known_free(
        grid,
        p0=[0.0, 0.0, 0.0],
        direction=[1.0, 0.0, 0.0],
        length_m=0.25,
        robot_radius_m=0.10,
    ) is False


def test_segment_known_free_ttl_expired_returns_false():
    """Returns False when depth observation exceeds TTL, True when within TTL."""
    grid = _MockDepthGrid(
        state_fn=lambda p: 0,
        last_seen_fn=lambda p: 10.0,
        depth_ttl_s=4.5,
    )
    # Age = 4.0 s <= 4.5 s -> True
    assert segment_known_free(
        grid,
        p0=[0.0, 0.0, 0.0],
        direction=[1.0, 0.0, 0.0],
        length_m=0.20,
        robot_radius_m=0.10,
        now_s=14.0,
    ) is True
    # Age = 5.0 s > 4.5 s -> False
    assert segment_known_free(
        grid,
        p0=[0.0, 0.0, 0.0],
        direction=[1.0, 0.0, 0.0],
        length_m=0.20,
        robot_radius_m=0.10,
        now_s=15.0,
    ) is False


def test_segment_known_free_radius_offset_obstacle_detected():
    """Detects an obstacle at lateral robot_radius_m offset even when centerline is FREE."""
    # Obstacle centered at (0.12, 0.095, 0.0) with radius 0.03 -> intersects r=0.10 tube,
    # while centerline y=0 is completely FREE.
    obs_center = np.array([0.12, 0.095, 0.0])
    grid = _MockDepthGrid(
        state_fn=lambda p: 2 if np.linalg.norm(p - obs_center) <= 0.03 else 0,
    )
    # With robot_radius_m=0.0 (centerline only), it would pass:
    assert segment_known_free(
        grid,
        p0=[0.0, 0.0, 0.0],
        direction=[1.0, 0.0, 0.0],
        length_m=0.25,
        robot_radius_m=0.0,
    ) is True
    # With robot_radius_m=0.10, lateral obstacle is detected -> False:
    assert segment_known_free(
        grid,
        p0=[0.0, 0.0, 0.0],
        direction=[1.0, 0.0, 0.0],
        length_m=0.25,
        robot_radius_m=0.10,
    ) is False


def test_segment_known_free_disabled_or_missing_depth_layer_returns_false():
    """Static map alone (depth layer disabled or grid=None) is never sufficient."""
    disabled_grid = _MockDepthGrid(state_fn=lambda p: 0, depth_enabled=False)
    assert segment_known_free(disabled_grid, [0, 0, 0], [1, 0, 0], 0.20, 0.10) is False
    assert segment_known_free(None, [0, 0, 0], [1, 0, 0], 0.20, 0.10) is False


# ---------------------------------------------------------------------------
# 3. select_escape_camera_axis & is_camera_aligned tests
# ---------------------------------------------------------------------------


def test_select_escape_camera_axis_stereo_da3_picks_closer_axis():
    """For stereo_da3 (+Y stereo, +X da3), selects whichever axis needs smaller rotation."""
    q_id = np.array([0.0, 0.0, 0.0, 1.0])

    # Direction 10 deg from +Y -> stereo (+Y) is 10 deg away vs da3 (+X) 80 deg away.
    d_near_y = np.array([math.sin(math.radians(10.0)), math.cos(math.radians(10.0)), 0.0])
    sel_y = select_escape_camera_axis(d_near_y, q_id, STEREO_DA3_CAMERA_AXES)
    assert sel_y.camera_name == "stereo"
    assert np.allclose(sel_y.axis_body, [0.0, 1.0, 0.0], atol=1e-9)
    assert sel_y.rotation_angle_deg == pytest.approx(10.0, abs=1e-6)
    assert np.allclose(quat_rotate(sel_y.target_quat, sel_y.axis_body), d_near_y, atol=1e-6)
    assert is_camera_aligned(d_near_y, q_id, STEREO_DA3_CAMERA_AXES, max_angle_deg=15.0) is True

    # Direction 12 deg from +X -> da3 (+X) is 12 deg away vs stereo (+Y) 78 deg away.
    d_near_x = np.array([math.cos(math.radians(12.0)), math.sin(math.radians(12.0)), 0.0])
    sel_x = select_escape_camera_axis(d_near_x, q_id, STEREO_DA3_CAMERA_AXES)
    assert sel_x.camera_name == "da3"
    assert np.allclose(sel_x.axis_body, [1.0, 0.0, 0.0], atol=1e-9)
    assert sel_x.rotation_angle_deg == pytest.approx(12.0, abs=1e-6)
    assert np.allclose(quat_rotate(sel_x.target_quat, sel_x.axis_body), d_near_x, atol=1e-6)
    assert is_camera_aligned(d_near_x, q_id, STEREO_DA3_CAMERA_AXES, max_angle_deg=15.0) is True


def test_select_escape_camera_axis_rotated_body_and_15deg_threshold():
    """Respects non-identity current_quat and 15 deg alignment threshold."""
    # Body yawed +90 deg around +Z: body +X -> world +Y, body +Y -> world -X.
    q_yaw90 = _quat_from_axis_angle([0.0, 0.0, 1.0], math.radians(90.0))

    # Target world -X aligns exactly with stereo (+Y body) -> 0 deg rotation.
    sel = select_escape_camera_axis([-1.0, 0.0, 0.0], q_yaw90, STEREO_DA3_CAMERA_AXES)
    assert sel.camera_name == "stereo"
    assert sel.rotation_angle_deg == pytest.approx(0.0, abs=1e-6)

    # Target world -Y is 90 deg from stereo (-X) and 180 deg from da3 (+Y) -> picks stereo (90 deg).
    sel_neg_y = select_escape_camera_axis([0.0, -1.0, 0.0], q_yaw90, STEREO_DA3_CAMERA_AXES)
    assert sel_neg_y.camera_name == "stereo"
    assert sel_neg_y.rotation_angle_deg == pytest.approx(90.0, abs=1e-6)
    assert geodesic_angle(q_yaw90, sel_neg_y.target_quat) == pytest.approx(math.radians(90.0), abs=1e-6)
    assert np.allclose(quat_rotate(sel_neg_y.target_quat, sel_neg_y.axis_body), [0.0, -1.0, 0.0], atol=1e-6)
    assert is_camera_aligned([0.0, -1.0, 0.0], q_yaw90, STEREO_DA3_CAMERA_AXES, max_angle_deg=15.0) is False


def test_select_escape_camera_axis_single_camera():
    """Single-camera configuration always selects that camera axis and handles 180 deg flip."""
    q_id = np.array([0.0, 0.0, 0.0, 1.0])

    # Single main (+X) looking toward +Y -> 90 deg rotation.
    sel_main = select_escape_camera_axis([0.0, 1.0, 0.0], q_id, SINGLE_MAIN_CAMERA_AXES)
    assert sel_main.camera_name == "main"
    assert np.allclose(sel_main.axis_body, [1.0, 0.0, 0.0], atol=1e-9)
    assert sel_main.rotation_angle_deg == pytest.approx(90.0, abs=1e-6)
    assert np.allclose(quat_rotate(sel_main.target_quat, sel_main.axis_body), [0.0, 1.0, 0.0], atol=1e-6)

    # Single stereo (+Y) looking toward -Y -> 180 deg flip without NaN.
    sel_stereo = select_escape_camera_axis([0.0, -1.0, 0.0], q_id, SINGLE_STEREO_CAMERA_AXES)
    assert sel_stereo.camera_name == "stereo"
    assert sel_stereo.rotation_angle_deg == pytest.approx(180.0, abs=1e-6)
    assert np.all(np.isfinite(sel_stereo.target_quat))
    assert np.allclose(quat_rotate(sel_stereo.target_quat, sel_stereo.axis_body), [0.0, -1.0, 0.0], atol=1e-6)


def _make_forward_cone_state_fn(
    p0,
    direction,
    half_angle_deg: float = 45.0,
    camera_offset_m: float = 0.0,
):
    """Simulate a forward-looking camera cone: KNOWN_FREE inside cone, UNKNOWN elsewhere."""
    origin = np.asarray(p0, dtype=float)
    u = np.asarray(direction, dtype=float)
    u = u / np.linalg.norm(u)
    half_rad = math.radians(half_angle_deg)

    def _state(pt):
        rel = np.asarray(pt, dtype=float) - origin
        s = float(np.dot(rel, u))
        z_cam = s - camera_offset_m
        if z_cam <= 0.0:
            return 1  # Behind camera lens -> UNKNOWN
        r_perp = float(np.linalg.norm(rel - s * u))
        if math.atan2(r_perp, z_cam) <= half_rad:
            return 0  # Inside forward FOV -> KNOWN_FREE
        return 1  # Outside lateral FOV -> UNKNOWN

    return _state


def test_segment_known_free_forward_fov_cone_allows_rear_and_outside_unknown():
    """Forward 45-deg cone KNOWN_FREE passes even when rear hemisphere & outside-FOV are UNKNOWN."""
    # Body-centered 45-deg cone
    grid_p0 = _MockDepthGrid(
        state_fn=_make_forward_cone_state_fn([0, 0, 0], [1, 0, 0], half_angle_deg=45.0),
        last_seen_fn=lambda _p: 10.0,
        depth_ttl_s=4.5,
    )
    assert segment_known_free(
        grid_p0, [0, 0, 0], [1, 0, 0], length_m=0.25, robot_radius_m=0.10, now_s=11.0
    ) is True
    assert segment_known_free(
        grid_p0, [0, 0, 0], [1, 0, 0], length_m=0.06, robot_radius_m=0.10, now_s=11.0
    ) is True

    # Camera offset 0.14 m ahead of body center (matching ib2.urdf cameraF/cameraL)
    grid_cam = _MockDepthGrid(
        state_fn=_make_forward_cone_state_fn(
            [0, 0, 0], [1, 0, 0], half_angle_deg=40.0, camera_offset_m=0.14
        ),
        last_seen_fn=lambda _p: 10.0,
        depth_ttl_s=4.5,
    )
    assert segment_known_free(
        grid_cam,
        [0, 0, 0],
        [1, 0, 0],
        length_m=0.06,
        robot_radius_m=0.10,
        now_s=11.0,
        fov_half_angle_deg=20.0,
        camera_offset_m=0.14,
    ) is True


def test_segment_known_free_forward_fov_cone_rejects_forward_unknown():
    """Returns False if any UNKNOWN region remains inside the forward-visible cone."""
    base_fn = _make_forward_cone_state_fn([0, 0, 0], [1, 0, 0], half_angle_deg=45.0)
    grid = _MockDepthGrid(
        state_fn=lambda p: 1 if p[0] > 0.20 else base_fn(p),
    )
    assert segment_known_free(
        grid, [0, 0, 0], [1, 0, 0], length_m=0.25, robot_radius_m=0.10
    ) is False


def test_segment_known_free_forward_fov_cone_rejects_lateral_and_forward_occupied():
    """Any OCCUPIED cell in the forward swept capsule (even outside FOV cone) vetoes PUSH."""
    base_fn = _make_forward_cone_state_fn([0, 0, 0], [1, 0, 0], half_angle_deg=45.0)

    # Lateral obstacle at (0.05, 0.09, 0.0): outside 45-deg cone (atan2(0.09, 0.05) = 61 deg)
    # but inside the r=0.10 swept capsule -> MUST return False.
    lat_obs = np.array([0.05, 0.09, 0.0])
    grid_lat = _MockDepthGrid(
        state_fn=lambda p: 2 if np.linalg.norm(p - lat_obs) <= 0.03 else base_fn(p),
    )
    assert segment_known_free(
        grid_lat, [0, 0, 0], [1, 0, 0], length_m=0.25, robot_radius_m=0.10
    ) is False

    # Forward obstacle on cap at (0.30, 0.0, 0.0) -> MUST return False.
    fwd_obs = np.array([0.30, 0.0, 0.0])
    grid_fwd = _MockDepthGrid(
        state_fn=lambda p: 2 if np.linalg.norm(p - fwd_obs) <= 0.03 else base_fn(p),
    )
    assert segment_known_free(
        grid_fwd, [0, 0, 0], [1, 0, 0], length_m=0.25, robot_radius_m=0.10
    ) is False


def test_segment_known_free_short_segment_non_vacuous_forward_probe():
    """Short segment with length+radius <= camera_offset never passes vacuously on UNKNOWN."""
    grid_unknown = _MockDepthGrid(state_fn=lambda _p: 1)
    assert segment_known_free(
        grid_unknown,
        [0, 0, 0],
        [1, 0, 0],
        length_m=0.02,
        robot_radius_m=0.10,
        fov_half_angle_deg=20.0,
        camera_offset_m=0.14,
    ) is False

    grid_cone = _MockDepthGrid(
        state_fn=_make_forward_cone_state_fn(
            [0, 0, 0], [1, 0, 0], half_angle_deg=40.0, camera_offset_m=0.14
        ),
    )
    assert segment_known_free(
        grid_cone,
        [0, 0, 0],
        [1, 0, 0],
        length_m=0.02,
        robot_radius_m=0.10,
        fov_half_angle_deg=20.0,
        camera_offset_m=0.14,
    ) is True


def test_segment_known_free_forward_cone_and_short_probe_enforce_ttl():
    """Both forward-FOV cone checks and the short-segment probe enforce depth TTL."""
    grid = _MockDepthGrid(
        state_fn=_make_forward_cone_state_fn(
            [0, 0, 0], [1, 0, 0], half_angle_deg=40.0, camera_offset_m=0.14
        ),
        last_seen_fn=lambda _p: 10.0,
        depth_ttl_s=4.5,
    )
    # Expired on normal segment (age = 5.0 > 4.5) -> False
    assert segment_known_free(
        grid, [0, 0, 0], [1, 0, 0], length_m=0.10, robot_radius_m=0.10,
        now_s=15.0, fov_half_angle_deg=20.0, camera_offset_m=0.14,
    ) is False
    # Expired on short-segment fallback probe (length+radius <= camera_offset) -> False
    assert segment_known_free(
        grid, [0, 0, 0], [1, 0, 0], length_m=0.02, robot_radius_m=0.10,
        now_s=15.0, fov_half_angle_deg=20.0, camera_offset_m=0.14,
    ) is False
