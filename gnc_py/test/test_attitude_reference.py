"""Unit tests for guidance/utils/attitude_reference.py (plain-value, no ROS)."""
import numpy as np

from sobits_intball2_gnc.control.utils.quat_math import quat_rotate
import pytest
from sobits_intball2_gnc.guidance.utils.attitude_reference import (
    IDENTITY_QUAT,
    compute_attitude_q_des,
    compute_camera_relative_quat,
    compute_look_at_q_des,
    compute_look_at_quat,
    compute_q_des,
    resolve_attitude_mode,
)

FORWARD = (1.0, 0.0, 0.0)


def test_low_speed_holds_previous_q_des():
    prev = np.array([0.0, 0.0, 0.7071, 0.7071])
    q = compute_q_des([0.001, 0.0, 0.0], prev, speed_threshold=0.05)
    assert np.allclose(q, prev)


def test_low_speed_with_no_previous_defaults_to_identity():
    q = compute_q_des([0.0, 0.0, 0.0], None, speed_threshold=0.05)
    assert np.allclose(q, IDENTITY_QUAT)


def test_already_aligned_gives_identity():
    q = compute_q_des([2.0, 0.0, 0.0], None, speed_threshold=0.05, forward_axis=FORWARD)
    assert np.allclose(q, IDENTITY_QUAT)


def test_points_forward_axis_along_v_des():
    v_des = [0.0, 1.0, 0.0]
    q = compute_q_des(v_des, None, speed_threshold=0.05, forward_axis=FORWARD)
    rotated = quat_rotate(q, np.array(FORWARD))
    assert np.allclose(rotated, [0.0, 1.0, 0.0], atol=1e-9)


def test_diagonal_direction():
    v_des = [1.0, 1.0, 0.0]
    q = compute_q_des(v_des, None, speed_threshold=0.05, forward_axis=FORWARD)
    rotated = quat_rotate(q, np.array(FORWARD))
    expected = np.array(v_des) / np.linalg.norm(v_des)
    assert np.allclose(rotated, expected, atol=1e-9)


def test_antiparallel_direction_is_valid_unit_quaternion():
    v_des = [-1.0, 0.0, 0.0]
    q = compute_q_des(v_des, None, speed_threshold=0.05, forward_axis=FORWARD)
    assert np.isclose(np.linalg.norm(q), 1.0)
    rotated = quat_rotate(q, np.array(FORWARD))
    assert np.allclose(rotated, [-1.0, 0.0, 0.0], atol=1e-9)


def test_speed_exactly_at_threshold_updates():
    q = compute_q_des([0.05, 0.0, 0.0], None, speed_threshold=0.05, forward_axis=FORWARD)
    assert np.allclose(q, IDENTITY_QUAT)


def _geodesic_angle(q_a, q_b):
    dot = float(np.clip(abs(np.dot(q_a, q_b)), -1.0, 1.0))
    return 2.0 * np.arccos(dot)


def test_rate_limit_caps_a_large_direction_reversal():
    # Facing +X (identity); v_des reverses to -X, which would otherwise
    # demand a full 180-degree jump in one tick.
    prev = IDENTITY_QUAT.copy()
    q = compute_q_des([-1.0, 0.0, 0.0], prev, speed_threshold=0.05,
                       forward_axis=FORWARD, dt=0.02, max_angular_rate=np.radians(20.0))
    stepped = _geodesic_angle(prev, q)
    assert stepped <= np.radians(20.0) * 0.02 + 1e-9


def test_rate_limit_is_no_op_when_target_already_within_reach():
    prev = IDENTITY_QUAT.copy()
    v_des = [1.0, 0.001, 0.0]  # a tiny direction change
    unlimited = compute_q_des(v_des, prev, speed_threshold=0.05, forward_axis=FORWARD)
    limited = compute_q_des(v_des, prev, speed_threshold=0.05, forward_axis=FORWARD,
                             dt=0.02, max_angular_rate=np.radians(20.0))
    assert np.allclose(unlimited, limited, atol=1e-9)


def test_rate_limit_disabled_without_dt_or_max_rate():
    prev = IDENTITY_QUAT.copy()
    v_des = [-1.0, 0.0, 0.0]
    unlimited = compute_q_des(v_des, prev, speed_threshold=0.05, forward_axis=FORWARD)
    same = compute_q_des(v_des, prev, speed_threshold=0.05, forward_axis=FORWARD, dt=0.02)
    assert np.allclose(unlimited, same)


def test_rate_limit_converges_over_repeated_steps():
    # Repeatedly stepping toward a fixed reversed target should monotonically
    # close the gap and eventually reach it.
    prev = IDENTITY_QUAT.copy()
    target_v = [-1.0, 0.0, 0.0]
    dt = 0.02
    max_rate = np.radians(20.0)
    angles = []
    q = prev
    for _ in range(int(np.pi / (max_rate * dt)) + 5):
        q = compute_q_des(target_v, q, speed_threshold=0.05, forward_axis=FORWARD,
                           dt=dt, max_angular_rate=max_rate)
        full_target = compute_q_des(target_v, None, speed_threshold=0.05, forward_axis=FORWARD)
        angles.append(_geodesic_angle(q, full_target))
    assert angles[-1] < 1e-6
    assert all(a2 <= a1 + 1e-9 for a1, a2 in zip(angles, angles[1:]))


def test_preserves_current_roll_instead_of_shortest_arc_convention():
    # Facing +X with a 90-degree roll baked in (rotation about +X itself).
    prev = np.array([np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)])
    v_des = [0.0, 1.0, 0.0]
    q = compute_q_des(v_des, prev, speed_threshold=0.05, forward_axis=FORWARD)
    # Still points forward_axis along v_des (the actual task).
    rotated = quat_rotate(q, np.array(FORWARD))
    assert np.allclose(rotated, [0.0, 1.0, 0.0], atol=1e-9)
    # But unlike the plain shortest-arc solution, some other body axis that
    # was fixed relative to `prev`'s roll (here, +Z) should have moved
    # continuously with the roll already present in `prev`, not jumped to
    # whatever the shortest-arc convention happens to produce.
    plain = compute_q_des(v_des, None, speed_threshold=0.05, forward_axis=FORWARD)
    z_axis = np.array([0.0, 0.0, 1.0])
    assert not np.allclose(quat_rotate(q, z_axis), quat_rotate(plain, z_axis), atol=1e-3)


def test_preserve_roll_is_noop_when_prev_has_no_twist_about_axis():
    # prev is a pure heading change from identity with zero roll about
    # forward_axis -- nothing to preserve, so behaves like the old plain
    # shortest-arc result.
    prev = IDENTITY_QUAT.copy()
    v_des = [0.0, 1.0, 0.0]
    q = compute_q_des(v_des, prev, speed_threshold=0.05, forward_axis=FORWARD)
    plain = compute_q_des(v_des, None, speed_threshold=0.05, forward_axis=FORWARD)
    assert np.allclose(q, plain, atol=1e-9)


def test_compute_look_at_quat_points_forward_axis_at_target():
    own_pos = [0.0, 0.0, 0.0]
    target_pos = [0.0, 2.0, 0.0]
    q = compute_look_at_quat(own_pos, target_pos, forward_axis=FORWARD)
    rotated = quat_rotate(q, np.array(FORWARD))
    assert np.allclose(rotated, [0.0, 1.0, 0.0], atol=1e-9)


def test_compute_look_at_quat_already_aligned_gives_identity():
    q = compute_look_at_quat([0.0, 0.0, 0.0], [3.0, 0.0, 0.0], forward_axis=FORWARD)
    assert np.allclose(q, IDENTITY_QUAT)


def test_compute_look_at_quat_raises_when_positions_coincide():
    with np.testing.assert_raises(ValueError):
        compute_look_at_quat([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], forward_axis=FORWARD)


STEREO = (0.0, 1.0, 0.0)


def test_compute_camera_relative_quat_same_axis_returns_target_unchanged():
    q_target = np.array([0.1, 0.2, 0.3, np.sqrt(1 - 0.1**2 - 0.2**2 - 0.3**2)])
    q = compute_camera_relative_quat(q_target, FORWARD, FORWARD)
    assert np.allclose(q, q_target)


def test_compute_camera_relative_quat_points_to_axis_at_what_from_axis_would_see():
    q_target = IDENTITY_QUAT.copy()
    q = compute_camera_relative_quat(q_target, FORWARD, STEREO)
    # Under q_target, FORWARD (body +X) points along world +X. The result
    # should instead point STEREO (body +Y) along that same world +X.
    rotated = quat_rotate(q, np.array(STEREO))
    expected = quat_rotate(q_target, np.array(FORWARD))
    assert np.allclose(rotated, expected, atol=1e-9)


def test_compute_camera_relative_quat_with_non_yaw_target():
    # A pure-yaw target commutes with the main->stereo offset (also a yaw), hiding
    # a reversed multiplication order.
    q_target = np.array([0.2, -0.3, 0.1, np.sqrt(1 - 0.2**2 - 0.3**2 - 0.1**2)])
    q = compute_camera_relative_quat(q_target, FORWARD, STEREO)
    rotated = quat_rotate(q, np.array(STEREO))
    expected = quat_rotate(q_target, np.array(FORWARD))
    assert np.allclose(rotated, expected, atol=1e-9)




def test_compute_look_at_q_des_points_forward_axis_with_roll_preservation_and_rate_limit():
    # Facing +X with 90-deg roll baked in; target is along +Y.
    prev = np.array([np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)])
    q = compute_look_at_q_des([0.0, 0.0, 0.0], [0.0, 2.0, 0.0], prev, forward_axis=FORWARD)
    assert np.allclose(quat_rotate(q, np.array(FORWARD)), [0.0, 1.0, 0.0], atol=1e-9)
    plain = compute_look_at_q_des([0.0, 0.0, 0.0], [0.0, 2.0, 0.0], None, forward_axis=FORWARD)
    z_axis = np.array([0.0, 0.0, 1.0])
    assert not np.allclose(quat_rotate(q, z_axis), quat_rotate(plain, z_axis), atol=1e-3)

    # Rate limit caps a 180-deg turn.
    q_lim = compute_look_at_q_des(
        [0.0, 0.0, 0.0], [-2.0, 0.0, 0.0], IDENTITY_QUAT.copy(),
        forward_axis=FORWARD, dt=0.05, max_angular_rate=np.radians(20.0),
    )
    assert _geodesic_angle(IDENTITY_QUAT, q_lim) <= np.radians(20.0) * 0.05 + 1e-9


def test_compute_look_at_q_des_holds_prev_on_singularity_and_missing_target():
    prev = np.array([0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)])
    # Missing target (e.g. TF dropout)
    assert np.allclose(compute_look_at_q_des([0.0, 0.0, 0.0], None, prev), prev)
    # Near singularity (< min_distance)
    assert np.allclose(
        compute_look_at_q_des([1.0, 2.0, 3.0], [1.0, 2.0, 3.0001], prev, min_distance=1e-3),
        prev,
    )
    # Non-finite target
    assert np.allclose(
        compute_look_at_q_des([0.0, 0.0, 0.0], [np.nan, 0.0, 0.0], prev),
        prev,
    )
    # Stereo camera forward axis
    q_stereo = compute_look_at_q_des([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], None, forward_axis=STEREO)
    assert np.allclose(quat_rotate(q_stereo, np.array(STEREO)), [1.0, 0.0, 0.0], atol=1e-9)


def test_compute_attitude_q_des_dispatches_all_modes():
    prev = np.array([0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)])
    assert np.allclose(compute_attitude_q_des("fixed", prev_q_des=prev, v_des=[1.0, 0.0, 0.0]), prev)
    q_ft = compute_attitude_q_des(
        "face_travel", prev_q_des=IDENTITY_QUAT.copy(), v_des=[0.0, 1.0, 0.0], forward_axis=FORWARD
    )
    assert np.allclose(quat_rotate(q_ft, np.array(FORWARD)), [0.0, 1.0, 0.0], atol=1e-9)
    q_la = compute_attitude_q_des(
        "look_at", prev_q_des=IDENTITY_QUAT.copy(),
        own_pos=[0.0, 0.0, 0.0], target_pos=[0.0, 0.0, 2.0], forward_axis=FORWARD,
    )
    assert np.allclose(quat_rotate(q_la, np.array(FORWARD)), [0.0, 0.0, 1.0], atol=1e-9)
    assert resolve_attitude_mode(None, face_travel=True) == "face_travel"
    assert resolve_attitude_mode(None, face_travel=False) == "fixed"
    with pytest.raises(ValueError, match="attitude_mode"):
        resolve_attitude_mode("invalid")


def test_compute_look_at_camera_offset_body_exact_los_and_near_field_guard():
    own_pos = np.array([1.0, -2.0, 0.5])
    target_pos = np.array([2.5, -1.2, 0.9])
    t_bc_zero = (0.0, 0.0, 0.0)
    t_bc_stereo = np.array([0.14, 0.05, 0.0])

    # Default (0,0,0) matches body-center aiming identically
    q_default = compute_look_at_q_des(own_pos, target_pos, None, forward_axis=FORWARD)
    q_zero = compute_look_at_q_des(
        own_pos, target_pos, None, forward_axis=FORWARD, camera_offset_body=t_bc_zero
    )
    assert np.allclose(q_default, q_zero, atol=1e-12)

    # Lateral stereo offset achieves exact 0 deg camera-frame LOS error (both without and with roll preservation)
    for prev in (None, np.array([0.1, -0.2, 0.3, np.sqrt(1.0 - 0.14)])):
        q_off = compute_look_at_q_des(
            own_pos, target_pos, prev, forward_axis=FORWARD, camera_offset_body=t_bc_stereo
        )
        cam_pos = own_pos + quat_rotate(q_off, t_bc_stereo)
        cam_fwd = quat_rotate(q_off, np.array(FORWARD))
        los = target_pos - cam_pos
        los_unit = los / np.linalg.norm(los)
        err_deg = np.degrees(np.arccos(np.clip(np.dot(cam_fwd, los_unit), -1.0, 1.0)))
        assert err_deg < 1e-6

    # One-shot compute_look_at_quat and dispatcher compute_attitude_q_des also support camera_offset_body
    q_oneshot = compute_look_at_quat(
        own_pos, target_pos, forward_axis=FORWARD, camera_offset_body=t_bc_stereo
    )
    cam_pos = own_pos + quat_rotate(q_oneshot, t_bc_stereo)
    los = target_pos - cam_pos
    assert np.allclose(
        quat_rotate(q_oneshot, np.array(FORWARD)), los / np.linalg.norm(los), atol=1e-9
    )

    q_disp = compute_attitude_q_des(
        "look_at", prev_q_des=None, own_pos=own_pos, target_pos=target_pos,
        forward_axis=FORWARD, camera_offset_body=t_bc_stereo,
    )
    assert np.allclose(q_disp, q_oneshot, atol=1e-12)

    # Near-field singularity guard: dist <= ||t_bc|| + margin falls back cleanly to body-center aiming
    near_target = own_pos + np.array([0.10, 0.05, 0.0])  # dist ~0.112 <= ||t_bc|| (~0.149) + 0.05
    q_near = compute_look_at_q_des(
        own_pos, near_target, None, forward_axis=FORWARD, camera_offset_body=t_bc_stereo
    )
    q_body = compute_look_at_q_des(own_pos, near_target, None, forward_axis=FORWARD)
    assert np.all(np.isfinite(q_near))
    assert np.allclose(q_near, q_body, atol=1e-12)


def test_camera_offset_body_normalization_and_validation_consistency():
    from sobits_intball2_gnc.guidance.evaluation.look_at_metrics import (
        compute_camera_pos_from_body,
        evaluate_look_at_dual,
    )

    own_pos = np.array([10.9, -5.0, 5.0])
    target_pos = np.array([10.9, -7.0, 5.0])
    t_bc_1d = np.array([0.145, 0.036, 0.0])
    t_bc_row = t_bc_1d.reshape(1, 3)
    t_bc_col = t_bc_1d.reshape(3, 1)

    q_1d = compute_look_at_q_des(own_pos, target_pos, None, forward_axis=FORWARD, camera_offset_body=t_bc_1d)
    q_row = compute_look_at_q_des(own_pos, target_pos, None, forward_axis=FORWARD, camera_offset_body=t_bc_row)
    q_col = compute_look_at_q_des(own_pos, target_pos, None, forward_axis=FORWARD, camera_offset_body=t_bc_col)
    np.testing.assert_allclose(q_row, q_1d, atol=1e-12)
    np.testing.assert_allclose(q_col, q_1d, atol=1e-12)

    q_id = np.array([0.0, 0.0, 0.0, 1.0])
    p_1d = compute_camera_pos_from_body(own_pos, q_id, camera_offset_body=t_bc_1d)
    p_row = compute_camera_pos_from_body(own_pos, q_id, camera_offset_body=t_bc_row)
    np.testing.assert_allclose(p_row, p_1d, atol=1e-12)

    for bad_offset in ([0.1, 0.2], [0.1, 0.2, 0.3, 0.4], [float("nan"), 0.0, 0.0], [0.0, float("inf"), 0.0]):
        with pytest.raises(ValueError, match="camera_offset_body"):
            compute_look_at_q_des(own_pos, target_pos, None, forward_axis=FORWARD, camera_offset_body=bad_offset)
        with pytest.raises(ValueError, match="camera_offset_body"):
            compute_camera_pos_from_body(own_pos, q_id, camera_offset_body=bad_offset)
        with pytest.raises(ValueError, match="camera_offset_body"):
            evaluate_look_at_dual([], np.empty((0, 3)), np.empty((0, 4)), target_pos, camera_offset_body=bad_offset)
