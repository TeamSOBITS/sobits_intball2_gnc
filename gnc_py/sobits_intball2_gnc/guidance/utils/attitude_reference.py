#!/usr/bin/env python3
"""Unified attitude reference utilities (ROS-agnostic).

Supports the three shared attitude modes:
- ``"fixed"``: hold the previous / initial quaternion unchanged.
- ``"face_travel"``: point ``forward_axis`` (body frame) along ``v_des(t)``;
  below ``speed_threshold`` hold ``prev_q_des``.
- ``"look_at"``: point ``forward_axis`` (body frame) from ``own_pos`` toward
  ``target_pos``; if ``target_pos`` is unavailable (``None``) or within
  ``min_distance`` (near singularity), hold ``prev_q_des``.

Both ``compute_q_des`` and ``compute_look_at_q_des`` share roll preservation
(``_preserve_roll``) and geodesic angular-rate limiting (``_rate_limited_step``).

Quaternions are ``[x, y, z, w]`` and represent the body's orientation in the
reference frame (i.e. ``quat_rotate(q, v_body) == v_ref``), matching
:mod:`sobits_intball2_gnc.control.utils.quat_math`.
"""
import numpy as np

from sobits_intball2_gnc.control.utils.quat_math import quat_conj, quat_mul

IDENTITY_QUAT = np.array([0.0, 0.0, 0.0, 1.0])
ATTITUDE_MODES = frozenset({"fixed", "face_travel", "look_at"})
DEFAULT_LOOK_AT_MIN_DISTANCE = 1e-3


def resolve_attitude_mode(attitude_mode=None, face_travel=True):
    """Normalize ``(attitude_mode, face_travel)`` to one of ``ATTITUDE_MODES``."""
    if attitude_mode is None:
        return "face_travel" if face_travel else "fixed"
    mode = str(attitude_mode)
    if mode not in ATTITUDE_MODES:
        raise ValueError(
            "attitude_mode must be one of %s (got %r)" % (sorted(ATTITUDE_MODES), attitude_mode)
        )
    return mode


def _hold_quat(prev_q_des):
    return IDENTITY_QUAT.copy() if prev_q_des is None else np.asarray(prev_q_des, dtype=float)


def _align_axis_q_des(direction, threshold, prev_q_des, forward_axis=(1.0, 0.0, 0.0),
                      dt=None, max_angular_rate=None):
    """Point ``forward_axis`` along ``direction`` with hold, roll preservation, and rate limit."""
    direction = np.asarray(direction, dtype=float)
    if direction.shape != (3,) or not np.all(np.isfinite(direction)):
        return _hold_quat(prev_q_des)
    norm = float(np.linalg.norm(direction))
    if norm < float(threshold) or norm <= 0.0:
        return _hold_quat(prev_q_des)

    forward_axis = np.asarray(forward_axis, dtype=float)
    axis_norm = float(np.linalg.norm(forward_axis))
    if axis_norm < 1e-12:
        raise ValueError("forward_axis must be non-zero")
    forward_axis = forward_axis / axis_norm

    target = _shortest_arc_quat(forward_axis, direction / norm)
    if prev_q_des is None:
        return target

    prev_q_des = np.asarray(prev_q_des, dtype=float)
    target = _preserve_roll(target, forward_axis, prev_q_des)

    if dt is None or max_angular_rate is None:
        return target

    return _rate_limited_step(prev_q_des, target, float(max_angular_rate) * float(dt))


def compute_q_des(v_des, prev_q_des, speed_threshold, forward_axis=(1.0, 0.0, 0.0),
                  dt=None, max_angular_rate=None):
    """Return ``q_des`` that points ``forward_axis`` (body frame) along ``v_des``.

    ``v_des`` is a reference-frame velocity vector. If its norm is below
    ``speed_threshold``, ``prev_q_des`` is returned unchanged (``None`` falls
    back to the identity quaternion, e.g. for the very first sample).

    When ``prev_q_des`` is given, the free roll about ``forward_axis`` is
    preserved via :func:`_preserve_roll`, and when both ``dt`` and
    ``max_angular_rate`` [rad/s] are given the step is rate-limited via
    :func:`_rate_limited_step`.
    """
    return _align_axis_q_des(
        v_des,
        speed_threshold,
        prev_q_des,
        forward_axis=forward_axis,
        dt=dt,
        max_angular_rate=max_angular_rate,
    )


def compute_look_at_q_des(own_pos, target_pos, prev_q_des, forward_axis=(1.0, 0.0, 0.0),
                          min_distance=DEFAULT_LOOK_AT_MIN_DISTANCE,
                          dt=None, max_angular_rate=None):
    """Return ``q_des`` that points ``forward_axis`` (body frame) from ``own_pos``
    toward ``target_pos`` with roll preservation, rate limiting, and singularity hold.

    If ``target_pos`` or ``own_pos`` is ``None`` (e.g. TF missing), contains
    non-finite values, or ``||target_pos - own_pos|| < min_distance``,
    ``prev_q_des`` is held unchanged (falling back to ``IDENTITY_QUAT`` when
    ``prev_q_des`` is ``None``).
    """
    if own_pos is None or target_pos is None:
        return _hold_quat(prev_q_des)
    own_pos = np.asarray(own_pos, dtype=float)
    target_pos = np.asarray(target_pos, dtype=float)
    if own_pos.shape != (3,) or target_pos.shape != (3,):
        return _hold_quat(prev_q_des)
    return _align_axis_q_des(
        target_pos - own_pos,
        min_distance,
        prev_q_des,
        forward_axis=forward_axis,
        dt=dt,
        max_angular_rate=max_angular_rate,
    )


def compute_attitude_q_des(attitude_mode, *, prev_q_des, v_des=None, own_pos=None,
                           target_pos=None, speed_threshold=0.02,
                           forward_axis=(1.0, 0.0, 0.0),
                           min_distance=DEFAULT_LOOK_AT_MIN_DISTANCE,
                           dt=None, max_angular_rate=None):
    """Dispatch ``q_des`` computation for ``fixed``, ``face_travel``, or ``look_at``."""
    mode = resolve_attitude_mode(attitude_mode)
    if mode == "fixed":
        return _hold_quat(prev_q_des)
    if mode == "face_travel":
        if v_des is None:
            return _hold_quat(prev_q_des)
        return compute_q_des(
            v_des,
            prev_q_des,
            speed_threshold,
            forward_axis=forward_axis,
            dt=dt,
            max_angular_rate=max_angular_rate,
        )
    return compute_look_at_q_des(
        own_pos,
        target_pos,
        prev_q_des,
        forward_axis=forward_axis,
        min_distance=min_distance,
        dt=dt,
        max_angular_rate=max_angular_rate,
    )


def compute_look_at_quat(own_pos, target_pos, forward_axis=(1.0, 0.0, 0.0)):
    """Return the quaternion that points ``forward_axis`` (body frame) at
    ``target_pos`` from ``own_pos`` (both in the same reference frame).

    A one-shot version of the "look at a point" policy (docs/
    movement_mode_design.md): unlike :func:`compute_look_at_q_des`, there is no
    ``prev_q_des``/rate-limiting/singularity-hold here.

    Raises ``ValueError`` if ``own_pos`` and ``target_pos`` coincide (no
    direction to look at).
    """
    own_pos = np.asarray(own_pos, dtype=float)
    target_pos = np.asarray(target_pos, dtype=float)
    direction = target_pos - own_pos
    distance = np.linalg.norm(direction)
    if distance < 1e-9:
        raise ValueError("own_pos and target_pos coincide; no look-at direction")
    return _shortest_arc_quat(np.asarray(forward_axis, dtype=float), direction / distance)


def compute_camera_relative_quat(q_target, from_axis, to_axis):
    """Return ``q`` such that ``to_axis`` (body frame) ends up pointing where
    ``from_axis`` would have pointed under ``q_target``.

    Use case: ``align_at_arrival`` wants "whatever the main camera would
    have seen facing ``q_target``, but through a different camera" (docs/
    movement_mode_design.md). ``from_axis``/``to_axis`` are two body-frame
    unit vectors (e.g. ``camera_forward_axis["main"]``/``["stereo"]``).
    When they're equal this returns ``q_target`` unchanged.
    """
    offset = _shortest_arc_quat(
        np.asarray(from_axis, dtype=float), np.asarray(to_axis, dtype=float)
    )
    return quat_mul(np.asarray(q_target, dtype=float), quat_conj(offset))


def _rate_limited_step(q_from, q_to, max_angle):
    """Step from ``q_from`` toward ``q_to`` by at most ``max_angle`` radians.

    ``max_angle`` is measured as the geodesic angle between the two
    orientations (``2*arccos(|dot(q_from, q_to)|)``, matching the metric used
    for tracking-error measurement elsewhere in this package). Returns
    ``q_to`` unchanged if it is already within ``max_angle`` of ``q_from``.
    """
    dot = np.dot(q_from, q_to)
    if dot < 0.0:
        # Double cover: q_to and -q_to represent the same orientation: pick
        # whichever sign is the shorter arc from q_from.
        q_to = -q_to
        dot = -dot
    dot = np.clip(dot, -1.0, 1.0)
    angle = 2.0 * np.arccos(dot)
    if angle <= max_angle or angle < 1e-9:
        return q_to
    return _slerp(q_from, q_to, max_angle / angle)


def _slerp(q0, q1, t):
    """Spherical linear interpolation between unit quaternions ``q0``/``q1``.

    Assumes the caller has already resolved the double-cover sign ambiguity
    (``dot(q0, q1) >= 0``), so this always takes the shorter arc.
    """
    dot = float(np.clip(np.dot(q0, q1), -1.0, 1.0))
    if dot > 0.9995:
        # Nearly identical: linear interpolation avoids a near-zero sin(theta_0)
        # division below.
        result = q0 + t * (q1 - q0)
        return result / np.linalg.norm(result)
    theta_0 = np.arccos(dot)
    theta = theta_0 * t
    sin_theta_0 = np.sin(theta_0)
    s0 = np.cos(theta) - dot * np.sin(theta) / sin_theta_0
    s1 = np.sin(theta) / sin_theta_0
    return s0 * q0 + s1 * q1


def _preserve_roll(q_ref, axis, reference_q):
    """Re-express ``q_ref``'s free rotation about ``axis`` to match ``reference_q``."""
    q_diff = quat_mul(quat_conj(q_ref), reference_q)
    proj = np.dot(q_diff[:3], axis) * axis
    twist = np.array([proj[0], proj[1], proj[2], q_diff[3]])
    norm = np.linalg.norm(twist)
    if norm < 1e-9:
        return q_ref
    twist = twist / norm
    return quat_mul(q_ref, twist)


def _shortest_arc_quat(a, b):
    """Quaternion ``q`` with minimal rotation such that ``quat_rotate(q, a) == b``.

    ``a`` and ``b`` must be unit vectors.
    """
    cross = np.cross(a, b)
    dot = np.dot(a, b)

    if dot < -1.0 + 1e-9:
        # a and b point in opposite directions: cross/dot degenerate to zero,
        # so pick an arbitrary axis orthogonal to a for the 180-degree turn.
        ortho = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(ortho) < 1e-6:
            ortho = np.cross(a, [0.0, 1.0, 0.0])
        ortho = ortho / np.linalg.norm(ortho)
        return np.array([ortho[0], ortho[1], ortho[2], 0.0])

    q = np.array([cross[0], cross[1], cross[2], dot + 1.0])
    return q / np.linalg.norm(q)
