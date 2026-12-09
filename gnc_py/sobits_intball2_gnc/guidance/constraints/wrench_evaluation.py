#!/usr/bin/env python3
"""Shared 3-DoF / 6-DoF 24-facet wrench-envelope evaluation utilities (ROS-agnostic).

Provides a single reusable pipeline from sampled attitude sequences ``q(t)`` to
body-frame angular rates ``(omega, omega_dot)``, 6-DoF body wrenches
``[F_body; tau_body]`` (``F_body = m R(q)^T a_world``,
``tau_body = I omega_dot + omega x (I omega)``), and 24-facet polytope usage
``max_i (F_i . w) / g_i`` so ``MincoTrajectory``, ``ToppraTrajectory``,
and future planners share identical feasibility checks.
"""
import numpy as np

from sobits_intball2_gnc.control.utils.quat_math import (
    quat_conj,
    quat_log,
    quat_mul,
    quat_rotate,
    rotvec_rates_to_body_rates,
    unwrap_rotvec,
)
from sobits_intball2_gnc.guidance.constraints.actuation_envelope import wrench_usage


def _normalize_quats(quats):
    q = np.asarray(quats, dtype=float)
    if q.ndim != 2 or q.shape[1] != 4:
        raise ValueError("quats must have shape (N, 4), got %s" % (q.shape,))
    norms = np.linalg.norm(q, axis=1, keepdims=True)
    if np.any(norms < 1e-12):
        raise ValueError("quats contains a zero-norm quaternion")
    return q / norms


def angular_rates_from_quaternions(times, quats):
    """Estimate body-frame ``(omegas, omega_dots)`` from a sampled quaternion sequence.

    Args:
        times: 1D strictly increasing timestamps of shape ``(N,)``, ``N >= 1``.
        quats: Unit quaternions ``[x, y, z, w]`` of shape ``(N, 4)``.

    Returns:
        Tuple ``(omegas, omega_dots)``, each of shape ``(N, 3)`` in the body frame.
    """
    t = np.asarray(times, dtype=float)
    if t.ndim != 1 or t.size < 1:
        raise ValueError("times must be a non-empty 1D array")
    q = _normalize_quats(quats)
    n = t.size
    if q.shape[0] != n:
        raise ValueError("times (%d) and quats (%d) length mismatch" % (n, q.shape[0]))
    if n == 1:
        return np.zeros((1, 3), dtype=float), np.zeros((1, 3), dtype=float)
    if np.any(np.diff(t) <= 0.0):
        raise ValueError("times must be strictly increasing")

    q0_conj = quat_conj(q[0])
    rotvecs = np.zeros((n, 3), dtype=float)
    for i in range(1, n):
        raw_rv = quat_log(quat_mul(q0_conj, q[i]))
        rotvecs[i] = unwrap_rotvec(raw_rv, rotvecs[i - 1])

    edge_order = 2 if n >= 3 else 1
    rv_dot = np.gradient(rotvecs, t, axis=0, edge_order=edge_order)
    rv_ddot = np.gradient(rv_dot, t, axis=0, edge_order=edge_order)

    omegas = np.zeros((n, 3), dtype=float)
    omega_dots = np.zeros((n, 3), dtype=float)
    for i in range(n):
        omegas[i], omega_dots[i] = rotvec_rates_to_body_rates(
            rotvecs[i], rv_dot[i], rv_ddot[i]
        )
    return omegas, omega_dots


def _inertia_mul(inertia, vec):
    """Multiply scalar, diagonal ``(3,)``, or matrix ``(3, 3)`` inertia by ``vec`` ``(N, 3)``."""
    arr = np.asarray(inertia, dtype=float)
    if arr.ndim == 0:
        return float(arr) * vec
    if arr.shape == (3,):
        return vec * arr[None, :]
    if arr.shape == (3, 3):
        return vec @ arr.T
    raise ValueError("inertia must be scalar, shape (3,), or shape (3, 3); got %s" % (arr.shape,))


def compute_body_wrenches(accels_world, quats, omegas_body, omega_dots_body, mass, inertia):
    """Compute 6-DoF body-frame wrenches ``[Fx, Fy, Fz, Tx, Ty, Tz]``.

    Supports either a single sample (``(3,)`` / ``(4,)`` -> ``(6,)``) or a batch
    of ``N`` samples (``(N, 3)`` / ``(N, 4)`` -> ``(N, 6)``).
    """
    a_arr = np.asarray(accels_world, dtype=float)
    single = a_arr.ndim == 1
    a = np.atleast_2d(a_arr)
    q = _normalize_quats(np.atleast_2d(np.asarray(quats, dtype=float)))
    omega = np.atleast_2d(np.asarray(omegas_body, dtype=float))
    omega_dot = np.atleast_2d(np.asarray(omega_dots_body, dtype=float))
    n = a.shape[0]
    if a.shape != (n, 3) or q.shape != (n, 4) or omega.shape != (n, 3) or omega_dot.shape != (n, 3):
        raise ValueError("inconsistent shapes for accels_world/quats/omegas_body/omega_dots_body")

    m = float(mass)
    forces = np.empty((n, 3), dtype=float)
    for i in range(n):
        forces[i] = m * quat_rotate(quat_conj(q[i]), a[i])

    i_omega = _inertia_mul(inertia, omega)
    torques = _inertia_mul(inertia, omega_dot) + np.cross(omega, i_omega)
    wrenches = np.hstack([forces, torques])
    return wrenches[0] if single else wrenches


def evaluate_3dof_wrench_usage(F, g, accels_world, q_fixed, mass):
    """Evaluate 24-facet wrench usage for translational accelerations under a fixed attitude."""
    a_arr = np.asarray(accels_world, dtype=float)
    single = a_arr.ndim == 1
    a = np.atleast_2d(a_arr)
    n = a.shape[0]
    q = np.broadcast_to(np.asarray(q_fixed, dtype=float), (n, 4))
    zeros = np.zeros((n, 3), dtype=float)
    wrenches = compute_body_wrenches(a, q, zeros, zeros, mass, 0.0)
    usage = wrench_usage(F, g, wrenches)
    return float(usage[0]) if single else usage


def evaluate_6dof_wrench_usage(F, g, times, accels_world, quats, mass, inertia,
                               omegas_body=None, omega_dots_body=None):
    """Evaluate per-sample 6-DoF 24-facet wrench usage along a sampled trajectory.

    When ``omegas_body`` or ``omega_dots_body`` is omitted, both are derived from
    ``(times, quats)`` via :func:`angular_rates_from_quaternions`.
    """
    if omegas_body is None or omega_dots_body is None:
        omegas_est, omega_dots_est = angular_rates_from_quaternions(times, quats)
        if omegas_body is None:
            omegas_body = omegas_est
        if omega_dots_body is None:
            omega_dots_body = omega_dots_est
    wrenches = compute_body_wrenches(
        accels_world, quats, omegas_body, omega_dots_body, mass, inertia
    )
    return wrench_usage(F, g, wrenches)


def evaluate_trajectory_6dof_wrench_usage(trajectory, F, g, mass, inertia,
                                          start_s=0.0, step_s=0.1):
    """Peak 6-DoF 24-facet wrench usage of ``trajectory`` on ``[start_s, duration]``.

    Uses ``trajectory.sample_body_angular(t)`` when available (e.g.
    ``MincoTrajectory``, ``ToppraTrajectory``); otherwise differentiates
    ``sample(t)``'s quaternion sequence via
    :func:`angular_rates_from_quaternions`.
    """
    end = float(trajectory.global_total_duration)
    t0 = min(float(start_s), end)
    step = float(step_s)
    if step <= 0.0:
        raise ValueError("step_s must be positive")
    times = np.arange(t0, end + step, step)
    if times.size == 0:
        times = np.array([t0], dtype=float)

    accels = np.empty((times.size, 3), dtype=float)
    quats = np.empty((times.size, 4), dtype=float)
    has_body_angular = hasattr(trajectory, "sample_body_angular")
    omegas = np.empty((times.size, 3), dtype=float) if has_body_angular else None
    omega_dots = np.empty((times.size, 3), dtype=float) if has_body_angular else None

    for i, t in enumerate(times):
        _, _, a, q = trajectory.sample(float(t))
        accels[i] = np.asarray(a, dtype=float)
        quats[i] = np.asarray(q, dtype=float)
        if has_body_angular:
            omega, alpha = trajectory.sample_body_angular(float(t))
            omegas[i] = np.asarray(omega, dtype=float)
            omega_dots[i] = np.asarray(alpha, dtype=float)

    usage = evaluate_6dof_wrench_usage(
        F,
        g,
        times,
        accels,
        quats,
        mass,
        inertia,
        omegas_body=omegas,
        omega_dots_body=omega_dots,
    )
    return float(np.max(usage))
