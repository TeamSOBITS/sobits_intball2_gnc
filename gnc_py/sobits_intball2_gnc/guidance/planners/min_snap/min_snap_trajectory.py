#!/usr/bin/env python3
"""Minimum-snap position trajectory with a fixed or look-at attitude (ROS-agnostic).

``trajectory_tracking_mode="static_min_snap"`` (``motion_profile: custom`` with ``trajectory_tracking_mode: static_min_snap``)
の軌道．goal を受けた時点で一度だけ解き，
:class:`~sobits_intball2_gnc.guidance.trajectory_tracking.static_trajectory_tracker.StaticTrajectoryTracker`
でそのまま最後まで追う（``static_minco`` と同じ形）．

位置は Mellinger & Kumar (2011) の多区間 minimum snap
（:mod:`~sobits_intball2_gnc.guidance.planners.min_snap.min_snap_trajectory_generator`）:
    1. 区間時間を区間の長さに比例して決める（``T_i = |Δp_i| / v_max``）
    2. ``optimize`` なら合計時間を変えずに比を最適化（論文 V-C (14)）
    3. 全区間を同じ倍率で伸び縮みさせ，``max|v| = v_max`` か
       ``max|a| = a_max`` のどちらかちょうどにする（論文 V-A-1）
    4. その区間時間で QP（論文 (10)(11)）を解く

姿勢は既定では移動中ずっと ``q0``（出発時の姿勢）のまま．``face_travel`` には対応しない
（到着後の姿勢合わせは ``align_at_arrival`` が受け持つ）．

``look_at_target`` を渡すと，姿勢は位置から決める: ``q(t) = look_at(p(t))``．
``p(t)`` から注視点への方向に ``forward_axis``（カメラ軸）を向け，カメラ軸まわりの
回転（ロール）は ``q0`` に合わせる（:func:`compute_look_at_q_des` に ``prev_q_des=q0``）．
姿勢を別に計画しないので，計画上の視線誤差は 0．``ω``・``ω̇`` は ``q(t)`` の
中心差分で求める．姿勢は位置の通り道だけで決まるため，時間を α 倍しても姿勢の
通り道は変わらず，``ω`` は 1/α，``ω̇`` は 1/α² になる（等方慣性ならジャイロ項
``ω×Iω`` は 0）．したがって下の時間スケーリング（案 A）がトルク込みでそのまま成り立つ．
経路が注視点に ``look_at_min_distance`` より近づく場合は計画失敗とする．

制約は既定では ``|v| <= v_max`` と ``|a| <= a_max`` のスカラー上限だけで，
wrench envelope（ファンの力・トルクの範囲）は考えない．

``wrench_envelope=(F, g)``・``mass``・``inertia`` を渡すと，``|a| <= a_max`` の代わりに
24 面の wrench envelope を課す（案 A: 時間スケーリング）．軌道の形は変えず，
使用率 ``u = max_t max_i (F_i . w(t) / g_i)`` が 1 を超えたら全区間の時間を
``sqrt(u)`` 倍する（時間を α 倍すると a・ω̇ は 1/α² になり，wrench も 1/α² になるため）．
``g`` には安全係数（``guidance.wrench_envelope_safety_margin``）を掛けたものを渡す．
"""
import math
import time

import numpy as np

from sobits_intball2_gnc.control.utils.quat_math import (
    geodesic_angle,
    quat_conj,
    quat_log,
    quat_mul,
)
from sobits_intball2_gnc.guidance.planners.min_snap.min_snap_trajectory_generator import (
    plan_segment_times,
    solve_min_snap,
)
from sobits_intball2_gnc.guidance.utils.attitude_reference import compute_look_at_q_des

MIN_SNAP_ORDERS = frozenset({2, 3, 4})

_NO_ACCEL_LIMIT = 1e9          # |a| is limited by the envelope instead of a scalar
_ENVELOPE_CHECK_STEP_S = 0.02  # sampling step of the usage check [s]
_ENVELOPE_TOLERANCE = 1e-3     # same as MINCO's VIOLATION_TOLERANCE
_ENVELOPE_STRETCH_EPS = 1e-4
_ENVELOPE_MAX_PASSES = 5
DEFAULT_LOOK_AT_MIN_DISTANCE_M = 0.1  # closest allowed approach to the look-at target [m]
_ANGULAR_DIFF_STEP_S = 5e-3   # central-difference step for omega / omega_dot [s]
_PATH_CHECK_SAMPLES = 400     # samples of the clearance check to the look-at target


class MinSnapInfeasibleError(ValueError):
    """The minimum-snap trajectory could not be built (e.g. two consecutive
    waypoints coincide, or the linear system is singular)."""


class MinSnapTrajectory:
    """Minimum-snap position path; attitude held at ``q0`` or looking at a point.

    See the module docstring.

    Satisfies the duck-typed interface ``StaticTrajectoryTracker`` needs
    (``sample(t) -> (p, v, a, q)``, ``sample_body_angular(t)`` and
    ``global_total_duration``), same as ``MincoTrajectory``.

    Args:
        position_waypoints: ``(n, 3)`` reference-frame positions, ``n >= 2``.
        q0: departure attitude (shape ``(4,)``), held for the whole trajectory.
        max_vel: ``|v|`` limit [m/s].
        max_accel: ``|a|`` limit [m/s^2].
        order: derivative order ``k`` whose squared integral is minimized
            (4 = snap, the paper's choice; 3 = jerk; 2 = acceleration).
        optimize_segment_times: optimize the ratio of segment times
            (paper V-C (14)) before scaling to the limits.
        wrench_envelope: ``(F, g)`` half-spaces ``F @ w <= g`` of the body-frame
            wrench (safety margin already applied to ``g``), or ``None``. When
            given with ``mass`` and ``inertia``, the envelope replaces the
            ``max_accel`` limit (``max_accel`` is then unused); ``max_vel`` still holds.
        mass, inertia: vehicle mass [kg] and isotropic inertia [kg m^2] for the envelope.
        look_at_target: reference-frame point ``(3,)`` to keep ``forward_axis``
            pointed at, or ``None`` (default) to hold ``q0``.
        forward_axis: body-frame camera axis aimed at ``look_at_target``.
        look_at_min_distance: closest allowed approach of the path to
            ``look_at_target`` [m].

    Raises:
        MinSnapInfeasibleError: if no trajectory can be built.
    """

    def __init__(self, position_waypoints, q0, max_vel, max_accel, order=4,
                 optimize_segment_times=True, wrench_envelope=None, mass=None,
                 inertia=None, look_at_target=None, forward_axis=(1.0, 0.0, 0.0),
                 look_at_min_distance=DEFAULT_LOOK_AT_MIN_DISTANCE_M):
        if order not in MIN_SNAP_ORDERS:
            raise ValueError("order must be one of %s" % sorted(MIN_SNAP_ORDERS))
        if not (max_vel > 0.0 and max_accel > 0.0):
            raise ValueError("max_vel and max_accel must be > 0")
        waypoints = np.asarray(position_waypoints, dtype=float)
        if waypoints.ndim != 2 or waypoints.shape[0] < 2 or waypoints.shape[1] != 3:
            raise ValueError("position_waypoints must have shape (n >= 2, 3)")
        self._q0 = np.asarray(q0, dtype=float)
        self.num_waypoints = waypoints.shape[0]
        self._look_at_target = None
        self._forward_axis = np.asarray(forward_axis, dtype=float)
        self._look_at_min_distance = float(look_at_min_distance)
        if look_at_target is not None:
            target = np.asarray(look_at_target, dtype=float).reshape(-1)
            if target.shape != (3,) or not np.all(np.isfinite(target)):
                raise ValueError("look_at_target must be a finite 3-vector")
            if not np.linalg.norm(self._forward_axis) > 0.0:
                raise ValueError("forward_axis must be non-zero")
            self._look_at_target = target
        # Look-at only: closest approach of the path to the target [m], and the angle
        # between q0 and the attitude the trajectory starts with [rad] (non-zero when
        # the camera was not pre-aligned to the target).
        self.look_at_min_clearance = None
        self.look_at_initial_error_rad = None
        use_envelope = wrench_envelope is not None
        if use_envelope and (mass is None or inertia is None):
            raise ValueError("wrench_envelope needs mass and inertia")
        # None unless the envelope is used.
        self.wrench_usage_peak = None
        self.wrench_time_stretch = 1.0

        t0 = time.perf_counter()
        try:
            # With the envelope, |a| is not limited by a scalar: only |v| sets the times here.
            segment_times = plan_segment_times(
                waypoints, max_vel, _NO_ACCEL_LIMIT if use_envelope else max_accel,
                k=order, optimize=optimize_segment_times)
            self._traj = solve_min_snap(waypoints, segment_times, k=order)
            if self._look_at_target is not None:
                # The path shape is fixed from here on (the stretch only rescales time).
                self._check_look_at_clearance()
            if use_envelope:
                segment_times = self._stretch_to_envelope(
                    waypoints, segment_times, order, wrench_envelope, mass, inertia)
        except (ValueError, np.linalg.LinAlgError) as exc:
            raise MinSnapInfeasibleError(str(exc)) from exc
        self.solve_wall_seconds = time.perf_counter() - t0
        self.segment_times = np.asarray(segment_times, dtype=float)
        if not np.all(np.isfinite(self.segment_times)):
            raise MinSnapInfeasibleError("non-finite segment times")

    def _check_look_at_clearance(self):
        ts = np.linspace(0.0, self._traj.duration, _PATH_CHECK_SAMPLES)
        dists = [np.linalg.norm(self._look_at_target - self._traj.evaluate(t, 0)) for t in ts]
        self.look_at_min_clearance = float(min(dists))
        if self.look_at_min_clearance < self._look_at_min_distance:
            raise MinSnapInfeasibleError(
                "path passes %.3f m from the look-at target (< %.3f m)"
                % (self.look_at_min_clearance, self._look_at_min_distance))
        self.look_at_initial_error_rad = float(
            geodesic_angle(self._q0, self._attitude_at(0.0)))

    def _stretch_to_envelope(self, waypoints, segment_times, order, wrench_envelope,
                             mass, inertia):
        """Scale all segment times by sqrt(usage) until the envelope holds (usage <= 1).

        wrench is proportional to 1/alpha^2 under a time scaling by alpha (rest-to-rest;
        fixed attitude, or a look-at attitude that depends on the position only), so one
        pass lands exactly on the boundary; the loop only
        guards against numerical residue. Never shortens the times (|v| set them).
        """
        from sobits_intball2_gnc.guidance.evaluation.wrench_evaluation import (
            evaluate_trajectory_6dof_wrench_usage,
        )

        F, g = wrench_envelope
        T = np.asarray(segment_times, dtype=float)
        for _ in range(_ENVELOPE_MAX_PASSES):
            usage = evaluate_trajectory_6dof_wrench_usage(
                self, F, g, mass, inertia, step_s=_ENVELOPE_CHECK_STEP_S)
            self.wrench_usage_peak = usage
            if usage <= 1.0 + _ENVELOPE_TOLERANCE:
                return T
            alpha = math.sqrt(usage) * (1.0 + _ENVELOPE_STRETCH_EPS)
            T = T * alpha
            self.wrench_time_stretch *= alpha
            self._traj = solve_min_snap(waypoints, T, k=order)
        raise MinSnapInfeasibleError(
            "wrench envelope usage %.3f > 1 after %d stretches"
            % (self.wrench_usage_peak, _ENVELOPE_MAX_PASSES))

    @property
    def global_total_duration(self):
        return self._traj.duration

    def _attitude_at(self, t):
        """Attitude at time ``t``: ``q0``, or ``forward_axis`` aimed at the target from
        ``p(t)`` with the roll about it matched to ``q0``."""
        if self._look_at_target is None:
            return self._q0.copy()
        p = self._traj.evaluate(float(t), 0)
        return np.asarray(
            compute_look_at_q_des(p, self._look_at_target, self._q0,
                                  forward_axis=self._forward_axis),
            dtype=float)

    def sample(self, t):
        """Return ``(p, v, a, q)`` at time ``t`` (clamped to the duration,
        holding the final state past it); ``q`` is ``q0`` or the look-at attitude."""
        t = float(t)
        p = self._traj.evaluate(t, 0)
        v = self._traj.evaluate(t, 1)
        a = self._traj.evaluate(t, 2)
        return p, v, a, self._attitude_at(t)

    def sample_body_angular(self, t):
        """Return body-frame ``(omega, omega_dot)``.

        Zero for the fixed attitude. For look-at, central differences of ``q`` over
        ``t - h, t, t + h`` (window kept inside ``[0, duration]``; zero past the end,
        where the state is held)."""
        if self._look_at_target is None:
            return np.zeros(3), np.zeros(3)
        duration = self._traj.duration
        h = min(_ANGULAR_DIFF_STEP_S, 0.5 * duration)
        t = float(t)
        if h <= 0.0 or t >= duration:
            return np.zeros(3), np.zeros(3)
        tc = min(max(t, h), duration - h)
        q_m, q_c, q_p = (self._attitude_at(tc - h), self._attitude_at(tc),
                         self._attitude_at(tc + h))
        # Body-frame rates over [tc-h, tc] and [tc, tc+h] (quat_log picks the short way).
        w_m = quat_log(quat_mul(quat_conj(q_m), q_c)) / h
        w_p = quat_log(quat_mul(quat_conj(q_c), q_p)) / h
        omega = 0.5 * (w_m + w_p)
        omega_dot = (w_p - w_m) / h
        if t != tc:
            # Outside the centered window: first-order extrapolation from tc.
            omega = omega + omega_dot * (t - tc)
        return omega, omega_dot
