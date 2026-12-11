#!/usr/bin/env python3
"""Generic replanning trajectory tracker for local planners (ROS-agnostic).

Every ``replan_period`` the local trajectory is re-solved by ``planner``
from the measured position and the reference velocity. A finite-difference
velocity estimate from bridged TF spikes on irregular timestamps, and the
planner's speed check admits max(v_max, |v0|), which would inflate planned
speeds; because the vehicle tracks the reference within millimetres, the
reference velocity is the cleaner estimate. With ``async_replan`` the solve runs in a
background thread while the current trajectory is followed; the adopted plan
is timed from the moment its start state was measured, so the solve lag is
skipped rather than replayed.

- Attitude: ``face_travel`` only (the 6-DoF wrench envelope assumes the body
  +x follows the velocity). ``forward_axis`` is turned toward the reference
  velocity, rate-limited, and held within ``goal_facing_hold_m`` of the goal
  or while the reference is nearly at rest.
- ``total_duration`` is ``inf`` until a plan that ends at the goal has been
  played out, then that time, so the executor's convergence check starts there.
- A failed initial plan raises; a failed replan keeps the current trajectory
  (``fallback_events``); a failed replan with nothing left to follow sets
  ``failed`` and the executor ends the goal.
"""
import inspect
import threading
import time

import numpy as np

from sobits_intball2_gnc.guidance.planners.common.local_plan import LocalPlanError
from sobits_intball2_gnc.guidance.utils.attitude_reference import compute_q_des

_ZERO3 = np.zeros(3)
# Below this reference speed the travel direction is noise; hold the attitude.
_FACING_MIN_SPEED = 0.01
# Spacing of the RViz preview path sampled from the active trajectory.
_PATH_PREVIEW_DT = 0.2


class ReplanTrajectoryTracker:
    """Args:
        p0, p_target: start and goal positions.
        pose_fn: ``() -> (pos, quat, stamp)`` or ``None`` (TF).
        tf_fresh_fn: ``(stamp) -> bool``; stale poses hold the last setpoint.
        q0: current attitude (its roll is kept).
        planner: local planner exposing ``grid`` and ``plan(p, v, static, depth, active=..., t_active=...)``.
        obstacle_map: :class:`ObstacleMap` (static points, depth cells and
            ``sensor_fresh_fn``).
        forward_axis: body axis turned toward the travel direction.
        replan_period: [s] between replans.
        goal_facing_hold_m, path_facing_max_rate_deg: see module docstring.
        async_replan: solve replans in a background thread.

    Raises :class:`LocalPlanError` if the initial plan fails.
    """

    def __init__(self, p0, p_target, pose_fn, tf_fresh_fn, q0, planner,
                 obstacle_map, forward_axis=(1.0, 0.0, 0.0), replan_period=1.0,
                 goal_facing_hold_m=0.3, path_facing_max_rate_deg=20.0, async_replan=True):
        if replan_period <= 0.0 or path_facing_max_rate_deg <= 0.0:
            raise ValueError("replan_period and path_facing_max_rate_deg must be positive")
        self._goal = np.asarray(p_target, dtype=float)
        self._pose_fn = pose_fn
        self._tf_fresh_fn = tf_fresh_fn
        self._planner = planner
        self._map = obstacle_map
        self._forward_axis = np.asarray(forward_axis, dtype=float)
        self._period = float(replan_period)
        self._hold_m = float(goal_facing_hold_m)
        self._max_rate = np.radians(float(path_facing_max_rate_deg))
        self._async = bool(async_replan)
        self._q = np.asarray(q0, dtype=float).copy()
        p0_arr = np.asarray(p0, dtype=float)
        self._p_hold = p0_arr.copy()
        self._last_t = None
        self._t_active = None  # tracker time at which the active plan starts
        self._since_replan = 0.0
        self._goal_reached_t = None
        self._pending_thread = None
        self._pending_result = None
        self._pending_start_t = None
        self._pending_lag = 0.0
        self.failed = None
        self.fallback_events = []
        self.last_body_angular = (_ZERO3.copy(), _ZERO3.copy())
        self.last_replan_occurred = False
        self.last_replan_solve_seconds = None
        self.last_replan_lag_seconds = None
        self.last_replan_source = None
        self.plans = []
        self._sfc_version = 0
        self._planner_accepts_t_now = self._detect_t_now_support(planner)

        t0 = time.perf_counter()
        self._active = self._solve(p0_arr, _ZERO3.copy(), None, 0.0, t_now=0.0)
        self.last_replan_solve_seconds = time.perf_counter() - t0
        self.plans.append(self._active.info)
        if getattr(self._active, "sfc_halfspaces", None):
            self._sfc_version = 1
        q_init = self._sample_active_quat(0.0)
        if q_init is not None:
            self._q = q_init
        else:
            self._q = self._facing(self._active.trajectory.sample(0.0)[1], p0_arr, rate_limited=False)

    @property
    def total_duration(self):
        return np.inf if self._goal_reached_t is None else self._goal_reached_t

    @property
    def goal_position(self):
        return self._goal

    @property
    def replanning_stopped(self):
        return self.failed is not None

    @property
    def path(self):
        """Positions of the active trajectory, for the RViz preview."""
        traj = self._active.trajectory
        times = np.append(np.arange(0.0, traj.duration, _PATH_PREVIEW_DT), traj.duration)
        return traj.sample_many(times)[0]

    @property
    def local_speed_samples(self):
        """``[(pos, speed), ...]`` samples of the active trajectory for RViz speed coloring."""
        traj = self._active.trajectory
        times = np.append(np.arange(0.0, traj.duration, _PATH_PREVIEW_DT), traj.duration)
        positions, velocities, _accels = traj.sample_many(times)
        speeds = np.linalg.norm(velocities, axis=1)
        return [(p.tolist(), float(s)) for p, s in zip(positions, speeds)]

    @property
    def sfc_halfspaces(self):
        """Safe Flight Corridor ``[(A, b), ...]`` of the active plan, if any."""
        return getattr(self._active, "sfc_halfspaces", None)

    @property
    def sfc_version(self) -> int:
        """Monotonic counter incremented only when a new plan updates the SFC."""
        return int(self._sfc_version)

    def set_obstacle_grid(self, grid):
        # Depth mode integrates into one grid in place; the planner reads it each solve.
        self._planner.grid = grid

    @staticmethod
    def _detect_t_now_support(planner):
        try:
            sig = inspect.signature(planner.plan)
        except (TypeError, ValueError):
            return False
        return (
            "t_now" in sig.parameters
            or any(param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values())
        )

    def _sample_active_quat(self, tau):
        fn = getattr(self._active, "sample_quat", None)
        if fn is None:
            fn = getattr(self._active.trajectory, "sample_quat", None)
        if callable(fn):
            q = fn(tau)
            if q is not None:
                return np.asarray(q, dtype=float)
        return None

    def _solve(self, p, v, active, t_active, t_now=None):
        static = self._map.static_points
        depth = np.asarray(self._map.depth_occupied_cells(), dtype=float).reshape(-1, 3)
        if self._planner_accepts_t_now:
            return self._planner.plan(
                p, v, static, depth, active=active, t_active=t_active, t_now=t_now
            )
        return self._planner.plan(p, v, static, depth, active=active, t_active=t_active)

    def _solve_in_background(self, p, v, active, t_active, t_now):
        try:
            self._pending_result = self._solve(p, v, active, t_active, t_now=t_now)
        except LocalPlanError as error:
            self._pending_result = error

    def _start_replan(self, t, p, v_ref):
        v = np.asarray(v_ref, dtype=float)
        t_active = t - self._t_active
        if not self._async:
            t0 = time.perf_counter()
            try:
                result = self._solve(p, v, self._active, t_active, t_now=t)
            except LocalPlanError as error:
                result = error
            self._adopt(result, t, 0.0, "sync", time.perf_counter() - t0)
            return
        self._pending_start_t = t
        self._pending_lag = 0.0
        self._pending_result = None
        self._pending_thread = threading.Thread(
            target=self._solve_in_background,
            args=(np.asarray(p, dtype=float), v, self._active, t_active, t), daemon=True)
        self._pending_thread.start()

    def _adopt(self, result, start_t, lag, source, wall_s=None):
        if isinstance(result, LocalPlanError):
            # The planner already falls back to the active tail when it has one,
            # so an error here means there is nothing safe left to follow.
            self.failed = str(result)
            self.fallback_events.append("plan_error")
            return
        if result.replan_failure:
            self.fallback_events.append("replan_failure")
        self.plans.append(result.info)
        if result.reused or result is self._active:
            return
        self._active = result
        self._t_active = start_t
        if getattr(result, "sfc_halfspaces", None):
            self._sfc_version += 1
        self.last_replan_occurred = True
        self.last_replan_solve_seconds = result.info.get("solve_s", wall_s)
        self.last_replan_lag_seconds = lag
        self.last_replan_source = source

    def _facing(self, v_ref, p, rate_limited, dt=0.0):
        if (np.linalg.norm(v_ref) < _FACING_MIN_SPEED
                or np.linalg.norm(self._goal - p) <= self._hold_m):
            return self._q
        return np.asarray(
            compute_q_des(
                v_ref, self._q, 1e-6, forward_axis=self._forward_axis,
                dt=(dt if rate_limited else None),
                max_angular_rate=(self._max_rate if rate_limited else None),
            ),
            dtype=float,
        )

    def sample(self, t):
        if self._t_active is None:
            self._t_active = t
        dt = 0.0 if self._last_t is None else max(0.0, t - self._last_t)
        self._last_t = t
        self.last_replan_occurred = False
        self._since_replan += dt
        if self._pending_thread is not None:
            self._pending_lag += dt
            if not self._pending_thread.is_alive():
                self._pending_thread = None
                self._adopt(self._pending_result, self._pending_start_t, self._pending_lag, "async")
        pose = self._pose_fn()
        fresh = pose is not None and self._tf_fresh_fn(pose[2])
        sensor_fn = getattr(self._map, "sensor_fresh_fn", None)
        if sensor_fn is not None and not sensor_fn():
            fresh = False
        if self.failed is not None or not fresh:
            return self._p_hold.copy(), _ZERO3.copy(), _ZERO3.copy(), self._q.copy()

        traj = self._active.trajectory
        tau = t - self._t_active
        p_ref, v_ref, a_ref = traj.sample(tau)
        played_out = tau >= traj.duration
        if (self._pending_thread is None and self._goal_reached_t is None
                and self._since_replan >= self._period - 1e-9):
            self._since_replan = 0.0
            self._start_replan(t, np.asarray(pose[0], dtype=float), v_ref)
            if self.failed is not None:
                self._p_hold = np.asarray(pose[0], dtype=float)
                return self._p_hold.copy(), _ZERO3.copy(), _ZERO3.copy(), self._q.copy()
            if self.last_replan_occurred:
                traj = self._active.trajectory
                tau = t - self._t_active
                p_ref, v_ref, a_ref = traj.sample(tau)
                played_out = tau >= traj.duration
        if played_out:
            v_ref, a_ref = _ZERO3.copy(), _ZERO3.copy()
            if self._active.reaches_goal and self._goal_reached_t is None:
                self._goal_reached_t = t
        q_plan = self._sample_active_quat(tau)
        if q_plan is not None:
            self._q = q_plan
        else:
            self._q = self._facing(v_ref, p_ref, rate_limited=True, dt=dt)
        self._p_hold = np.asarray(p_ref, dtype=float)
        return self._p_hold.copy(), np.asarray(v_ref, dtype=float), np.asarray(a_ref, dtype=float), self._q.copy()
