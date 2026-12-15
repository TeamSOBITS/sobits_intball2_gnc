#!/usr/bin/env python3
"""replan_minco: EGO-Planner v2-style global/local replanning tracker
(ROS-agnostic, pure).

Production port of the design in ``docs/archive/achieved/
2026-09-20_ego_v2_style_replan_migration_plan.md`` (offline verification log:
``docs/archive/achieved/2026-09-20_ego_planner_v2_aligned_local_replan_design_and_offline_
verification.md``, facts 44-54). Selected with ``trajectory_tracking_mode=
"replan_minco"``; sim-validated, including obstacle avoidance (``docs/archive/
achieved/2026-09-26_obstacle_emergency_stop_and_recovery.md``).

Architecture, matching EGO-Planner v2's actual global/local role split
(inverted from v2's "heavy global, cheap local"): a global MINCO trajectory
built once, and every ``local_replan_period`` seconds a fresh local
``MincoTrajectory`` from the previous local's own state at the current time
(EGO-Planner v2 ``planFromLocalTraj``; only the very first local plan starts
from the measured pose) to a look-ahead point on the global. That local *is*
the tracked trajectory -- the closed-form quintic Hermite connector layer v2
has is dropped entirely. How the global and each local are built (look-ahead
target, face travel two-solve, multi-piece seeds, obstacle rebound) lives in
:class:`~sobits_intball2_gnc.guidance.planners.minco.minco_local_planner.
MincoLocalPlanner` (EGO-Planner v2 ``planner_manager``); this class is the
``ego_replan_fsm`` side: when to replan, collision checks, emergency stop.

Fallback semantics (``docs/archive/achieved/2026-09-20_ego_v2_style_replan_migration_plan.md``
"1.5", decided 2026-09-23 -- simplicity-first, ported from v2's local-Hermite
fallback rather than inventing new latch/hard-stop machinery):

- TF stale/unavailable: freezes *everything* as a one-way latch
  (``replanning_stopped``) -- ``sample()`` just keeps returning the last output.
- Local replan failing (``MincoInfeasibleError``): keeps using the
  *previous* local trajectory untouched; retried every subsequent period,
  no latch (self-healing if a later solve succeeds). Unlike v2's closed-form
  Hermite (which is re-evaluated past its own horizon by construction, since
  it's built to reach the look-ahead point exactly), a free-time-solved
  ``MincoTrajectory`` sampled past its own ``global_total_duration`` would
  need to extrapolate a quintic polynomial past the domain it was fit to,
  which can diverge -- but ``MincoTrajectory.sample()`` already clamps at
  its own duration and holds the terminal state (module docstring of that
  class), so no special handling is needed here.
- First-ever local build failing (in the constructor, no previous trajectory
  to fall back to): raises ``MincoInfeasibleError``, same as the global
  build failing -- the caller (``GuidanceExecutor``) already handles this
  uniformly (falls back to ``"static_minco"``).
- Replans keep going after the local target reaches ``p_target``
  (``touch_goal``) until the goal-touching local has played out, which is
  also ``total_duration`` (EGO-Planner v2 ``EXEC_TRAJ``: replan once the
  current local has run ``thresh_replan_time``, done when ``touch_the_goal``
  and ``t_cur > duration``). Stopping at ``touch_goal`` left the rest of the
  route unreplanned -- no reaction to obstacles there (``docs/2026-09-23_
  replanning_minco_v3_remaining_tasks.md`` A1). The previous ETA-only
  ``total_duration`` never ended the goal under a steady-state TF offset
  (``docs/archive/achieved/2026-09-23_replanning_minco_v3_fix_live_sim_verification.md``).

No velocity estimator: replans start from the reference state, so measured
pose is only used for the first plan, the TF-freshness latch and the ETA.

``async_replan=True`` solves the local in a background thread while
``sample()`` keeps playing the old local (EGO-Planner v2's planner/
``traj_server`` split), so a slow solve no longer stalls the setpoint stream.
The new local's t=0 is when its start state was sampled, not when the solve
finished as in EGO v2: with 0.2-0.35 s solves the latter jumps the reference
back by v*solve_time (``docs/2026-09-24_replanning_minco_replan_face_travel_
replan_gap_offline_check.md``).

With ``async_replan`` and obstacles, a collision does not wait for the replan
when braking only after the expected solve wait would already enter the grid
(the vehicle needs ~0.4 m to stop, unlike EGO's drone); a landed solve is judged
on the grid current at landing rather than re-solved; and replanning continues
while braking, switching to a collision-free local instead of stopping
(``docs/archive/achieved/2026-09-26_obstacle_emergency_stop_and_recovery.md``).
"""
import collections
import threading

import numpy as np

from sobits_intball2_gnc.control.utils.quat_math import quat_conj, quat_log, quat_mul
from sobits_intball2_gnc.guidance.evaluation.wrench_evaluation import (
    evaluate_trajectory_6dof_wrench_usage,
)
from sobits_intball2_gnc.guidance.planners.minco.minco_local_planner import MincoLocalPlanner
from sobits_intball2_gnc.guidance.planners.minco.minco_trajectory import MincoInfeasibleError

DEFAULT_LOCAL_REPLAN_PERIOD_S = 1.0
DEFAULT_PLANNING_HORIZON_M = 2.0
# EGO-Planner v2 safety_timer_ period.
DEFAULT_COLLISION_CHECK_PERIOD_S = 0.05
# Sampling step [s] for the planned wrench-usage report of an adopted local.
WRENCH_USE_STEP_S = 0.1
# Expected async solve wait: margin x the longest of the recent waits, fallback before any.
REPLAN_WAIT_FALLBACK_S = 1.0
REPLAN_WAIT_MARGIN = 1.2
REPLAN_WAIT_WINDOW = 10
# Maximum physical displacement [m] and time [s] allowed to exit the inflated shell when
# recovering from an emergency stop that ended marginally inside inflated_occupied.
INITIAL_ESCAPE_MAX_DIST_M = 0.18
INITIAL_ESCAPE_MAX_TIME_S = 2.0


def _uninflated_occupied(grid, pt):
    """Return True if ``pt`` lies in a raw (uninflated) obstacle/wall cell, when supported."""
    fn = getattr(grid, "occupied", None)
    if callable(fn):
        return bool(fn(pt))
    depth_fn = getattr(grid, "depth_occupied", None)
    if callable(depth_fn):
        return bool(depth_fn(pt))
    return False


class ReplanMincoTracker:
    """See module docstring.

    Args:
        p0: initial position, shape ``(3,)``.
        p_target: target position, shape ``(3,)``.
        pose_fn: callable ``() -> (pos, quat, stamp) | None``.
        tf_fresh_fn: callable ``(stamp) -> bool``.
        q0: reference attitude ``[x,y,z,w]`` -- ``p0``'s attitude is assumed
            to equal ``q0`` exactly, matching ``MincoTrajectory``'s
            head-attitude convention. Attitude is out of scope (module
            docstring); this class always commands ``q0``.
        target_speed, max_accel: forwarded to the (one-time) global
            ``MincoTrajectory(..., target_speed=..., max_accel=...)``. Both
            non-None selects ``plan_minco_heuristic_time``, both ``None``
            selects the free-time ``plan_minco`` path (must be given
            together, same rule as ``MincoTrajectory`` itself). The local
            layer always uses the free-time path regardless of this choice;
            ``max_accel`` (if given) also sets the braking distance inside
            which the local terminal velocity is forced to zero.
        route_waypoints: optional ordered interior via points, shape
            ``(N, 3)``, included once in the global route. No retirement
            logic (module docstring).
        local_replan_period: seconds between local replans.
        planning_horizon_m: look-ahead distance, meters, for the local
            segment's target point along the global trajectory.
        via_half_width, wrench_safety_margin, attitude_resample_spacing_m:
            forwarded to the global ``MincoTrajectory(...)`` build only (the
            local layer is always a 2-waypoint, no-via-point segment, so
            ``via_half_width`` doesn't apply to it).
        initial_v0: initial velocity, shape ``(3,)``, default zero.
        face_travel, forward_axis, local_max_vel: see module docstring;
            ``local_max_vel`` [m/s] is only used with ``face_travel``.
        local_piece_length_m: with ``face_travel``, splits the local's
            position-shape solve into ``ceil(distance / this)`` (>= 2) pieces
            with unboxed interior points, seeded from the previous local then
            the global (EGO-Planner v2 ``polyTraj_piece_length``/
            ``computeInitState``). ``None`` keeps the single-piece shape solve.
        obstacle_grid, obstacle_clearance_soft: ``sobits_intball2_gnc_cpp.OccupancyGrid``
            the local shape solve avoids (EGO-Planner v2 rebound, needs
            ``local_piece_length_m``); a goal inside it is moved back along the
            global to the first free point (``mondifyInCollisionFinalGoal``).
        stop_profile_fn, emergency_time_s, collision_check_period: EGO-Planner v2
            ``checkCollisionCallback`` (with ``obstacle_grid``): every period the
            current local is checked ahead (first 3/4, all when it touches the
            goal); on a collision it replans at once, and if that fails with the
            collision under ``emergency_time_s`` away it plays
            ``stop_profile_fn(p, v, q, omega)`` (an object with ``sample(t) ->
            (p, v, a, q, omega, alpha)`` and ``duration``, e.g. ``StoppingProfile``)
            and holds its end, replanning from rest every period until one
            succeeds (``EMERGENCY_STOP`` then ``GEN_NEW_TRAJ``). ``emergency_time_s=None``
            uses the stop profile's own duration (EGO's fixed 1 s assumes a drone
            that brakes in a fraction of a second). With ``async_replan`` see the
            module docstring for stopping early and resuming while braking.
        sensor_fresh_fn: ``() -> bool`` for a map fed by a sensor (with ``obstacle_grid``
            and ``stop_profile_fn``): while it is False the vehicle plays the stop
            profile and holds without replanning, since the map can no longer see
            new obstacles.
        async_replan: see module docstring. ``False`` solves inside
            ``sample()`` (deterministic, for offline/unit use).

    Raises:
        ValueError: if ``target_speed``/``max_accel`` are not given together.
            Also if ``local_replan_period``/``planning_horizon_m`` is not
            positive.
        MincoInfeasibleError: if the initial global or local solve fails.
    """

    def __init__(self, p0, p_target, pose_fn, tf_fresh_fn, q0,
                 target_speed, max_accel, route_waypoints=None,
                 local_replan_period=DEFAULT_LOCAL_REPLAN_PERIOD_S,
                 planning_horizon_m=DEFAULT_PLANNING_HORIZON_M,
                 via_half_width=0.3, wrench_safety_margin=1.0,
                 corridor_planes=None,
                 attitude_resample_spacing_m=None,
                 initial_v0=None, face_travel=False, forward_axis=(1.0, 0.0, 0.0),
                 local_max_vel=None, async_replan=False, local_piece_length_m=None,
                 obstacle_grid=None, obstacle_clearance_soft=0.5, stop_profile_fn=None,
                 emergency_time_s=None,
                 collision_check_period=DEFAULT_COLLISION_CHECK_PERIOD_S,
                 sensor_fresh_fn=None, reference_route=None,
                 obstacle_clearance=None, wrench_envelope=None, mass=None, inertia=None,
                 scalar_limits=None, obstacle_lbfgs_delta=None, report_wrench_use=True):
        if (target_speed is None) != (max_accel is None):
            raise ValueError(
                "target_speed and max_accel must be given together (both "
                "None selects MincoTrajectory's free-time plan_minco path, "
                "both non-None selects plan_minco_heuristic_time)"
            )
        if local_piece_length_m is not None and (not face_travel or local_piece_length_m <= 0.0):
            raise ValueError("local_piece_length_m needs face_travel and must be positive")
        if obstacle_grid is not None and local_piece_length_m is None:
            raise ValueError("obstacle_grid needs local_piece_length_m")
        if local_replan_period <= 0.0 or planning_horizon_m <= 0.0:
            raise ValueError(
                "local_replan_period and planning_horizon_m must be positive "
                "(got %r, %r)" % (local_replan_period, planning_horizon_m)
            )

        p0 = np.asarray(p0, dtype=float)
        self._pose_fn = pose_fn
        self._tf_fresh_fn = tf_fresh_fn
        self._q0 = np.asarray(q0, dtype=float)
        self._local_replan_period = float(local_replan_period)
        self._async_replan = bool(async_replan)
        self._stop_profile_fn = stop_profile_fn
        self._sensor_fresh_fn = sensor_fresh_fn
        self._emergency_time_s = None if emergency_time_s is None else float(emergency_time_s)
        self._collision_check_period = float(collision_check_period)
        self._since_collision_check = 0.0
        self._stop_profile = None
        self._stop_elapsed = 0.0
        self.last_collision_ahead_s = None
        self.emergency_stops = 0
        self._rest_replan_failures = 0
        self._pending_thread = None
        self._pending_result = None
        self._pending_lag = 0.0
        self._collision_replan_pending = False
        self._pending_is_brake_replan = False
        self._brake_replan_t = 0.0
        self._brake_switch = None
        self._escape_until_local_t = None
        self._recent_replan_waits = collections.deque(maxlen=REPLAN_WAIT_WINDOW)

        v0 = np.zeros(3) if initial_v0 is None else np.asarray(initial_v0, dtype=float)
        self._last_p_now = p0.copy()

        self.last_fallback_reason = None
        # Every fallback in order, not only the last: the executor logs each one (the experiments count them).
        self.fallback_events = []
        self.last_replan_occurred = False
        self.last_local_fallback = False
        self.last_replan_solve_seconds = None
        self.last_replan_lag_seconds = None
        self.last_replan_source = None
        self.last_replan_collides = None
        self.last_replan_jump_m = None
        self.last_replan_wrench_use = None
        # (F, g) half-spaces and the isotropic mass / inertia, only to report how much of the envelope
        # an adopted local plan uses; the planner enforces its own copy.
        self._wrench_envelope = wrench_envelope
        self._mass = mass
        self._inertia = inertia
        self._report_wrench_use = bool(report_wrench_use)

        self._planner = MincoLocalPlanner(
            p0, v0, p_target, self._q0, target_speed, max_accel, route_waypoints,
            planning_horizon_m, via_half_width, wrench_safety_margin,
            attitude_resample_spacing_m, face_travel, forward_axis, local_max_vel,
            local_piece_length_m, obstacle_grid, obstacle_clearance_soft, corridor_planes,
            reference_route, obstacle_clearance, scalar_limits, obstacle_lbfgs_delta)
        self.last_goal_moved_out_of_obstacle = False

        self._local_elapsed = 0.0
        self._since_replan_attempt = 0.0
        self._local_trajectory, self._local_touches_goal = self._build_local(
            p0, v0, np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), None, 0.0)
        self.last_replan_solve_seconds = self._local_trajectory.solve_wall_seconds

        self._fallen_back = False
        self._prev_t = 0.0
        p_out, v_out, a_out, q_out = self._local_trajectory.sample(0.0)
        self._last_output = (p_out, v_out, a_out, q_out)
        self.last_body_angular = self._local_trajectory.sample_body_angular(0.0)

        # The planner only checks the local's first 2/3 of constraint points, which can be far
        # less than 2/3 of its time (a collapsed piece), so the very first local can cross an
        # obstacle: hold at rest and replan like after an emergency stop instead of flying it.
        self.initial_local_collides = (obstacle_grid is not None
                                       and self._local_collides(self._local_trajectory,
                                                                self._local_touches_goal))
        if self.initial_local_collides and stop_profile_fn is not None:
            self._start_emergency_stop(self._stop_profile_at_reference(), "initial_local_collides")

    @property
    def replanning_stopped(self):
        return self._fallen_back

    def sample(self, t):
        self.last_replan_occurred = False
        self.last_local_fallback = False
        if self._fallen_back:
            return self._last_output

        pose = self._pose_fn()
        if pose is None or not self._tf_fresh_fn(pose[2]):
            self._fallen_back = True
            self._note_fallback("tf_stale")
            self.last_body_angular = (np.zeros(3), np.zeros(3))
            return self._last_output

        self._last_p_now = np.asarray(pose[0], dtype=float)

        dt = float(t) - self._prev_t
        if dt <= 0.0:
            return self._last_output
        self._prev_t = float(t)

        self._local_elapsed += dt
        self._since_replan_attempt += dt
        if self._pending_thread is None and self._planner.goal_in_obstacle():
            p_ref, v_ref, _a, _q = self._local_trajectory.sample(self._local_elapsed)
            if self._planner.move_goal_out_of_obstacle(p_ref, v_ref):
                self.last_goal_moved_out_of_obstacle = True
        sensor_stale = (self._sensor_fresh_fn is not None and self._stop_profile_fn is not None
                        and not self._sensor_fresh_fn())
        if sensor_stale and self._stop_profile is None:
            self._start_emergency_stop(self._stop_profile_at_reference(), "sensor_stale")
        if self._stop_profile is not None:
            return self._sample_emergency_stop(dt, allow_resume=not sensor_stale)
        if self._planner.obstacle_grid is not None:
            self._since_collision_check += dt
            if self._since_collision_check >= self._collision_check_period:
                self._since_collision_check = 0.0
                self._check_collision()
                if self._stop_profile is not None:
                    return self._sample_emergency_stop(0.0)
        if self._pending_thread is not None:
            self._pending_lag += dt
            if not self._pending_thread.is_alive():
                self._pending_thread = None
                self._recent_replan_waits.append(self._pending_lag)
                self._adopt_local(self._pending_result, self._pending_lag, "async")
                if self._collision_replan_pending:
                    self._resolve_collision_replan()
                    if self._stop_profile is not None:
                        return self._sample_emergency_stop(0.0)
        elif (not self._goal_local_played_out()
                and self._local_elapsed >= self._local_replan_period
                and self._since_replan_attempt >= self._local_replan_period):
            self._since_replan_attempt = 0.0
            if self._async_replan:
                self._start_background_replan()
            else:
                self._adopt_local(self._try_build_local(self._reference_start_state()), 0.0, "periodic")

        p_out, v_out, a_out, q_out = self._local_trajectory.sample(self._local_elapsed)
        self.last_body_angular = self._local_trajectory.sample_body_angular(
            self._local_elapsed)

        self._last_output = (p_out, v_out, a_out, q_out)
        return self._last_output

    def _reference_start_state(self):
        p_ref, v_ref, a_ref, _q = self._local_trajectory.sample(self._local_elapsed)
        rv_ref = self._local_trajectory.sample_rotvec_derivatives(self._local_elapsed)
        return (p_ref, v_ref, a_ref, *rv_ref, self._local_trajectory, self._local_elapsed)

    def _collision_ahead_s(self):
        """Time until the current local first enters the inflated grid, checked from now
        over its first 3/4 (all of it when it touches the goal), or ``None``.

        While executing the short validated escape prefix of a rest-recovery trajectory
        (``_escape_until_local_t``), uninflated obstacles/walls are still checked immediately
        and the post-escape remainder is checked strictly against ``inflated_occupied``.
        Once the vehicle exits into free space, normal monitoring resumes immediately."""
        if self._escape_until_local_t is not None:
            grid = self._planner.obstacle_grid
            cur_pt = list(self._local_trajectory.sample(self._local_elapsed)[0])
            if self._local_elapsed >= self._escape_until_local_t or not grid.inflated_occupied(cur_pt):
                self._escape_until_local_t = None
            else:
                end = self._local_trajectory.global_total_duration * (
                    1.0 if self._local_touches_goal else 0.75
                )
                speed = self._planner.local_max_vel or self._planner.global_avg_speed
                t_step = grid.resolution / 2.0 / max(speed, 1e-6)
                t = self._local_elapsed
                grace_end = min(self._escape_until_local_t, end)
                while t < grace_end:
                    if _uninflated_occupied(grid, list(self._local_trajectory.sample(t)[0])):
                        return t - self._local_elapsed
                    t += t_step
                post = self._first_collision_s(
                    self._local_trajectory, self._local_touches_goal, grace_end
                )
                if post is not None:
                    return (grace_end - self._local_elapsed) + post
                return None
        return self._first_collision_s(self._local_trajectory, self._local_touches_goal,
                                       self._local_elapsed)

    def _scan_collision(self, local, touches_goal, t_from, allow_initial_escape=False):
        """Return ``(collision_ahead_s, escape_until_t)`` for ``local`` starting at ``t_from``.

        When ``allow_initial_escape=True`` and ``t_from`` starts inside ``inflated_occupied``,
        permits exiting the inflated shell ONLY if:
        - no sample hits an uninflated (real) obstacle/wall cell,
        - cumulative escape path length stays within ``INITIAL_ESCAPE_MAX_DIST_M``,
        - escape completes within ``INITIAL_ESCAPE_MAX_TIME_S`` (and before ``end``), and
        - the entire post-escape remainder ``[escape_until_t, end]`` is strictly free.
        """
        end = local.global_total_duration * (1.0 if touches_goal else 0.75)
        grid = self._planner.obstacle_grid
        speed = self._planner.local_max_vel or self._planner.global_avg_speed
        t_step = grid.resolution / 2.0 / max(speed, 1e-6)
        t = t_from
        escape_until_t = None
        if allow_initial_escape and t <= end and grid.inflated_occupied(list(local.sample(t)[0])):
            p_prev = np.asarray(local.sample(t)[0], dtype=float)
            arc_dist = 0.0
            while t <= end:
                p_cur = np.asarray(local.sample(t)[0], dtype=float)
                pt = list(p_cur)
                if _uninflated_occupied(grid, pt):
                    return t - t_from, None
                if not grid.inflated_occupied(pt):
                    escape_until_t = t
                    break
                arc_dist += float(np.linalg.norm(p_cur - p_prev))
                p_prev = p_cur
                if arc_dist > INITIAL_ESCAPE_MAX_DIST_M or (t - t_from) > INITIAL_ESCAPE_MAX_TIME_S:
                    return 0.0, None
                t += t_step
            if escape_until_t is None:
                return 0.0, None
        while t <= end:
            pt = list(local.sample(t)[0])
            if _uninflated_occupied(grid, pt) or grid.inflated_occupied(pt):
                return t - t_from, None
            t += t_step
        return None, escape_until_t

    def _first_collision_s(self, local, touches_goal, t_from, allow_initial_escape=False):
        col_s, _escape_t = self._scan_collision(
            local, touches_goal, t_from, allow_initial_escape=allow_initial_escape
        )
        return col_s

    def _local_collides(self, local, touches_goal):
        return self._first_collision_s(local, touches_goal, 0.0) is not None

    def _rest_replan_collides(self, local, touches_goal):
        grid = self._planner.obstacle_grid
        if grid is not None and grid.inflated_occupied(list(local.sample(0.0)[0])):
            col_s, _escape_t = self._scan_collision(
                local, touches_goal, 0.0, allow_initial_escape=True
            )
            return col_s is not None
        return self._local_collides(local, touches_goal)

    def set_obstacle_grid(self, grid):
        """Swap in a rebuilt grid (obstacles changed); the next collision check uses it."""
        if self._planner.obstacle_grid is None:
            raise ValueError("set_obstacle_grid needs a tracker built with obstacle_grid")
        self._planner.obstacle_grid = grid

    def _check_collision(self):
        self.last_collision_ahead_s = self._collision_ahead_s()
        if self.last_collision_ahead_s is None:
            return
        if self._async_replan:
            # Like EGO v2: keep playing the old local while replanning, decide to stop on the
            # result -- unless braking after the expected wait would already be too late.
            self._collision_replan_pending = True
            if self._pending_thread is None:
                self._start_background_replan()
            if self._stop_profile_fn is not None and self._braking_after_wait_collides():
                self._start_emergency_stop(self._stop_profile_at_reference())
            return
        result = self._try_build_local(self._reference_start_state())
        if result is not None:
            self._adopt_local(result, 0.0, "collision")
            self._since_replan_attempt = 0.0
            return
        self._emergency_stop_if_collision_close()

    def _expected_replan_wait_s(self):
        if not self._recent_replan_waits:
            return REPLAN_WAIT_FALLBACK_S
        return REPLAN_WAIT_MARGIN * max(self._recent_replan_waits)

    def _braking_after_wait_collides(self):
        local, grid = self._local_trajectory, self._planner.obstacle_grid
        t_brake = min(self._local_elapsed + self._expected_replan_wait_s(),
                      local.global_total_duration)
        for t in np.arange(self._local_elapsed, t_brake, self._collision_check_period):
            if grid.inflated_occupied(list(local.sample(t)[0])):
                return True
        p, v, _a, q = local.sample(t_brake)
        omega, _alpha = local.sample_body_angular(t_brake)
        profile = self._stop_profile_fn(p, v, q, omega)
        for t in np.append(np.arange(0.0, profile.duration, 0.1), profile.duration):
            if grid.inflated_occupied(list(profile.sample(t)[0])):
                return True
        return False

    def _start_background_replan(self):
        self._start_background_solve(self._reference_start_state())

    def _start_background_solve(self, start_state, brake_replan_t=None, reject_fn=None):
        self._since_replan_attempt = 0.0
        self._pending_lag = 0.0
        self._pending_is_brake_replan = brake_replan_t is not None
        self._brake_replan_t = brake_replan_t
        self._pending_thread = threading.Thread(
            target=self._solve_local_in_background, args=(start_state, reject_fn), daemon=True)
        self._pending_thread.start()

    def _resolve_collision_replan(self):
        # Judged on the grid current now, whichever grid the solve started on: with a camera the
        # grid changes every frame, so re-solving pre-collision solves would never settle.
        self._collision_replan_pending = False
        self.last_collision_ahead_s = self._collision_ahead_s()
        if self.last_collision_ahead_s is None:
            return
        self._emergency_stop_if_collision_close()
        if self._stop_profile is None:
            self._collision_replan_pending = True
            self._start_background_replan()

    def _stop_profile_at_reference(self):
        p_ref, v_ref, _a, q_ref = self._local_trajectory.sample(self._local_elapsed)
        omega_ref, _alpha = self._local_trajectory.sample_body_angular(self._local_elapsed)
        return self._stop_profile_fn(p_ref, v_ref, q_ref, omega_ref)

    def _note_fallback(self, reason):
        self.last_fallback_reason = reason
        self.fallback_events.append(reason)

    def _start_emergency_stop(self, profile, reason="emergency_stop"):
        self._stop_profile = profile
        self._stop_elapsed = 0.0
        self._brake_switch = None
        self._escape_until_local_t = None
        self.emergency_stops += 1
        self._note_fallback(reason)

    def _emergency_stop_if_collision_close(self):
        if self._stop_profile_fn is None:
            return
        profile = self._stop_profile_at_reference()
        emergency_time = (profile.duration if self._emergency_time_s is None
                          else self._emergency_time_s)
        if self.last_collision_ahead_s < emergency_time:
            self._start_emergency_stop(profile)

    def _sample_emergency_stop(self, dt, allow_resume=True):
        """Play the stop profile, then hold its end and replan from rest every period.
        With ``async_replan``, keep replanning while braking and switch to a collision-free
        result instead of stopping. ``allow_resume=False`` only brakes and holds."""
        t_now = self._stop_elapsed + dt
        if self._pending_thread is not None:
            if self._pending_thread.is_alive():
                # build_local mutates planner state: no rest replan while a solve runs.
                self._since_replan_attempt = 0.0
            else:
                self._take_brake_replan_result(t_now)
        if not allow_resume:
            self._brake_switch = None
        if self._brake_switch is not None and t_now >= self._brake_switch[0]:
            return self._switch_from_brake(t_now)
        if (allow_resume and self._async_replan and self._pending_thread is None
                and self._brake_switch is None and t_now < self._stop_profile.duration):
            self._start_brake_replan(t_now)
        self._stop_elapsed = t_now
        profile = self._stop_profile
        t = min(self._stop_elapsed, profile.duration)
        p, v, a, q, omega, alpha = profile.sample(t)
        self.last_body_angular = (np.asarray(omega), np.asarray(alpha))
        self._last_output = (p, v, a, q)
        if allow_resume and self._stop_elapsed >= profile.duration:
            if self._since_replan_attempt >= self._local_replan_period:
                self._since_replan_attempt = 0.0
                rv = quat_log(quat_mul(quat_conj(self._q0), np.asarray(q, dtype=float)))
                reject_fn = (
                    self._rest_replan_collides
                    if self._planner.obstacle_grid is not None
                    else None
                )
                result = self._try_build_local(
                    (np.asarray(p), np.zeros(3), np.zeros(3), rv, np.zeros(3), np.zeros(3), None, 0.0),
                    reject_fn=reject_fn,
                )
                # Like a brake replan, a rest replan must not resume into an obstacle.
                if result is not None and not (reject_fn is not None and reject_fn(*result)):
                    escape_until_t = None
                    grid = self._planner.obstacle_grid
                    if grid is not None and grid.inflated_occupied(list(result[0].sample(0.0)[0])):
                        _col_s, escape_until_t = self._scan_collision(
                            *result, 0.0, allow_initial_escape=True
                        )
                    self._stop_profile = None
                    self._rest_replan_failures = 0
                    self._adopt_local(result, 0.0, "rest")
                    self._escape_until_local_t = escape_until_t
                else:
                    self._rest_replan_failures += 1
        return self._last_output

    def _start_brake_replan(self, t_now):
        """Solve from where the brake will be once the solve lands, so switching there
        keeps the reference continuous."""
        profile = self._stop_profile
        t_switch = min(t_now + self._expected_replan_wait_s(), profile.duration)
        p, v, a, q, _omega, _alpha = profile.sample(t_switch)
        rv = quat_log(quat_mul(quat_conj(self._q0), np.asarray(q, dtype=float)))
        reject_fn = self._local_collides if self._planner.obstacle_grid is not None else None
        self._start_background_solve(
            (np.asarray(p), np.asarray(v), np.asarray(a), rv, np.zeros(3), np.zeros(3), None, 0.0),
            brake_replan_t=t_switch,
            reject_fn=reject_fn)

    def _take_brake_replan_result(self, t_now):
        result, was_brake_replan = self._pending_result, self._pending_is_brake_replan
        self._pending_thread = None
        self._pending_result = None
        self._pending_is_brake_replan = False
        # A solve started before the stop began from the old motion: dropped.
        self._collision_replan_pending = False
        if isinstance(result, Exception):
            raise result
        if (was_brake_replan and result is not None and t_now <= self._brake_replan_t
                and not self._local_collides(*result)):
            self._brake_switch = (self._brake_replan_t, result)

    def _switch_from_brake(self, t_now):
        t_switch, result = self._brake_switch
        self._brake_switch = None
        self._stop_profile = None
        self._rest_replan_failures = 0
        self._adopt_local(result, t_now - t_switch, "brake")
        p_out, v_out, a_out, q_out = self._local_trajectory.sample(self._local_elapsed)
        self.last_body_angular = self._local_trajectory.sample_body_angular(self._local_elapsed)
        self._last_output = (p_out, v_out, a_out, q_out)
        return self._last_output

    def _goal_local_played_out(self):
        return (self._local_touches_goal
                and self._local_elapsed >= self._local_trajectory.global_total_duration)

    def _try_build_local(self, start_state, reject_fn=None):
        try:
            if reject_fn is None:
                return self._build_local(*start_state)
            return self._build_local(*start_state, reject_fn)
        except MincoInfeasibleError:
            return None

    def _solve_local_in_background(self, start_state, reject_fn=None):
        try:
            result = self._try_build_local(start_state, reject_fn=reject_fn)
            if result is not None and self._report_wrench_use:
                # Here, not in _adopt_local: computed in the setpoint loop it held the setpoints for
                # ~0.05-0.1 s per adoption, and the vehicle fell behind and saturated the fans.
                result[0].planned_wrench_use = self._planned_wrench_use(result[0], 0.0)
            self._pending_result = result
        except Exception as exc:  # re-raised on the sampling thread in _adopt_local
            self._pending_result = exc

    def _adopt_local(self, result, lag, source):
        if isinstance(result, Exception):
            raise result
        if result is None:
            # _local_elapsed deliberately not reset: keeps the reference
            # continuous on the old local trajectory until a retry succeeds.
            self._note_fallback("minco_infeasible_local")
            self.last_local_fallback = True
            return
        # How far the reference jumps when the new local replaces the old one: grows with the solve
        # lag, since the new local is sampled ``lag`` seconds in while the old one has played on.
        p_before = np.asarray(self._local_trajectory.sample(self._local_elapsed)[0], dtype=float)
        self._local_trajectory, self._local_touches_goal = result
        self._local_elapsed = lag
        self._escape_until_local_t = None
        self.last_replan_jump_m = float(np.linalg.norm(
            np.asarray(self._local_trajectory.sample(lag)[0], dtype=float) - p_before))
        self.last_replan_occurred = True
        self.last_replan_solve_seconds = self._local_trajectory.solve_wall_seconds
        self.last_replan_lag_seconds = lag
        self.last_replan_source = source
        # Only background solves carry it (whole local, not from ``lag``); None for the synchronous ones.
        self.last_replan_wrench_use = getattr(self._local_trajectory, "planned_wrench_use", None)
        self.last_replan_collides = (self._planner.obstacle_grid is not None
                                     and self._local_collides(*result))

    def _planned_wrench_use(self, trajectory, start_s, step_s=WRENCH_USE_STEP_S):
        """Peak share of the 24-facet 6-DoF wrench envelope from ``start_s`` to its end; None when unconfigured."""
        if self._wrench_envelope is None or self._mass is None or self._inertia is None:
            return None
        F, g = self._wrench_envelope
        return evaluate_trajectory_6dof_wrench_usage(
            trajectory, F, g, self._mass, self._inertia,
            start_s=start_s, step_s=step_s,
        )

    @property
    def total_duration(self):
        """End of the goal-touching local trajectory once it exists, else a
        genuine ETA (remaining measured distance over the global average
        speed, always ahead of ``t`` so the reference keeps advancing)."""
        if self._local_touches_goal and self._stop_profile is None:
            local_start_t = self._prev_t - self._local_elapsed
            return local_start_t + self._local_trajectory.global_total_duration
        remaining = float(np.linalg.norm(self._planner.p_target - self._last_p_now))
        eta = remaining / max(self._planner.global_avg_speed, 1e-6)
        return self._prev_t + eta

    @property
    def trajectory(self):
        """The (one-time-built) global trajectory -- analogous to v2's
        ``trajectory`` property, e.g. for an RViz preview."""
        return self._planner.global_trajectory

    @property
    def local_trajectory(self):
        return self._local_trajectory

    @property
    def goal_position(self):
        """Where the vehicle ends up: the requested goal, or the free point it was
        moved back to when an obstacle covers it."""
        return self._planner.p_target.copy()

    def _build_local(self, p0, v0, a0, rv0, rv_rate0, rv_accel0, prev_local, prev_elapsed,
                     reject_fn=None):
        return self._planner.build_local(p0, v0, a0, rv0, rv_rate0, rv_accel0, prev_local,
                                         prev_elapsed, rest_failures=self._rest_replan_failures,
                                         reject_fn=reject_fn)
