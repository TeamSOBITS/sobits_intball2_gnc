#!/usr/bin/env python3
"""Pre-departure reference route runner (ROS-agnostic).

Owns the ``REFERENCE_*`` constants, :class:`ReferenceRouteError`,
:class:`AlignmentAborted`, clearance option resolution, initial/post-align
depth waiting, and reference route planning with retry/TTL-hold scoping.
"""
import contextlib

import numpy as np

from sobits_intball2_gnc.guidance.guidance_params import resolve_depth_source_defaults
from sobits_intball2_gnc.guidance.search.reference_route import (
    AStarPlanningError,
    plan_reference_route,
    route_prefix_is_free,
)

STATUS_SUCCESS = "success"
STATUS_CANCELED = "canceled"

# Depth frames integrated before the reference route is planned, and how long
# the sim clock waits for them (docs/minco_astar_reference_global.md 3.1).
REFERENCE_DEPTH_FRAMES = 6
REFERENCE_DEPTH_TIMEOUT_S = 3.0
REFERENCE_ROUTE_MAX_ATTEMPTS = 3
REFERENCE_ROUTE_TIME_BUDGET_S = 20.0


class ReferenceRouteError(RuntimeError):
    """No usable pre-departure reference route; the goal ends planning_failed."""


class AlignmentAborted(RuntimeError):
    """A pre-alignment inside route planning returned a non-success status."""

    def __init__(self, status):
        super().__init__(status)
        self.status = status


def _resolve_reference_route_clearance_options(
    trajectory_tracking_mode,
    *,
    gcopter_clearance_aware_astar=None,
    gcopter_clearance_preserving_shortcut=None,
    gusto_clearance_aware_astar=None,
    gusto_clearance_preserving_shortcut=None,
    scvx_clearance_aware_astar=None,
    scvx_clearance_preserving_shortcut=None,
    ipc_clearance_aware_astar=None,
    ipc_clearance_preserving_shortcut=None,
):
    """Resolve ``(clearance_aware_astar, clearance_preserving_shortcut)`` for reference routing."""
    if trajectory_tracking_mode == "replan_space_gcopter":
        return (
            True if gcopter_clearance_aware_astar is None else bool(gcopter_clearance_aware_astar),
            True if gcopter_clearance_preserving_shortcut is None else bool(gcopter_clearance_preserving_shortcut),
        )
    if trajectory_tracking_mode == "replan_gcopter":
        return (
            bool(gcopter_clearance_aware_astar),
            bool(gcopter_clearance_preserving_shortcut),
        )
    if trajectory_tracking_mode == "replan_gusto":
        return (
            bool(gusto_clearance_aware_astar),
            bool(gusto_clearance_preserving_shortcut),
        )
    if trajectory_tracking_mode == "replan_scvx":
        return (
            bool(scvx_clearance_aware_astar),
            bool(scvx_clearance_preserving_shortcut),
        )
    if trajectory_tracking_mode in ("replan_ipc", "direct_ipc"):
        return (
            bool(ipc_clearance_aware_astar),
            bool(ipc_clearance_preserving_shortcut),
        )
    return False, False


def obstacle_snapshot(executor):
    grid = executor._obstacle_map.grid
    grid = grid.snapshot() if hasattr(grid, "snapshot") else grid
    if executor._obstacle_map.depth_bounds is None:
        raise ReferenceRouteError("the A* reference route needs a static map (obstacle_map_file)")
    return grid, executor._obstacle_map.depth_bounds


def fetch_static_esdf_and_depth_points(executor):
    static_esdf = getattr(executor._obstacle_map, "static_esdf", None)
    depth_points = getattr(executor._obstacle_map, "depth_points", None)
    if depth_points is None:
        cells_fn = getattr(executor._obstacle_map, "depth_occupied_cells", None)
        if callable(cells_fn):
            cells = cells_fn()
            if cells is not None:
                depth_points = np.asarray(cells, dtype=float).reshape(-1, 3)
    return static_esdf, depth_points


def solve_route(
    executor,
    p0,
    p_target,
    clearance_aware_astar=False,
    clearance_preserving_shortcut=False,
    allow_start_escape=True,
    start_escape_max_m=0.25,
):
    grid, bounds = obstacle_snapshot(executor)
    need_clearance = bool(clearance_aware_astar or clearance_preserving_shortcut)
    need_start_escape_env = bool(allow_start_escape and grid.inflated_occupied(list(p0)))
    static_esdf, depth_points = (
        fetch_static_esdf_and_depth_points(executor)
        if (need_clearance or need_start_escape_env)
        else (None, None)
    )
    static_points = None
    if clearance_preserving_shortcut and static_esdf is None:
        static_points = getattr(executor._obstacle_map, "static_points", None)
    try:
        if need_clearance:
            return plan_reference_route(
                p0, p_target, grid, bounds,
                clearance_aware_astar=bool(clearance_aware_astar),
                clearance_preserving_shortcut=bool(clearance_preserving_shortcut),
                static_esdf=static_esdf,
                depth_points=depth_points,
                static_points=static_points,
                allow_start_escape=bool(allow_start_escape),
                start_escape_max_m=float(start_escape_max_m),
            )
        if need_start_escape_env:
            return plan_reference_route(
                p0, p_target, grid, bounds,
                static_esdf=static_esdf,
                depth_points=depth_points,
                allow_start_escape=bool(allow_start_escape),
                start_escape_max_m=float(start_escape_max_m),
            )
        return plan_reference_route(
            p0, p_target, grid, bounds,
            allow_start_escape=bool(allow_start_escape),
            start_escape_max_m=float(start_escape_max_m),
        )
    except AStarPlanningError as exc:
        raise ReferenceRouteError("the reference route could not be planned (%s)" % exc)


def wait_for_depth(
    executor,
    *,
    post_align=False,
    required_sources=None,
    required_frames=None,
    timeout_s=None,
    after_stamp_s=None,
    is_cancel_requested=None,
):
    """Block until ``required_frames`` confirmed depth frames arrive on the sim
    clock. A timeout is not fatal on its own: the route is checked against
    whatever the grid holds, and a blocked one fails there."""
    obs_map = executor._obstacle_map
    if not obs_map.uses_depth:
        return
    if post_align:
        defaults = resolve_depth_source_defaults(getattr(obs_map, "depth_source", "gt"))
        frames_needed = int(defaults["post_align_depth_frames"] if required_frames is None else required_frames)
        wait_timeout_s = float(defaults["post_align_depth_timeout_s"] if timeout_s is None else timeout_s)
    else:
        frames_needed = int(REFERENCE_DEPTH_FRAMES if required_frames is None else required_frames)
        wait_timeout_s = float(REFERENCE_DEPTH_TIMEOUT_S if timeout_s is None else timeout_s)
    if frames_needed <= 0 and after_stamp_s is None:
        return

    frame_count_fn = getattr(obs_map, "depth_source_frame_count", None)
    status_fn = getattr(obs_map, "depth_source_status", None)
    deadline = executor._clock_seconds() + wait_timeout_s
    def _stamps_fresh(srcs):
        if after_stamp_s is None:
            return True
        if callable(status_fn):
            st = status_fn(executor._clock_seconds(), wait_timeout_s, srcs)
            return all(
                (info := st.get(s, {})).get("stamp") is not None
                and float(info["stamp"]) > float(after_stamp_s)
                and bool(info.get("fresh", True))
                for s in srcs
            )
        last_s = obs_map.last_depth_stamp
        return last_s is not None and float(last_s) > float(after_stamp_s)

    if callable(frame_count_fn):
        if required_sources is not None:
            sources = tuple(required_sources)
        else:
            req_fn = getattr(obs_map, "required_source_ids", None)
            sources = tuple(req_fn()) if callable(req_fn) else ()
        if not sources:
            sources = ("primary",)
        initial_counts = {src: int(frame_count_fn(src)) for src in sources}
        seen = 0
        while executor._clock_seconds() < deadline - 1e-9:
            if callable(is_cancel_requested) and is_cancel_requested():
                raise AlignmentAborted(STATUS_CANCELED)
            seen = min(int(frame_count_fn(src)) - initial_counts[src] for src in sources)
            if seen >= frames_needed and _stamps_fresh(sources):
                break
            executor._spin(executor._dt)
            if callable(is_cancel_requested) and is_cancel_requested():
                raise AlignmentAborted(STATUS_CANCELED)
        seen = max(0, min(int(frame_count_fn(src)) - initial_counts[src] for src in sources))
    else:
        seen = 0
        sources = ("primary",)
        last = obs_map.last_depth_stamp
        while (seen < frames_needed or not _stamps_fresh(sources)) and executor._clock_seconds() < deadline - 1e-9:
            if callable(is_cancel_requested) and is_cancel_requested():
                raise AlignmentAborted(STATUS_CANCELED)
            executor._spin(executor._dt)
            if callable(is_cancel_requested) and is_cancel_requested():
                raise AlignmentAborted(STATUS_CANCELED)
            stamp = obs_map.last_depth_stamp
            if stamp is not None and stamp != last:
                last = stamp
                seen += 1

    if seen < frames_needed:
        executor._log.warn(
            "[GuidanceExecutor] only %d of %d depth frames arrived in %.2fs "
            "%s the reference route"
            % (seen, frames_needed, wait_timeout_s,
               "after pre-align for" if post_align else "before planning")
        )
    elif not _stamps_fresh(sources):
        executor._log.warn(
            "[GuidanceExecutor] depth frames stayed stale after %.2fs "
            "%s the reference route"
            % (wait_timeout_s,
               "after pre-align for" if post_align else "before planning")
        )


def plan_reference_route_with_retry(
    executor,
    p0,
    q0,
    p_target,
    forward_axis,
    can_align,
    is_cancel_requested,
    clearance_aware_astar=False,
    clearance_preserving_shortcut=False,
    visible_free_prefix_m=1.5,
    allow_start_escape=True,
    start_escape_max_m=0.25,
    hold_delay_hook=None,
    required_sources=None,
    departure_callback=None,
):
    """The pre-departure route both tracking methods share
    (docs/minco_astar_reference_global.md 2 and 3.1).

    Each attempt scopes ``hold_depth_ttl`` around A* + pre-align +
    post-align wait + visible-prefix check (releasing it and running
    ``expire_depth`` before any retry so stale rotation ghosts are not
    preserved across retries). Returns ``(route, p0, q0)``, raising
    :class:`ReferenceRouteError` when no usable route comes out and
    :class:`AlignmentAborted` when a turn was cancelled or aborted.
    """
    if executor._obstacle_map is None:
        raise ReferenceRouteError("global_planner='astar' needs an obstacle map")
    hold_fn = getattr(executor._obstacle_map, "hold_depth_ttl", None)
    _now = executor._clock_seconds
    deadline = _now() + REFERENCE_ROUTE_TIME_BUDGET_S

    def _make_hold_ctx():
        return hold_fn() if callable(hold_fn) else contextlib.nullcontext()

    def _call_solve():
        if callable(hold_delay_hook):
            hold_delay_hook()
        return executor._solve_route(
            p0, p_target,
            clearance_aware_astar=clearance_aware_astar,
            clearance_preserving_shortcut=clearance_preserving_shortcut,
            allow_start_escape=allow_start_escape,
            start_escape_max_m=start_escape_max_m,
        )

    executor._wait_for_depth(
        required_sources=required_sources,
        is_cancel_requested=is_cancel_requested,
    )

    for attempt in range(REFERENCE_ROUTE_MAX_ATTEMPTS):
        should_retry = False
        with _make_hold_ctx() as hold_ctl:
            route = _call_solve()
            if can_align and len(route) > 1:
                align_target = route[1]
                if len(route) > 2:
                    raw_grid = getattr(executor._obstacle_map, "grid", None)
                    if raw_grid is not None and hasattr(raw_grid, "inflated_occupied"):
                        if raw_grid.inflated_occupied(list(np.asarray(route[0], dtype=float))):
                            align_target = route[2]
                status, p0, q0, rotated = executor._pre_align_toward(
                    align_target, p0, q0, forward_axis, is_cancel_requested)
                if status != STATUS_SUCCESS:
                    raise AlignmentAborted(status)
                if rotated:
                    align_done_t = _now()
                    executor._wait_for_depth(
                        post_align=True,
                        required_sources=required_sources,
                        after_stamp_s=align_done_t,
                        is_cancel_requested=is_cancel_requested,
                    )

            grid, bounds = executor._obstacle_snapshot()
            static_esdf, depth_points = executor._fetch_static_esdf_and_depth_points()
            if route_prefix_is_free(
                route,
                grid,
                bounds,
                max_distance_m=visible_free_prefix_m,
                allow_uninflated_start_escape=bool(allow_start_escape),
                start_escape_max_m=float(start_escape_max_m),
                static_esdf=static_esdf,
                depth_points=depth_points,
            ):
                break

            is_last_attempt = (attempt + 1 >= REFERENCE_ROUTE_MAX_ATTEMPTS)
            if is_last_attempt or executor._clock_seconds() >= deadline:
                raise ReferenceRouteError(
                    "the reference route is still blocked after %d attempt(s)"
                    % (attempt + 1))

            executor._log.warn(
                "[GuidanceExecutor] the reference route is blocked by newer depth "
                "-- replanning (attempt %d/%d)"
                % (attempt + 1, REFERENCE_ROUTE_MAX_ATTEMPTS))
            should_retry = True
            if hold_ctl is not None and hasattr(hold_ctl, "suppress_refresh"):
                hold_ctl.suppress_refresh()

        if should_retry:
            expire_fn = getattr(executor._obstacle_map, "expire_depth", None)
            if callable(expire_fn):
                last_stamp = getattr(executor._obstacle_map, "last_depth_stamp", None)
                now_s = float(last_stamp) if last_stamp is not None else executor._clock_seconds()
                expire_fn(now_s)
    else:
        raise ReferenceRouteError("the reference route could not be validated")

    route_len_m = sum(float(np.linalg.norm(b - a)) for a, b in zip(route[:-1], route[1:]))
    executor._log.info(
        "[GuidanceExecutor] reference route: %d vertices, %.2f m"
        % (len(route), route_len_m))
    sim_t = executor._clock_seconds()
    if executor._event_logger.enabled:
        executor._event_logger.emit(
            "reference_route",
            goal_id=executor._active_goal_id,
            sim_t=sim_t,
            vertices=int(len(route)),
            length_m=float(route_len_m),
        )
    if executor._reference_route_callback is not None:
        executor._reference_route_callback(route)
    if callable(departure_callback):
        departure_callback(sim_t)
    return route, p0, q0
