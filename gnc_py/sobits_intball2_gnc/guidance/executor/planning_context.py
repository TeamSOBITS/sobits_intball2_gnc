#!/usr/bin/env python3
"""Unified planning context passed to every registered tracker builder (ROS-agnostic).

Collects the per-goal start/target state, shared vehicle/dynamics parameters,
map/route context, unified attitude mode / look-at callback, and runtime
callbacks into one dataclass so planner builders registered in
:mod:`~sobits_intball2_gnc.guidance.executor.tracker_builder` share a single
uniform signature ``(ctx: PlanningContext, options: dict)``.
"""
from dataclasses import dataclass, field, fields, is_dataclass
import inspect
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np

from sobits_intball2_gnc.guidance.utils.attitude_reference import resolve_attitude_mode


@dataclass
class PlanningContext:
    """Shared inputs for building a trajectory tracker for one ``move_to`` goal.

    ``attitude_mode`` is normalized to one of ``"fixed"``, ``"face_travel"``,
    or ``"look_at"`` and kept consistent with ``face_travel``
    (``face_travel == (attitude_mode == "face_travel")``).
    """

    p0: Any
    q0: Any
    p_target: Any
    via_waypoints: List[Any] = field(default_factory=list)
    forward_axis: Any = (1.0, 0.0, 0.0)
    face_travel: bool = True

    # Shared environment / global route context
    obstacle_map: Any = None
    reference_route: Any = None

    # Shared vehicle & dynamics constraints
    target_speed: float = 0.5
    max_accel: Optional[float] = None
    max_angular_rate: Optional[float] = None
    wrench_envelope: Any = None
    physical_wrench_envelope: Any = None
    wrench_envelope_safety_margin: float = 0.7
    mass: Optional[float] = None
    inertia: Any = None

    # Runtime callbacks (DI, ROS-agnostic)
    pose_fn: Optional[Callable[[], Any]] = None
    tf_fresh_fn: Optional[Callable[[Any], bool]] = None
    tf_staleness_timeout: Optional[float] = None
    velocity_fn: Optional[Callable[[], Any]] = None
    angular_velocity_fn: Optional[Callable[[], Any]] = None
    stop_profile_fn: Optional[Callable[..., Any]] = None
    logger: Any = None
    register_obstacle_tracker: Optional[Callable[[Any], None]] = None
    replan_scheduler_factory: Optional[Callable[[], Any]] = None

    # Unified attitude interface ("fixed" | "face_travel" | "look_at")
    attitude_mode: Optional[str] = None
    look_at_target_fn: Optional[Callable[[], Optional[np.ndarray]]] = None

    def __post_init__(self) -> None:
        if self.attitude_mode is None:
            self.attitude_mode = resolve_attitude_mode(None, face_travel=self.face_travel)
        else:
            self.attitude_mode = resolve_attitude_mode(self.attitude_mode)
            self.face_travel = self.attitude_mode == "face_travel"

    @property
    def waypoints(self) -> List[Any]:
        """Full ordered waypoint list ``[p0, *via_waypoints, p_target]``."""
        return [self.p0, *self.via_waypoints, self.p_target]


BuilderFn = Callable[[PlanningContext, Dict[str, Any]], Tuple[Any, Any]]


class TrajectoryBuildError(RuntimeError):
    pass


def _config_accepts_field(config_cls: Any, field_name: str) -> bool:
    """Return True if ``config_cls`` accepts ``field_name`` as a keyword argument."""
    try:
        if is_dataclass(config_cls):
            return any(f.name == field_name for f in fields(config_cls))
    except TypeError:
        pass
    try:
        sig = inspect.signature(config_cls)
        if field_name in sig.parameters:
            return True
        return any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        return False


def _obstacle_tracker_kwargs(ctx: PlanningContext, options: Mapping[str, Any]) -> Dict[str, Any]:
    if ctx.obstacle_map is None:
        if ctx.logger is not None:
            ctx.logger.warn(
                "[TrackerBuilder] minco_obstacle_avoidance needs an "
                "obstacle map -- planning without obstacles"
            )
        return {}
    kwargs: Dict[str, Any] = {
        "obstacle_grid": ctx.obstacle_map.grid,
        "local_piece_length_m": options.get("local_piece_length_m"),
        "obstacle_clearance_soft": options.get("obstacle_clearance_soft", 0.2),
        "obstacle_clearance": options.get("obstacle_clearance"),
        "obstacle_lbfgs_delta": options.get("obstacle_lbfgs_delta"),
    }
    if ctx.stop_profile_fn is not None:
        kwargs["stop_profile_fn"] = ctx.stop_profile_fn
        if ctx.obstacle_map.sensor_fresh_fn is not None:
            kwargs["sensor_fresh_fn"] = ctx.obstacle_map.sensor_fresh_fn
    elif ctx.logger is not None:
        ctx.logger.warn(
            "[TrackerBuilder] no allocator/mass/inertia -- obstacle "
            "avoidance replans without an emergency stop"
        )
    return kwargs

