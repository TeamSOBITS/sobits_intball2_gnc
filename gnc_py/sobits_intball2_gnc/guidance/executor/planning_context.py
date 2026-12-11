#!/usr/bin/env python3
"""Unified planning context passed to every registered tracker builder (ROS-agnostic).

Collects the per-goal start/target state, shared vehicle/dynamics parameters,
map/route context, unified attitude mode / look-at callback, and runtime
callbacks into one dataclass so planner builders registered in
:mod:`~sobits_intball2_gnc.guidance.executor.tracker_builder` share a single
uniform signature ``(ctx: PlanningContext, options: dict)``.
"""
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional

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
    mass: Optional[float] = None
    inertia: Any = None

    # Runtime callbacks (DI, ROS-agnostic)
    pose_fn: Optional[Callable[[], Any]] = None
    tf_fresh_fn: Optional[Callable[[Any], bool]] = None
    velocity_fn: Optional[Callable[[], Any]] = None
    angular_velocity_fn: Optional[Callable[[], Any]] = None
    stop_profile_fn: Optional[Callable[..., Any]] = None
    logger: Any = None
    register_obstacle_tracker: Optional[Callable[[Any], None]] = None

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
