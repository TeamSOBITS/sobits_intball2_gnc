#!/usr/bin/env python3
"""Unified planning context passed to every registered tracker builder (ROS-agnostic).

Collects the per-goal start/target state, shared vehicle/dynamics parameters,
map/route context, and runtime callbacks into one dataclass so planner builders
registered in :mod:`~sobits_intball2_gnc.guidance.executor.tracker_builder`
share a single uniform signature ``(ctx: PlanningContext, options: dict)``.
"""
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional

import numpy as np


@dataclass
class PlanningContext:
    """Shared inputs for building a trajectory tracker for one ``move_to`` goal.

    ``attitude_mode`` and ``look_at_target_fn`` are optional extension points
    reserved for the unified attitude interface (Step 2b); in Step 2a, builders
    continue to read ``face_travel`` and ``forward_axis`` with unchanged behavior.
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
    stop_profile_fn: Optional[Callable[..., Any]] = None
    logger: Any = None
    register_obstacle_tracker: Optional[Callable[[Any], None]] = None

    # Reserved for unified attitude modes ("fixed" | "face_travel" | "look_at") in Step 2b
    attitude_mode: Optional[str] = None
    look_at_target_fn: Optional[Callable[[], Optional[np.ndarray]]] = None

    @property
    def waypoints(self) -> List[Any]:
        """Full ordered waypoint list ``[p0, *via_waypoints, p_target]``."""
        return [self.p0, *self.via_waypoints, self.p_target]
