#!/usr/bin/env python3
"""Common plan output, error type, and trajectory contract for local planners.

Trajectory contract (duck-typed; all track-A trajectories must provide):
    duration: float
        Total trajectory duration [s].
    sample(t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]
        Position, velocity, and acceleration ``(3,)`` at ``t`` clipped to ``[0, duration]``.
    sample_many(ts) -> tuple[np.ndarray, np.ndarray, np.ndarray]
        Position, velocity, and acceleration ``(N, 3)`` at 1-D timestamps ``ts``.
    slice_from(t: float) -> same trajectory type
        Remaining portion of the trajectory from ``t`` onward, re-timed to start at ``0.0``.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np


class LocalPlanError(RuntimeError):
    """Raised when local planning fails without a reusable fallback tail."""


@dataclass
class LocalPlan:
    """Output of one local replanning cycle.

    Attributes:
        trajectory: Trajectory object satisfying the module-level trajectory
            contract (``duration``, ``sample``, ``sample_many``, ``slice_from``).
        waypoints: Planned waypoint polyline ``(M, 3)``.
        v_tail: Terminal velocity target ``(3,)`` [m/s].
        reaches_goal: Whether this plan ends at the global goal.
        reused: Whether an active trajectory tail or goal-hold was reused.
        replan_failure: Whether replanning fell back to the active tail after an error.
        info: Diagnostic dictionary for this planning cycle.
    """

    trajectory: Any
    waypoints: np.ndarray
    v_tail: np.ndarray
    reaches_goal: bool
    reused: bool
    replan_failure: bool
    info: dict[str, Any]
