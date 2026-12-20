#!/usr/bin/env python3
"""Common plan output, error type, and trajectory contract for local planners.

Trajectory contract (duck-typed; all local-planner trajectories must provide):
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
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np


class LocalPlanError(RuntimeError):
    """Raised when local planning fails without a reusable fallback tail."""


def corridor_segments_to_halfspaces(
    corridors: Optional[Sequence[Any]],
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Convert planner corridor representations into canonical ``(A, b)`` halfspaces.

    Each returned item ``(A, b)`` has ``A.shape == (M, 3)`` and ``b.shape == (M,)``
    defining the convex polyhedron ``{x in R^3 : A @ x <= b}``.

    Supported input element formats:
    - ``(lo, hi, planes)`` where ``lo``, ``hi`` are 3-element box bounds and
      ``planes`` is an iterable of ``(pt, inward_normal)`` pairs satisfying
      ``inward_normal @ (x - pt) >= 0``.
    - ``H`` ndarray of shape ``(M, 4)`` where ``H[:, :3] @ x + H[:, 3] <= 0``.
    - ``(A, b)`` pair where ``A`` has shape ``(M, 3)`` and ``b`` has shape ``(M,)``.
    """
    if not corridors:
        return []

    result: List[Tuple[np.ndarray, np.ndarray]] = []
    for item in corridors:
        if isinstance(item, np.ndarray):
            arr = np.asarray(item, dtype=float)
            if arr.ndim == 2 and arr.shape[1] == 4 and arr.shape[0] > 0:
                A = np.ascontiguousarray(arr[:, :3], dtype=float)
                b = np.ascontiguousarray(-arr[:, 3], dtype=float)
                result.append((A, b))
            continue

        if not isinstance(item, (tuple, list)):
            continue

        if len(item) == 2:
            A = np.asarray(item[0], dtype=float)
            b = np.asarray(item[1], dtype=float).reshape(-1)
            if A.ndim == 2 and A.shape[1] == 3 and A.shape[0] == b.shape[0] and A.shape[0] > 0:
                result.append((np.ascontiguousarray(A), np.ascontiguousarray(b)))
            continue

        if len(item) == 3:
            lo_a = np.asarray(item[0], dtype=float).reshape(3)
            hi_a = np.asarray(item[1], dtype=float).reshape(3)
            planes = item[2] or ()
            rows_a = [
                [1.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, -1.0],
            ]
            rows_b = [
                float(hi_a[0]),
                float(-lo_a[0]),
                float(hi_a[1]),
                float(-lo_a[1]),
                float(hi_a[2]),
                float(-lo_a[2]),
            ]
            for pt, nm in planes:
                nm_a = np.asarray(nm, dtype=float).reshape(3)
                pt_a = np.asarray(pt, dtype=float).reshape(3)
                # Inward normal satisfies nm @ (x - pt) >= 0  <=>  (-nm) @ x <= -nm @ pt
                rows_a.append([-float(nm_a[0]), -float(nm_a[1]), -float(nm_a[2])])
                rows_b.append(-float(np.dot(nm_a, pt_a)))
            result.append((np.asarray(rows_a, dtype=float), np.asarray(rows_b, dtype=float)))

    return result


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
        sample_quat: Optional callable ``(tau: float) -> np.ndarray`` returning a
            planned attitude quaternion ``[x, y, z, w]`` at local time ``tau``.
        sfc_halfspaces: Optional list of ``(A, b)`` Safe Flight Corridor polyhedra
            (``A @ x <= b``) built during this planning cycle.
    """

    trajectory: Any
    waypoints: np.ndarray
    v_tail: np.ndarray
    reaches_goal: bool
    reused: bool
    replan_failure: bool
    info: dict[str, Any]
    sample_quat: Optional[Callable[[float], np.ndarray]] = None
    sfc_halfspaces: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None
    failure_kind: Optional[str] = None
