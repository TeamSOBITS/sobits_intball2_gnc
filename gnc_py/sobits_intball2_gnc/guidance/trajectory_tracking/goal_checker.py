"""Single goal-reached predicate shared by trajectory trackers.

Design intent (PR-1a2a, refactoring plan §3.3 / §4.1):
- Single source of truth for ``goal_reached`` evaluated *before*
  ``SafetyGatekeeper.evaluate()`` on every control tick.
- Prevents flyby false successes by requiring fresh velocity estimation
  (``not vel_meas_stale``) and low measured speed (``||v_meas|| <= v_goal_tol``).
- Prevents goal-vicinity ``SAFE_HOLD`` 10 s timeout false aborts by allowing
  goal completion during ``SAFE_HOLD`` while blocking it during active braking
  or abort states (``EMERGENCY_BRAKE``, ``BACKUP_STOP``, ``ABORT``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np

DEFAULT_GOAL_POS_TOL_M: float = 0.05
DEFAULT_V_GOAL_TOL_MPS: float = 0.04

_BLOCKING_GK_STATES = frozenset({
    "EMERGENCY_BRAKE",
    "BACKUP_STOP",
    "ABORT",
})


def _state_name(gatekeeper_state: Any) -> Optional[str]:
    if gatekeeper_state is None:
        return None
    val = getattr(gatekeeper_state, "value", gatekeeper_state)
    return str(val)


@dataclass(frozen=True, slots=True)
class GoalChecker:
    """Pure goal-reached evaluator with anti-flyby velocity gating."""

    pos_tolerance_m: float = DEFAULT_GOAL_POS_TOL_M
    v_goal_tol: float = DEFAULT_V_GOAL_TOL_MPS

    def __post_init__(self) -> None:
        if not np.isfinite(self.pos_tolerance_m) or float(self.pos_tolerance_m) < 0.0:
            raise ValueError("pos_tolerance_m must be finite and non-negative")
        if not np.isfinite(self.v_goal_tol) or float(self.v_goal_tol) < 0.0:
            raise ValueError("v_goal_tol must be finite and non-negative")

    def is_goal_reached(
        self,
        *,
        pos_meas: Optional[Sequence[float]],
        goal_pos: Optional[Sequence[float]],
        vel_meas: Optional[Sequence[float]],
        vel_meas_stale: bool,
        gatekeeper_state: Any = None,
    ) -> bool:
        """Return True iff the robot is settled at ``goal_pos``.

        All of the following must hold:
        1. ``gatekeeper_state`` is not ``EMERGENCY_BRAKE``, ``BACKUP_STOP``, or
           ``ABORT`` (``SAFE_HOLD`` while stopped at the goal is permitted).
        2. ``pos_meas`` and ``goal_pos`` are finite 3D vectors with
           ``||pos_meas - goal_pos|| <= pos_tolerance_m``.
        3. ``vel_meas_stale`` is ``False`` and ``vel_meas`` is a finite 3D vector.
        4. ``||vel_meas|| <= v_goal_tol``.
        """
        if _state_name(gatekeeper_state) in _BLOCKING_GK_STATES:
            return False
        if pos_meas is None or goal_pos is None:
            return False
        if bool(vel_meas_stale) or vel_meas is None:
            return False
        try:
            p = np.asarray(pos_meas, dtype=float).reshape(3)
            g = np.asarray(goal_pos, dtype=float).reshape(3)
            v = np.asarray(vel_meas, dtype=float).reshape(3)
        except (TypeError, ValueError):
            return False
        if not (np.all(np.isfinite(p)) and np.all(np.isfinite(g)) and np.all(np.isfinite(v))):
            return False
        if float(np.linalg.norm(g - p)) > float(self.pos_tolerance_m):
            return False
        if float(np.linalg.norm(v)) > float(self.v_goal_tol):
            return False
        return True
