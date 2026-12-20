#!/usr/bin/env python3
"""Common interface for trajectory trackers (ROS-agnostic, pure).

A trajectory tracker turns "the current goal's elapsed time" into a sampled
``(p, v, a, q_des)`` reference, and owns the decision of *how* that reference
gets produced tick to tick -- either by sampling a fixed, open-loop
trajectory (:mod:`static_trajectory_tracker`) or by periodically re-planning it
(:mod:`replan_trajectory_tracker`).
"""
from typing import Protocol, runtime_checkable


@runtime_checkable
class BaseTrajectoryTracker(Protocol):
    """Shared contract for trajectory trackers; see module docstring."""

    def sample(self, t):
        """Return ``(p, v, a, q_des)`` at global time ``t`` [s] -- elapsed time
        since the current goal's start, unaffected by any re-planning that
        happens underneath. Called once per control-loop tick (currently
        50Hz, ``guidance.rate``); an implementation that re-plans decides
        internally, on its own slower cadence, when a given call also
        triggers a re-plan.
        """
        ...

    # ``(omega_des, alpha_des)`` of the most recent ``sample()``'s ``q_des``,
    # in the ``q_des`` body frame; zeros while the setpoint is held fixed.
    last_body_angular: tuple

    @property
    def total_duration(self):
        """Current global "reaches the target" time [s], on the same time
        axis as ``sample(t)``'s ``t`` -- i.e. the trajectory's
        ``global_total_duration``. Fixed for
        :class:`~static_trajectory_tracker.StaticTrajectoryTracker`; may
        change over time (each re-plan) for
        :class:`~replan_trajectory_tracker.ReplanTrajectoryTracker`.
        """
        ...
