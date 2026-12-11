"""Base adapter protocol, GlobalAStar route builder, and adapter registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

import sobits_intball2_gnc_cpp as cpp

from offline_eval.core.esdf import JemEsdf
from offline_eval.core.occupancy import OccupancySnapshot
from offline_eval.core.scenarios import Scenario
from offline_eval.core.ssot import GncSsot


@dataclass
class PlannerCommand:
    """Output of a single planner step consumed by the 50 Hz closed-loop runner."""

    pos_des: np.ndarray
    vel_des: np.ndarray
    acc_des: np.ndarray | None = None
    direct_force_world: np.ndarray | None = None
    q_des_override: np.ndarray | None = None
    plan_waypoints: np.ndarray | None = None
    replanned: bool = False
    replan_failed: bool = False
    solve_time_ms: float = 0.0
    info: dict[str, Any] = field(default_factory=dict)


class PlannerAdapter(ABC):
    """Uniform thin wrapper around an upstream sobits_intball2_gnc planner."""

    name: str = ""

    def __init__(self, ssot: GncSsot, esdf: JemEsdf, scenario: Scenario) -> None:
        self.ssot = ssot
        self.esdf = esdf
        self.scenario = scenario
        self.global_route: np.ndarray = np.vstack([scenario.start, scenario.goal])

    @abstractmethod
    def initialize(self, snapshot: OccupancySnapshot) -> None:
        """Compute initial route / trajectory before the control loop starts."""

    @abstractmethod
    def step(
        self,
        t: float,
        pos: np.ndarray,
        vel: np.ndarray,
        quat: np.ndarray,
        snapshot: OccupancySnapshot,
    ) -> PlannerCommand:
        """Return the desired reference or direct force at time ``t``."""


def build_global_route(
    start: np.ndarray,
    goal: np.ndarray,
    snapshot: OccupancySnapshot,
    *,
    spacing_m: float = 0.5,
) -> np.ndarray:
    """Compute a collision-free global route using upstream C++ GlobalAStar."""
    lo, hi = snapshot.bounds
    astar = cpp.GlobalAStar(
        snapshot.grid,
        lo.tolist(),
        hi.tolist(),
        26,
        0,
        0.5,
    )
    res, pts = astar.search(
        np.asarray(start, dtype=np.float64).tolist(),
        np.asarray(goal, dtype=np.float64).tolist(),
    )
    if not pts or len(pts) < 2:
        # Straight-line fallback resampled at spacing_m
        p0 = np.asarray(start, dtype=np.float64)
        p1 = np.asarray(goal, dtype=np.float64)
        dist = float(np.linalg.norm(p1 - p0))
        n = max(2, int(np.ceil(dist / max(spacing_m, 0.1))) + 1)
        return np.linspace(p0, p1, n)

    raw = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    # Downsample to roughly spacing_m while preserving start & goal
    out = [raw[0]]
    acc = 0.0
    for i in range(1, raw.shape[0] - 1):
        acc += float(np.linalg.norm(raw[i] - raw[i - 1]))
        if acc >= spacing_m:
            out.append(raw[i])
            acc = 0.0
    out.append(raw[-1])
    return np.asarray(out, dtype=np.float64)


ADAPTER_REGISTRY: dict[str, Callable[[GncSsot, JemEsdf, Scenario], PlannerAdapter]] = {}


def register_adapter(
    name: str,
) -> Callable[[Callable[[GncSsot, JemEsdf, Scenario], PlannerAdapter]], Any]:
    def _dec(factory: Callable[[GncSsot, JemEsdf, Scenario], PlannerAdapter]) -> Any:
        ADAPTER_REGISTRY[name] = factory
        return factory

    return _dec


def list_methods() -> list[str]:
    return sorted(ADAPTER_REGISTRY.keys())


def create_adapter(
    method: str, ssot: GncSsot, esdf: JemEsdf, scenario: Scenario
) -> PlannerAdapter:
    if method not in ADAPTER_REGISTRY:
        raise ValueError(
            f"Unknown method {method!r}; available methods: {list_methods()}"
        )
    return ADAPTER_REGISTRY[method](ssot, esdf, scenario)
