"""Base adapter protocol, GlobalAStar route builder, and adapter registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import inspect
from typing import Any, Callable

import numpy as np

import sobits_intball2_gnc_cpp as cpp

from eval.headless.core.esdf import JemEsdf
from eval.headless.core.occupancy import OccupancySnapshot
from eval.headless.core.scenarios import JAXA_PAPER_GOAL, JAXA_PAPER_START, Scenario
from eval.headless.core.defaults import GncDefaults

EVAL_PROFILES: tuple[str, ...] = ("default", "runtime_faithful")
ROUTE_MODES: tuple[str, ...] = ("astar", "shortcut_arch")
SFC_BACKENDS: tuple[str, ...] = ("box", "emvp", "firi")
ATTITUDE_MODES: tuple[str, ...] = ("face_travel", "look_at")

# Matches gnc_py tracker_builder.py and eval/gazebo/core/scenario.py:
# currently only replan_rrt_star supports attitude_mode='look_at'.
# To enable look_at for another planner in the future, add its method name here
# (and set supported_attitude_modes = ("face_travel", "look_at") on its adapter).
LOOK_AT_COMPATIBLE_METHODS: frozenset[str] = frozenset({"replan_rrt_star"})


def validate_attitude_compatibility(method: str, attitude_mode: str) -> None:
    """Reject unsupported (method, attitude_mode) combinations at evaluation entry."""
    if attitude_mode not in ATTITUDE_MODES:
        raise ValueError(
            f"Unknown attitude_mode {attitude_mode!r}; expected one of {ATTITUDE_MODES}"
        )
    if attitude_mode == "look_at" and method not in LOOK_AT_COMPATIBLE_METHODS:
        compat = ", ".join(sorted(LOOK_AT_COMPATIBLE_METHODS))
        raise ValueError(
            f"method {method!r} does not support attitude_mode='look_at' "
            f"(supported: {compat})"
        )

# Exact 4-vertex shortcut arch route observed in Gazebo global_route.csv.gz for
# the canonical JEM start -> goal corridor.
GAZEBO_ARCH_4V_ROUTE = np.array(
    [
        [10.936, -3.030, 5.000],
        [10.925, -5.825, 5.325],
        [10.925, -8.175, 5.225],
        [10.936, -8.330, 5.000],
    ],
    dtype=np.float64,
)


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
    adopted_solve_time_ms: float | None = None
    plan_lag_ms: float | None = None
    info: dict[str, Any] = field(default_factory=dict)


class PlannerAdapter(ABC):
    """Uniform thin wrapper around an upstream sobits_intball2_gnc planner."""

    name: str = ""
    supported_attitude_modes: tuple[str, ...] = ("face_travel",)

    def __init__(
        self,
        ssot: GncDefaults,
        esdf: JemEsdf,
        scenario: Scenario,
        *,
        profile: str = "default",
    ) -> None:
        if profile not in EVAL_PROFILES:
            raise ValueError(f"Unknown eval profile {profile!r}; expected one of {EVAL_PROFILES}")
        if scenario.attitude_mode not in ATTITUDE_MODES:
            raise ValueError(
                f"Unknown attitude_mode {scenario.attitude_mode!r}; expected one of {ATTITUDE_MODES}"
            )
        if scenario.attitude_mode not in self.supported_attitude_modes:
            method_name = self.name or type(self).__name__
            compat = ", ".join(self.supported_attitude_modes)
            raise ValueError(
                f"method {method_name!r} does not support attitude_mode={scenario.attitude_mode!r} "
                f"(supported: {compat})"
            )
        self.ssot = ssot
        self.esdf = esdf
        self.scenario = scenario
        self.profile = profile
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


def build_shortcut_arch_route(start: np.ndarray, goal: np.ndarray) -> np.ndarray:
    """Return a 4-vertex shortcut arch route matching Gazebo's global route geometry."""
    p0 = np.asarray(start, dtype=np.float64).reshape(3)
    p1 = np.asarray(goal, dtype=np.float64).reshape(3)
    if (
        float(np.linalg.norm(p0 - JAXA_PAPER_START)) <= 0.05
        and float(np.linalg.norm(p1 - JAXA_PAPER_GOAL)) <= 0.05
    ):
        route = GAZEBO_ARCH_4V_ROUTE.copy()
        route[0] = p0
        route[-1] = p1
        return route
    mid1 = p0 + 0.52 * (p1 - p0) + np.array([0.0, 0.0, 0.325], dtype=np.float64)
    mid2 = p0 + 0.96 * (p1 - p0) + np.array([0.0, 0.0, 0.225], dtype=np.float64)
    return np.vstack([p0, mid1, mid2, p1])


def build_global_route(
    start: np.ndarray,
    goal: np.ndarray,
    snapshot: OccupancySnapshot,
    *,
    spacing_m: float = 0.5,
    route_mode: str = "astar",
) -> np.ndarray:
    """Compute a collision-free global route using GlobalAStar or 4-vertex shortcut arch."""
    if route_mode not in ROUTE_MODES:
        raise ValueError(f"Unknown route_mode {route_mode!r}; expected one of {ROUTE_MODES}")
    if route_mode == "shortcut_arch":
        return build_shortcut_arch_route(start, goal)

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


ADAPTER_REGISTRY: dict[str, Callable[..., PlannerAdapter]] = {}


def register_adapter(
    name: str,
) -> Callable[[Callable[..., PlannerAdapter]], Any]:
    def _dec(factory: Callable[..., PlannerAdapter]) -> Any:
        ADAPTER_REGISTRY[name] = factory
        return factory

    return _dec


def list_methods() -> list[str]:
    return sorted(ADAPTER_REGISTRY.keys())


def create_adapter(
    method: str,
    ssot: GncDefaults,
    esdf: JemEsdf,
    scenario: Scenario,
    *,
    profile: str = "default",
    **adapter_kwargs: Any,
) -> PlannerAdapter:
    if method not in ADAPTER_REGISTRY:
        raise ValueError(
            f"Unknown method {method!r}; available methods: {list_methods()}"
        )
    if profile not in EVAL_PROFILES:
        raise ValueError(f"Unknown eval profile {profile!r}; expected one of {EVAL_PROFILES}")
    validate_attitude_compatibility(method, scenario.attitude_mode)
    factory = ADAPTER_REGISTRY[method]
    if profile == "default" and not adapter_kwargs:
        return factory(ssot, esdf, scenario)

    call_kwargs = dict(adapter_kwargs)
    sig = inspect.signature(factory)
    has_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if has_var_kw or "profile" in sig.parameters:
        call_kwargs.setdefault("profile", profile)
    elif profile != "default":
        raise ValueError(
            f"Adapter {method!r} does not accept eval profile {profile!r}"
        )
    if not has_var_kw:
        call_kwargs = {k: v for k, v in call_kwargs.items() if k in sig.parameters}
    return factory(ssot, esdf, scenario, **call_kwargs)
