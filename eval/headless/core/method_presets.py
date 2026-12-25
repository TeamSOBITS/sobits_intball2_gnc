"""SSOT registry resolving method names to (ExecutionRequest, JaxaControlChain) presets."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from sobits_intball2_gnc.control.controllers.delay_predictor import (
    DEFAULT_DELAY_COMPENSATION_S,
)
from sobits_intball2_gnc.control.controllers.so3_attitude_controller import (
    DEFAULT_SO3_ATTITUDE_ENABLED,
    DEFAULT_SO3_MAX_TORQUE,
)
from sobits_intball2_gnc.guidance.params.execution_request import ExecutionRequest

from eval.headless.core.defaults import GncDefaults
from eval.headless.core.scenarios import Scenario

EVAL_PROFILES: tuple[str, ...] = ("default", "runtime_faithful")
SFC_BACKENDS: tuple[str, ...] = ("box", "emvp", "firi")
ATTITUDE_MODES: tuple[str, ...] = ("face_travel", "look_at")
LOOK_AT_COMPATIBLE_METHODS: frozenset[str] = frozenset({"replan_rrt_star", "static_min_snap"})


@dataclass(frozen=True)
class MethodPreset:
    """Resolved production execution and controller settings for a named method."""

    name: str
    trajectory_tracking_mode: str
    optimal_thrust_allocation: bool = False
    so3_attitude_enabled: bool = DEFAULT_SO3_ATTITUDE_ENABLED
    so3_max_torque: float = DEFAULT_SO3_MAX_TORQUE
    control_envelope_projection: bool = False
    control_envelope_rho: float = 0.98
    control_envelope_torque_rho: float = 0.0
    control_envelope_allocator_aware: bool = False
    delay_compensation_s: float = DEFAULT_DELAY_COMPENSATION_S
    supported_attitude_modes: tuple[str, ...] = ("face_travel",)
    request_overrides: dict[str, Any] = field(default_factory=dict)

    def control_chain_kwargs(self) -> dict[str, Any]:
        """Return keyword arguments for ``JaxaControlChain(...)``."""
        return {
            "trajectory_envelope_projection": bool(self.control_envelope_projection),
            "trajectory_envelope_rho": float(self.control_envelope_rho),
            "trajectory_envelope_torque_rho": float(self.control_envelope_torque_rho),
            "trajectory_envelope_allocator_aware": bool(
                self.control_envelope_allocator_aware
            ),
            "optimal_thrust_allocation": bool(self.optimal_thrust_allocation),
            "so3_attitude_enabled": bool(self.so3_attitude_enabled),
            "so3_max_torque": float(self.so3_max_torque),
            "delay_compensation_s": float(self.delay_compensation_s),
        }

    def build_execution_request(
        self,
        scenario: Scenario,
        ssot: GncDefaults,
        *,
        async_replan: bool = False,
        **extra_overrides: Any,
    ) -> ExecutionRequest:
        """Build an immutable ``ExecutionRequest`` for ``GuidanceExecutor.execute()``."""
        validate_attitude_compatibility(self.name, scenario.attitude_mode)
        kwargs: dict[str, Any] = {
            "trajectory_tracking_mode": self.trajectory_tracking_mode,
            "target_speed": float(ssot.max_vel_mps),
            "face_travel": scenario.attitude_mode == "face_travel",
            "attitude_mode": scenario.attitude_mode,
            "minco_async_replan": bool(async_replan),
            "replan_async": bool(async_replan),
        }
        if scenario.attitude_mode == "look_at" and scenario.look_at_target is not None:
            kwargs["look_at_target_position"] = tuple(
                float(x) for x in scenario.look_at_target
            )
        if scenario.attitude_mode == "look_at" and scenario.look_at_frame:
            kwargs["look_at_target_frame"] = str(scenario.look_at_frame)
        kwargs.update(self.request_overrides)
        kwargs.update(extra_overrides)
        # Drop any optional keys not accepted by ExecutionRequest.from_kwargs().
        from sobits_intball2_gnc.guidance.params.execution_request import (
            _DOMAIN_FIELD_MAP,
        )

        filtered = {k: v for k, v in kwargs.items() if k in _DOMAIN_FIELD_MAP}
        return ExecutionRequest.from_kwargs(**filtered)


_PRESETS: dict[str, MethodPreset] = {
    "replan_space_gcopter": MethodPreset(
        name="replan_space_gcopter",
        trajectory_tracking_mode="replan_space_gcopter",
        optimal_thrust_allocation=False,
        control_envelope_projection=True,
        control_envelope_rho=0.98,
        control_envelope_torque_rho=0.72,
        control_envelope_allocator_aware=True,
        request_overrides={
            "gcopter_clearance_aware_astar": True,
            "gcopter_clearance_preserving_shortcut": True,
            "gcopter_truncate_fix_stub": True,
            "gcopter_low_speed_stretch_guard": True,
            "gcopter_overextension_guard": True,
        },
    ),
    "replan_space_gcopter_wls": MethodPreset(
        name="replan_space_gcopter_wls",
        trajectory_tracking_mode="replan_space_gcopter",
        optimal_thrust_allocation=True,
        control_envelope_projection=True,
        control_envelope_rho=0.98,
        control_envelope_torque_rho=0.72,
        control_envelope_allocator_aware=False,
        request_overrides={
            "gcopter_clearance_aware_astar": True,
            "gcopter_clearance_preserving_shortcut": True,
            "gcopter_truncate_fix_stub": True,
            "gcopter_low_speed_stretch_guard": True,
            "gcopter_overextension_guard": True,
        },
    ),
    "replan_space_gcopter_wls_so3": MethodPreset(
        name="replan_space_gcopter_wls_so3",
        trajectory_tracking_mode="replan_space_gcopter",
        optimal_thrust_allocation=True,
        so3_attitude_enabled=True,
        control_envelope_projection=True,
        control_envelope_rho=0.98,
        control_envelope_torque_rho=0.72,
        control_envelope_allocator_aware=False,
        request_overrides={
            "gcopter_clearance_aware_astar": True,
            "gcopter_clearance_preserving_shortcut": True,
            "gcopter_truncate_fix_stub": True,
            "gcopter_low_speed_stretch_guard": True,
            "gcopter_overextension_guard": True,
        },
    ),
    "replan_gcopter": MethodPreset(
        name="replan_gcopter",
        trajectory_tracking_mode="replan_gcopter",
    ),
    "replan_gusto": MethodPreset(
        name="replan_gusto",
        trajectory_tracking_mode="replan_gusto",
    ),
    "replan_scvx": MethodPreset(
        name="replan_scvx",
        trajectory_tracking_mode="replan_scvx",
    ),
    "replan_rrt_star": MethodPreset(
        name="replan_rrt_star",
        trajectory_tracking_mode="replan_rrt_star",
        supported_attitude_modes=("face_travel", "look_at"),
    ),
    # Same settings as eval/gazebo's static_min_snap: straight start -> goal line, no arrival
    # re-alignment, node-default WLS allocation, no control-side envelope projection.
    "static_min_snap": MethodPreset(
        name="static_min_snap",
        trajectory_tracking_mode="static_min_snap",
        optimal_thrust_allocation=True,
        supported_attitude_modes=("face_travel", "look_at"),
        request_overrides={
            "global_planner": "straight",
            "align_at_arrival": False,
        },
    ),
}


def list_methods() -> tuple[str, ...]:
    """Return sorted tuple of registered method preset names."""
    return tuple(sorted(_PRESETS))


def get_method_preset(name: str) -> MethodPreset:
    """Look up a ``MethodPreset`` by canonical method name."""
    key = str(name).strip()
    if key not in _PRESETS:
        raise KeyError(
            f"Unknown method preset {name!r}; expected one of {list_methods()}"
        )
    return _PRESETS[key]


def validate_attitude_compatibility(method: str, attitude_mode: str) -> None:
    """Reject unsupported ``(method, attitude_mode)`` combinations."""
    if attitude_mode not in ATTITUDE_MODES:
        raise ValueError(
            f"Unknown attitude_mode {attitude_mode!r}; expected one of {ATTITUDE_MODES}"
        )
    preset = _PRESETS.get(method)
    supported = (
        preset.supported_attitude_modes
        if preset is not None
        else (("face_travel", "look_at") if method in LOOK_AT_COMPATIBLE_METHODS else ("face_travel",))
    )
    if attitude_mode not in supported:
        raise ValueError(
            f"method {method!r} does not support attitude_mode={attitude_mode!r} "
            f"(supported: {', '.join(supported)})"
        )
