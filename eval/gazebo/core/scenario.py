"""Trial conditions: YAML SSOT obstacle patterns, GNC methods, attitude modes, and parameter mapping."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

from eval.headless.core.scenarios import (
    DEFAULT_PATTERNS_PATH,
    ObstacleSpec,
    load_patterns,
    resolve_pattern,
)

_GNC_CONFIG_DIR = Path(__file__).resolve().parents[3] / "gnc_py" / "config"
_STATIC_OVERRIDE_SKIP_KEYS = frozenset({
    "motion_profile",
    "trajectory_tracking_mode",
    "global_planner",
    "attitude_reference_mode",
    "esdf_startup_load",
    "obstacle_grid_separate_inflation",
    "obstacle_grid_sphere_inflation",
    "obstacle_grid_static_inflation",
    "obstacle_grid_depth_inflation",
})


@lru_cache(maxsize=4)
def _load_override_guidance_params(filename: str) -> Dict[str, Any]:
    """Load dynamic ``guidance.*`` parameters from a ``gnc_py/config/*.yaml`` override."""
    path = _GNC_CONFIG_DIR / filename
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    guidance = data.get("/**", {}).get("ros__parameters", {}).get("guidance", {}) or {}
    out: Dict[str, Any] = {}
    for key, value in guidance.items():
        if key == "depth" or key in _STATIC_OVERRIDE_SKIP_KEYS:
            continue
        out[f"guidance.{key}"] = value
    return out

# All supported Gazebo evaluation methods
METHODS: Tuple[str, ...] = (
    "replan_rrt_star",
    "replan_minco",
    "replan_gcopter",
    "replan_space_gcopter",
    "replan_space_gcopter_wls",
    "replan_space_gcopter_wls_so3",
    "replan_space_gcopter_wls_delay",
    "replan_gusto",
    "replan_gusto_x_wls",
    "replan_scvx",
    "direct_dial_mpc",
    "direct_ipc",
    "static_minco",
    "static_min_snap",
)

STATIC_METHODS = frozenset({"static_minco", "static_min_snap"})
DIRECT_FORCE_METHODS = frozenset({"direct_dial_mpc", "direct_ipc"})
REPLAN_METHODS = frozenset(m for m in METHODS if m.startswith("replan_"))
REPLAN_SPACE_GCOPTER_WLS_METHODS = frozenset({
    "replan_space_gcopter_wls",
    "replan_space_gcopter_wls_so3",
    "replan_space_gcopter_wls_delay",
})
WLS_METHODS = frozenset(REPLAN_SPACE_GCOPTER_WLS_METHODS | {"replan_gusto_x_wls"})
REPLAN_SPACE_GCOPTER_FAMILY_METHODS = frozenset(REPLAN_SPACE_GCOPTER_WLS_METHODS | {"replan_space_gcopter"})

# Methods whose guidance builder supports attitude_reference_mode='look_at' (tracker_builder.py):
# replan_rrt_star, and static_min_snap (look-at attitude planned with the trajectory; the
# target is read once at departure).
LOOK_AT_COMPATIBLE_METHODS = frozenset({"replan_rrt_star", "static_min_snap"})

DEPTH_SOURCES: Tuple[str, ...] = ("virtual", "stereo", "da3", "da3_stereo", "stereo_da3")
AUX_STEREO_MAX_DEPTH_M: float = 2.0
AUX_DA3_MAX_DEPTH_M: float = 2.5
DEFAULT_MAX_DEPTH_BY_SOURCE: Dict[str, float] = {
    "virtual": 2.5,
    "stereo": 2.0,
    "da3": 2.5,
    "da3_stereo": 2.5,
    "stereo_da3": 2.0,
}
LOOK_AT_CAMERAS: Tuple[str, ...] = ("main", "stereo")
ATTITUDE_MODES: Tuple[str, ...] = ("face_travel", "look_at")
UNREACHABLE_PATTERNS = frozenset({"dead_end_blocked", "gz_blocked_corridor"})
EXPECTED_OUTCOMES: Tuple[str, ...] = ("reach", "abort")

START_LOCATION = "jaxa_paper_start"
GOAL_LOCATION = "jaxa_paper_goal"

# rrt_star_lookahead_m = v * kd / kp (~1.8 * v with JAXA gains: 0.11 m <-> 0.06 m/s, 0.27 m <-> 0.15 m/s)
LOOKAHEAD_PER_SPEED_S = 1.8

# Default delay compensation [s] for replan_space_gcopter_wls_delay (Gazebo ROS 2 / bridge latency ablation)
DELAY_ABLATION_S = 0.05

# Per-method speed parameter in gnc_py/config/gnc_params.yaml
_SPEED_PARAM_BY_METHOD: Dict[str, str] = {
    "replan_minco": "guidance.minco_local_max_vel",
    "replan_gcopter": "guidance.gcopter_local_max_vel",
    "replan_space_gcopter": "guidance.gcopter_local_max_vel",
    "replan_space_gcopter_wls": "guidance.gcopter_local_max_vel",
    "replan_space_gcopter_wls_so3": "guidance.gcopter_local_max_vel",
    "replan_space_gcopter_wls_delay": "guidance.gcopter_local_max_vel",
    "replan_gusto": "guidance.gusto_local_max_vel",
    "replan_gusto_x_wls": "guidance.gusto_local_max_vel",
    "replan_scvx": "guidance.scvx_local_max_vel",
    "direct_dial_mpc": "guidance.dial_mpc_local_max_vel",
    "direct_ipc": "guidance.ipc_local_max_vel",
    "static_minco": "guidance.target_speed",
    "static_min_snap": "guidance.target_speed",
}


def requires_direct_duty(method: str, *, v1_baseline: bool = False) -> bool:
    """True if ``method`` requires ``control.optimal_thrust_allocation_enabled: true``.

    Under the default GNC config (``gnc_params.yaml``), WLS optimal thrust allocation
    is enabled for every non-direct-force method except ``replan_space_gcopter`` (the explicit
    non-WLS ablation preset paired with ``replan_space_gcopter_wls``). Pass ``v1_baseline=True``
    to reproduce legacy v1.0 runs where only ``WLS_METHODS`` enabled WLS.
    """
    if v1_baseline:
        return method in WLS_METHODS
    return method not in DIRECT_FORCE_METHODS and method != "replan_space_gcopter"


def expand_methods(methods: Sequence[str]) -> List[str]:
    """Expand ``['all']`` to all supported methods, preserving order and deduplicating."""
    out: List[str] = []
    for raw in methods:
        token = str(raw).strip()
        if token.lower() == "all":
            for m in METHODS:
                if m not in out:
                    out.append(m)
        else:
            if token not in METHODS:
                raise ValueError(f"unknown method: {token!r}; expected one of {METHODS} or 'all'")
            if token not in out:
                out.append(token)
    if not out:
        raise ValueError("at least one method must be specified")
    return out


def validate_attitude_compatibility(
    method: str,
    attitude_mode: str,
    look_at_frame: str = "",
    look_at_pos: Optional[Sequence[float]] = None,
) -> None:
    """Validate attitude mode and method compatibility before launching Gazebo trials."""
    if attitude_mode not in ATTITUDE_MODES:
        raise ValueError(
            f"unknown attitude_mode: {attitude_mode!r}; expected one of {ATTITUDE_MODES}"
        )
    if attitude_mode == "look_at":
        if method not in LOOK_AT_COMPATIBLE_METHODS:
            compat = ", ".join(sorted(LOOK_AT_COMPATIBLE_METHODS))
            raise ValueError(
                f"method {method!r} does not support attitude_mode='look_at' "
                f"(supported: {compat})"
            )
        has_frame = bool(str(look_at_frame or "").strip())
        has_pos = look_at_pos is not None and len(look_at_pos) == 3
        if not has_frame and not has_pos:
            raise ValueError(
                "attitude_mode='look_at' requires --look-at-frame or --look-at-pos X Y Z"
            )


def build_box_sdf(name: str, size: Sequence[float], mass: float = 1.0) -> str:
    """Build a physics-enabled microgravity SDF XML string for a box obstacle."""
    sx, sy, sz = (float(v) for v in size)
    m = float(mass)
    if sx <= 0.0 or sy <= 0.0 or sz <= 0.0:
        raise ValueError(f"box size must be positive, got {(sx, sy, sz)}")
    if m <= 0.0:
        raise ValueError(f"box mass must be positive, got {m}")
    ixx = m * (sy * sy + sz * sz) / 12.0
    iyy = m * (sx * sx + sz * sz) / 12.0
    izz = m * (sx * sx + sy * sy) / 12.0
    return f"""<?xml version="1.0"?>
<sdf version="1.6">
  <model name="{name}">
    <static>false</static>
    <link name="link">
      <gravity>false</gravity>
      <inertial>
        <mass>{m:.6g}</mass>
        <inertia>
          <ixx>{ixx:.6g}</ixx><ixy>0</ixy><ixz>0</ixz>
          <iyy>{iyy:.6g}</iyy><iyz>0</iyz>
          <izz>{izz:.6g}</izz>
        </inertia>
      </inertial>
      <collision name="collision">
        <geometry><box><size>{sx:.6g} {sy:.6g} {sz:.6g}</size></box></geometry>
      </collision>
      <visual name="visual">
        <geometry><box><size>{sx:.6g} {sy:.6g} {sz:.6g}</size></box></geometry>
        <material>
          <ambient>0.6 0.6 0.6 1</ambient>
          <diffuse>0.6 0.6 0.6 1</diffuse>
        </material>
      </visual>
    </link>
  </model>
</sdf>
"""


def default_look_at_camera(depth_source: str) -> str:
    """Return the default camera axis for ``depth_source`` when not explicitly specified."""
    return "stereo" if depth_source in ("stereo", "stereo_da3") else "main"


@dataclass(frozen=True)
class Scenario:
    pattern: str
    method: str
    speed_mps: float
    max_depth_m: float = 2.5
    start: str = START_LOCATION
    goal: str = GOAL_LOCATION
    # MINCO's wrench envelope on/off (applies to replan_minco only; None for others).
    envelope: Optional[bool] = None
    depth_source: str = "virtual"
    look_at_camera: Optional[str] = None
    attitude_mode: str = "face_travel"
    look_at_frame: str = ""
    look_at_pos: Optional[Tuple[float, float, float]] = None
    pattern_file: Optional[str] = None
    expected_outcome: Optional[str] = None
    obstacles: Tuple[ObstacleSpec, ...] = field(init=False)

    def __post_init__(self) -> None:
        canonical_pat, specs = resolve_pattern(self.pattern, pattern_file=self.pattern_file)
        object.__setattr__(self, "pattern", canonical_pat)
        object.__setattr__(self, "obstacles", tuple(specs))
        if self.expected_outcome is None:
            object.__setattr__(
                self,
                "expected_outcome",
                "abort" if canonical_pat in UNREACHABLE_PATTERNS else "reach",
            )
        if self.expected_outcome not in EXPECTED_OUTCOMES:
            raise ValueError(
                f"unknown expected_outcome: {self.expected_outcome!r}; expected one of {EXPECTED_OUTCOMES}"
            )

        if self.method not in METHODS:
            raise ValueError(f"unknown method: {self.method!r}; expected one of {METHODS}")
        if self.speed_mps <= 0.0 or self.max_depth_m <= 0.0:
            raise ValueError("speed_mps and max_depth_m must be positive")
        if self.depth_source not in DEPTH_SOURCES:
            raise ValueError(f"unknown depth source: {self.depth_source!r}")
        if self.look_at_camera is None:
            object.__setattr__(self, "look_at_camera", default_look_at_camera(self.depth_source))
        if self.look_at_camera not in LOOK_AT_CAMERAS:
            raise ValueError(f"unknown look_at_camera: {self.look_at_camera!r}")

        norm_pos: Optional[Tuple[float, float, float]] = None
        if self.look_at_pos is not None:
            if len(self.look_at_pos) != 3:
                raise ValueError(f"look_at_pos must have 3 elements, got {self.look_at_pos!r}")
            norm_pos = tuple(float(v) for v in self.look_at_pos)  # type: ignore[assignment]
            object.__setattr__(self, "look_at_pos", norm_pos)

        validate_attitude_compatibility(
            self.method,
            self.attitude_mode,
            look_at_frame=self.look_at_frame,
            look_at_pos=norm_pos,
        )

        if self.method != "replan_minco" and self.envelope is not None:
            raise ValueError("envelope applies to replan_minco only")
        if self.method == "replan_minco" and self.envelope is None:
            object.__setattr__(self, "envelope", True)

    @property
    def obstacle_names(self) -> List[str]:
        return [o.slot for o in self.obstacles]

    @property
    def label(self) -> str:
        envelope = "_envoff" if self.envelope is False else ""
        source = f"_d{self.depth_source}" if self.depth_source != "virtual" else ""
        camera = "_cstereo" if self.look_at_camera != "main" else ""
        att = "_lookat" if self.attitude_mode == "look_at" else ""
        return (
            f"{self.pattern}_{self.method}{envelope}"
            f"_v{self.speed_mps:g}_d{self.max_depth_m:g}{source}{camera}{att}"
        )

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["obstacles"] = [asdict(o) for o in self.obstacles]
        if self.look_at_pos is not None:
            d["look_at_pos"] = list(self.look_at_pos)
        return d


def _guidance_tracking_mode(method: str) -> str:
    """Map evaluation method presets to ``/guidance_node`` trajectory_tracking_mode."""
    if method in REPLAN_SPACE_GCOPTER_WLS_METHODS:
        return "replan_space_gcopter"
    if method == "replan_gusto_x_wls":
        return "replan_gusto"
    return method


def method_parameters(scenario: Scenario) -> List[Dict[str, Any]]:
    """Return ordered parameter batches for ``/guidance_node`` (profile first, then overrides).

    Every key matches ``gnc_py/config/gnc_params.yaml``.
    """
    global_planner = "straight" if scenario.method in STATIC_METHODS else "astar"
    overrides: Dict[str, Any] = {
        "guidance.trajectory_tracking_mode": _guidance_tracking_mode(scenario.method),
        "guidance.global_planner": global_planner,
        "guidance.attitude_reference_mode": scenario.attitude_mode,
        "guidance.look_at_camera": scenario.look_at_camera,
        # static_min_snap holds its departure attitude, so it skips pre_align -- except in
        # look_at, where the trajectory starts aimed at the target and needs the pre-align.
        "guidance.pre_align": (
            scenario.method != "static_min_snap" or scenario.attitude_mode == "look_at"
        ),
        "guidance.align_at_arrival": (
            scenario.method != "static_min_snap" and scenario.attitude_mode != "look_at"
        ),
        "guidance.smooth_low_speed_heading": False,
        "guidance.fov_alignment_enabled": False,
        "guidance.braking_cap_enabled": False,
        "guidance.safety_gatekeeper_enabled": False,
    }

    if scenario.attitude_mode == "look_at":
        overrides["guidance.look_at_target_frame"] = str(scenario.look_at_frame or "")
        overrides["guidance.look_at_target_position"] = (
            [float(v) for v in scenario.look_at_pos] if scenario.look_at_pos is not None else []
        )
    else:
        overrides["guidance.look_at_target_frame"] = ""
        overrides["guidance.look_at_target_position"] = []

    if scenario.method == "replan_rrt_star":
        overrides["guidance.rrt_star_lookahead_m"] = float(
            LOOKAHEAD_PER_SPEED_S * scenario.speed_mps
        )
    elif scenario.method == "replan_minco":
        overrides["guidance.minco_local_max_vel"] = float(scenario.speed_mps)
        overrides["guidance.minco_obstacle_avoidance"] = True
        overrides["guidance.minco_envelope"] = bool(scenario.envelope)
    elif scenario.method == "static_min_snap":
        overrides["guidance.target_speed"] = float(scenario.speed_mps)
        if scenario.attitude_mode != "look_at":
            overrides["guidance.attitude_reference_mode"] = "fixed"
    else:
        speed_key = _SPEED_PARAM_BY_METHOD[scenario.method]
        overrides[speed_key] = float(scenario.speed_mps)
        if scenario.method in REPLAN_SPACE_GCOPTER_FAMILY_METHODS:
            overrides.update(_load_override_guidance_params("replan_space_gcopter_override.yaml"))
        elif scenario.method == "replan_gusto_x_wls":
            replan_space_gcopter_shared = {
                k: v
                for k, v in _load_override_guidance_params("replan_space_gcopter_override.yaml").items()
                if not k.startswith("guidance.gcopter_")
            }
            overrides.update(replan_space_gcopter_shared)
            overrides["guidance.gusto_clearance_aware_astar"] = True
            overrides["guidance.gusto_clearance_preserving_shortcut"] = True
        elif scenario.method == "replan_gcopter":
            overrides.update(_load_override_guidance_params("v1_baseline_override.yaml"))
        elif scenario.method == "replan_gusto":
            v1_shared = {
                k: v
                for k, v in _load_override_guidance_params("v1_baseline_override.yaml").items()
                if not k.startswith("guidance.gcopter_")
            }
            overrides.update(v1_shared)
            overrides["guidance.gusto_clearance_aware_astar"] = False
            overrides["guidance.gusto_clearance_preserving_shortcut"] = False
        elif scenario.method == "replan_scvx":
            v1_shared = {
                k: v
                for k, v in _load_override_guidance_params("v1_baseline_override.yaml").items()
                if not k.startswith("guidance.gcopter_")
            }
            overrides.update(v1_shared)
            overrides["guidance.scvx_clearance_aware_astar"] = False
            overrides["guidance.scvx_clearance_preserving_shortcut"] = False

    return [{"guidance.motion_profile": "custom"}, overrides]


def control_parameters(scenario: Scenario) -> Dict[str, Any]:
    """Return ``/jaxa_control_node`` parameters for ``scenario`` (matches ``gnc_params.yaml``).

    Explicitly sets all Step 3 controller flags on every preset so switching
    presets on a live ``/jaxa_control_node`` never leaks a previous trial's flag.
    """
    step3: Dict[str, Any] = {
        "trajectory_controller.so3_attitude_enabled": False,
        "trajectory_controller.delay_compensation_s": 0.0,
    }
    if scenario.method == "replan_space_gcopter":
        return {
            "trajectory_controller.trajectory_envelope_projection": True,
            "trajectory_controller.trajectory_envelope_rho": 0.98,
            "trajectory_controller.trajectory_envelope_torque_rho": 0.72,
            "trajectory_controller.trajectory_envelope_allocator_aware": True,
            **step3,
        }
    if scenario.method in WLS_METHODS:
        if scenario.method == "replan_space_gcopter_wls_so3":
            step3["trajectory_controller.so3_attitude_enabled"] = True
        elif scenario.method == "replan_space_gcopter_wls_delay":
            step3["trajectory_controller.delay_compensation_s"] = float(DELAY_ABLATION_S)
        return {
            "trajectory_controller.trajectory_envelope_projection": True,
            "trajectory_controller.trajectory_envelope_rho": 0.98,
            "trajectory_controller.trajectory_envelope_torque_rho": 0.72,
            "trajectory_controller.trajectory_envelope_allocator_aware": False,
            **step3,
        }
    return {
        "trajectory_controller.trajectory_envelope_projection": False,
        "trajectory_controller.trajectory_envelope_torque_rho": 0.0,
        "trajectory_controller.trajectory_envelope_allocator_aware": False,
        **step3,
    }


__all__ = [
    "ATTITUDE_MODES",
    "AUX_DA3_MAX_DEPTH_M",
    "AUX_STEREO_MAX_DEPTH_M",
    "DEFAULT_MAX_DEPTH_BY_SOURCE",
    "DEFAULT_PATTERNS_PATH",
    "DELAY_ABLATION_S",
    "DEPTH_SOURCES",
    "DIRECT_FORCE_METHODS",
    "EXPECTED_OUTCOMES",
    "GOAL_LOCATION",
    "LOOKAHEAD_PER_SPEED_S",
    "LOOK_AT_CAMERAS",
    "LOOK_AT_COMPATIBLE_METHODS",
    "METHODS",
    "ObstacleSpec",
    "REPLAN_METHODS",
    "REPLAN_SPACE_GCOPTER_FAMILY_METHODS",
    "REPLAN_SPACE_GCOPTER_WLS_METHODS",
    "START_LOCATION",
    "STATIC_METHODS",
    "UNREACHABLE_PATTERNS",
    "WLS_METHODS",
    "Scenario",
    "build_box_sdf",
    "control_parameters",
    "default_look_at_camera",
    "expand_methods",
    "load_patterns",
    "method_parameters",
    "requires_direct_duty",
    "resolve_pattern",
    "validate_attitude_compatibility",
]
