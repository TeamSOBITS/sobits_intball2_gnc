"""Trial conditions: YAML SSOT obstacle patterns, 9 GNC methods, attitude modes, and parameter mapping."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from eval.headless.core.scenarios import (
    DEFAULT_PATTERNS_PATH,
    ObstacleSpec,
    load_patterns,
    resolve_pattern,
)

# All 9 supported Gazebo evaluation methods
METHODS: Tuple[str, ...] = (
    "replan_rrt_star",
    "replan_minco",
    "replan_gcopter",
    "replan_gusto",
    "replan_scvx",
    "direct_dial_mpc",
    "direct_ipc",
    "static_minco",
    "static_min_snap",
)

STATIC_METHODS = frozenset({"static_minco", "static_min_snap"})
DIRECT_FORCE_METHODS = frozenset({"direct_dial_mpc", "direct_ipc"})
REPLAN_METHODS = frozenset(m for m in METHODS if m.startswith("replan_"))

# Matches tracker_builder.py: only replan_rrt_star supports attitude_reference_mode='look_at'.
LOOK_AT_COMPATIBLE_METHODS = frozenset({"replan_rrt_star"})

DEPTH_SOURCES: Tuple[str, ...] = ("virtual", "stereo")
LOOK_AT_CAMERAS: Tuple[str, ...] = ("main", "stereo")
ATTITUDE_MODES: Tuple[str, ...] = ("face_travel", "look_at")

START_LOCATION = "jaxa_paper_start"
GOAL_LOCATION = "jaxa_paper_goal"

# rrt_star_lookahead_m = v * kd / kp (~1.8 * v with JAXA gains: 0.11 m <-> 0.06 m/s, 0.27 m <-> 0.15 m/s)
LOOKAHEAD_PER_SPEED_S = 1.8

# Per-method speed parameter in gnc_py/config/gnc_params.yaml
_SPEED_PARAM_BY_METHOD: Dict[str, str] = {
    "replan_minco": "guidance.minco_local_max_vel",
    "replan_gcopter": "guidance.gcopter_local_max_vel",
    "replan_gusto": "guidance.gusto_local_max_vel",
    "replan_scvx": "guidance.scvx_local_max_vel",
    "direct_dial_mpc": "guidance.dial_mpc_local_max_vel",
    "direct_ipc": "guidance.ipc_local_max_vel",
    "static_minco": "guidance.target_speed",
    "static_min_snap": "guidance.target_speed",
}


def expand_methods(methods: Sequence[str]) -> List[str]:
    """Expand ``['all']`` to all 9 methods, preserving order and deduplicating."""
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


@dataclass(frozen=True)
class Scenario:
    pattern: str
    method: str
    speed_mps: float
    max_depth_m: float = 3.0
    start: str = START_LOCATION
    goal: str = GOAL_LOCATION
    # MINCO's wrench envelope on/off (applies to replan_minco only; None for others).
    envelope: Optional[bool] = None
    depth_source: str = "virtual"
    look_at_camera: str = "main"
    attitude_mode: str = "face_travel"
    look_at_frame: str = ""
    look_at_pos: Optional[Tuple[float, float, float]] = None
    pattern_file: Optional[str] = None
    obstacles: Tuple[ObstacleSpec, ...] = field(init=False)

    def __post_init__(self) -> None:
        canonical_pat, specs = resolve_pattern(self.pattern, pattern_file=self.pattern_file)
        object.__setattr__(self, "pattern", canonical_pat)
        object.__setattr__(self, "obstacles", tuple(specs))

        if self.method not in METHODS:
            raise ValueError(f"unknown method: {self.method!r}; expected one of {METHODS}")
        if self.speed_mps <= 0.0 or self.max_depth_m <= 0.0:
            raise ValueError("speed_mps and max_depth_m must be positive")
        if self.depth_source not in DEPTH_SOURCES:
            raise ValueError(f"unknown depth source: {self.depth_source!r}")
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
        source = "_dstereo" if self.depth_source != "virtual" else ""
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


def method_parameters(scenario: Scenario) -> List[Dict[str, Any]]:
    """Return ordered parameter batches for ``/guidance_node`` (profile first, then overrides).

    Every key matches ``gnc_py/config/gnc_params.yaml``.
    """
    global_planner = "straight" if scenario.method in STATIC_METHODS else "astar"
    overrides: Dict[str, Any] = {
        "guidance.trajectory_tracking_mode": scenario.method,
        "guidance.global_planner": global_planner,
        "guidance.attitude_reference_mode": scenario.attitude_mode,
        "guidance.look_at_camera": scenario.look_at_camera,
        "guidance.pre_align": scenario.method != "static_min_snap",
        "guidance.align_at_arrival": (
            scenario.method != "static_min_snap" and scenario.attitude_mode != "look_at"
        ),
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
        overrides["guidance.attitude_reference_mode"] = "fixed"
    else:
        speed_key = _SPEED_PARAM_BY_METHOD[scenario.method]
        overrides[speed_key] = float(scenario.speed_mps)

    return [{"guidance.motion_profile": "custom"}, overrides]


__all__ = [
    "ATTITUDE_MODES",
    "DEFAULT_PATTERNS_PATH",
    "DEPTH_SOURCES",
    "DIRECT_FORCE_METHODS",
    "GOAL_LOCATION",
    "LOOKAHEAD_PER_SPEED_S",
    "LOOK_AT_CAMERAS",
    "LOOK_AT_COMPATIBLE_METHODS",
    "METHODS",
    "ObstacleSpec",
    "REPLAN_METHODS",
    "START_LOCATION",
    "STATIC_METHODS",
    "Scenario",
    "build_box_sdf",
    "expand_methods",
    "load_patterns",
    "method_parameters",
    "resolve_pattern",
    "validate_attitude_compatibility",
]
