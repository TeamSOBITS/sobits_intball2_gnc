"""Standardized JEM evaluation routes, YAML-driven obstacle patterns, and levels."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
import yaml

from eval.headless.core.human_mesh import (
    DEFAULT_DRIFT_MPS,
    HumanObstacle,
    build_box_obstacle,
    build_human_obstacle,
    discover_human_mesh_dir,
    rpy_to_matrix,
)
from eval.headless.core.motion import MotionSpec, parse_motion_spec

if TYPE_CHECKING:
    from eval.headless.core.defaults import GncDefaults


# Standardized JAXA paper corridor endpoints inside JEM
JAXA_PAPER_START = np.array([10.936, -3.030, 5.000], dtype=np.float64)
JAXA_PAPER_GOAL = np.array([10.936, -8.330, 5.000], dtype=np.float64)

DEFAULT_LOOK_AT_TARGET = np.array([10.936, -8.330, 5.000], dtype=np.float64)

DEFAULT_PATTERNS_PATH = Path(__file__).resolve().parents[1] / "configs" / "patterns.yaml"
DEFAULT_ISS_LOCATION_YAML = (
    Path(__file__).resolve().parents[3] / "gnc_py" / "maps" / "iss_location.yaml"
)


@dataclass(frozen=True)
class ObstacleSpec:
    """Single obstacle entry loaded from a YAML pattern definition."""

    slot: str
    type: str  # "mesh", "box" or "object"
    position: tuple[float, float, float]
    rotation_rpy: tuple[float, float, float] = (0.0, 0.0, 0.0)
    mesh: str | None = None
    size: tuple[float, float, float] | None = None
    mass: float = 1.0
    publish_tf: bool = False
    tf_frame: str | None = None
    motion: MotionSpec | None = None
    # type "object": a named portable object (e.g. "laptop") spawned from the
    # intball2_programs ``models/<model>.sdf`` template; ``size`` is its bounding box,
    # used for clearance checks and the optional collision block.
    model: str | None = None
    collision: bool = False

    def __post_init__(self) -> None:
        if self.type not in ("mesh", "box", "object"):
            raise ValueError(
                f"Unsupported obstacle type {self.type!r}; expected 'mesh', 'box' or 'object'"
            )
        if len(self.position) != 3:
            raise ValueError(f"Obstacle position must have 3 elements, got {self.position!r}")
        if len(self.rotation_rpy) != 3:
            raise ValueError(
                f"Obstacle rotation_rpy must have 3 elements, got {self.rotation_rpy!r}"
            )
        if self.type == "mesh":
            if not self.mesh:
                raise ValueError(f"Mesh obstacle {self.slot!r} requires a non-empty 'mesh' field")
        elif self.type == "object":
            if not self.model:
                raise ValueError(f"Object obstacle {self.slot!r} requires a non-empty 'model' field")
            if self.size is None or len(self.size) != 3 or any(v <= 0.0 for v in self.size):
                raise ValueError(
                    f"Object obstacle {self.slot!r} requires positive 3-element 'size', got {self.size!r}"
                )
        else:
            if self.size is None or len(self.size) != 3 or any(v <= 0.0 for v in self.size):
                raise ValueError(
                    f"Box obstacle {self.slot!r} requires positive 3-element 'size', got {self.size!r}"
                )
            if self.mass <= 0.0:
                raise ValueError(f"Box obstacle {self.slot!r} mass must be positive, got {self.mass}")
        if self.tf_frame is not None:
            cleaned = str(self.tf_frame).strip()
            object.__setattr__(self, "tf_frame", cleaned or None)

    @property
    def resolved_tf_frame(self) -> str:
        """TF child frame name used when ``publish_tf`` is True."""
        return self.tf_frame if self.tf_frame else self.slot


@dataclass(frozen=True)
class PatternDefinition:
    """Obstacle list plus optional pattern-level ``start`` / ``goal`` endpoints."""

    name: str
    obstacles: list[ObstacleSpec]
    start: tuple[float, float, float] | None = None
    goal: tuple[float, float, float] | None = None


def resolve_pattern_file_path(
    pattern_file: Path | str | None,
    *,
    base_dir: Path | None = None,
) -> Path | None:
    """Resolve a pattern YAML path relative to ``base_dir``, CWD, or ``configs/``."""
    if pattern_file is None:
        return None
    p = Path(pattern_file)
    if p.is_absolute():
        return p
    candidates: list[Path] = []
    if base_dir is not None:
        candidates.append(Path(base_dir) / p)
    candidates.append(p)
    candidates.append(DEFAULT_PATTERNS_PATH.parent / p)
    candidates.append(DEFAULT_PATTERNS_PATH.parents[3] / p)
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return (Path(base_dir) / p) if base_dir is not None else p


def load_iss_location_frames(
    iss_location_yaml: Path | str | None = None,
) -> set[str]:
    """Load existing TF frame names defined in ``gnc_py/maps/iss_location.yaml``."""
    path = Path(iss_location_yaml) if iss_location_yaml is not None else DEFAULT_ISS_LOCATION_YAML
    if not path.is_file():
        return set()
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    loc_pose = raw.get("location_pose") if isinstance(raw, dict) else None
    if not isinstance(loc_pose, dict):
        return set()
    return {str(k).strip() for k in loc_pose.keys() if str(k).strip()}


def find_tf_frame_collisions(
    obstacles: Sequence[ObstacleSpec],
    *,
    existing_frames: set[str] | None = None,
    iss_location_yaml: Path | str | None = None,
) -> dict[str, str]:
    """Return ``{slot: reason}`` for any ``publish_tf=True`` obstacle colliding with existing or duplicate TF frames."""
    known = (
        existing_frames
        if existing_frames is not None
        else load_iss_location_frames(iss_location_yaml)
    )
    collisions: dict[str, str] = {}
    seen: dict[str, str] = {}
    for obs in obstacles:
        if not obs.publish_tf:
            continue
        frame = obs.resolved_tf_frame
        if frame in known:
            collisions[obs.slot] = (
                f"tf_frame {frame!r} collides with existing frame in iss_location.yaml"
            )
        elif frame in seen:
            collisions[obs.slot] = (
                f"tf_frame {frame!r} duplicates obstacle {seen[frame]!r} in the same pattern"
            )
        else:
            seen[frame] = obs.slot
    return collisions


def _parse_vec3(
    raw: Any, field_name: str, default: tuple[float, float, float] | None = None
) -> tuple[float, float, float]:
    if raw is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required 3-element field {field_name!r}")
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise ValueError(f"Field {field_name!r} must be a 3-element sequence, got {raw!r}")
    return (float(raw[0]), float(raw[1]), float(raw[2]))


def _parse_obstacle_entries(
    raw_name: Any, entries: list[Any], path: Path
) -> list[ObstacleSpec]:
    specs: list[ObstacleSpec] = []
    for idx, item in enumerate(entries, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Obstacle #{idx} in pattern {raw_name!r} must be a mapping")
        obs_type = str(item.get("type", "mesh")).strip().lower()
        slot = str(item.get("slot") or item.get("name") or f"{obs_type}_{idx}")
        pos = _parse_vec3(item.get("position"), "position")
        rpy = _parse_vec3(item.get("rotation_rpy"), "rotation_rpy", default=(0.0, 0.0, 0.0))
        publish_tf = bool(item.get("publish_tf", False))
        raw_tf_frame = item.get("tf_frame")
        tf_frame = str(raw_tf_frame).strip() if raw_tf_frame is not None else None
        motion = parse_motion_spec(item.get("motion"))

        if obs_type == "mesh":
            mesh_name = str(item.get("mesh", "")).strip()
            specs.append(
                ObstacleSpec(
                    slot=slot,
                    type="mesh",
                    position=pos,
                    rotation_rpy=rpy,
                    mesh=mesh_name,
                    publish_tf=publish_tf,
                    tf_frame=tf_frame,
                    motion=motion,
                )
            )
        elif obs_type == "box":
            size = _parse_vec3(item.get("size"), "size")
            mass = float(item.get("mass", 1.0))
            specs.append(
                ObstacleSpec(
                    slot=slot,
                    type="box",
                    position=pos,
                    rotation_rpy=rpy,
                    size=size,
                    mass=mass,
                    publish_tf=publish_tf,
                    tf_frame=tf_frame,
                    motion=motion,
                )
            )
        elif obs_type == "object":
            specs.append(
                ObstacleSpec(
                    slot=slot,
                    type="object",
                    position=pos,
                    rotation_rpy=rpy,
                    model=str(item.get("model", "")).strip(),
                    size=_parse_vec3(item.get("size"), "size"),
                    collision=bool(item.get("collision", False)),
                    publish_tf=publish_tf,
                    tf_frame=tf_frame,
                    motion=motion,
                )
            )
        else:
            raise ValueError(
                f"Unsupported obstacle type {obs_type!r} in pattern {raw_name!r} ({path})"
            )
    return specs


def load_pattern_definitions(
    pattern_file: Path | str | None = None,
) -> dict[str, PatternDefinition]:
    """Load pattern definitions from YAML, supporting list entries or mappings with ``start``/``goal``."""
    path = (
        resolve_pattern_file_path(pattern_file)
        if pattern_file is not None
        else DEFAULT_PATTERNS_PATH
    )
    assert path is not None
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    if isinstance(raw, dict) and "patterns" in raw:
        raw_patterns = raw["patterns"]
    elif isinstance(raw, dict):
        raw_patterns = raw
    else:
        raise ValueError(f"Invalid pattern YAML root in {path}: expected mapping")

    if not isinstance(raw_patterns, dict):
        raise ValueError(f"'patterns' in {path} must be a mapping")

    definitions: dict[str, PatternDefinition] = {}
    for raw_name, entry in raw_patterns.items():
        key = str(raw_name).strip().lower()
        pat_start: tuple[float, float, float] | None = None
        pat_goal: tuple[float, float, float] | None = None
        if entry is None:
            entries: list[Any] = []
        elif isinstance(entry, list):
            entries = entry
        elif isinstance(entry, dict):
            raw_obs = entry.get("obstacles")
            if raw_obs is None:
                entries = []
            elif isinstance(raw_obs, list):
                entries = raw_obs
            else:
                raise ValueError(
                    f"Pattern {raw_name!r} in {path} field 'obstacles' must be a list"
                )
            if entry.get("start") is not None:
                pat_start = _parse_vec3(entry.get("start"), f"patterns.{raw_name}.start")
            if entry.get("goal") is not None:
                pat_goal = _parse_vec3(entry.get("goal"), f"patterns.{raw_name}.goal")
        else:
            raise ValueError(
                f"Pattern {raw_name!r} in {path} must map to a list of obstacles or a pattern mapping"
            )
        specs = _parse_obstacle_entries(raw_name, entries, path)
        definitions[key] = PatternDefinition(
            name=key,
            obstacles=specs,
            start=pat_start,
            goal=pat_goal,
        )
    return definitions


def load_patterns(pattern_file: Path | str | None = None) -> dict[str, list[ObstacleSpec]]:
    """Load obstacle patterns from YAML, normalizing pattern names to lowercase."""
    return {
        key: defn.obstacles
        for key, defn in load_pattern_definitions(pattern_file).items()
    }


def resolve_pattern_definition(
    pattern: str,
    pattern_file: Path | str | None = None,
) -> PatternDefinition:
    """Look up a pattern name case-insensitively and return its ``PatternDefinition``."""
    definitions = load_pattern_definitions(pattern_file)
    key = str(pattern).strip().lower()
    if key not in definitions:
        raise ValueError(
            f"Unsupported pattern {pattern!r}; expected one of {sorted(definitions)}"
        )
    return definitions[key]


def resolve_pattern(
    pattern: str,
    pattern_file: Path | str | None = None,
) -> tuple[str, list[ObstacleSpec]]:
    """Look up a pattern name case-insensitively and return ``(canonical_name, specs)``."""
    defn = resolve_pattern_definition(pattern, pattern_file=pattern_file)
    return defn.name, defn.obstacles


# Loaded default SSOT patterns (lowercase keys)
PATTERN_PLACEMENTS: dict[str, list[ObstacleSpec]] = load_patterns()


@dataclass(frozen=True)
class LevelSpec:
    level: int
    name: str
    perception_mode: str  # "none", "oracle", "camera"
    enable_drift: bool
    depth_noise_std_m: float
    force_scale: float
    pos_noise_std_m: float
    vel_noise_std_mps: float
    enable_compute_latency: bool = False


LEVEL_SPECS: dict[int, LevelSpec] = {
    1: LevelSpec(
        level=1,
        name="walls_only",
        perception_mode="none",
        enable_drift=False,
        depth_noise_std_m=0.0,
        force_scale=1.0,
        pos_noise_std_m=0.0,
        vel_noise_std_mps=0.0,
        enable_compute_latency=False,
    ),
    2: LevelSpec(
        level=2,
        name="known_obstacles",
        perception_mode="oracle",
        enable_drift=False,
        depth_noise_std_m=0.0,
        force_scale=1.0,
        pos_noise_std_m=0.0,
        vel_noise_std_mps=0.0,
        enable_compute_latency=False,
    ),
    3: LevelSpec(
        level=3,
        name="realistic",
        perception_mode="camera",
        enable_drift=True,
        depth_noise_std_m=0.005,
        force_scale=1.0,
        pos_noise_std_m=0.0,
        vel_noise_std_mps=0.0,
        enable_compute_latency=False,
    ),
    4: LevelSpec(
        level=4,
        name="perturbed",
        perception_mode="camera",
        enable_drift=True,
        depth_noise_std_m=0.015,
        force_scale=0.90,
        pos_noise_std_m=0.005,
        vel_noise_std_mps=0.003,
        enable_compute_latency=True,
    ),
}


@dataclass
class Scenario:
    pattern: str
    level: int
    start: np.ndarray
    goal: np.ndarray
    obstacles: list[HumanObstacle]
    level_spec: LevelSpec
    attitude_mode: str = "face_travel"
    look_at_target: np.ndarray | None = None
    look_at_frame: str | None = None
    max_time_s: float = 120.0
    arrival_tol_m: float = 0.25
    arrival_vel_tol_mps: float = 0.05
    seed: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


def build_scenario(
    ssot: GncDefaults,
    *,
    pattern: str = "a",
    level: int = 3,
    start: np.ndarray | list[float] | None = None,
    goal: np.ndarray | list[float] | None = None,
    attitude_mode: str = "face_travel",
    look_at_target: np.ndarray | list[float] | None = None,
    look_at_frame: str | None = None,
    max_time_s: float = 120.0,
    seed: int = 0,
    mesh_dir: Path | None = None,
    pattern_file: Path | str | None = None,
    enable_compute_latency: bool | None = None,
) -> Scenario:
    """Construct a Scenario from YAML pattern definitions (mesh or box obstacles)."""
    if level not in LEVEL_SPECS:
        raise ValueError(f"Unsupported level {level!r}; expected one of {sorted(LEVEL_SPECS)}")

    pattern_def = resolve_pattern_definition(pattern, pattern_file=pattern_file)
    canonical_pattern = pattern_def.name
    obstacle_specs = pattern_def.obstacles

    spec = LEVEL_SPECS[level]
    if enable_compute_latency is not None:
        spec = replace(spec, enable_compute_latency=bool(enable_compute_latency))
    if start is not None:
        p_start = np.asarray(start, dtype=np.float64).reshape(3)
    elif pattern_def.start is not None:
        p_start = np.asarray(pattern_def.start, dtype=np.float64).reshape(3)
    else:
        p_start = JAXA_PAPER_START.copy()

    if goal is not None:
        p_goal = np.asarray(goal, dtype=np.float64).reshape(3)
    elif pattern_def.goal is not None:
        p_goal = np.asarray(pattern_def.goal, dtype=np.float64).reshape(3)
    else:
        p_goal = JAXA_PAPER_GOAL.copy()

    cleaned_frame = str(look_at_frame).strip() if look_at_frame is not None else None
    if cleaned_frame == "":
        cleaned_frame = None
    target = (
        None
        if look_at_target is None
        else np.asarray(look_at_target, dtype=np.float64).reshape(3)
    )
    if attitude_mode == "look_at" and target is None and cleaned_frame is None:
        target = p_goal.copy()

    discovered_dir = mesh_dir if mesh_dir is not None else discover_human_mesh_dir()
    base_mesh_rot = rpy_to_matrix(*ssot.human_mesh_rpy)
    obstacles: list[HumanObstacle] = []
    if spec.perception_mode != "none":
        drift = DEFAULT_DRIFT_MPS if spec.enable_drift else np.zeros(3, dtype=np.float64)
        for obs_spec in obstacle_specs:
            if obs_spec.type == "mesh":
                mesh_name = obs_spec.mesh or ""
                if mesh_name.startswith("package://") or "/" in mesh_name:
                    uri = mesh_name
                else:
                    uri = f"package://intball2_programs/media/meshes/human_obstacles/{mesh_name}"
                placement_rot = rpy_to_matrix(*obs_spec.rotation_rpy) @ base_mesh_rot
                obstacles.append(
                    build_human_obstacle(
                        name=obs_spec.slot,
                        position=np.asarray(obs_spec.position, dtype=np.float64),
                        mesh_uri=uri,
                        mesh_dir=discovered_dir,
                        drift_mps=drift,
                        placement_rot=placement_rot,
                        scale=ssot.human_mesh_scale,
                        motion=obs_spec.motion,
                        tf_frame=obs_spec.tf_frame,
                    )
                )
            elif obs_spec.type == "box" or (obs_spec.type == "object" and obs_spec.collision):
                assert obs_spec.size is not None
                obstacles.append(
                    build_box_obstacle(
                        name=obs_spec.slot,
                        position=np.asarray(obs_spec.position, dtype=np.float64),
                        size=obs_spec.size,
                        rotation_rpy=obs_spec.rotation_rpy,
                        drift_mps=drift,
                        motion=obs_spec.motion,
                        tf_frame=obs_spec.tf_frame,
                    )
                )

    return Scenario(
        pattern=canonical_pattern,
        level=level,
        start=p_start,
        goal=p_goal,
        obstacles=obstacles,
        level_spec=spec,
        attitude_mode=attitude_mode,
        look_at_target=target,
        look_at_frame=cleaned_frame,
        max_time_s=float(max_time_s),
        seed=int(seed),
    )
