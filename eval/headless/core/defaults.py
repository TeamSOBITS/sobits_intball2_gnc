"""Single-source-of-truth (SSOT) loader for sobits_intball2_gnc configs and control chain.

Loads vehicle, controller, camera, GNC, and ESDF parameters directly from
``gnc_py/config/{jaxa_control.yaml, virtual_camera.yaml, gnc_params.yaml}``
and ``gnc_py/maps/jem_esdf.{npy,json}`` without duplicating constants.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import os

import numpy as np
import yaml

from sobits_intball2_gnc.common.dynamics.wrench_envelope import (
    wrench_envelope_halfspaces,
)
from sobits_intball2_gnc.control.utils.jaxa_control_params import (
    load_jaxa_control,
    make_attitude_controller,
    make_position_controller,
    make_thrust_allocator,
)
from sobits_intball2_gnc.control.utils.quat_math import quat_rotate
from sobits_intball2_gnc.control.utils.thrust_allocator import ThrustAllocator


def resolve_repo_root() -> Path:
    """Return the sobits_intball2_gnc repository root containing gnc_py/."""
    env = os.environ.get("INTBALL2_GNC_REPO_ROOT")
    if env:
        p = Path(env)
        if (p / "gnc_py" / "config").is_dir():
            return p
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "gnc_py" / "config").is_dir():
            return parent
    raise FileNotFoundError(
        "Could not locate gnc_py/config relative to eval.headless. "
        "Set INTBALL2_GNC_REPO_ROOT to the repository root."
    )


def resolve_config_dir() -> Path:
    return resolve_repo_root() / "gnc_py" / "config"


def resolve_maps_dir() -> Path:
    env = os.environ.get("JEM_ESDF_DIR")
    if env:
        return Path(env)
    return resolve_repo_root() / "gnc_py" / "maps"


@dataclass(frozen=True)
class CameraSpec:
    name: str
    link_frame: str
    width: int
    height: int
    horizontal_fov_rad: float
    downsample: int
    rate_hz: float
    min_range_m: float
    max_range_m: float
    forward_axis: np.ndarray
    half_fov_deg: float

    @property
    def ds_width(self) -> int:
        return max(1, self.width // max(1, self.downsample))

    @property
    def ds_height(self) -> int:
        return max(1, self.height // max(1, self.downsample))


@dataclass(frozen=True)
class DepthMapSpec:
    p_hit: float
    p_miss: float
    p_min: float
    p_max: float
    p_occ: float
    resolution_m: float
    inflation_m: float


@dataclass(frozen=True)
class GncDefaults:
    """Consolidated SSOT loaded from gnc_py/config/*.yaml."""

    repo_root: Path
    config_dir: Path
    maps_dir: Path
    jaxa_control_path: Path
    gnc_params_path: Path
    virtual_camera_path: Path

    mass_kg: float
    inertia_diag: np.ndarray
    control_rate_hz: float
    max_vel_mps: float
    max_force_axis_n: np.ndarray
    max_torque_nm: float
    max_angular_rate_deg: float
    attitude_speed_threshold_mps: float
    wrench_envelope_safety_margin: float
    fj_max_n: float
    n_fans: int

    allocator: ThrustAllocator
    wrench_H: np.ndarray
    wrench_g: np.ndarray
    wrench_H_safe: np.ndarray
    wrench_g_safe: np.ndarray

    main_camera: CameraSpec
    depth_map: DepthMapSpec
    human_mesh_uris: tuple[str, ...]
    human_mesh_rpy: tuple[float, float, float]
    human_mesh_scale: float

    raw_gnc_params: dict[str, Any]
    raw_jaxa_control: dict[str, Any]
    raw_virtual_camera: dict[str, Any]

    @property
    def inertia_scalar(self) -> float:
        return float(np.mean(self.inertia_diag))

    @property
    def a_max_axis(self) -> tuple[float, float, float]:
        a = self.max_force_axis_n / self.mass_kg
        return (float(a[0]), float(a[1]), float(a[2]))


def _extract_ros_params(doc: dict[str, Any]) -> dict[str, Any]:
    if "/**" in doc and isinstance(doc["/**"], dict):
        return doc["/**"].get("ros__parameters", {}) or {}
    for val in doc.values():
        if isinstance(val, dict) and "ros__parameters" in val:
            return val["ros__parameters"] or {}
    return doc


def load_defaults(repo_root: Path | None = None) -> GncDefaults:
    """Load all SSOT parameters from gnc_py/config/."""
    root = repo_root if repo_root is not None else resolve_repo_root()
    cfg_dir = root / "gnc_py" / "config"
    maps_dir = (
        Path(os.environ["JEM_ESDF_DIR"])
        if os.environ.get("JEM_ESDF_DIR")
        else root / "gnc_py" / "maps"
    )

    jaxa_path = cfg_dir / "jaxa_control.yaml"
    gnc_path = cfg_dir / "gnc_params.yaml"
    cam_path = cfg_dir / "virtual_camera.yaml"

    raw_jaxa = load_jaxa_control(str(jaxa_path))
    with gnc_path.open("r", encoding="utf-8") as f:
        raw_gnc_full = yaml.safe_load(f) or {}
    raw_gnc = _extract_ros_params(raw_gnc_full)

    with cam_path.open("r", encoding="utf-8") as f:
        raw_cam_full = yaml.safe_load(f) or {}
    raw_cam_params = _extract_ros_params(raw_cam_full)
    raw_cam = raw_cam_params.get("virtual_camera", raw_cam_params)

    ctl_body = raw_jaxa.get("ctl_body", raw_jaxa)
    mass = float(ctl_body["mass"])
    Is = ctl_body["Is"]
    inertia_diag = np.array(
        [float(Is["xx"]), float(Is["yy"]), float(Is["zz"])], dtype=np.float64
    )

    ta_cfg = raw_gnc.get("thrust_allocator", {})
    tc_cfg = raw_gnc.get("trajectory_controller", {})
    guid_cfg = raw_gnc.get("guidance", {})
    hover_cfg = raw_gnc.get("hover_control", {})
    depth_cfg = guid_cfg.get("depth", {})

    fj_max = float(ta_cfg.get("fj_max", raw_jaxa.get("fan", {}).get("Fmax", 0.06)))
    safety_margin = float(guid_cfg.get("wrench_envelope_safety_margin", 0.7))

    fan_pos = np.asarray(ta_cfg["fan_positions"], dtype=np.float64).reshape(-1, 3)
    fan_vec = np.asarray(ta_cfg["fan_vectors"], dtype=np.float64).reshape(-1, 3)
    cg = np.asarray(ta_cfg.get("cg", [0.0, 0.0, 0.0]), dtype=np.float64)
    allocator = ThrustAllocator(
        fan_positions=fan_pos,
        fan_vectors=fan_vec,
        cg=cg,
        fj_max=fj_max,
    )
    wrench_H, wrench_g = wrench_envelope_halfspaces(
        allocator.A, fj_max=fj_max, safety_margin=1.0
    )
    wrench_H_safe, wrench_g_safe = wrench_envelope_halfspaces(
        allocator.A, fj_max=fj_max, safety_margin=safety_margin
    )

    # Camera spec (main camera) — strictly sourced from virtual_camera.yaml
    cam_main = raw_cam["cameras"]["main"]
    hfov = float(cam_main["horizontal_fov"])
    fwd_axes = guid_cfg.get("camera_forward_axis", {})
    main_fwd = np.asarray(fwd_axes.get("main", [1.0, 0.0, 0.0]), dtype=np.float64)
    main_fwd = main_fwd / max(float(np.linalg.norm(main_fwd)), 1e-12)

    main_camera = CameraSpec(
        name="main",
        link_frame=str(cam_main["link_frame"]),
        width=int(cam_main["width"]),
        height=int(cam_main["height"]),
        horizontal_fov_rad=hfov,
        downsample=int(raw_cam["downsample"]),
        rate_hz=float(raw_cam["rate_hz"]),
        min_range_m=float(raw_cam["min_range"]),
        max_range_m=float(raw_cam["max_range"]),
        forward_axis=main_fwd,
        half_fov_deg=float(np.degrees(0.5 * hfov)),
    )

    depth_map = DepthMapSpec(
        p_hit=float(depth_cfg.get("p_hit", 0.65)),
        p_miss=float(depth_cfg.get("p_miss", 0.35)),
        p_min=float(depth_cfg.get("p_min", 0.12)),
        p_max=float(depth_cfg.get("p_max", 0.90)),
        p_occ=float(depth_cfg.get("p_occ", 0.80)),
        resolution_m=float(guid_cfg.get("obstacle_grid_resolution", 0.05)),
        inflation_m=float(guid_cfg.get("obstacle_grid_inflation", 0.20)),
    )

    # Human obstacle mesh URIs, rpy, and scale from virtual_camera.yaml (mesh: section)
    uris: list[str] = []
    mesh_rpy: tuple[float, float, float] | None = None
    mesh_scale: float | None = None
    mesh_entries = raw_cam.get("mesh", {})
    if not isinstance(mesh_entries, dict) or not mesh_entries:
        raise KeyError(f"Missing 'virtual_camera.mesh' definitions in {cam_path}")
    for obj_name, obj in mesh_entries.items():
        if not isinstance(obj, dict):
            continue
        uri = str(obj.get("uri", ""))
        if not uri or "human_obstacles" not in uri:
            continue
        uris.append(uri)
        if mesh_rpy is None and "rpy" in obj and len(obj["rpy"]) == 3:
            mesh_rpy = (float(obj["rpy"][0]), float(obj["rpy"][1]), float(obj["rpy"][2]))
        if mesh_scale is None and "scale" in obj:
            mesh_scale = float(obj["scale"])
    if not uris or mesh_rpy is None or mesh_scale is None:
        raise KeyError(f"No human_obstacles entries found under 'virtual_camera.mesh' in {cam_path}")

    return GncDefaults(
        repo_root=root,
        config_dir=cfg_dir,
        maps_dir=maps_dir,
        jaxa_control_path=jaxa_path,
        gnc_params_path=gnc_path,
        virtual_camera_path=cam_path,
        mass_kg=mass,
        inertia_diag=inertia_diag,
        control_rate_hz=float(hover_cfg.get("control_rate", 50.0)),
        max_vel_mps=float(guid_cfg.get("minco_local_max_vel", 0.15)),
        max_force_axis_n=np.asarray(
            tc_cfg.get("max_force", [0.181, 0.0996, 0.122]), dtype=np.float64
        ),
        max_torque_nm=float(tc_cfg.get("max_torque", 0.32)),
        max_angular_rate_deg=float(guid_cfg.get("max_angular_rate_deg", 90.0)),
        attitude_speed_threshold_mps=float(
            guid_cfg.get("attitude_speed_threshold", 0.02)
        ),
        wrench_envelope_safety_margin=safety_margin,
        fj_max_n=fj_max,
        n_fans=int(fan_pos.shape[0]),
        allocator=allocator,
        wrench_H=wrench_H,
        wrench_g=wrench_g,
        wrench_H_safe=wrench_H_safe,
        wrench_g_safe=wrench_g_safe,
        main_camera=main_camera,
        depth_map=depth_map,
        human_mesh_uris=tuple(uris),
        human_mesh_rpy=mesh_rpy,
        human_mesh_scale=mesh_scale,
        raw_gnc_params=raw_gnc,
        raw_jaxa_control=raw_jaxa,
        raw_virtual_camera=raw_cam,
    )


class JaxaControlChain:
    """Thin wrapper around the upstream C++ JAXA position/attitude/allocator chain."""

    def __init__(self, ssot: GncDefaults, dt: float | None = None) -> None:
        self.ssot = ssot
        self.dt = float(dt if dt is not None else 1.0 / ssot.control_rate_hz)
        self.pos_ctl = make_position_controller(ssot.raw_jaxa_control)
        self.att_ctl = make_attitude_controller(ssot.raw_jaxa_control)
        self.thrust_alloc = make_thrust_allocator(ssot.raw_jaxa_control)
        self.reset()

    def reset(self) -> None:
        self.pos_ctl.reset()

    def step(
        self,
        t: float,
        pos: np.ndarray,
        vel: np.ndarray,
        quat: np.ndarray,
        omega: np.ndarray,
        pos_des: np.ndarray,
        vel_des: np.ndarray,
        q_des: np.ndarray,
        *,
        acc_des_world: np.ndarray | None = None,
        direct_force_world: np.ndarray | None = None,
        force_scale: float = 1.0,
    ) -> dict[str, np.ndarray]:
        """Compute commanded & achieved body wrench and fan duties."""
        if direct_force_world is not None:
            f_world_cmd = np.asarray(direct_force_world, dtype=np.float64)
            f_body_cmd = quat_rotate(_q_conj(quat), f_world_cmd)
        else:
            a_ref = (
                np.zeros(3, dtype=np.float64)
                if acc_des_world is None
                else np.asarray(acc_des_world, dtype=np.float64)
            )
            f_body_cmd = np.asarray(
                self.pos_ctl.force_command(
                    float(t),
                    np.asarray(pos, dtype=np.float64).tolist(),
                    np.asarray(vel, dtype=np.float64).tolist(),
                    np.asarray(quat, dtype=np.float64).tolist(),
                    np.asarray(pos_des, dtype=np.float64).tolist(),
                    np.asarray(vel_des, dtype=np.float64).tolist(),
                    a_ref.tolist(),
                ),
                dtype=np.float64,
            )

        tau_body_cmd = np.asarray(
            self.att_ctl.torque_command(
                np.asarray(quat, dtype=np.float64).tolist(),
                np.asarray(omega, dtype=np.float64).tolist(),
                np.asarray(q_des, dtype=np.float64).tolist(),
                [0.0, 0.0, 0.0],
            ),
            dtype=np.float64,
        )
        duties = np.asarray(
            self.thrust_alloc.duty(f_body_cmd.tolist(), tau_body_cmd.tolist()),
            dtype=np.float64,
        )
        f_ach, tau_ach = self.ssot.allocator.achieved_wrench(duties)
        f_body_act = np.asarray(f_ach, dtype=np.float64) * float(force_scale)
        tau_body_act = np.asarray(tau_ach, dtype=np.float64) * float(force_scale)
        f_world_act = quat_rotate(quat, f_body_act)
        return {
            "force_body_cmd": f_body_cmd,
            "torque_body_cmd": tau_body_cmd,
            "duties": duties,
            "force_body_act": f_body_act,
            "torque_body_act": tau_body_act,
            "force_world_act": f_world_act,
        }


def _q_conj(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)
