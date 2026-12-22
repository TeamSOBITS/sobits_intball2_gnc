"""Single-source-of-truth (SSOT) loader for sobits_intball2_gnc configs and control chain.

Loads vehicle, controller, camera, GNC, and ESDF parameters directly from
``gnc_py/config/{jaxa_control.yaml, virtual_camera.yaml, gnc_params.yaml}``
and ``gnc_py/maps/jem_esdf.{npy,json}`` without duplicating constants.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import os

import numpy as np
import yaml

from sobits_intball2_gnc.common.dynamics.wrench_envelope import (
    _parse_allocator_params,
    project_force_to_wrench_envelope_with_alpha,
    project_wrench_for_allocator,
    wrench_envelope_halfspaces,
)
from sobits_intball2_gnc.control.controllers.jaxa_control_params import (
    extract_thrust_allocator_params,
    load_jaxa_control,
    make_attitude_controller,
    make_position_controller,
    make_thrust_allocator,
)
from sobits_intball2_gnc.control.allocators.optimal_thrust_allocator import (
    OptimalThrustAllocator,
)
from sobits_intball2_gnc.control.controllers.delay_predictor import (
    DEFAULT_DELAY_COMPENSATION_S,
    StateDelayPredictor,
    validate_delay_compensation_s,
)
from sobits_intball2_gnc.control.controllers.so3_attitude_controller import (
    DEFAULT_SO3_ATTITUDE_ENABLED,
    DEFAULT_SO3_MAX_TORQUE,
    SO3AttitudeController,
    validate_so3_max_torque,
)
from sobits_intball2_gnc.control.utils.quat_math import quat_rotate
from sobits_intball2_gnc.control.allocators.thrust_allocator import ThrustAllocator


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
    source_id: str = "primary"
    mount_translation_body_m: np.ndarray = field(
        default_factory=lambda: np.array([0.14, 0.0, 0.0], dtype=np.float64)
    )
    R_body_link: np.ndarray = field(
        default_factory=lambda: np.eye(3, dtype=np.float64)
    )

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
    separate_inflation: bool = True
    static_inflation_m: float = 0.18
    depth_inflation_m: float = 0.25
    sphere_inflation: bool = True
    ttl_s: float = 4.5
    max_range_m: float = 2.5
    init_unknown: bool = True
    near_out_of_fov_keep_radius_m: float = 2.5
    near_out_of_fov_max_ttl_s: float = 30.0
    wall_gate_enabled: bool = True
    wall_gate_tol_hard_m: float = 0.12
    wall_gate_tol_soft_m: float = 0.20
    wall_gate_anchor_radius_m: float = 0.15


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

    cameras: dict[str, CameraSpec]
    depth_map: DepthMapSpec
    human_mesh_uris: tuple[str, ...]
    human_mesh_rpy: tuple[float, float, float]
    human_mesh_scale: float

    raw_gnc_params: dict[str, Any]
    raw_jaxa_control: dict[str, Any]
    raw_virtual_camera: dict[str, Any]
    enabled_cameras: tuple[str, ...] = ("main",)

    @property
    def main_camera(self) -> CameraSpec:
        return self.cameras["main"]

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

    # Camera specs (main + stereo) — strictly sourced from virtual_camera.yaml
    # URDF mount extrinsics relative to body_link:
    #   main   (cameraF_link): t=[0.14, 0.0, 0.0],   rpy=(0, 0, 0)    -> R=I_3
    #   stereo (cameraL_link): t=[0.025, 0.14, 0.0], rpy=(0, 0, pi/2) -> R=Rz(pi/2)
    camera_mounts: dict[str, tuple[str, np.ndarray, np.ndarray, tuple[float, float, float]]] = {
        "main": (
            "primary",
            np.array([0.14, 0.0, 0.0], dtype=np.float64),
            np.eye(3, dtype=np.float64),
            (1.0, 0.0, 0.0),
        ),
        "stereo": (
            "stereo",
            np.array([0.025, 0.14, 0.0], dtype=np.float64),
            np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64),
            (0.0, 1.0, 0.0),
        ),
    }
    fwd_axes = guid_cfg.get("camera_forward_axis", {})
    cameras: dict[str, CameraSpec] = {}
    raw_cameras = raw_cam.get("cameras", {})
    for cam_name in ("main", "stereo"):
        if cam_name not in raw_cameras:
            continue
        cam_cfg = raw_cameras[cam_name]
        hfov = float(cam_cfg["horizontal_fov"])
        source_id, mount_t, r_body_link, default_fwd = camera_mounts[cam_name]
        fwd = np.asarray(fwd_axes.get(cam_name, default_fwd), dtype=np.float64)
        fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-12)
        cameras[cam_name] = CameraSpec(
            name=cam_name,
            link_frame=str(cam_cfg["link_frame"]),
            width=int(cam_cfg["width"]),
            height=int(cam_cfg["height"]),
            horizontal_fov_rad=hfov,
            downsample=int(raw_cam["downsample"]),
            rate_hz=float(raw_cam["rate_hz"]),
            min_range_m=float(raw_cam["min_range"]),
            max_range_m=float(raw_cam["max_range"]),
            forward_axis=fwd,
            half_fov_deg=float(np.degrees(0.5 * hfov)),
            source_id=source_id,
            mount_translation_body_m=mount_t.copy(),
            R_body_link=r_body_link.copy(),
        )
    if "main" not in cameras:
        raise KeyError(f"Missing 'virtual_camera.cameras.main' in {cam_path}")
    raw_enabled = raw_cam.get("enabled_cameras", ("main",))
    enabled_cameras = tuple(str(c) for c in raw_enabled) if raw_enabled else ("main",)

    depth_map = DepthMapSpec(
        p_hit=float(depth_cfg.get("p_hit", 0.65)),
        p_miss=float(depth_cfg.get("p_miss", 0.35)),
        p_min=float(depth_cfg.get("p_min", 0.12)),
        p_max=float(depth_cfg.get("p_max", 0.90)),
        p_occ=float(depth_cfg.get("p_occ", 0.80)),
        resolution_m=float(guid_cfg.get("obstacle_grid_resolution", 0.05)),
        inflation_m=float(guid_cfg.get("obstacle_grid_inflation", 0.20)),
        separate_inflation=bool(guid_cfg.get("obstacle_grid_separate_inflation", True)),
        static_inflation_m=float(guid_cfg.get("obstacle_grid_static_inflation", 0.18)),
        depth_inflation_m=float(guid_cfg.get("obstacle_grid_depth_inflation", 0.25)),
        sphere_inflation=bool(guid_cfg.get("obstacle_grid_sphere_inflation", True)),
        ttl_s=float(depth_cfg.get("ttl_s", 4.5)),
        max_range_m=float(depth_cfg.get("max_range", 2.5)),
        init_unknown=bool(depth_cfg.get("init_unknown", True)),
        near_out_of_fov_keep_radius_m=float(depth_cfg.get("near_out_of_fov_keep_radius_m", 2.5)),
        near_out_of_fov_max_ttl_s=float(depth_cfg.get("near_out_of_fov_max_ttl_s", 30.0)),
        wall_gate_enabled=bool(depth_cfg.get("wall_gate_enabled", True)),
        wall_gate_tol_hard_m=float(depth_cfg.get("wall_gate_tol_hard", 0.12)),
        wall_gate_tol_soft_m=float(depth_cfg.get("wall_gate_tol_soft", 0.20)),
        wall_gate_anchor_radius_m=float(depth_cfg.get("wall_gate_anchor_radius", 0.15)),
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
        cameras=cameras,
        depth_map=depth_map,
        human_mesh_uris=tuple(uris),
        human_mesh_rpy=mesh_rpy,
        human_mesh_scale=mesh_scale,
        raw_gnc_params=raw_gnc,
        raw_jaxa_control=raw_jaxa,
        raw_virtual_camera=raw_cam,
        enabled_cameras=enabled_cameras,
    )


class JaxaControlChain:
    """Thin wrapper around the upstream C++ JAXA position/attitude/allocator chain."""

    def __init__(
        self,
        ssot: GncDefaults,
        dt: float | None = None,
        *,
        trajectory_envelope_projection: bool = False,
        trajectory_envelope_rho: float = 0.98,
        trajectory_envelope_torque_rho: float = 0.0,
        trajectory_envelope_allocator_aware: bool = False,
        optimal_thrust_allocation: bool = False,
        so3_attitude_enabled: bool = DEFAULT_SO3_ATTITUDE_ENABLED,
        so3_max_torque: float = DEFAULT_SO3_MAX_TORQUE,
        delay_compensation_s: float = DEFAULT_DELAY_COMPENSATION_S,
    ) -> None:
        rho = float(trajectory_envelope_rho)
        if not np.isfinite(rho) or not (0.0 < rho <= 1.0):
            raise ValueError(f"trajectory_envelope_rho must be in (0, 1], got {trajectory_envelope_rho!r}")
        torque_rho = float(trajectory_envelope_torque_rho)
        if not np.isfinite(torque_rho) or not (0.0 <= torque_rho <= 1.0):
            raise ValueError(
                f"trajectory_envelope_torque_rho must be in [0, 1], got {trajectory_envelope_torque_rho!r}"
            )
        if torque_rho > 0.0 and torque_rho > rho:
            raise ValueError(
                f"trajectory_envelope_torque_rho ({torque_rho!r}) must be <= trajectory_envelope_rho ({rho!r})"
            )
        alloc_aware = bool(trajectory_envelope_allocator_aware)
        try:
            raw_alloc = (
                extract_thrust_allocator_params(ssot.raw_jaxa_control)
                if "fan" in ssot.raw_jaxa_control
                else None
            )
        except (KeyError, ValueError):
            if alloc_aware:
                raise
            raw_alloc = None
        parsed_alloc = (
            _parse_allocator_params(raw_alloc) if raw_alloc is not None else None
        )
        if raw_alloc is not None and parsed_alloc is None:
            if alloc_aware:
                raise ValueError(
                    "trajectory_envelope_allocator_aware=True requires valid non-negative jaxa_control.fan parameters"
                )
        if alloc_aware and parsed_alloc is None:
            raise ValueError(
                "trajectory_envelope_allocator_aware=True requires valid jaxa_control.fan parameters"
            )
        self.ssot = ssot
        self.dt = float(dt if dt is not None else 1.0 / ssot.control_rate_hz)
        self.trajectory_envelope_projection = bool(trajectory_envelope_projection)
        self.trajectory_envelope_rho = rho
        self.trajectory_envelope_torque_rho = torque_rho
        self.trajectory_envelope_allocator_aware = alloc_aware
        self.allocator_params = parsed_alloc
        self.optimal_thrust_allocation = bool(optimal_thrust_allocation)
        so3_tau_max = validate_so3_max_torque(so3_max_torque)
        delay_s = validate_delay_compensation_s(delay_compensation_s)
        self.so3_attitude_enabled = bool(so3_attitude_enabled)
        self.so3_max_torque = so3_tau_max
        self.delay_compensation_s = delay_s
        self.delay_predictor = (
            StateDelayPredictor(delay_s=delay_s) if delay_s > 0.0 else None
        )
        self._prev_applied_accel_world = np.zeros(3, dtype=np.float64)
        self.pos_ctl = make_position_controller(ssot.raw_jaxa_control)
        self.att_ctl = (
            SO3AttitudeController.from_jaxa_config(
                ssot.raw_jaxa_control, max_torque_norm=so3_tau_max
            )
            if self.so3_attitude_enabled
            else make_attitude_controller(ssot.raw_jaxa_control)
        )
        self.thrust_alloc = make_thrust_allocator(ssot.raw_jaxa_control)
        self.optimal_alloc = (
            OptimalThrustAllocator.from_thrust_allocator(ssot.allocator)
            if self.optimal_thrust_allocation
            else None
        )
        self.reset()

    def reset(self) -> None:
        self.pos_ctl.reset()
        set_freeze = getattr(self.pos_ctl, "set_freeze_integral", None)
        if callable(set_freeze):
            set_freeze(False)
        if self.delay_predictor is not None:
            self.delay_predictor.reset()
        self._prev_applied_accel_world = np.zeros(3, dtype=np.float64)

    def reset_for_checkpoint(self) -> None:
        """Reset only position controller state on checkpoint receipt.

        Mirrors ``JaxaTrackingController.set_checkpoints()``
        (``tracking_controller.py:468-474``), which calls ``self._pos.reset()``
        without clearing ``_delay_predictor`` or ``_prev_applied_accel_world``.
        """
        self.pos_ctl.reset()

    def reset_position_and_delay_state(self) -> None:
        """Reset position controller and cached applied accel on mode switch.

        Mirrors ``tracking_controller.py:661-663`` (``_pos.reset()`` +
        ``_reset_delay(reset_delay=False)``).
        """
        self.pos_ctl.reset()
        self._prev_applied_accel_world = np.zeros(3, dtype=np.float64)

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
        omega_des: np.ndarray | None = None,
        alpha_des: np.ndarray | None = None,
        force_scale: float = 1.0,
    ) -> dict[str, np.ndarray]:
        """Compute commanded & achieved body wrench and fan duties."""
        _ = alpha_des  # Reserved for future feedforward torque wiring.
        w_des_list = (
            [0.0, 0.0, 0.0]
            if omega_des is None
            else np.asarray(omega_des, dtype=np.float64).reshape(3).tolist()
        )
        if direct_force_world is not None:
            f_world_cmd = np.asarray(direct_force_world, dtype=np.float64)
            f_body_cmd = quat_rotate(_q_conj(quat), f_world_cmd)
            tau_body_cmd = np.asarray(
                self.att_ctl.torque_command(
                    np.asarray(quat, dtype=np.float64).tolist(),
                    np.asarray(omega, dtype=np.float64).tolist(),
                    np.asarray(q_des, dtype=np.float64).tolist(),
                    w_des_list,
                ),
                dtype=np.float64,
            )
        else:
            a_ref = (
                np.zeros(3, dtype=np.float64)
                if acc_des_world is None
                else np.asarray(acc_des_world, dtype=np.float64)
            )
            pos_des_arr = np.asarray(pos_des, dtype=np.float64)
            vel_des_arr = np.asarray(vel_des, dtype=np.float64)
            if self.delay_predictor is not None and self.delay_compensation_s > 0.0:
                pos_ctrl, vel_ctrl = self.delay_predictor.predict(float(t), pos, vel)
                tau = self.delay_compensation_s
                pos_des_eff = pos_des_arr + vel_des_arr * tau + 0.5 * a_ref * (tau ** 2)
                vel_des_eff = vel_des_arr + a_ref * tau
            else:
                pos_ctrl = np.asarray(pos, dtype=np.float64)
                vel_ctrl = np.asarray(vel, dtype=np.float64)
                pos_des_eff = pos_des_arr
                vel_des_eff = vel_des_arr
            f_body_cmd = np.asarray(
                self.pos_ctl.force_command(
                    float(t),
                    pos_ctrl.tolist(),
                    vel_ctrl.tolist(),
                    np.asarray(quat, dtype=np.float64).tolist(),
                    pos_des_eff.tolist(),
                    vel_des_eff.tolist(),
                    a_ref.tolist(),
                ),
                dtype=np.float64,
            )
            tau_body_cmd = np.asarray(
                self.att_ctl.torque_command(
                    np.asarray(quat, dtype=np.float64).tolist(),
                    np.asarray(omega, dtype=np.float64).tolist(),
                    np.asarray(q_des, dtype=np.float64).tolist(),
                    w_des_list,
                ),
                dtype=np.float64,
            )
        proj_alpha = 1.0
        proj_beta = 1.0
        proj_triggered = False
        if self.trajectory_envelope_projection and direct_force_world is None:
            if (
                self.trajectory_envelope_torque_rho > 0.0
                or self.trajectory_envelope_allocator_aware
            ):
                f_body_cmd, tau_body_cmd, proj_alpha, proj_beta = (
                    project_wrench_for_allocator(
                        f_body_cmd,
                        tau_body_cmd,
                        self.ssot.wrench_H,
                        self.ssot.wrench_g,
                        rho_ctl=self.trajectory_envelope_rho,
                        torque_rho=self.trajectory_envelope_torque_rho,
                        allocator_aware=self.trajectory_envelope_allocator_aware,
                        allocator_params=self.allocator_params,
                    )
                )
            else:
                f_body_cmd, proj_alpha = project_force_to_wrench_envelope_with_alpha(
                    f_body_cmd,
                    tau_body_cmd,
                    self.ssot.wrench_H,
                    self.ssot.wrench_g * self.trajectory_envelope_rho,
                )
            proj_triggered = bool(proj_alpha < 1.0 - 1e-6)
            set_freeze = getattr(self.pos_ctl, "set_freeze_integral", None)
            if callable(set_freeze):
                set_freeze(proj_triggered)
        if self.optimal_alloc is not None:
            alloc_res = self.optimal_alloc.allocate(f_body_cmd, tau_body_cmd)
            duties = np.asarray(alloc_res.duty, dtype=np.float64)
            u_thrust = np.asarray(alloc_res.u_thrust, dtype=np.float64)
            f_ach = np.asarray(alloc_res.wrench_achieved[:3], dtype=np.float64)
            tau_ach = np.asarray(alloc_res.wrench_achieved[3:6], dtype=np.float64)
            alloc_saturated = bool(alloc_res.saturated)
            alloc_power_l2 = float(alloc_res.power_l2)
        else:
            duties = np.asarray(
                self.thrust_alloc.duty(f_body_cmd.tolist(), tau_body_cmd.tolist()),
                dtype=np.float64,
            )
            f_ach, tau_ach = self.ssot.allocator.achieved_wrench(duties)
            u_thrust = None
            alloc_saturated = None
            alloc_power_l2 = None
        f_ach_arr = np.asarray(f_ach, dtype=np.float64)
        tau_ach_arr = np.asarray(tau_ach, dtype=np.float64)
        f_body_act = f_ach_arr * float(force_scale)
        tau_body_act = tau_ach_arr * float(force_scale)
        f_world_act = quat_rotate(quat, f_body_act)
        if self.delay_predictor is not None:
            # Feed strictly nominal (unscaled) achieved acceleration to the
            # delay predictor so hidden physics disturbance force_scale never leaks.
            a_nom_world = quat_rotate(quat, f_ach_arr) / self.ssot.mass_kg
            self._prev_applied_accel_world = a_nom_world
            self.delay_predictor.record(float(t), a_nom_world)
        out: dict[str, Any] = {
            "force_body_cmd": f_body_cmd,
            "torque_body_cmd": tau_body_cmd,
            "duties": duties,
            "force_body_act": f_body_act,
            "torque_body_act": tau_body_act,
            "force_world_act": f_world_act,
            "proj_alpha": float(proj_alpha),
            "proj_beta": float(proj_beta),
            "proj_triggered": proj_triggered,
        }
        if self.optimal_alloc is not None:
            out["u_thrust"] = u_thrust
            out["alloc_saturated"] = alloc_saturated
            out["alloc_power_l2"] = alloc_power_l2
        return out


def _q_conj(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)
