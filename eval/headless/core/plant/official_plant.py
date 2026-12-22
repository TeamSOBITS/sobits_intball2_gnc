"""Composite JAXA int-ball2_simulator plant model (PR-H3b).

Combines thruster (substepped at Gazebo's 1000 Hz ConnectWorldUpdateBegin rate
matching ``thr.cpp:52-54`` and ``sim.yaml:168-169``), JPM airflow, Hill orbital
force, URDF 3x3 rigid-body RK4 dynamics, ESDF collision checking, delayed/noisy
NavBus, IMU sensor, and deterministic named RNG streams.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Literal

import numpy as np

from eval.headless.core.plant.airflow import AirflowConfig, OfficialAirflowModel
from eval.headless.core.plant.hill import DEFAULT_ISS_OMEGA_RAD_S, compute_hill_force
from eval.headless.core.plant.nav_imu import (
    ImuConfig,
    ImuSample,
    ImuSensor,
    NavBus,
    NavConfig,
    NavState,
)
from eval.headless.core.plant.rigid_body import (
    DEFAULT_URDF_INERTIA_3X3,
    DEFAULT_URDF_MASS_KG,
    DEFAULT_URDF_R_BODY_M,
    UrdfBodyParams,
    check_esdf_collision,
    normalize_quat_xyzw,
    step_rigid_body_rk4,
)
from eval.headless.core.plant.rng import NamedRngStreams
from eval.headless.core.plant.thruster import (
    NUM_FANS,
    OfficialThrusterPlant,
    ThrusterConfig,
)

GAZEBO_PHYSICS_DT_S: float = 0.001  # 1000 Hz default ODE max_step_size


def _quat_to_rot_xyzw(q: np.ndarray) -> np.ndarray:
    x, y, z, w = (float(v) for v in normalize_quat_xyzw(q))
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


@dataclass(frozen=True)
class OfficialPlantConfig:
    """Configuration for :class:`OfficialPlantModel`."""

    seed: int = 0
    force_scale: float = 1.0
    thruster_dt_s: float = GAZEBO_PHYSICS_DT_S
    nav_dt_s: float = 0.005
    nav_delay_s: float = 0.1
    airflow_enabled: bool = True
    airflow_mode: Literal["knn", "trilinear"] = "knn"
    airflow_loop_mode: Literal["clamp", "wrap"] = "clamp"
    airflow_noise_enabled: bool = True
    airflow_update_period_s: float = 0.1
    airflow_use_jpm_transform: bool = True
    hill_enabled: bool = True
    hill_update_period_s: float = 0.1
    hill_omega_rad_s: float = DEFAULT_ISS_OMEGA_RAD_S
    thruster_noise_enabled: bool = True
    thruster_quantize_pca9685: bool = True
    thruster_cg_offset_enabled: bool = True
    fsm_saturation_cutoff_enabled: bool = False
    n_saturation: int = 4
    nav_noise_enabled: bool = True
    imu_noise_enabled: bool = True
    mass_kg: float = DEFAULT_URDF_MASS_KG
    inertia_3x3: np.ndarray | None = None
    r_body_m: float = DEFAULT_URDF_R_BODY_M


@dataclass(frozen=True)
class OfficialPlantStep:
    """State, sensor readings, collision status, and wrench telemetry for one step."""

    pos: np.ndarray
    vel: np.ndarray
    quat: np.ndarray
    omega: np.ndarray
    nav_state: NavState
    imu_sample: ImuSample
    collision: bool
    esdf_dist_m: float | None
    force_body_thr: np.ndarray
    torque_body_thr: np.ndarray
    fan_forces: np.ndarray
    force_world_airflow: np.ndarray
    torque_world_airflow: np.ndarray
    force_world_hill: np.ndarray
    force_world_total: np.ndarray
    torque_body_total: np.ndarray
    collision_rising_edge: bool = False


def _fd_esdf_normal(
    esdf_fn: Callable[[np.ndarray], float],
    pos: np.ndarray,
    eps: float = 0.01,
) -> np.ndarray:
    """Estimate outward unit normal of an ESDF scalar field via central differences."""
    grad = np.zeros(3, dtype=np.float64)
    for i in range(3):
        dp = np.zeros(3, dtype=np.float64)
        dp[i] = eps
        grad[i] = (float(esdf_fn(pos + dp)) - float(esdf_fn(pos - dp))) / (2.0 * eps)
    norm = float(np.linalg.norm(grad))
    if norm > 1e-9 and np.isfinite(norm):
        return grad / norm
    return np.zeros(3, dtype=np.float64)


class OfficialPlantModel:
    """Composite JAXA ``int-ball2_simulator`` plant model for realistic eval."""

    def __init__(self, config: OfficialPlantConfig | None = None) -> None:
        self.config = config if config is not None else OfficialPlantConfig()
        self.rng = NamedRngStreams(self.config.seed)
        inertia = (
            DEFAULT_URDF_INERTIA_3X3.copy()
            if self.config.inertia_3x3 is None
            else np.asarray(self.config.inertia_3x3, dtype=np.float64).reshape(3, 3)
        )
        self.body_params = UrdfBodyParams(
            mass_kg=float(self.config.mass_kg),
            inertia_3x3=inertia,
            r_body_m=float(self.config.r_body_m),
        )
        self.thruster = OfficialThrusterPlant(
            ThrusterConfig(
                quantize_pca9685=self.config.thruster_quantize_pca9685,
                noise_enabled=self.config.thruster_noise_enabled,
                force_scale=float(self.config.force_scale),
                cg_offset_enabled=self.config.thruster_cg_offset_enabled,
                n_saturation=int(self.config.n_saturation),
                fsm_saturation_cutoff_enabled=bool(self.config.fsm_saturation_cutoff_enabled),
            )
        )
        self.airflow: OfficialAirflowModel | None = (
            OfficialAirflowModel(
                AirflowConfig(
                    mode=self.config.airflow_mode,
                    loop_mode=self.config.airflow_loop_mode,
                    noise_enabled=self.config.airflow_noise_enabled,
                    use_jpm_transform=self.config.airflow_use_jpm_transform,
                )
            )
            if self.config.airflow_enabled
            else None
        )
        self.nav_bus = NavBus(
            NavConfig(
                delay_s=float(self.config.nav_delay_s),
                dt=float(self.config.nav_dt_s),
                enabled_noise=self.config.nav_noise_enabled,
            ),
            rng=self.rng.get("nav_state"),
        )
        self.imu = ImuSensor(
            ImuConfig(add_noise=self.config.imu_noise_enabled),
            rng=self.rng.get("imu_noise"),
        )
        self.pos = np.zeros(3, dtype=np.float64)
        self.vel = np.zeros(3, dtype=np.float64)
        self.quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        self.omega = np.zeros(3, dtype=np.float64)
        self._t0: float = 0.0
        self._last_airflow_t: float | None = None
        self._last_airflow_force = np.zeros(3, dtype=np.float64)
        self._last_airflow_torque = np.zeros(3, dtype=np.float64)
        self._last_hill_t: float | None = None
        self._last_hill_force = np.zeros(3, dtype=np.float64)
        self.collision_count: int = 0
        self._in_collision: bool = False

    def reset(
        self,
        pos: np.ndarray,
        vel: np.ndarray,
        quat: np.ndarray,
        omega: np.ndarray,
        *,
        sim_t: float = 0.0,
    ) -> tuple[NavState, ImuSample]:
        """Reset plant state, RNG streams, filter buffers, sensors, and disturbance caches."""
        self.rng.reset()
        self._t0 = float(sim_t)
        self.pos = np.asarray(pos, dtype=np.float64).reshape(3).copy()
        self.vel = np.asarray(vel, dtype=np.float64).reshape(3).copy()
        self.quat = normalize_quat_xyzw(quat).copy()
        self.omega = np.asarray(omega, dtype=np.float64).reshape(3).copy()
        self.thruster.reset()
        self.nav_bus.reset(rng=self.rng.get("nav_state"))
        self.imu.reset(rng=self.rng.get("imu_noise"))
        self._last_airflow_t = None
        self._last_airflow_force = np.zeros(3, dtype=np.float64)
        self._last_airflow_torque = np.zeros(3, dtype=np.float64)
        self._last_hill_t = None
        self._last_hill_force = np.zeros(3, dtype=np.float64)
        self.collision_count = 0
        self._in_collision = False
        nav_state = self.nav_bus.prefill(
            self.pos,
            self.vel,
            self.quat,
            self.omega,
            acc=np.zeros(3),
            stamp_end=self._t0,
        )
        imu_sample = self.imu.sample(self.omega, np.zeros(3), stamp=self._t0)
        return nav_state, imu_sample

    def _update_airflow(self, sim_t_rel: float) -> tuple[np.ndarray, np.ndarray]:
        if self.airflow is None:
            return np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
        period = float(self.config.airflow_update_period_s)
        if (
            self._last_airflow_t is None
            or period <= 0.0
            or (sim_t_rel - self._last_airflow_t) >= period - 1e-9
        ):
            f_af, t_af = self.airflow.compute_wrench(
                self.pos, self.vel, sim_t_rel, rng=self.rng.get("airflow")
            )
            self._last_airflow_force = np.asarray(f_af, dtype=np.float64)
            self._last_airflow_torque = np.asarray(t_af, dtype=np.float64)
            self._last_airflow_t = float(sim_t_rel)
        return self._last_airflow_force.copy(), self._last_airflow_torque.copy()

    def _update_hill(self, sim_t_rel: float) -> np.ndarray:
        if not self.config.hill_enabled:
            return np.zeros(3, dtype=np.float64)
        period = float(self.config.hill_update_period_s)
        if (
            self._last_hill_t is None
            or period <= 0.0
            or (sim_t_rel - self._last_hill_t) >= period - 1e-9
        ):
            self._last_hill_force = compute_hill_force(
                self.pos,
                self.vel,
                mass_kg=self.body_params.mass_kg,
                omega_rad_s=self.config.hill_omega_rad_s,
            )
            self._last_hill_t = float(sim_t_rel)
        return self._last_hill_force.copy()

    def step(
        self,
        duty_8: np.ndarray,
        sim_t: float,
        dt: float,
        esdf_fn: Callable[[np.ndarray], float] | None = None,
        collision_query_fn: Callable[[np.ndarray], tuple[float, np.ndarray]] | None = None,
    ) -> OfficialPlantStep:
        """Advance the composite plant by ``dt`` with 1000 Hz thruster substeps."""
        duty = np.asarray(duty_8, dtype=np.float64).reshape(NUM_FANS)
        dt_f = float(dt)
        if dt_f <= 0.0:
            raise ValueError(f"dt must be positive, got {dt}")
        thr_dt = max(1e-6, float(self.config.thruster_dt_s))
        n_sub = max(1, int(math.floor(dt_f / thr_dt + 0.5)))
        sub_dt = dt_f / float(n_sub)

        sim_t_rel = max(0.0, float(sim_t) - self._t0)
        f_af_w, tau_af_w = self._update_airflow(sim_t_rel)
        f_hill_w = self._update_hill(sim_t_rel)
        thr_rng = self.rng.get("fan_thrust")

        f_body_acc = np.zeros(3, dtype=np.float64)
        tau_body_acc = np.zeros(3, dtype=np.float64)
        f_world_tot_acc = np.zeros(3, dtype=np.float64)
        fan_acc = np.zeros(NUM_FANS, dtype=np.float64)
        f_world_tot_last = np.zeros(3, dtype=np.float64)
        tau_body_tot_last = np.zeros(3, dtype=np.float64)

        for _ in range(n_sub):
            f_b_thr, tau_b_thr, fan_f = self.thruster.step(duty, rng=thr_rng)
            r_wb = _quat_to_rot_xyzw(self.quat)
            f_world_tot = r_wb @ f_b_thr + f_af_w + f_hill_w
            tau_body_tot = tau_b_thr + r_wb.T @ tau_af_w
            self.pos, self.vel, self.quat, self.omega = step_rigid_body_rk4(
                self.pos,
                self.vel,
                self.quat,
                self.omega,
                f_world_tot,
                tau_body_tot,
                sub_dt,
                params=self.body_params,
            )
            f_body_acc += f_b_thr
            tau_body_acc += tau_b_thr
            f_world_tot_acc += f_world_tot
            fan_acc += fan_f
            f_world_tot_last = f_world_tot
            tau_body_tot_last = tau_body_tot

        inv_n = 1.0 / float(n_sub)
        f_body_thr_avg = f_body_acc * inv_n
        tau_body_thr_avg = tau_body_acc * inv_n
        f_world_tot_avg = f_world_tot_acc * inv_n
        fan_forces_avg = fan_acc * inv_n

        esdf_dist: float | None = None
        collision = False
        collision_rising_edge = False
        r_body = self.body_params.r_body_m
        if collision_query_fn is not None:
            dist_val, normal = collision_query_fn(self.pos)
            esdf_dist = float(dist_val)
            collision = check_esdf_collision(esdf_dist, r_body_m=r_body)
            if collision:
                n = np.asarray(normal, dtype=np.float64).reshape(3)
                n_norm = float(np.linalg.norm(n))
                if n_norm > 1e-9 and np.isfinite(n_norm):
                    n = n / n_norm
                    # Push out to the boundary surface (eliminates sticky-wall trap)
                    self.pos = self.pos + (r_body - esdf_dist) * n
                    # Inelastic slide: remove approaching normal velocity component only
                    vn = float(np.dot(self.vel, n))
                    if vn < 0.0:
                        self.vel = self.vel - vn * n
                else:
                    self.vel = np.zeros(3, dtype=np.float64)
        elif esdf_fn is not None:
            esdf_dist = float(esdf_fn(self.pos))
            collision = check_esdf_collision(esdf_dist, r_body_m=r_body)
            if collision:
                n = _fd_esdf_normal(esdf_fn, self.pos)
                n_norm = float(np.linalg.norm(n))
                if n_norm > 1e-9:
                    self.pos = self.pos + (r_body - esdf_dist) * n
                    vn = float(np.dot(self.vel, n))
                    if vn < 0.0:
                        self.vel = self.vel - vn * n
                else:
                    self.vel = np.zeros(3, dtype=np.float64)

        if collision and not self._in_collision:
            collision_rising_edge = True
            self.collision_count += 1
        self._in_collision = collision

        acc_world = f_world_tot_avg / self.body_params.mass_kg
        r_wb_end = _quat_to_rot_xyzw(self.quat)
        acc_body = r_wb_end.T @ acc_world

        nav_state = self.nav_bus.push(
            self.pos,
            self.vel,
            self.quat,
            self.omega,
            acc=acc_world,
            stamp=float(sim_t),
        )
        imu_sample = self.imu.sample(self.omega, acc_body, stamp=float(sim_t))

        return OfficialPlantStep(
            pos=self.pos.copy(),
            vel=self.vel.copy(),
            quat=self.quat.copy(),
            omega=self.omega.copy(),
            nav_state=nav_state,
            imu_sample=imu_sample,
            collision=collision,
            esdf_dist_m=esdf_dist,
            force_body_thr=f_body_thr_avg,
            torque_body_thr=tau_body_thr_avg,
            fan_forces=fan_forces_avg,
            force_world_airflow=f_af_w,
            torque_world_airflow=tau_af_w,
            force_world_hill=f_hill_w,
            force_world_total=f_world_tot_last,
            torque_body_total=tau_body_tot_last,
            collision_rising_edge=collision_rising_edge,
        )
