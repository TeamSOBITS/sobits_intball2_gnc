"""Official JAXA int-ball2_simulator JPM airflow model (headless port).

Ports the ISS/JPM cabin airflow disturbance plugin from
``jaxa/int-ball2_simulator`` (commit ``e88db9d08f8c2f43c4054b047b00712b513a1c60``,
``airflow.cpp``, ``force_table_linear.csv``, ``sim.yaml``) using the pre-built
compressed asset ``eval/headless/assets/airflow/jpm_airflow_601f_f16.npz``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

# sim.yaml:19-21 (JPM pose in ISS ACS / World frame)
DEFAULT_JPM_POS_M: tuple[float, float, float] = (10.9358938, -2.3364698, 4.85058720)
DEFAULT_JPM_ATT_RAD: tuple[float, float, float] = (float(np.pi), 0.0, float(-0.5 * np.pi))

DEFAULT_ASSET_PATH = (
    Path(__file__).resolve().parents[2]
    / "assets"
    / "airflow"
    / "jpm_airflow_601f_f16.npz"
)

EPS: float = 1e-10
_DEFAULT_LOAD_POINTS: tuple[tuple[float, float, float], ...] = (
    (0.1, 0.0, 0.0),
    (-0.1, 0.0, 0.0),
    (0.0, 0.1, 0.0),
    (0.0, -0.1, 0.0),
    (0.0, 0.0, 0.1),
    (0.0, 0.0, -0.1),
)


def _rpy_to_rot(rpy_rad: tuple[float, float, float]) -> np.ndarray:
    """Intrinsic ZYX / Gazebo Euler (roll, pitch, yaw) to 3x3 rotation matrix."""
    r, p, y = float(rpy_rad[0]), float(rpy_rad[1]), float(rpy_rad[2])
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def _quat_to_rot_xyzw(q: np.ndarray) -> np.ndarray:
    arr = np.asarray(q, dtype=np.float64).reshape(4)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Quaternion must be finite, got {q}")
    norm = float(np.linalg.norm(arr))
    if norm <= 0.0:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = arr / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


@dataclass(frozen=True)
class AirflowConfig:
    """Configuration for :class:`OfficialAirflowModel`.

    Defaults match ``sim.yaml`` in ``jaxa/int-ball2_simulator``.
    """

    asset_path: Path = DEFAULT_ASSET_PATH
    mode: Literal["knn", "trilinear"] = "knn"
    loop_mode: Literal["clamp", "wrap"] = "clamp"
    noise_enabled: bool = True
    force_stddev: float = 0.005
    torque_stddev: float = 0.005
    kappa: float = 0.06
    radius: float = 0.1
    k_neighbors: int = 216
    load_points: tuple[tuple[float, float, float], ...] = field(
        default=_DEFAULT_LOAD_POINTS
    )
    time_step_s: float = 1.0
    use_jpm_transform: bool = False
    jpm_pos: tuple[float, float, float] = DEFAULT_JPM_POS_M
    jpm_att_rad: tuple[float, float, float] = DEFAULT_JPM_ATT_RAD
    trilinear_grid_res_m: float = 0.25
    trilinear_clamp_oob: bool = False


def _non_axis_aligned_trilinear(
    verts: np.ndarray,
    vels: np.ndarray,
    point: np.ndarray,
) -> np.ndarray:
    """Exact port of ``airflow.cpp`` ``lerp(vertex, point)``.

    Args:
        verts: ``(8, 3)`` vertex positions indexed by octant bitmask
            ``((dz < 0) << 2) | ((dy < 0) << 1) | (dx < 0)``.
        vels: ``(8, 3)`` wind velocities at those vertices.
        point: ``(3,)`` query position.

    Returns:
        ``(3,)`` interpolated wind velocity, or zeros on degenerate denominators.
    """
    px, py, pz = float(point[0]), float(point[1]), float(point[2])

    # -Z face (octants 0..3)
    dx01 = verts[1, 0] - verts[0, 0]
    if abs(dx01) < EPS:
        return np.zeros(3, dtype=np.float64)
    w01_0 = (verts[1, 0] - px) / dx01
    w01_1 = (px - verts[0, 0]) / dx01
    v01 = w01_0 * vels[0] + w01_1 * vels[1]
    y01 = w01_0 * verts[0, 1] + w01_1 * verts[1, 1]
    z01 = w01_0 * verts[0, 2] + w01_1 * verts[1, 2]

    dx23 = verts[3, 0] - verts[2, 0]
    if abs(dx23) < EPS:
        return np.zeros(3, dtype=np.float64)
    w23_0 = (verts[3, 0] - px) / dx23
    w23_1 = (px - verts[2, 0]) / dx23
    v23 = w23_0 * vels[2] + w23_1 * vels[3]
    y23 = w23_0 * verts[2, 1] + w23_1 * verts[3, 1]
    z23 = w23_0 * verts[2, 2] + w23_1 * verts[3, 2]

    dy03 = y23 - y01
    if abs(dy03) < EPS:
        return np.zeros(3, dtype=np.float64)
    w03_0 = (y23 - py) / dy03
    w03_1 = (py - y01) / dy03
    v03 = w03_0 * v01 + w03_1 * v23
    z03 = w03_0 * z01 + w03_1 * z23

    # +Z face (octants 4..7)
    dx45 = verts[5, 0] - verts[4, 0]
    if abs(dx45) < EPS:
        return np.zeros(3, dtype=np.float64)
    w45_0 = (verts[5, 0] - px) / dx45
    w45_1 = (px - verts[4, 0]) / dx45
    v45 = w45_0 * vels[4] + w45_1 * vels[5]
    y45 = w45_0 * verts[4, 1] + w45_1 * verts[5, 1]
    z45 = w45_0 * verts[4, 2] + w45_1 * verts[5, 2]

    dx67 = verts[7, 0] - verts[6, 0]
    if abs(dx67) < EPS:
        return np.zeros(3, dtype=np.float64)
    w67_0 = (verts[7, 0] - px) / dx67
    w67_1 = (px - verts[6, 0]) / dx67
    v67 = w67_0 * vels[6] + w67_1 * vels[7]
    y67 = w67_0 * verts[6, 1] + w67_1 * verts[7, 1]
    z67 = w67_0 * verts[6, 2] + w67_1 * verts[7, 2]

    dy47 = y67 - y45
    if abs(dy47) < EPS:
        return np.zeros(3, dtype=np.float64)
    w47_0 = (y67 - py) / dy47
    w47_1 = (py - y45) / dy47
    v47 = w47_0 * v45 + w47_1 * v67
    z47 = w47_0 * z45 + w47_1 * z67

    # Final Z blend
    dz = z47 - z03
    if abs(dz) < EPS:
        return np.zeros(3, dtype=np.float64)
    return ((z47 - pz) * v03 + (pz - z03) * v47) / dz


class OfficialAirflowModel:
    """JAXA ``int-ball2_simulator`` JPM cabin airflow force & torque model."""

    def __init__(self, config: AirflowConfig | None = None) -> None:
        self.config = config if config is not None else AirflowConfig()
        if self.config.mode not in ("knn", "trilinear"):
            raise ValueError(f"Unsupported airflow mode: {self.config.mode!r}")
        if self.config.loop_mode not in ("clamp", "wrap"):
            raise ValueError(f"Unsupported loop_mode: {self.config.loop_mode!r}")

        asset_path = Path(self.config.asset_path)
        with np.load(asset_path) as data:
            self.xyz = np.asarray(data["xyz"], dtype=np.float64)
            self.vel = np.asarray(data["vel"], dtype=np.float16)
            self.timestamps_ms = np.asarray(data["timestamps_ms"], dtype=np.int32)
            self.force_table_v = np.asarray(data["force_table_v"], dtype=np.float64)
            self.force_table_f = np.asarray(data["force_table_f"], dtype=np.float64)

        self.num_frames = int(self.timestamps_ms.shape[0])
        self.num_points = int(self.xyz.shape[0])
        self.duration_s = float(self.timestamps_ms[-1] - self.timestamps_ms[0]) / 1000.0
        self.wrap_period_s = float(self.num_frames) * float(self.config.time_step_s)
        self.load_points = np.asarray(self.config.load_points, dtype=np.float64)
        self.load_point_norms = np.linalg.norm(self.load_points, axis=1)
        self.surface_area = 4.0 * np.pi * (self.config.radius ** 2)
        self.torque_coeff = 0.125 * self.config.radius * self.config.kappa * self.surface_area
        self._jpm_pos = np.asarray(self.config.jpm_pos, dtype=np.float64)
        self._r_jpm = _rpy_to_rot(self.config.jpm_att_rad)
        self._grid_min = self.xyz.min(axis=0)
        self._grid_max = self.xyz.max(axis=0)

        self._reg_shape: tuple[int, int, int] | None = None
        self._reg_step: np.ndarray | None = None
        self._reg_node_idx: np.ndarray | None = None
        self._reg_node_w: np.ndarray | None = None
        if self.config.mode == "trilinear":
            self._build_regular_grid_index()

    def _build_regular_grid_index(self) -> None:
        """Precompute inverse-distance weights from JPM cloud to a 3D regular grid.

        Enables O(1) trilinear lookup per query while keeping memory negligible
        (stores 4 nearest cloud indices/weights per regular-grid node instead of
        duplicating 601 velocity frames).
        """
        res = max(float(self.config.trilinear_grid_res_m), 0.05)
        span = self._grid_max - self._grid_min
        nx = max(2, int(np.ceil(span[0] / res)) + 1)
        ny = max(2, int(np.ceil(span[1] / res)) + 1)
        nz = max(2, int(np.ceil(span[2] / res)) + 1)
        xs = np.linspace(self._grid_min[0], self._grid_max[0], nx)
        ys = np.linspace(self._grid_min[1], self._grid_max[1], ny)
        zs = np.linspace(self._grid_min[2], self._grid_max[2], nz)
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        nodes = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)

        # 4-NN IDW weights computed once at initialization
        k = min(4, self.num_points)
        diff = nodes[:, None, :] - self.xyz[None, :, :]
        dist_sq = np.einsum("ijk,ijk->ij", diff, diff)
        idx = np.argpartition(dist_sq, kth=k - 1, axis=1)[:, :k]
        d2 = np.take_along_axis(dist_sq, idx, axis=1)
        d = np.sqrt(np.maximum(d2, 0.0))
        exact = d[:, 0] < EPS
        w = 1.0 / np.maximum(d, 1e-6)
        w /= np.sum(w, axis=1, keepdims=True)
        if np.any(exact):
            w[exact] = 0.0
            w[exact, 0] = 1.0

        self._reg_shape = (nx, ny, nz)
        self._reg_step = np.array(
            [
                (self._grid_max[0] - self._grid_min[0]) / float(nx - 1),
                (self._grid_max[1] - self._grid_min[1]) / float(ny - 1),
                (self._grid_max[2] - self._grid_min[2]) / float(nz - 1),
            ],
            dtype=np.float64,
        )
        self._reg_node_idx = idx.reshape(nx, ny, nz, k)
        self._reg_node_w = w.reshape(nx, ny, nz, k)

    def world_to_jpm_pos(
        self,
        pos_world: np.ndarray,
        *,
        iss_cg: np.ndarray | None = None,
        iss_quat: np.ndarray | None = None,
    ) -> np.ndarray:
        """Transform World position [m] to JPM reference frame (coordinate_transform.cpp:188-195)."""
        p_w = np.asarray(pos_world, dtype=np.float64).reshape(3)
        cg = np.zeros(3, dtype=np.float64) if iss_cg is None else np.asarray(iss_cg, dtype=np.float64).reshape(3)
        lvlh_pos = p_w - cg
        if iss_quat is not None:
            r_iss = _quat_to_rot_xyzw(iss_quat)
            iss_body_pos = r_iss.T @ lvlh_pos
        else:
            iss_body_pos = lvlh_pos
        return self._r_jpm.T @ (iss_body_pos - (self._jpm_pos - cg))

    def world_to_jpm_vel(
        self,
        pos_world: np.ndarray,
        vel_world: np.ndarray,
        *,
        iss_cg: np.ndarray | None = None,
        iss_quat: np.ndarray | None = None,
        iss_omega: np.ndarray | None = None,
    ) -> np.ndarray:
        """Transform World velocity [m/s] to JPM/DS frame (coordinate_transform.cpp:199-210)."""
        p_w = np.asarray(pos_world, dtype=np.float64).reshape(3)
        v_w = np.asarray(vel_world, dtype=np.float64).reshape(3)
        cg = np.zeros(3, dtype=np.float64) if iss_cg is None else np.asarray(iss_cg, dtype=np.float64).reshape(3)
        lvlh_pos = p_w - cg
        if iss_quat is not None:
            r_iss = _quat_to_rot_xyzw(iss_quat)
            iss_body_pos = r_iss.T @ lvlh_pos
            iss_body_vel = r_iss.T @ v_w
        else:
            iss_body_pos = lvlh_pos
            iss_body_vel = v_w
        if iss_omega is not None:
            w_iss = np.asarray(iss_omega, dtype=np.float64).reshape(3)
            iss_body_vel = iss_body_vel - np.cross(w_iss, iss_body_pos)
        return self._r_jpm.T @ iss_body_vel

    def jpm_to_world_vec(
        self,
        vec_jpm: np.ndarray,
        *,
        iss_quat: np.ndarray | None = None,
    ) -> np.ndarray:
        """Rotate a free vector from JPM/DS frame back to World frame."""
        v = self._r_jpm @ np.asarray(vec_jpm, dtype=np.float64).reshape(3)
        if iss_quat is not None:
            v = _quat_to_rot_xyzw(iss_quat) @ v
        return v

    def _resolve_time(self, sim_t: float) -> tuple[int, int, float]:
        """Map simulation time [s] to ``(frame_now, frame_next, alpha)``."""
        t = float(sim_t)
        if not np.isfinite(t):
            raise ValueError(f"sim_t must be finite, got {sim_t}")
        if self.config.loop_mode == "wrap":
            period = self.wrap_period_s
            t = (t % period) if period > 0.0 else 0.0
        else:
            if t < 0.0:
                t = 0.0
            elif t > self.duration_s:
                t = self.duration_s

        step_ms = int(t * 1000.0)
        ts_step = int(round(self.config.time_step_s * 1000.0))
        frame_now = step_ms // ts_step
        if frame_now >= self.num_frames:
            frame_now = self.num_frames - 1
        elif frame_now < 0:
            frame_now = 0

        if self.config.loop_mode == "wrap":
            frame_next = (frame_now + 1) % self.num_frames
        else:
            frame_next = min(frame_now + 1, self.num_frames - 1)

        t_now = float(self.timestamps_ms[frame_now]) / 1000.0
        alpha = (t - t_now) / self.config.time_step_s
        if alpha < 0.0:
            alpha = 0.0
        elif alpha > 1.0:
            alpha = 1.0
        if frame_now == frame_next:
            alpha = 0.0
        return frame_now, frame_next, alpha

    def _select_octant_indices(self, point: np.ndarray) -> np.ndarray | None:
        """Select closest point per octant matching ``airflow.cpp`` ``selectVertex``.

        Returns an array of 8 indices into ``self.xyz``, or ``None`` if any
        octant is empty within the ``k_neighbors`` nearest candidates.
        """
        diff = point - self.xyz  # px - vx, py - vy, pz - vz
        dist_sq = np.einsum("ij,ij->i", diff, diff)

        k = min(int(self.config.k_neighbors), self.num_points)
        cand_idx = np.argsort(dist_sq, kind="mergesort")[:k]

        cand_diff = diff[cand_idx]
        octants = (
            ((cand_diff[:, 2] < 0.0).astype(np.int32) << 2)
            | ((cand_diff[:, 1] < 0.0).astype(np.int32) << 1)
            | (cand_diff[:, 0] < 0.0).astype(np.int32)
        )

        selected = np.full(8, -1, dtype=np.int64)
        found = 0
        for i in range(k):
            o = int(octants[i])
            if selected[o] < 0:
                selected[o] = int(cand_idx[i])
                found += 1
                if found == 8:
                    return selected
        return None

    def _sample_regular_grid_at_frame(self, point: np.ndarray, frame_idx: int) -> np.ndarray:
        """O(1) trilinear interpolation over the precomputed 3D regular grid."""
        assert self._reg_shape is not None and self._reg_step is not None
        assert self._reg_node_idx is not None and self._reg_node_w is not None
        nx, ny, nz = self._reg_shape
        u = (point - self._grid_min) / self._reg_step
        if not self.config.trilinear_clamp_oob:
            if (
                u[0] < 0.0 or u[0] > float(nx - 1)
                or u[1] < 0.0 or u[1] > float(ny - 1)
                or u[2] < 0.0 or u[2] > float(nz - 1)
            ):
                return np.zeros(3, dtype=np.float64)
        ux = float(np.clip(u[0], 0.0, float(nx - 1)))
        uy = float(np.clip(u[1], 0.0, float(ny - 1)))
        uz = float(np.clip(u[2], 0.0, float(nz - 1)))
        ix = min(int(np.floor(ux)), nx - 2)
        iy = min(int(np.floor(uy)), ny - 2)
        iz = min(int(np.floor(uz)), nz - 2)
        tx, ty, tz = ux - ix, uy - iy, uz - iz

        vel_frame = self.vel[frame_idx]

        def _node_v(i: int, j: int, k: int) -> np.ndarray:
            ids = self._reg_node_idx[i, j, k]
            ws = self._reg_node_w[i, j, k]
            return np.asarray(ws @ vel_frame[ids].astype(np.float64), dtype=np.float64)

        c00 = (1.0 - tx) * _node_v(ix, iy, iz) + tx * _node_v(ix + 1, iy, iz)
        c10 = (1.0 - tx) * _node_v(ix, iy + 1, iz) + tx * _node_v(ix + 1, iy + 1, iz)
        c01 = (1.0 - tx) * _node_v(ix, iy, iz + 1) + tx * _node_v(ix + 1, iy, iz + 1)
        c11 = (1.0 - tx) * _node_v(ix, iy + 1, iz + 1) + tx * _node_v(ix + 1, iy + 1, iz + 1)
        c0 = (1.0 - ty) * c00 + ty * c10
        c1 = (1.0 - ty) * c01 + ty * c11
        return (1.0 - tz) * c0 + tz * c1

    def _sample_jpm_wind(self, point_jpm: np.ndarray, sim_t: float) -> np.ndarray:
        frame_now, frame_next, alpha = self._resolve_time(sim_t)
        if self.config.mode == "trilinear":
            wind_now = self._sample_regular_grid_at_frame(point_jpm, frame_now)
            if alpha == 0.0 or frame_next == frame_now:
                return wind_now
            wind_next = self._sample_regular_grid_at_frame(point_jpm, frame_next)
            return (1.0 - alpha) * wind_now + alpha * wind_next

        selected_idx = self._select_octant_indices(point_jpm)
        if selected_idx is None:
            return np.zeros(3, dtype=np.float64)
        verts = self.xyz[selected_idx]
        vels_now = self.vel[frame_now, selected_idx].astype(np.float64)
        wind_now = _non_axis_aligned_trilinear(verts, vels_now, point_jpm)
        if alpha == 0.0 or frame_next == frame_now:
            return wind_now
        vels_next = self.vel[frame_next, selected_idx].astype(np.float64)
        wind_next = _non_axis_aligned_trilinear(verts, vels_next, point_jpm)
        return (1.0 - alpha) * wind_now + alpha * wind_next

    def sample_wind(
        self,
        pos: np.ndarray,
        sim_t: float,
        *,
        iss_cg: np.ndarray | None = None,
        iss_quat: np.ndarray | None = None,
    ) -> np.ndarray:
        """Sample JPM wind velocity ``[m/s]``.

        When ``config.use_jpm_transform`` is ``True``, ``pos`` is interpreted in
        World frame, transformed to JPM frame, and the returned wind vector is
        rotated back to World frame. When ``False``, ``pos`` and wind are in JPM frame.
        """
        arr = np.asarray(pos, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"pos must be finite, got {pos}")
        if self.config.use_jpm_transform:
            point_jpm = self.world_to_jpm_pos(arr, iss_cg=iss_cg, iss_quat=iss_quat)
            wind_jpm = self._sample_jpm_wind(point_jpm, sim_t)
            return self.jpm_to_world_vec(wind_jpm, iss_quat=iss_quat)
        return self._sample_jpm_wind(arr, sim_t)

    def lookup_drag_magnitude(self, speed: float) -> float:
        """Linearly interpolate drag force [N] from ``force_table`` with endpoint clamping."""
        s = float(speed)
        if not np.isfinite(s):
            raise ValueError(f"speed must be finite, got {speed}")
        if s <= 0.0:
            return 0.0
        return float(
            np.interp(
                s,
                self.force_table_v,
                self.force_table_f,
                left=float(self.force_table_f[0]),
                right=float(self.force_table_f[-1]),
            )
        )

    def compute_wrench(
        self,
        pos_world: np.ndarray,
        vel_world: np.ndarray,
        sim_t: float,
        rng: np.random.Generator | None = None,
        *,
        iss_cg: np.ndarray | None = None,
        iss_quat: np.ndarray | None = None,
        iss_omega: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute aerodynamic ``(force_world, torque_world)`` in [N] and [N·m].

        Matches ``airflow.cpp:256-310, 590-662``.
        """
        pos = np.asarray(pos_world, dtype=np.float64).reshape(3)
        vel = np.asarray(vel_world, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(pos)) or not np.all(np.isfinite(vel)):
            raise ValueError("pos_world and vel_world must be finite")

        if self.config.use_jpm_transform:
            pos_jpm = self.world_to_jpm_pos(pos, iss_cg=iss_cg, iss_quat=iss_quat)
            vel_jpm = self.world_to_jpm_vel(pos, vel, iss_cg=iss_cg, iss_quat=iss_quat, iss_omega=iss_omega)
        else:
            pos_jpm = pos
            vel_jpm = vel

        # Translational drag force (computed in JPM frame)
        wind_jpm = self._sample_jpm_wind(pos_jpm, sim_t)
        rel_vel = vel_jpm - wind_jpm
        rel_norm = float(np.linalg.norm(rel_vel))
        if rel_norm < EPS:
            force_jpm = np.zeros(3, dtype=np.float64)
        else:
            drag_mag = self.lookup_drag_magnitude(rel_norm)
            force_jpm = -drag_mag * (rel_vel / rel_norm)

        # Rotational aerodynamic torque over 6 surface load points (JPM frame)
        t_accum = np.zeros(3, dtype=np.float64)
        for i in range(self.load_points.shape[0]):
            arm = self.load_points[i]
            arm_norm = float(self.load_point_norms[i])
            if arm_norm < EPS:
                continue
            wind_lp = self._sample_jpm_wind(pos_jpm + arm, sim_t)
            rel_vel_lp = wind_lp - vel_jpm
            t_accum += np.cross(arm, rel_vel_lp) / arm_norm
        torque_jpm = self.torque_coeff * t_accum

        # Multiplicative Gaussian noise
        if self.config.noise_enabled:
            gen = rng if rng is not None else np.random.default_rng(0)
            if self.config.force_stddev > 0.0:
                force_jpm = force_jpm * (
                    1.0 + self.config.force_stddev * gen.standard_normal(3)
                )
            if self.config.torque_stddev > 0.0:
                torque_jpm = torque_jpm * (
                    1.0 + self.config.torque_stddev * gen.standard_normal(3)
                )

        if self.config.use_jpm_transform:
            return (
                self.jpm_to_world_vec(force_jpm, iss_quat=iss_quat),
                self.jpm_to_world_vec(torque_jpm, iss_quat=iss_quat),
            )
        return force_jpm, torque_jpm
