"""Virtual depth perception and 3D occupancy map backed by sobits_intball2_gnc_cpp."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np

import sobits_intball2_gnc_cpp as cpp

from eval.headless.core.esdf import JemEsdf
from eval.headless.core.human_mesh import HumanObstacle
from eval.headless.core.defaults import GncDefaults


@dataclass
class OccupancySnapshot:
    """Obstacle snapshot passed to upstream local planners."""

    timestamp: float
    static_points: np.ndarray
    depth_points: np.ndarray
    grid: cpp.OccupancyGrid
    bounds: tuple[np.ndarray, np.ndarray]

    @property
    def points(self) -> np.ndarray:
        if self.static_points.size == 0:
            return self.depth_points
        if self.depth_points.size == 0:
            return self.static_points
        return np.vstack([self.static_points, self.depth_points])


class MeshPerceptionState:
    """Simulates main-camera depth rendering and log-odds occupancy fusion.

    Uses ``"camera"`` perception mode (nominal/realistic): 10 Hz virtual depth camera
    integrated into the C++ log-odds OccupancyGrid.
    """

    def __init__(
        self,
        ssot: GncDefaults,
        esdf: JemEsdf,
        obstacles: Iterable[HumanObstacle],
        *,
        perception_mode: str = "camera",
        depth_noise_std_m: float = 0.0,
        seed: int = 0,
        eager_esdf: bool = False,
        static_inflation: float | None = None,
        depth_inflation: float | None = None,
        wall_gate_config: dict[str, Any] | None = None,
        depth_ttl_s: float = 0.0,
        depth_max_range_m: float | None = None,
        init_unknown: bool = False,
        enabled_cameras: Sequence[str] | None = None,
        render_threads: int = 1,
    ) -> None:
        self.ssot = ssot
        self.esdf = esdf
        self.obstacles = list(obstacles)
        self.perception_mode = str(perception_mode)
        self.depth_noise_std_m = float(depth_noise_std_m)
        self._rng = np.random.default_rng(int(seed))
        self.enabled_cameras: tuple[str, ...] = (
            tuple(enabled_cameras)
            if enabled_cameras is not None
            else tuple(ssot.enabled_cameras)
        )
        self.render_threads = max(1, int(render_threads))

        cam = ssot.cameras[self.enabled_cameras[0]] if self.enabled_cameras else ssot.main_camera
        dm = ssot.depth_map
        self.rate_hz = cam.rate_hz
        self.period_s = 1.0 / max(self.rate_hz, 1e-6)
        self.min_range_m = cam.min_range_m
        self.max_range_m = (
            float(depth_max_range_m) if depth_max_range_m is not None else cam.max_range_m
        )
        self.depth_ttl_s = float(depth_ttl_s)
        self.init_unknown = bool(init_unknown)
        self.width = cam.ds_width
        self.height = cam.ds_height
        self.fx = 0.5 * self.width / float(np.tan(0.5 * cam.horizontal_fov_rad))
        self.fy = self.fx
        self.cx = 0.5 * self.width
        self.cy = 0.5 * self.height
        self.mesh_resolution_m = float(
            ssot.raw_virtual_camera.get("mesh_resolution", 0.02)
        )

        self.static_points = esdf.surface_points(max_dist_m=0.05, stride=2)
        self.bounds = (esdf.bounds_min.copy(), esdf.bounds_max.copy())

        self.eager_esdf = bool(eager_esdf)
        self.static_inflation = float(static_inflation) if static_inflation is not None else None
        self.depth_inflation = float(depth_inflation) if depth_inflation is not None else None
        self.wall_gate_config = dict(wall_gate_config) if wall_gate_config is not None else None

        if self.static_inflation is None and self.depth_inflation is None:
            self.grid = cpp.OccupancyGrid(dm.resolution_m, dm.inflation_m)
        else:
            self.grid = cpp.OccupancyGrid(
                dm.resolution_m,
                dm.inflation_m,
                static_inflation=self.static_inflation,
                depth_inflation=self.depth_inflation,
            )
        if self.static_points.shape[0] > 0:
            self.grid.add_points(self.static_points.reshape(-1).tolist())
        self.grid.enable_depth_layer(
            self.bounds[0].tolist(),
            self.bounds[1].tolist(),
            dm.p_hit,
            dm.p_miss,
            dm.p_min,
            dm.p_max,
            dm.p_occ,
            self.min_range_m,
            self.max_range_m,
            1,
            init_unknown=self.init_unknown,
            depth_ttl_s=self.depth_ttl_s,
            depth_max_range_m=self.max_range_m,
        )
        if self.wall_gate_config is not None and bool(self.wall_gate_config.get("enabled", False)):
            interior_mask = None
            if hasattr(cpp, "build_interior_mask"):
                from sobits_intball2_gnc.guidance.search.static_esdf_map import DEFAULT_JEM_INTERIOR_SEED
                interior_mask = cpp.build_interior_mask(
                    esdf.grid,
                    esdf.origin.tolist(),
                    esdf.res,
                    list(DEFAULT_JEM_INTERIOR_SEED),
                )
            self.grid.set_wall_gate_esdf(
                esdf.grid,
                esdf.origin.tolist(),
                esdf.res,
                interior_mask,
            )
            self.grid.set_wall_gate_config(
                enabled=True,
                tol_hard_m=float(self.wall_gate_config.get("tol_hard_m", 0.12)),
                tol_soft_m=float(self.wall_gate_config.get("tol_soft_m", 0.20)),
                keep_cell_m=float(self.wall_gate_config.get("keep_cell_m", 0.15)),
            )

        self._renderer = cpp.DepthRenderer()
        if self.static_points.shape[0] > 0:
            self._renderer.set_static(
                self.static_points.reshape(-1).tolist(),
                max(dm.resolution_m, 0.05),
            )
        self._shape_ids: list[int] = []
        for obs in self.obstacles:
            pts = obs.base_vertices
            if pts.shape[0] > 4000:
                stride = max(1, pts.shape[0] // 4000)
                pts = pts[::stride]
            sid = self._renderer.add_shape(
                pts.reshape(-1).tolist(), max(self.mesh_resolution_m, 0.06)
            )
            self._shape_ids.append(int(sid))

        self._last_update_t = -1e9
        self._cached_depth_points = np.zeros((0, 3), dtype=np.float64)

    def _integrate_camera(self, pos: np.ndarray, quat: np.ndarray, t: float) -> np.ndarray:
        r_wb = _quat_to_rot(quat)
        pos_arr = np.asarray(pos, dtype=np.float64)
        eye3 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        instances = [
            (sid, eye3, obs.center_at(t, robot_pos=pos_arr).tolist())
            for sid, obs in zip(self._shape_ids, self.obstacles)
        ]
        for name in self.enabled_cameras:
            cam = self.ssot.cameras[name]
            width = cam.ds_width
            height = cam.ds_height
            fx = 0.5 * width / float(np.tan(0.5 * cam.horizontal_fov_rad))
            fy = fx
            cx = 0.5 * width
            cy = 0.5 * height
            r_world_link = r_wb @ cam.R_body_link
            cam_pos = pos_arr + r_wb @ cam.mount_translation_body_m
            # Camera optical frame in world: Z_opt = +X_link, X_opt = -Y_link, Y_opt = -Z_link
            r_wc = np.column_stack(
                [-r_world_link[:, 1], -r_world_link[:, 2], r_world_link[:, 0]]
            ).astype(np.float64)
            depth = np.asarray(
                self._renderer.render(
                    cam_pos.tolist(),
                    r_wc.reshape(-1).tolist(),
                    fx,
                    fy,
                    cx,
                    cy,
                    width,
                    height,
                    instances,
                    [],
                    cam.max_range_m,
                    self.render_threads,
                ),
                dtype=np.float32,
            )
            if self.depth_noise_std_m > 0.0:
                valid = (
                    np.isfinite(depth)
                    & (depth >= cam.min_range_m)
                    & (depth <= cam.max_range_m)
                )
                if np.any(valid):
                    noise = self._rng.normal(
                        0.0, self.depth_noise_std_m, size=int(np.sum(valid))
                    )
                    depth[valid] = np.clip(
                        depth[valid] + noise.astype(np.float32),
                        cam.min_range_m,
                        cam.max_range_m,
                    )
            try:
                self.grid.integrate_depth(
                    depth,
                    fx,
                    fy,
                    cx,
                    cy,
                    r_wc,
                    cam_pos.tolist(),
                    stamp_s=float(t),
                    source_id=cam.source_id,
                )
            except TypeError:
                try:
                    self.grid.integrate_depth(
                        depth,
                        fx,
                        fy,
                        cx,
                        cy,
                        r_wc,
                        cam_pos.tolist(),
                        stamp_s=float(t),
                    )
                except TypeError:
                    self.grid.integrate_depth(
                        depth,
                        fx,
                        fy,
                        cx,
                        cy,
                        r_wc,
                        cam_pos.tolist(),
                    )
        occ = np.asarray(self.grid.depth_occupied_cells(), dtype=np.float64)
        return occ.reshape(-1, 3) if occ.size > 0 else np.zeros((0, 3), dtype=np.float64)

    def update(self, t: float, pos: np.ndarray, quat: np.ndarray) -> OccupancySnapshot:
        """Update occupancy state (throttled to camera rate_hz in camera mode)."""
        # Advance dynamic obstacle motion triggers at full loop rate so distance
        # triggers latch accurately at every simulation step.
        has_dynamic = False
        for obs in self.obstacles:
            if obs.motion is not None:
                has_dynamic = True
                obs.center_at(t, robot_pos=pos)

        if t - self._last_update_t >= self.period_s - 1e-6 or self._last_update_t < 0:
            self._cached_depth_points = self._integrate_camera(pos, quat, t)
            self._last_update_t = t

        return OccupancySnapshot(
            timestamp=float(t),
            static_points=self.static_points,
            depth_points=self._cached_depth_points,
            grid=self.grid,
            bounds=self.bounds,
        )


def _quat_to_rot(q: np.ndarray) -> np.ndarray:
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )
