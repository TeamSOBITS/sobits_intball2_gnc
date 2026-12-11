#!/usr/bin/env python3
"""Lightweight dynamic obstacle cluster tracker from depth point clouds (ROS-agnostic).

Tracks 3D clusters directly from depth-occupied cell centers (or explicit box
inputs when provided) to estimate cluster velocities and position uncertainty
for spatio-temporal corridor inflation and visibility-aware yaw planning.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class TrackedCluster:
    track_id: int
    pos: np.ndarray
    vel: np.ndarray
    radius: float
    cov_pos: np.ndarray = field(default_factory=lambda: np.eye(3) * 0.0025)
    age: int = 1
    last_time: float = 0.0


class DynamicCloudTracker:
    """Cluster depth points and estimate cluster velocity and position uncertainty."""

    def __init__(
        self,
        cluster_cell_m: float = 0.25,
        min_cluster_pts: int = 3,
        max_assoc_dist_m: float = 0.60,
        vel_ema_alpha: float = 0.50,
        v_max_est_mps: float = 1.50,
        max_uncertainty_m: float = 0.10,
        max_clusters: int = 12,
    ) -> None:
        self.cluster_cell_m = float(cluster_cell_m)
        self.min_cluster_pts = int(min_cluster_pts)
        self.max_assoc_dist_m = float(max_assoc_dist_m)
        self.vel_ema_alpha = float(vel_ema_alpha)
        self.v_max_est_mps = float(v_max_est_mps)
        self.max_uncertainty_m = float(max_uncertainty_m)
        self.max_clusters = int(max_clusters)
        self._tracks: list[TrackedCluster] = []
        self._next_id: int = 1
        self._last_time: float | None = None

    @property
    def tracks(self) -> list[TrackedCluster]:
        return list(self._tracks)

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1
        self._last_time = None

    def _cluster_points(self, pts: np.ndarray) -> list[tuple[np.ndarray, float, np.ndarray]]:
        """Grid-based 26-connected-component clustering of 3D depth points."""
        if len(pts) == 0:
            return []
        cell = max(self.cluster_cell_m, 1e-3)
        keys = np.floor(pts / cell).astype(np.int64)
        cell_map: dict[tuple[int, int, int], list[int]] = {}
        for idx, k in enumerate(keys):
            tk = (int(k[0]), int(k[1]), int(k[2]))
            cell_map.setdefault(tk, []).append(idx)

        visited: set[tuple[int, int, int]] = set()
        clusters: list[tuple[int, np.ndarray, float, np.ndarray]] = []

        for start_cell in cell_map:
            if start_cell in visited:
                continue
            queue = [start_cell]
            visited.add(start_cell)
            pt_indices: list[int] = []
            while queue:
                cx, cy, cz = queue.pop()
                pt_indices.extend(cell_map[(cx, cy, cz)])
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for dz in (-1, 0, 1):
                            if dx == 0 and dy == 0 and dz == 0:
                                continue
                            nb = (cx + dx, cy + dy, cz + dz)
                            if nb in cell_map and nb not in visited:
                                visited.add(nb)
                                queue.append(nb)
            if len(pt_indices) < self.min_cluster_pts:
                continue
            c_pts = pts[pt_indices]
            centroid = np.mean(c_pts, axis=0)
            diffs = c_pts - centroid[None, :]
            radius = float(np.max(np.linalg.norm(diffs, axis=1)))
            if len(c_pts) >= 4:
                cov = np.cov(diffs.T)
                if cov.shape != (3, 3):
                    cov = np.eye(3) * 0.0025
            else:
                cov = np.eye(3) * 0.0025
            clusters.append((len(pt_indices), centroid, radius, cov))

        clusters.sort(key=lambda item: item[0], reverse=True)
        return [(c[1], c[2], c[3]) for c in clusters[: self.max_clusters]]

    def update(self, depth_points: np.ndarray, t_now: float | None = None) -> list[TrackedCluster]:
        """Update tracked dynamic clusters from depth_points (N, 3)."""
        pts = np.asarray(depth_points, dtype=float).reshape(-1, 3)
        if len(pts) > 0:
            pts = pts[np.all(np.isfinite(pts), axis=1)]
        if t_now is None:
            t_cur = 0.0 if self._last_time is None else self._last_time + 1.0
        else:
            t_cur = float(t_now)
            if self._last_time is not None and t_cur <= self._last_time + 1e-9:
                # Duplicate timestamp (e.g., retry on the same snapshot):
                # keep existing velocity estimates instead of decaying them.
                return list(self._tracks)
        dt = 1.0 if self._last_time is None else max(t_cur - self._last_time, 1e-3)
        self._last_time = t_cur

        detections = self._cluster_points(pts)
        if not detections:
            self._tracks = []
            return []

        used_prev: set[int] = set()
        new_tracks: list[TrackedCluster] = []

        for centroid, radius, cov in detections:
            best_i = -1
            best_dist = self.max_assoc_dist_m
            for i, tr in enumerate(self._tracks):
                if i in used_prev:
                    continue
                pred = tr.pos + tr.vel * dt
                d = float(np.linalg.norm(centroid - pred))
                d_raw = float(np.linalg.norm(centroid - tr.pos))
                dist = min(d, d_raw)
                if dist < best_dist:
                    best_dist = dist
                    best_i = i

            if best_i >= 0:
                used_prev.add(best_i)
                prev = self._tracks[best_i]
                raw_vel = (centroid - prev.pos) / dt
                v_norm = float(np.linalg.norm(raw_vel))
                if v_norm > self.v_max_est_mps:
                    raw_vel = raw_vel * (self.v_max_est_mps / v_norm)
                vel = self.vel_ema_alpha * raw_vel + (1.0 - self.vel_ema_alpha) * prev.vel
                # Treat sub-millimeter voxel jitter as stationary.
                if float(np.linalg.norm(vel)) < 0.005:
                    vel = np.zeros(3, dtype=float)
                innov = float(np.linalg.norm(raw_vel - prev.vel))
                sigma2 = min(self.max_uncertainty_m ** 2, 0.0004 + 0.05 * innov * innov)
                cov_pos = 0.5 * cov + np.eye(3) * sigma2
                new_tracks.append(
                    TrackedCluster(
                        track_id=prev.track_id,
                        pos=centroid,
                        vel=vel,
                        radius=radius,
                        cov_pos=cov_pos,
                        age=prev.age + 1,
                        last_time=t_cur,
                    )
                )
            else:
                new_tracks.append(
                    TrackedCluster(
                        track_id=self._next_id,
                        pos=centroid,
                        vel=np.zeros(3, dtype=float),
                        radius=radius,
                        cov_pos=cov + np.eye(3) * 0.001,
                        age=1,
                        last_time=t_cur,
                    )
                )
                self._next_id += 1

        self._tracks = new_tracks
        return list(self._tracks)

    def update_from_boxes(
        self, boxes: list[dict[str, Any]], t_now: float | None = None
    ) -> list[TrackedCluster]:
        """Update tracker from box obstacle dicts (optional explicit velocity)."""
        if t_now is None:
            t_cur = 0.0 if self._last_time is None else self._last_time + 1.0
        else:
            t_cur = float(t_now)
        self._last_time = t_cur
        new_tracks: list[TrackedCluster] = []
        for idx, ob in enumerate(boxes):
            center = np.asarray(ob["center"], dtype=float)
            half = np.asarray(ob.get("half", [0.15, 0.15, 0.15]), dtype=float)
            vel = np.asarray(ob.get("vel", [0.0, 0.0, 0.0]), dtype=float)
            radius = float(np.linalg.norm(half))
            new_tracks.append(
                TrackedCluster(
                    track_id=idx + 1,
                    pos=center,
                    vel=vel,
                    radius=radius,
                    cov_pos=np.eye(3) * 0.0004,
                    age=2,
                    last_time=t_cur,
                )
            )
        self._tracks = new_tracks
        return list(self._tracks)

    def cluster_centers(self) -> np.ndarray:
        """Return (D, 3) array of tracked dynamic cluster centroids."""
        if not self._tracks:
            return np.zeros((0, 3), dtype=float)
        return np.vstack([tr.pos for tr in self._tracks]).astype(float)

    def predict_sweep_points(
        self, t_start: float, t_end: float, n_steps: int = 4
    ) -> tuple[np.ndarray, float]:
        """Return predicted dynamic obstacle sweep points over [t_start, t_end]
        and the uncertainty inflation margin (capped at max_uncertainty_m).
        """
        if not self._tracks:
            return np.zeros((0, 3), dtype=float), 0.0

        taus = np.linspace(
            max(0.0, float(t_start)),
            max(float(t_start), float(t_end)),
            max(2, int(n_steps)),
        )
        pts: list[np.ndarray] = []
        max_unc = 0.0
        axes = np.array(
            [
                [1.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, -1.0],
            ],
            dtype=float,
        )
        for tr in self._tracks:
            speed = float(np.linalg.norm(tr.vel))
            if speed < 1e-4:
                continue
            base_sigma = float(np.sqrt(max(0.0, np.trace(tr.cov_pos) / 3.0)))
            unc = min(self.max_uncertainty_m, base_sigma + 0.02 * float(t_end) * speed)
            max_unc = max(max_unc, unc)
            r_eff = min(tr.radius, 0.35)
            for tau in taus:
                c = tr.pos + tr.vel * float(tau)
                pts.append(c[None, :])
                if r_eff > 0.02:
                    pts.append(c[None, :] + r_eff * axes)

        if not pts:
            return np.zeros((0, 3), dtype=float), 0.0
        return np.vstack(pts).astype(float), float(min(self.max_uncertainty_m, max_unc))
