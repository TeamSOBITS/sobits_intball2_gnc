"""Immutable obstacle snapshot, reset result, reobservation config, and TTL lease types."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

import numpy as np

if TYPE_CHECKING:
    from sobits_intball2_gnc.guidance.search.obstacle_map import ObstacleMap
    from sobits_intball2_gnc.guidance.search.static_esdf_map import StaticEsdfMap


def _as_readonly_array(arr, dtype=float, shape=None) -> np.ndarray:
    """Return a contiguous read-only copy (or view if already immutable & matching)."""
    out = np.asarray(arr, dtype=dtype)
    if shape is not None:
        out = out.reshape(shape)
    if out.flags.writeable or not out.flags.c_contiguous or out.base is not None:
        out = np.array(out, dtype=dtype, copy=True, order="C")
        out.setflags(write=False)
    return out



@dataclass(frozen=True)
class ObstacleSnapshot:
    """Immutable, thread-safe snapshot of static + depth obstacle state.

    Keeps ``static_points`` and ``depth_points`` cleanly separated and read-only
    so worker threads (e.g., 10 Hz sampling MPC or corridor-based MPC) can read
    consistent geometry without locking against depth callbacks.
    """

    version: int
    static_points: np.ndarray
    depth_points: np.ndarray
    static_esdf: Optional[StaticEsdfMap]
    depth_stamp: Optional[float]
    depth_point_count: int
    static_point_count: int
    inflation: float
    bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None
    depth_source_masks: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        static_ro = _as_readonly_array(self.static_points, dtype=np.float64, shape=(-1, 3))
        depth_ro = _as_readonly_array(self.depth_points, dtype=np.float64, shape=(-1, 3))
        object.__setattr__(self, "static_points", static_ro)
        object.__setattr__(self, "depth_points", depth_ro)
        object.__setattr__(self, "static_point_count", int(len(static_ro)))
        object.__setattr__(self, "depth_point_count", int(len(depth_ro)))
        object.__setattr__(self, "version", int(self.version))
        object.__setattr__(self, "inflation", float(self.inflation))
        if self.bounds is not None:
            lo = _as_readonly_array(self.bounds[0], dtype=np.float64, shape=(3,))
            hi = _as_readonly_array(self.bounds[1], dtype=np.float64, shape=(3,))
            object.__setattr__(self, "bounds", (lo, hi))
        if self.depth_source_masks is not None:
            masks_ro = _as_readonly_array(self.depth_source_masks, dtype=np.uint8, shape=(-1,))
            object.__setattr__(self, "depth_source_masks", masks_ro)

    def depth_occupied_cells(self) -> np.ndarray:
        """Return read-only ``(M, 3)`` depth-occupied cell centers."""
        return self.depth_points

    def depth_occupied_cells_with_source_masks(self) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Return ``(depth_points, depth_source_masks)``."""
        return self.depth_points, self.depth_source_masks


@dataclass(frozen=True)
class DepthLayerResetResult:
    """Structured result returned by :meth:`ObstacleMap.reset_depth_layer`."""

    clear_epoch: int
    obs_seq: int
    cleared_cells: int
    cleared_sources: int
    cleared_auxiliary_invalidated: int
    snapshot_version: int
    reason: str = ""
    uses_depth: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "clear_epoch": int(self.clear_epoch),
            "obs_seq": int(self.obs_seq),
            "cleared_cells": int(self.cleared_cells),
            "cleared_sources": int(self.cleared_sources),
            "cleared_auxiliary_invalidated": int(self.cleared_auxiliary_invalidated),
            "snapshot_version": int(self.snapshot_version),
            "reason": str(self.reason),
            "uses_depth": bool(self.uses_depth),
        }


@dataclass(frozen=True)
class ReobservationWaitConfig:
    """Configuration for post-reset fresh-observation gating (default OFF)."""

    enabled: bool = False
    min_obs_delta: int = 1
    require_valid_depth: bool = False

    def __post_init__(self) -> None:
        if int(self.min_obs_delta) < 1:
            raise ValueError(
                f"min_obs_delta must be >= 1, got {self.min_obs_delta!r}"
            )
        object.__setattr__(self, "enabled", bool(self.enabled))
        object.__setattr__(self, "min_obs_delta", int(self.min_obs_delta))
        object.__setattr__(self, "require_valid_depth", bool(self.require_valid_depth))


_DIRECT_LEASE_TOKEN = object()


class TtlLease:
    """Owner-scoped depth-TTL hold lease handle for :class:`ObstacleMap`.

    Guarantees idempotent ``acquire()`` / ``release()`` for a single handle
    using the owning :class:`ObstacleMap`'s locked lease state as the single
    source of truth, without clobbering other owners or sibling handles.
    """

    def __init__(
        self,
        obstacle_map: "ObstacleMap",
        owner: str,
        *,
        now_s=None,
        refresh_timestamps: bool = True,
    ) -> None:
        self._map = obstacle_map
        self.owner = str(owner or "default")
        self._now_s = now_s
        self._refresh_timestamps = bool(refresh_timestamps)
        self._token = object()

    @property
    def active(self) -> bool:
        return bool(self._map.has_depth_ttl_lease(self.owner, _token=self._token))

    def acquire(self) -> bool:
        return bool(
            self._map.acquire_depth_ttl_lease(
                self.owner, now_s=self._now_s, _token=self._token
            )
        )

    def release(self, *, refresh_timestamps: Optional[bool] = None) -> bool:
        eff_refresh = (
            self._refresh_timestamps
            if refresh_timestamps is None
            else bool(refresh_timestamps)
        )
        return bool(
            self._map.release_depth_ttl_lease(
                self.owner, refresh_timestamps=eff_refresh, _token=self._token
            )
        )

    def __enter__(self) -> "TtlLease":
        self.acquire()
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.release()

