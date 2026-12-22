"""Obstacle map for local planners: static OctoMap points plus keyed boxes or depth.

Boxes (``/guidance/virtual_obstacles``) are keyed so they can be updated or
removed; every box change builds a fresh ``sobits_intball2_gnc_cpp.OccupancyGrid``
instead of mutating the current one, since a local solve may be reading it on
another thread with the GIL released (``plan_minco`` drops the GIL).

In depth mode the grid is built once with a log-odds depth layer over the static
map's extent and depth frames are integrated into it in place; the grid's own
reader/writer lock keeps that safe against concurrent solves.

For direct-force and corridor planners that consume static ESDF and separated
static/depth point clouds from worker threads, :class:`StaticEsdfMap` and
:class:`ObstacleSnapshot` provide immutable, read-only views with disk caching
under ``~/.cache/sobits_intball2_gnc/``.
"""
import contextlib
import threading
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from sobits_intball2_gnc.guidance.search.obstacle_types import (
    _DIRECT_LEASE_TOKEN,
    DepthLayerResetResult,
    ObstacleSnapshot,
    ReobservationWaitConfig,
    TtlLease,
)
from sobits_intball2_gnc.guidance.search.static_esdf_map import (
    DEFAULT_ESDF_CACHE_DIR,
    DEFAULT_JEM_INTERIOR_SEED,
    StaticEsdfMap,
)


class ObstacleMap:
    def __init__(
        self,
        resolution,
        inflation,
        map_file=None,
        depth_params=None,
        depth_margin=0.3,
        esdf_cache_dir=DEFAULT_ESDF_CACHE_DIR,
        eager_esdf: bool = False,
        esdf_file: Optional[str] = None,
        static_inflation: Optional[float] = None,
        depth_inflation: Optional[float] = None,
        wall_gate_config: Optional[Dict[str, object]] = None,
        sphere_inflation: bool = False,
        interior_seed: Optional[Sequence[float]] = None,
        reobservation_wait_config: Optional[ReobservationWaitConfig] = None,
    ):
        import sobits_intball2_gnc_cpp  # 遅延import: minco_trajectory.pyと同じ理由
        self._gnc_cpp = sobits_intball2_gnc_cpp
        self._resolution = float(resolution)
        self._inflation = float(inflation)
        self._static_inflation = float(static_inflation) if static_inflation is not None else None
        self._depth_inflation = float(depth_inflation) if depth_inflation is not None else None
        self._sphere_inflation = bool(sphere_inflation)
        self._wall_gate_config = dict(wall_gate_config) if wall_gate_config is not None else None
        self._eager_esdf = bool(eager_esdf)
        self._interior_seed = (
            tuple(float(v) for v in np.asarray(interior_seed, dtype=np.float64).reshape(3))
            if interior_seed is not None
            else DEFAULT_JEM_INTERIOR_SEED
        )
        self._map_file = map_file
        self._esdf_file = str(esdf_file).strip() if esdf_file else None
        self._esdf_cache_dir = esdf_cache_dir
        self._points = (sobits_intball2_gnc_cpp.load_octomap_points(map_file)[1] if map_file else [])
        self._static_array = None
        self._static_esdf: Optional[StaticEsdfMap] = None
        self._esdf_loaded = False
        self._boxes = {}
        # Lock acquisition order invariant: always _depth_write_lock -> _lock.
        self._depth_write_lock = threading.RLock()
        self._lock = threading.RLock()
        self._snapshot_version = 0
        self._clear_epoch = 0
        self._depth_obs_seq = 0
        self._valid_depth_obs_seq = 0
        self._last_clear_obs_seq = 0
        self._last_clear_valid_obs_seq = 0
        self._last_reset_reason = ""
        self._reobs_wait_config = (
            reobservation_wait_config
            if reobservation_wait_config is not None
            else ReobservationWaitConfig()
        )
        self._reobs_wait_epoch: Optional[int] = None
        self._reobs_wait_base_seq: Optional[int] = None
        self._reobs_wait_min_obs_delta: int = 0
        self._listeners = []
        self._depth_params = dict(depth_params) if depth_params is not None else None
        self._depth_source = (
            str(self._depth_params.pop("depth_source", "gt"))
            if self._depth_params is not None
            else "gt"
        )
        self.last_depth_stamp = None
        self.last_valid_depth_stamp = None
        self._depth_source_stamps: Dict[str, float] = {}
        self._depth_source_frames: Dict[str, int] = {}
        self._depth_source_configs: Dict[str, Dict[str, object]] = {}
        self._depth_source_profiles: Dict[str, str] = {"primary": self._depth_source}
        self._auxiliary_invalidated: set[str] = set()
        self._initial_unknown_sphere_cleared = False
        self._depth_ttl_leases: set[str] = set()
        self._depth_ttl_owner_tokens: Dict[str, set[object]] = {}
        self._depth_ttl_hold_cm = None
        self._depth_ttl_hold_ctl = None
        # ``() -> bool`` set by the owner in depth mode; trackers stop while it is False.
        self.sensor_fresh_fn = None

        wall_gate_enabled = bool(
            self._wall_gate_config is not None and self._wall_gate_config.get("enabled", False)
        )
        if self._eager_esdf or wall_gate_enabled:
            self._static_esdf = StaticEsdfMap.load_or_build(
                map_file=self._map_file,
                static_points=self.static_points if self.static_point_count > 0 else None,
                resolution=self._resolution,
                cache_dir=self._esdf_cache_dir,
                strict_precomputed=True,
                esdf_file=self._esdf_file,
            )
            self._esdf_loaded = True
            if self._static_esdf is not None:
                self._static_esdf.compute_interior_mask(seed_world=self._interior_seed)

        self.grid = self._build({})
        # Also the reference-route A* search box, so boxes mode needs it too.
        self.depth_bounds = None
        if self._points:
            pts = np.asarray(self._points).reshape(-1, 3)
            self.depth_bounds = (pts.min(axis=0) - depth_margin, pts.max(axis=0) + depth_margin)
        if self._depth_params is not None:
            if self.depth_bounds is None:
                raise ValueError("depth mode needs a static map to size the depth layer")
            self.grid.enable_depth_layer(list(self.depth_bounds[0]), list(self.depth_bounds[1]),
                                         **self._depth_params)
            set_profile_fn = getattr(self.grid, "set_depth_source_profile", None)
            if callable(set_profile_fn) and self._depth_source:
                set_profile_fn("primary", self._depth_source)
            if wall_gate_enabled:
                self._configure_wall_gate(self.grid)

    def _configure_wall_gate(self, grid) -> None:
        cfg = self._wall_gate_config or {}
        if self._static_esdf is not None:
            grid.set_wall_gate_esdf(
                self._static_esdf.values,
                self._static_esdf.origin.tolist(),
                self._static_esdf.resolution,
                self._static_esdf.interior_mask,
            )
        grid.set_wall_gate_config(
            enabled=bool(cfg.get("enabled", False)),
            tol_hard_m=float(cfg.get("tol_hard_m", 0.12)),
            tol_soft_m=float(cfg.get("tol_soft_m", 0.20)),
            keep_cell_m=float(cfg.get("keep_cell_m", 0.15)),
        )

    @property
    def uses_depth(self):
        return self._depth_params is not None

    @property
    def resolution(self):
        return self._resolution

    @property
    def static_point_count(self):
        return len(self._points) // 3

    @property
    def static_points(self):
        """Static map points as a read-only ``(N, 3)`` array, built once."""
        if self._static_array is None:
            with self._lock:
                if self._static_array is None:
                    arr = np.array(self._points, dtype=float, copy=True, order="C").reshape(-1, 3)
                    arr.setflags(write=False)
                    self._static_array = arr
        return self._static_array

    @property
    def static_esdf(self) -> Optional[StaticEsdfMap]:
        """Static ESDF loaded lazily (or eagerly when ``eager_esdf=True``)."""
        if not self._esdf_loaded:
            with self._lock:
                if not self._esdf_loaded:
                    self._static_esdf = StaticEsdfMap.load_or_build(
                        map_file=self._map_file,
                        static_points=self.static_points if self.static_point_count > 0 else None,
                        resolution=self._resolution,
                        cache_dir=self._esdf_cache_dir,
                        esdf_file=self._esdf_file,
                    )
                    self._esdf_loaded = True
        return self._static_esdf

    @property
    def inflation(self):
        """Configured robot-plus-margin inflation in metres."""
        return self._inflation

    @property
    def static_inflation(self) -> float:
        """Effective static-layer hard inflation in metres."""
        return self._static_inflation if self._static_inflation is not None else self._inflation

    @property
    def depth_inflation(self) -> float:
        """Effective depth-layer hard inflation in metres."""
        return self._depth_inflation if self._depth_inflation is not None else self._inflation

    @property
    def sphere_inflation(self) -> bool:
        """Whether the depth layer uses Euclidean sphere inflation."""
        return self._sphere_inflation

    def wall_gate_stats(self) -> Dict[str, int]:
        """Cumulative 2-band wall-gate statistics from the C++ OccupancyGrid."""
        return dict(self.grid.wall_gate_stats())

    def last_wall_gate_stats(self) -> Dict[str, int]:
        """Last-frame 2-band wall-gate statistics from the C++ OccupancyGrid."""
        return dict(self.grid.last_wall_gate_stats())

    def snapshot(self, include_esdf: bool = True) -> ObstacleSnapshot:
        """Capture an immutable, thread-safe snapshot of static and depth obstacles."""
        esdf = self.static_esdf if include_esdf else None
        static_pts = self.static_points
        with self._lock:
            version = self._snapshot_version
            depth_stamp = self.last_depth_stamp
            grid = self.grid
            masks_raw = None
            if self.uses_depth:
                with_masks_fn = getattr(grid, "depth_occupied_cells_with_source_masks", None)
                if callable(with_masks_fn):
                    depth_raw, masks_raw = with_masks_fn()
                else:
                    depth_raw = grid.depth_occupied_cells()
            else:
                depth_raw = None
        if depth_raw is not None:
            depth_pts = np.ascontiguousarray(
                np.asarray(depth_raw, dtype=np.float64).reshape(-1, 3)
            )
        else:
            depth_pts = np.zeros((0, 3), dtype=np.float64)
        depth_pts.setflags(write=False)
        if masks_raw is not None:
            masks_arr = np.ascontiguousarray(
                np.asarray(masks_raw, dtype=np.uint8).reshape(-1)
            )
            masks_arr.setflags(write=False)
        else:
            masks_arr = None
        return ObstacleSnapshot(
            version=version,
            static_points=static_pts,
            depth_points=depth_pts,
            static_esdf=esdf,
            depth_stamp=depth_stamp,
            depth_point_count=len(depth_pts),
            static_point_count=len(static_pts),
            inflation=self._inflation,
            bounds=self.depth_bounds,
            depth_source_masks=masks_arr,
        )

    def boxes(self):
        """``{key: (center, half_extents)}`` currently in the map."""
        with self._lock:
            return dict(self._boxes)

    def add_listener(self, fn):
        """``fn(grid)`` is called with each newly built grid."""
        self._listeners.append(fn)

    def apply(self, clear=False, set_boxes=None, remove=()):
        """Clear (optionally), then set ``{key: (center, half_extents)}`` and
        drop ``remove`` keys, rebuilding the grid once."""
        if self.uses_depth:
            raise RuntimeError("boxes are not applied in depth mode")
        with self._lock:
            if clear:
                self._boxes.clear()
            for key, (center, half) in (set_boxes or {}).items():
                self._boxes[key] = (np.asarray(center, dtype=float),
                                    np.abs(np.asarray(half, dtype=float)))
            for key in remove:
                self._boxes.pop(key, None)
            grid = self._build(self._boxes)
            self.grid = grid
            self._initial_unknown_sphere_cleared = False
            self._snapshot_version += 1
        for fn in self._listeners:
            fn(grid)

    @property
    def clear_epoch(self) -> int:
        """Monotonic counter bumped on every ``reset_depth_layer`` / ``clear_depth_layer`` call."""
        with self._lock:
            return self._clear_epoch

    @property
    def depth_obs_seq(self) -> int:
        """Monotonic counter bumped on every confirmed ``integrate_depth`` update."""
        with self._lock:
            return self._depth_obs_seq

    @property
    def last_reset_reason(self) -> str:
        """Reason string recorded by the most recent ``reset_depth_layer`` call."""
        with self._lock:
            return self._last_reset_reason

    @property
    def reobservation_wait_enabled(self) -> bool:
        """Whether post-reset fresh-observation waiting is enabled (default OFF)."""
        with self._lock:
            return self._reobs_wait_config.enabled

    @property
    def reobservation_wait_config(self) -> ReobservationWaitConfig:
        """Immutable configuration for post-reset fresh-observation waiting."""
        with self._lock:
            return self._reobs_wait_config

    def configure_reobservation_wait(
        self,
        *,
        enabled: bool = False,
        min_obs_delta: int = 1,
        require_valid_depth: bool = False,
    ) -> ReobservationWaitConfig:
        """Configure the post-reset re-observation wait hook (default OFF)."""
        cfg = ReobservationWaitConfig(
            enabled=enabled,
            min_obs_delta=min_obs_delta,
            require_valid_depth=require_valid_depth,
        )
        with self._lock:
            self._reobs_wait_config = cfg
            if not cfg.enabled:
                self._reobs_wait_epoch = None
                self._reobs_wait_base_seq = None
                self._reobs_wait_min_obs_delta = 0
        return cfg

    def arm_reobservation_wait(
        self,
        *,
        clear_epoch: Optional[int] = None,
        min_obs_delta: Optional[int] = None,
    ) -> None:
        """Arm waiting for ``min_obs_delta`` observations since ``clear_epoch``."""
        with self._lock:
            eff_epoch = self._clear_epoch if clear_epoch is None else int(clear_epoch)
            eff_min = (
                self._reobs_wait_config.min_obs_delta
                if min_obs_delta is None
                else int(min_obs_delta)
            )
            if eff_min < 1:
                raise ValueError(f"min_obs_delta must be >= 1, got {eff_min!r}")
            self._reobs_wait_epoch = eff_epoch
            self._reobs_wait_base_seq = self._depth_obs_seq
            self._reobs_wait_min_obs_delta = eff_min

    def has_fresh_observations_since(
        self,
        clear_epoch: int,
        min_obs_delta: int = 1,
        *,
        now_stamp: Optional[float] = None,
        timeout: Optional[float] = None,
    ) -> bool:
        """Return True iff at least ``min_obs_delta`` observations arrived since ``clear_epoch``."""
        target_epoch = int(clear_epoch)
        req_delta = int(min_obs_delta)
        with self._lock:
            if target_epoch != self._clear_epoch:
                return False
            if req_delta > 0:
                if (self._depth_obs_seq - self._last_clear_obs_seq) < req_delta:
                    return False
                if (
                    self._reobs_wait_config.require_valid_depth
                    and (self._valid_depth_obs_seq - self._last_clear_valid_obs_seq) < req_delta
                ):
                    return False
        if now_stamp is not None and timeout is not None:
            return self.depth_fresh(now_stamp, timeout)
        return True

    def is_waiting_for_reobservation(
        self,
        *,
        now_stamp: Optional[float] = None,
        timeout: Optional[float] = None,
    ) -> bool:
        """Return True while post-reset re-observation wait is enabled and unsatisfied."""
        with self._lock:
            if not self._reobs_wait_config.enabled:
                return False
            wait_epoch = self._reobs_wait_epoch
            min_delta = self._reobs_wait_min_obs_delta
        if wait_epoch is None:
            return False
        return not self.has_fresh_observations_since(
            wait_epoch,
            min_delta,
            now_stamp=now_stamp,
            timeout=timeout,
        )

    def reset_depth_layer(self, reason: str = "") -> DepthLayerResetResult:
        """Reset only the depth layer and its metadata while preserving the static map.

        Thread-safe under ``self._lock``. Bumps ``clear_epoch`` and ``snapshot_version``,
        keeps ``depth_obs_seq`` strictly monotonic, and leaves static map points,
        ``depth_bounds`` (A* search box), and ``static_esdf`` untouched.
        """
        reason_str = str(reason or "")
        with self._depth_write_lock:
            with self._lock:
                cleared_cells = 0
                if self.uses_depth:
                    occ_fn = getattr(self.grid, "depth_occupied_cells", None)
                    if callable(occ_fn):
                        try:
                            cleared_cells = int(len(occ_fn()))
                        except Exception:
                            cleared_cells = 0
                cleared_sources = len(set(self._depth_source_stamps) | set(self._depth_source_frames))
                cleared_aux = len(self._auxiliary_invalidated)

                self._clear_epoch += 1
                self._last_clear_obs_seq = self._depth_obs_seq
                self._last_clear_valid_obs_seq = self._valid_depth_obs_seq
                self._last_reset_reason = reason_str
                if self.uses_depth:
                    self.grid.clear_depth_layer()
                self.last_depth_stamp = None
                self.last_valid_depth_stamp = None
                self._depth_source_stamps.clear()
                self._depth_source_frames.clear()
                self._auxiliary_invalidated.clear()
                self._initial_unknown_sphere_cleared = False
                self._snapshot_version += 1

                if self._reobs_wait_config.enabled:
                    self._reobs_wait_epoch = self._clear_epoch
                    self._reobs_wait_base_seq = self._depth_obs_seq
                    self._reobs_wait_min_obs_delta = self._reobs_wait_config.min_obs_delta
                else:
                    self._reobs_wait_epoch = None
                    self._reobs_wait_base_seq = None
                    self._reobs_wait_min_obs_delta = 0

                return DepthLayerResetResult(
                    clear_epoch=self._clear_epoch,
                    obs_seq=self._depth_obs_seq,
                    cleared_cells=cleared_cells,
                    cleared_sources=cleared_sources,
                    cleared_auxiliary_invalidated=cleared_aux,
                    snapshot_version=self._snapshot_version,
                    reason=reason_str,
                    uses_depth=self.uses_depth,
                )

    def clear_depth_layer(self) -> None:
        """Clear the depth layer and reset initial unknown-sphere clearing state."""
        self.reset_depth_layer(reason="clear_depth_layer")

    def integrate_depth(
        self,
        depth,
        fx,
        fy,
        cx,
        cy,
        rotation,
        origin,
        stamp,
        *,
        source_id: str = "primary",
        allow_free_clear: bool = True,
        min_range: Optional[float] = None,
        max_range: Optional[float] = None,
        skip_pixel: Optional[int] = None,
        body_position: Optional[Sequence[float]] = None,
    ):
        """Integrate one depth frame (optical frame pose in the map frame) taken at ``stamp``."""
        rot_list = np.asarray(rotation, dtype=float).ravel().tolist()
        orig_list = list(np.asarray(origin, dtype=float))
        extra_kwargs = {}
        if source_id is not None and str(source_id) != "primary":
            extra_kwargs["source_id"] = str(source_id)
        if (
            not allow_free_clear
            or min_range is not None
            or max_range is not None
            or skip_pixel is not None
        ):
            extra_kwargs["allow_free_clear"] = bool(allow_free_clear)
            if min_range is not None:
                extra_kwargs["min_range"] = float(min_range)
            if max_range is not None:
                extra_kwargs["max_range"] = float(max_range)
            if skip_pixel is not None:
                extra_kwargs["skip_pixel"] = int(skip_pixel)
        with self._depth_write_lock:
            with self._lock:
                epoch_in = self._clear_epoch
                grid = self.grid
            if stamp is not None:
                try:
                    stats = grid.integrate_depth(
                        depth, fx, fy, cx, cy, rot_list, orig_list,
                        stamp_s=float(stamp), **extra_kwargs,
                    )
                except TypeError:
                    if extra_kwargs:
                        raise
                    stats = grid.integrate_depth(
                        depth, fx, fy, cx, cy, rot_list, orig_list
                    )
            else:
                stats = grid.integrate_depth(
                    depth, fx, fy, cx, cy, rot_list, orig_list, **extra_kwargs
                )

            clear_sphere_fn = getattr(grid, "clear_sphere_known_free", None)
            init_unknown = bool(self._depth_params and self._depth_params.get("init_unknown", False))
            if callable(clear_sphere_fn) and init_unknown:
                body_list = None
                if body_position is not None:
                    body_arr = np.asarray(body_position, dtype=float).reshape(3)
                    if np.all(np.isfinite(body_arr)):
                        body_list = body_arr.tolist()
                do_initial = False
                with self._lock:
                    if self._clear_epoch != epoch_in:
                        return (0, 0, 0)
                    if not self._initial_unknown_sphere_cleared:
                        self._initial_unknown_sphere_cleared = True
                        do_initial = True
                if do_initial:
                    eff_min_range = (
                        float(min_range)
                        if min_range is not None
                        else float(self._depth_params.get("min_range", 0.30))
                    )
                    init_radius = max(eff_min_range, 0.30)
                    if body_list is not None:
                        clear_sphere_fn(body_list, init_radius, preserve_occupied=True)
                    clear_sphere_fn(orig_list, init_radius, preserve_occupied=True)
                if body_list is not None:
                    clear_sphere_fn(body_list, 0.10, preserve_occupied=True)
            with self._lock:
                if self._clear_epoch != epoch_in:
                    return (0, 0, 0)
                points_n = int(stats[0]) if isinstance(stats, (tuple, list)) and len(stats) > 0 else 0
                cells_n = int(stats[1]) if isinstance(stats, (tuple, list)) and len(stats) > 1 else 0
                has_valid_depth = points_n > 0 or cells_n > 0
                if stamp is not None:
                    stamp_f = float(stamp)
                    prev_src = self._depth_source_stamps.get(source_id)
                    self._depth_source_stamps[source_id] = (
                        stamp_f if prev_src is None else max(prev_src, stamp_f)
                    )
                    self.last_depth_stamp = (
                        stamp_f
                        if self.last_depth_stamp is None
                        else max(self.last_depth_stamp, stamp_f)
                    )
                    if has_valid_depth:
                        self.last_valid_depth_stamp = (
                            stamp_f
                            if self.last_valid_depth_stamp is None
                            else max(self.last_valid_depth_stamp, stamp_f)
                        )
                self._depth_source_frames[source_id] = self._depth_source_frames.get(source_id, 0) + 1
                self._depth_obs_seq += 1
                if has_valid_depth:
                    self._valid_depth_obs_seq += 1
                self._auxiliary_invalidated.discard(str(source_id or "primary"))
                self._snapshot_version += 1
            return stats

    def expire_depth(self, now_s: float) -> int:
        """Expire depth-occupied cells at ``now_s`` independent of ``integrate_depth``."""
        if not self.uses_depth or not np.isfinite(now_s) or float(now_s) < 0.0:
            return 0
        expire_fn = getattr(self.grid, "expire_depth", None)
        if not callable(expire_fn):
            return 0
        expired = int(expire_fn(float(now_s)))
        if expired > 0:
            with self._lock:
                self._snapshot_version += 1
        return expired

    def set_depth_source_profile(self, source_id: str, profile: str) -> None:
        """Register C++ ``DepthSourceModel`` profile for ``source_id``."""
        sid = str(source_id or "primary")
        prof = str(profile or "gt")
        with self._lock:
            self._depth_source_profiles[sid] = prof
        fn = getattr(self.grid, "set_depth_source_profile", None)
        if callable(fn):
            fn(sid, prof)

    def set_depth_source_timeout_ms(self, source_id: str, timeout_ms: float) -> None:
        """Set per-source observation freshness timeout (ms) on the C++ grid."""
        sid = str(source_id or "primary")
        fn = getattr(self.grid, "set_depth_source_timeout_ms", None)
        if callable(fn):
            fn(sid, float(timeout_ms))

    def invalidate_depth_source_observation(self, source_id: str) -> None:
        """Invalidate and remove the coarse z-buffer observation for ``source_id``."""
        sid = str(source_id or "primary")
        fn = getattr(self.grid, "invalidate_depth_source_observation", None)
        if callable(fn):
            fn(sid)

    def register_depth_source(
        self,
        source_id: str,
        *,
        role: str = "auxiliary",
        timeout: Optional[float] = None,
        profile: Optional[str] = None,
    ) -> None:
        """Register freshness role/timeout/profile for ``source_id``."""
        sid = str(source_id or "primary")
        role_norm = str(role or "auxiliary").strip().lower()
        if role_norm not in ("required", "auxiliary"):
            raise ValueError(f"role must be 'required' or 'auxiliary', got {role!r}")
        eff_timeout = None if timeout is None else float(timeout)
        with self._lock:
            self._depth_source_configs[sid] = {
                "role": role_norm,
                "timeout": eff_timeout,
                "profile": profile,
            }
            self._auxiliary_invalidated.discard(sid)
        if profile is not None:
            self.set_depth_source_profile(sid, str(profile))
        if eff_timeout is not None and eff_timeout > 0.0:
            self.set_depth_source_timeout_ms(sid, eff_timeout * 1000.0)

    def depth_source_profiles(self) -> Dict[str, str]:
        """Return mapping of ``source_id -> profile``."""
        with self._lock:
            return dict(self._depth_source_profiles)

    def required_source_ids(self) -> Tuple[str, ...]:
        """Return registered depth source IDs with ``role == 'required'``."""
        with self._lock:
            return tuple(
                sid
                for sid, cfg in self._depth_source_configs.items()
                if cfg.get("role") == "required"
            )

    def depth_fresh(self, now_stamp, timeout):
        """Check depth freshness with per-source ``required`` AND / ``auxiliary`` degradation.

        Single-source mode (no multi-source configs registered beyond ``primary``)
        preserves the original ``last_depth_stamp`` check.
        """
        with self._lock:
            configs = dict(self._depth_source_configs)
            stamps = dict(self._depth_source_stamps)
        if not configs or (len(configs) == 1 and "primary" in configs):
            if "primary" in configs and configs["primary"].get("timeout") is not None:
                eff_to = float(configs["primary"]["timeout"])
            else:
                eff_to = float(timeout)
            return self.last_depth_stamp is not None and now_stamp - self.last_depth_stamp <= eff_to

        all_required_fresh = True
        to_invalidate: list[str] = []
        for sid, info in configs.items():
            src_to = info.get("timeout")
            eff_to = float(src_to) if (src_to is not None and float(src_to) > 0.0) else float(timeout)
            src_stamp = stamps.get(sid)
            is_fresh = src_stamp is not None and (now_stamp - src_stamp) <= eff_to
            if info.get("role", "required") == "required":
                if not is_fresh:
                    all_required_fresh = False
            else:
                if not is_fresh:
                    with self._lock:
                        if sid not in self._auxiliary_invalidated:
                            self._auxiliary_invalidated.add(sid)
                            to_invalidate.append(sid)
        for sid in to_invalidate:
            self.invalidate_depth_source_observation(sid)
        return all_required_fresh

    def depth_source_status(
        self,
        now_stamp: Optional[float],
        timeout: float,
        expected_sources: Sequence[str] = (),
    ) -> Dict[str, Dict[str, object]]:
        """Per-source freshness, role, timeout, and frame counts."""
        with self._lock:
            stamps = dict(self._depth_source_stamps)
            frames = dict(self._depth_source_frames)
            configs = dict(self._depth_source_configs)
        names = list(dict.fromkeys(list(expected_sources) + list(configs.keys()) + list(stamps.keys()) + list(frames.keys())))
        status: Dict[str, Dict[str, object]] = {}
        for name in names:
            src_stamp = stamps.get(name)
            cfg = configs.get(name, {})
            src_to = cfg.get("timeout")
            eff_to = float(src_to) if (src_to is not None and float(src_to) > 0.0) else float(timeout)
            age = (
                float(now_stamp) - src_stamp
                if now_stamp is not None and src_stamp is not None
                else None
            )
            fresh = age is not None and age <= eff_to
            status[name] = {
                "stamp": src_stamp,
                "age": age,
                "fresh": fresh,
                "frames": frames.get(name, 0),
                "role": cfg.get("role", "primary" if name == "primary" else "auxiliary"),
                "timeout": eff_to,
            }
        return status

    @property
    def depth_source(self) -> str:
        """Configured primary depth source profile (e.g. ``'gt'``, ``'stereo'``, ``'da3'``)."""
        return str(getattr(self, "_depth_source", "gt") or "gt")

    def depth_source_frame_count(self, source_id: str = "primary") -> int:
        """Thread-safe confirmed integrated frame count for ``source_id``."""
        key = str(source_id or "primary")
        lock = getattr(self, "_lock", None)
        if lock is not None:
            with lock:
                frames = getattr(self, "_depth_source_frames", None)
                return int(frames.get(key, 0)) if isinstance(frames, dict) else 0
        frames = getattr(self, "_depth_source_frames", None)
        return int(frames.get(key, 0)) if isinstance(frames, dict) else 0

    def last_integration_stats(self, source_id: str = "") -> Dict[str, Any]:
        """Return ``DepthIntegrationStats`` dict for ``source_id`` (or latest when empty)."""
        stats_fn = getattr(self.grid, "last_integration_stats", None)
        if callable(stats_fn):
            return dict(stats_fn(str(source_id or "")))
        lock_wait, integrate = self.grid.last_integration_timing()
        prep_fn = getattr(self.grid, "last_integration_prep_s", None)
        prep = float(prep_fn()) if callable(prep_fn) else 0.0
        return {
            "points": 0,
            "cells_updated": 0,
            "cells_flipped": 0,
            "cells_expired": 0,
            "lock_wait_s": float(lock_wait),
            "integrate_s": float(integrate),
            "prep_s": prep,
            "wall_gate_total_rays": 0,
            "wall_gate_blocked": 0,
            "wall_gate_anchor_kept": 0,
        }

    def depth_occupied_cells(self):
        return self.grid.depth_occupied_cells()

    def depth_occupied_cells_with_source_masks(self) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Return ``((N, 3) centers, (N,) uint8 source_masks)`` if supported, else ``(centers, None)``."""
        fn = getattr(self.grid, "depth_occupied_cells_with_source_masks", None)
        if callable(fn):
            return fn()
        return self.grid.depth_occupied_cells(), None

    def acquire_depth_ttl_lease(self, owner: str, now_s=None, *, _token=None) -> bool:
        """Acquire a depth-TTL hold lease for ``owner``.

        The underlying depth-layer TTL hold is entered when active leases
        transition from 0 to 1 and stays held until *all* owners release.
        Returns ``True`` if ``owner`` (or handle ``_token``) was newly added,
        ``False`` if already held.
        """
        owner_key = str(owner or "default")
        # Direct (_token=None) callers share a dedicated sentinel token in
        # _depth_ttl_owner_tokens so releasing a sibling TtlLease handle cannot
        # prematurely drop a direct lease.
        token = _DIRECT_LEASE_TOKEN if _token is None else _token
        with self._lock:
            tokens = self._depth_ttl_owner_tokens.setdefault(owner_key, set())
            is_new = token not in tokens
            tokens.add(token)
            self._depth_ttl_leases.add(owner_key)
            if self._depth_ttl_hold_cm is None:
                cm = self.hold_depth_ttl(now_s=now_s)
                ctl = cm.__enter__()
                self._depth_ttl_hold_cm = cm
                self._depth_ttl_hold_ctl = ctl
            return is_new

    def release_depth_ttl_lease(
        self,
        owner: str,
        *,
        refresh_timestamps: bool = True,
        _token=None,
    ) -> bool:
        """Release ``owner``'s depth-TTL hold lease.

        When called with ``_token``, only that handle's reference is released;
        the owner remains leased while sibling handles still hold tokens.
        When called directly without ``_token``, the owner and all associated
        handle tokens are cleared immediately.
        The underlying depth-layer TTL hold is exited only when the last
        active owner releases its lease. Returns ``True`` if a lease/handle
        was actually removed.
        """
        owner_key = str(owner or "default")
        with self._lock:
            if _token is not None:
                tokens = self._depth_ttl_owner_tokens.get(owner_key)
                if not tokens or _token not in tokens:
                    return False
                tokens.remove(_token)
                if tokens:
                    return True
                self._depth_ttl_owner_tokens.pop(owner_key, None)
                if owner_key not in self._depth_ttl_leases:
                    return True
                self._depth_ttl_leases.remove(owner_key)
            else:
                self._depth_ttl_owner_tokens.pop(owner_key, None)
                if owner_key not in self._depth_ttl_leases:
                    return False
                self._depth_ttl_leases.remove(owner_key)
            if not self._depth_ttl_leases and self._depth_ttl_hold_cm is not None:
                cm = self._depth_ttl_hold_cm
                ctl = self._depth_ttl_hold_ctl
                self._depth_ttl_hold_cm = None
                self._depth_ttl_hold_ctl = None
                if not refresh_timestamps and ctl is not None:
                    ctl.suppress_refresh()
                cm.__exit__(None, None, None)
            return True

    def active_depth_ttl_leases(self) -> frozenset:
        """Return an immutable snapshot of active depth-TTL lease owners."""
        with self._lock:
            return frozenset(self._depth_ttl_leases)

    def has_depth_ttl_lease(self, owner: str, *, _token=None) -> bool:
        """Return ``True`` if ``owner`` (or handle ``_token``) currently holds a depth-TTL lease."""
        owner_key = str(owner or "default")
        with self._lock:
            if owner_key not in self._depth_ttl_leases:
                return False
            if _token is not None:
                tokens = self._depth_ttl_owner_tokens.get(owner_key)
                return bool(tokens and _token in tokens)
            return True

    def ttl_lease(self, owner: str, now_s=None, *, refresh_timestamps: bool = True):
        """Return a scoped :class:`TtlLease` handle for ``owner``."""
        return TtlLease(self, owner, now_s=now_s, refresh_timestamps=refresh_timestamps)

    @contextlib.contextmanager
    def hold_depth_ttl(self, now_s=None):
        """Pause depth-layer TTL expiry while the block executes.

        Miss rays still clear free space while held. On exit (including on
        exception or cancellation), TTL expiry is always resumed and pre-hold
        occupied cells' timestamps are refreshed to ``now_s`` (callable or float),
        ``self.last_depth_stamp``, or the C++ grid's latest integrated stamp,
        unless ``controller.suppress_refresh()`` was called inside the block.
        """
        class _HoldController:
            def __init__(self) -> None:
                self.refresh_on_exit: bool = True

            def suppress_refresh(self) -> None:
                self.refresh_on_exit = False

        controller = _HoldController()
        grid = self.grid
        hold_fn = getattr(grid, "hold_depth_ttl", None)
        resume_fn = getattr(grid, "resume_depth_ttl", None)
        if not self.uses_depth or not callable(hold_fn) or not callable(resume_fn):
            yield controller
            return
        def _resolve_now():
            resolved = None
            if callable(now_s):
                try:
                    val = now_s()
                    if val is not None:
                        resolved = float(val)
                except Exception:
                    resolved = None
            elif now_s is not None:
                resolved = float(now_s)
            if resolved is None and self.last_depth_stamp is not None:
                resolved = float(self.last_depth_stamp)
            if resolved is not None and np.isfinite(resolved) and resolved >= 0.0:
                return resolved
            return None

        entry_now = _resolve_now()
        if entry_now is not None:
            hold_fn(entry_now)
        else:
            hold_fn()
        try:
            yield controller
        finally:
            resolved_now = _resolve_now()
            if controller.refresh_on_exit:
                if resolved_now is not None:
                    resume_fn(resolved_now)
                else:
                    resume_fn()
            else:
                try:
                    if resolved_now is not None:
                        resume_fn(resolved_now, refresh_timestamps=False)
                    else:
                        resume_fn(refresh_timestamps=False)
                except TypeError:
                    if resolved_now is not None:
                        resume_fn(resolved_now)
                    else:
                        resume_fn()

    def _build(self, boxes):
        if self._static_inflation is None and self._depth_inflation is None and not self._sphere_inflation:
            grid = self._gnc_cpp.OccupancyGrid(self._resolution, self._inflation)
        else:
            grid = self._gnc_cpp.OccupancyGrid(
                self._resolution,
                self._inflation,
                static_inflation=self._static_inflation,
                depth_inflation=self._depth_inflation,
                sphere_inflation=self._sphere_inflation,
            )
        if self._points:
            grid.add_points(self._points)
        for center, half in boxes.values():
            grid.add_box(list(center), list(half))
        return grid
