#!/usr/bin/env python3
"""Optional Rerun live 3D viewer and ``.rrd`` recorder for ``eval.headless``.

This module keeps ``rerun-sdk`` as a strictly optional dependency: importing
this module never imports ``rerun``. The SDK is imported lazily only when a
:class:`RerunViewerSink` is started.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from sobits_intball2_gnc.common.dynamics.wrench_envelope import wrench_usage
from sobits_intball2_gnc.control.utils.quat_math import quat_rotate

from eval.headless.core.metrics import DUTY_SATURATION, INTBALL2_RADIUS_M

RERUN_INSTALL_HINT = (
    "rerun-sdk is not installed. Install it with:\n"
    '  pip install "rerun-sdk>=0.20,<0.23"\n'
    'or inside the ROS 2 container:\n'
    '  python3 -m pip install "rerun-sdk>=0.20,<0.23"'
)

# Safety Gatekeeper highlight colors (RGB uint8).
GK_COLORS: dict[str, tuple[int, int, int]] = {
    "nominal": (46, 134, 222),   # blue
    "shape": (243, 156, 18),     # yellow / orange
    "brake": (231, 76, 60),      # red
}

_OBS_BASE_COLOR: tuple[int, int, int] = (140, 155, 175)
_OBS_FOV_COLOR: tuple[int, int, int] = (255, 214, 10)
_GLOBAL_ROUTE_COLOR: tuple[int, int, int] = (0, 210, 235)
_LOCAL_PLAN_COLOR: tuple[int, int, int] = (255, 145, 0)
_CLOSEST_LINE_COLOR: tuple[int, int, int] = (235, 59, 90)
_START_COLOR: tuple[int, int, int] = (46, 204, 113)
_GOAL_COLOR: tuple[int, int, int] = (155, 89, 182)
_JEM_WIRE_COLOR: tuple[int, int, int] = (105, 120, 140)
_CAMERA_FOV_COLOR: tuple[int, int, int] = (241, 196, 15)
_THRUST_COLOR: tuple[int, int, int] = (52, 231, 228)
_LOOK_AT_COLOR: tuple[int, int, int] = (255, 64, 200)
_CAMERA_AXIS_COLOR: tuple[int, int, int] = (0, 255, 255)


def classify_gk_state(raw_state: str | None) -> str:
    """Map raw Gatekeeper/executor state string to ``nominal``, ``shape``, or ``brake``."""
    s = str(raw_state or "NOMINAL").strip().lower()
    if any(k in s for k in ("brake", "ebrake", "emergency", "abort", "collision")):
        return "brake"
    if any(k in s for k in ("shape", "yield", "safe_hold", "backup", "degrad", "caution", "hold")):
        return "shape"
    return "nominal"


def should_emit_frame(
    sim_t: float,
    last_emit_sim_t: float | None,
    rerun_hz: float,
) -> bool:
    """Return True if a frame at ``sim_t`` should be logged under ``rerun_hz`` throttling."""
    if last_emit_sim_t is None:
        return True
    hz = float(rerun_hz)
    if hz <= 0.0:
        return True
    period = 1.0 / hz
    return (float(sim_t) - float(last_emit_sim_t)) >= (period - 1e-9)


logger = logging.getLogger(__name__)
_JEM_WIREFRAME_WARNED = False


def compute_pace_sleep_s(
    sim_t: float,
    trial_sim_t0: float | None,
    elapsed_wall_s: float,
    *,
    mode: str,
    speed: float,
) -> float:
    """Compute wall-clock sleep seconds anchored to trial start to prevent drift."""
    if mode != "live" or trial_sim_t0 is None:
        return 0.0
    spd = float(speed)
    if spd <= 0.0:
        return 0.0
    sim_elapsed = float(sim_t) - float(trial_sim_t0)
    if sim_elapsed <= 0.0:
        return 0.0
    target_wall_s = sim_elapsed / spd
    return max(0.0, target_wall_s - max(0.0, float(elapsed_wall_s)))


def resolve_save_path(
    save_arg: Path | str | None,
    *,
    single_trial: bool,
    trial_out_dir: Path | None = None,
    trial_id: str | None = None,
) -> Path | None:
    """Resolve the ``.rrd`` output path for single-trial or batch execution."""
    if save_arg is None:
        return None
    p = Path(save_arg)
    if single_trial:
        if p.is_dir():
            return p / f"{trial_id or 'trial'}.rrd"
        return p
    if p.is_dir() or p.suffix.lower() != ".rrd":
        name = f"{trial_id or 'trial'}.rrd"
        return p / name
    if trial_out_dir is not None:
        return Path(trial_out_dir) / "trial.rrd"
    return p


def _import_rerun() -> Any:
    """Lazily import ``rerun`` or raise ``RuntimeError`` with install instructions."""
    try:
        import rerun as rr  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(RERUN_INSTALL_HINT) from exc
    return rr


def _corridor_segments_to_strips(
    segments: Sequence[tuple[float, float, float, float, float, float]],
) -> list[np.ndarray]:
    """Convert ESDF corridor ``(y0, y1, xmin, xmax, zmin, zmax)`` sections into 3D polylines."""
    if not segments:
        return []
    strips: list[np.ndarray] = []

    def _rect(y_val: float, xmin: float, xmax: float, zmin: float, zmax: float) -> np.ndarray:
        return np.array(
            [
                [xmin, y_val, zmin],
                [xmax, y_val, zmin],
                [xmax, y_val, zmax],
                [xmin, y_val, zmax],
                [xmin, y_val, zmin],
            ],
            dtype=np.float32,
        )

    corner_pts: list[list[tuple[float, float, float]]] = [[], [], [], []]
    for idx, (y0, y1, xmin, xmax, zmin, zmax) in enumerate(segments):
        corners = ((xmin, zmin), (xmax, zmin), (xmax, zmax), (xmin, zmax))
        y_start = y0 if idx == 0 else 0.5 * (segments[idx - 1][1] + y0)
        y_end = y1 if idx == len(segments) - 1 else 0.5 * (y1 + segments[idx + 1][0])
        for c_i, (cx, cz) in enumerate(corners):
            corner_pts[c_i].append((cx, y_start, cz))
            corner_pts[c_i].append((cx, y_end, cz))
    for pts in corner_pts:
        strips.append(np.asarray(pts, dtype=np.float32))

    first, last = segments[0], segments[-1]
    strips.append(_rect(first[0], first[2], first[3], first[4], first[5]))
    strips.append(_rect(last[1], last[2], last[3], last[4], last[5]))
    for idx in range(len(segments) - 1):
        s_a, s_b = segments[idx], segments[idx + 1]
        y_step = 0.5 * (s_a[1] + s_b[0])
        strips.append(_rect(y_step, s_a[2], s_a[3], s_a[4], s_a[5]))
        strips.append(_rect(y_step, s_b[2], s_b[3], s_b[4], s_b[5]))
    return strips


def _build_jem_wireframe_strips(esdf: Any) -> list[np.ndarray]:
    """Extract JEM interior wireframe strips from ``esdf`` reusing ``plot_trial_3d``."""
    global _JEM_WIREFRAME_WARNED
    try:
        from eval.headless.tools.plot_trial_3d import _extract_esdf_corridor_segments

        segs = _extract_esdf_corridor_segments(esdf)
        return _corridor_segments_to_strips(segs)
    except Exception as exc:
        if not _JEM_WIREFRAME_WARNED:
            _JEM_WIREFRAME_WARNED = True
            logger.warning("Failed to build JEM wireframe strips for Rerun viewer: %s", exc)
        return []


def _camera_cone_strips(
    pos: np.ndarray,
    quat: np.ndarray,
    cam: Any,
    *,
    length_m: float = 1.6,
) -> list[np.ndarray]:
    """Build 3D FOV cone wireframe line strips for one camera entry."""
    hfov = float(getattr(cam, "horizontal_fov_rad", math.radians(80.0)))
    vfov = float(getattr(cam, "vertical_fov_rad", hfov * 0.75))
    mount_t = np.asarray(getattr(cam, "mount_translation_body_m", (0.0, 0.0, 0.0)), dtype=np.float64)
    r_bl = np.asarray(getattr(cam, "R_body_link", np.eye(3)), dtype=np.float64)
    apex_w = pos + quat_rotate(quat, mount_t)

    hw = math.tan(0.5 * hfov) * length_m
    hh = math.tan(0.5 * vfov) * length_m
    corners_link = np.array(
        [
            [length_m, -hw, -hh],
            [length_m, hw, -hh],
            [length_m, hw, hh],
            [length_m, -hw, hh],
        ],
        dtype=np.float64,
    )
    corners_w = np.array(
        [apex_w + quat_rotate(quat, r_bl @ c) for c in corners_link],
        dtype=np.float32,
    )
    apex_f = apex_w.astype(np.float32)
    strips: list[np.ndarray] = [
        np.vstack([corners_w, corners_w[0:1]]),
    ]
    for c in corners_w:
        strips.append(np.vstack([apex_f[None, :], c[None, :]]))
    return strips


def _points_in_any_camera_fov(
    pts: np.ndarray,
    pos: np.ndarray,
    quat: np.ndarray,
    cameras: Sequence[Any],
    *,
    max_range_m: float = 4.0,
) -> np.ndarray:
    """Return boolean mask of points lying approximately inside any enabled camera FOV."""
    n = pts.shape[0]
    mask = np.zeros(n, dtype=bool)
    if n == 0 or not cameras:
        return mask
    for cam in cameras:
        hfov = float(getattr(cam, "horizontal_fov_rad", math.radians(80.0)))
        vfov = float(getattr(cam, "vertical_fov_rad", hfov * 0.75))
        mount_t = np.asarray(getattr(cam, "mount_translation_body_m", (0.0, 0.0, 0.0)), dtype=np.float64)
        r_bl = np.asarray(getattr(cam, "R_body_link", np.eye(3)), dtype=np.float64)
        cam_pos = pos + quat_rotate(quat, mount_t)
        cam_fwd = quat_rotate(quat, r_bl @ np.array([1.0, 0.0, 0.0], dtype=np.float64))
        cam_left = quat_rotate(quat, r_bl @ np.array([0.0, 1.0, 0.0], dtype=np.float64))
        cam_up = quat_rotate(quat, r_bl @ np.array([0.0, 0.0, 1.0], dtype=np.float64))

        rel = pts - cam_pos[None, :]
        depth = rel @ cam_fwd
        lat = rel @ cam_left
        vert = rel @ cam_up
        r_max = float(min(max_range_m, getattr(cam, "max_range_m", max_range_m)))
        tan_h = math.tan(0.5 * hfov)
        tan_v = math.tan(0.5 * vfov)
        in_cam = (
            (depth > 0.05)
            & (depth <= r_max)
            & (np.abs(lat) <= depth * tan_h)
            & (np.abs(vert) <= depth * tan_v)
        )
        mask |= in_cam
    return mask


def _log_scalar(rr: Any, path: str, value: float) -> None:
    """Log a scalar time-series value compatible with Rerun 0.20-0.22+."""
    scalar_cls = getattr(rr, "Scalar", None)
    if scalar_cls is None:
        scalar_cls = getattr(rr, "Scalars")
    rr.log(path, scalar_cls(float(value)))


def _set_sim_time(rr: Any, sim_t: float) -> None:
    """Set Rerun timeline ``sim_time`` compatible with Rerun 0.20-0.22+."""
    if hasattr(rr, "set_time_seconds"):
        rr.set_time_seconds("sim_time", float(sim_t))
    elif hasattr(rr, "set_time"):
        rr.set_time("sim_time", duration=float(sim_t))


@dataclass
class _ObstacleCache:
    slot: str
    obs: Any
    points: np.ndarray




def _send_default_blueprint(rr: Any) -> None:
    """Configure a clean default Rerun layout (large 3D view, no ground grid, split metrics)."""
    if not hasattr(rr, "send_blueprint"):
        return
    try:
        rrb = getattr(rr, "blueprint", None)
        if rrb is None:
            import rerun.blueprint as rrb  # type: ignore[import-not-found]
        line_grid_cls = getattr(getattr(rrb, "archetypes", None), "LineGrid3D", None)
        spatial_kwargs: dict[str, Any] = {
            "name": "Int-Ball2 3D",
            "origin": "/world",
            "background": rrb.Background(color=[15, 19, 26]),
        }
        if line_grid_cls is not None:
            spatial_kwargs["line_grid"] = line_grid_cls(visible=False)
        bp = rrb.Blueprint(
            rrb.Horizontal(
                rrb.Spatial3DView(**spatial_kwargs),
                rrb.Vertical(
                    rrb.TimeSeriesView(
                        name="Clearance (m)",
                        origin="/metrics",
                        contents=[
                            "/metrics/wall_clearance_m",
                            "/metrics/human_clearance_m",
                        ],
                    ),
                    rrb.TimeSeriesView(
                        name="Speed (m/s)",
                        origin="/metrics",
                        contents=["/metrics/speed_mps"],
                    ),
                    rrb.TimeSeriesView(
                        name="Control (Wrench / Sat)",
                        origin="/metrics",
                        contents=[
                            "/metrics/wrench_usage",
                            "/metrics/fan_saturated",
                        ],
                    ),
                    rrb.TextLogView(name="Events", origin="/logs/events"),
                    row_shares=[0.30, 0.24, 0.28, 0.18],
                ),
                column_shares=[0.74, 0.26],
            ),
            rrb.BlueprintPanel(state="collapsed"),
            rrb.SelectionPanel(state="collapsed"),
            rrb.TimePanel(state="collapsed"),
        )
        rr.send_blueprint(bp)
    except Exception as exc:
        logger.debug("Skipping default Rerun blueprint: %s", exc)


class RerunViewerSink:
    """Read-only step observer that streams or records ``eval.headless`` trials in Rerun."""

    def __init__(
        self,
        *,
        mode: str = "live",
        save_path: Path | str | None = None,
        speed: float = 1.0,
        hz: float = 15.0,
        app_id: str = "sobits_intball2_gnc_headless",
        rerun_module: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        monotonic_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        if mode not in ("live", "save"):
            raise ValueError(f"mode must be 'live' or 'save', got {mode!r}")
        if mode == "save" and save_path is None:
            raise ValueError("save_path is required when mode='save'")
        self.mode = mode
        self.save_path = Path(save_path) if save_path is not None else None
        self.speed = float(speed)
        self.hz = float(hz)
        self.app_id = str(app_id)
        self._sleep_fn = sleep_fn
        self._monotonic_fn = monotonic_fn
        self._rr = rerun_module if rerun_module is not None else _import_rerun()

        self._initialized = False
        self._trial_index = 0
        self._last_emit_sim_t: float | None = None
        self._trial_sim_t0: float | None = None
        self._trial_wall_t0: float | None = None
        self._trail_pts: list[np.ndarray] = []
        self._last_phase: str | None = None
        self._last_gk_state: str | None = None
        self._obs_caches: list[_ObstacleCache] = []
        self._cameras: list[Any] = []
        self._look_at_target: np.ndarray | None = None
        self._esdf: Any = None
        self._ssot: Any = None
        self._last_global_route_len: int = -1
        self.emitted_frames: int = 0

    @staticmethod
    def _init_live_recording(rr: Any, app_id: str, recording_id: str, *, spawn: bool) -> bool:
        """Initialize a per-trial live recording; return False if ``recording_id`` is unsupported."""
        try:
            rr.init(app_id, recording_id=recording_id, spawn=spawn)
            return True
        except TypeError:
            if spawn:
                rr.init(app_id, spawn=True)
            return False

    def begin_trial(
        self,
        *,
        trial_label: str,
        scenario: Any,
        ssot: Any,
        esdf: Any,
        enabled_cameras: Sequence[str] | None = None,
        save_path: Path | str | None = None,
    ) -> None:
        """Prepare Rerun viewer/recording and log static trial geometry."""
        rr = self._rr
        self._trial_index += 1
        self._last_emit_sim_t = None
        self._trial_sim_t0 = None
        self._trial_wall_t0 = None
        self._trail_pts = []
        self._last_phase = None
        self._last_gk_state = None
        self._last_global_route_len = -1
        self._esdf = esdf
        self._ssot = ssot

        cam_names = tuple(enabled_cameras) if enabled_cameras is not None else tuple(getattr(ssot, "enabled_cameras", ()))
        cams_map: Mapping[str, Any] = getattr(ssot, "cameras", {})
        self._cameras = [cams_map[n] for n in cam_names if n in cams_map]

        is_first = not self._initialized
        needs_static_clear = False
        if self.mode == "live":
            isolated = self._init_live_recording(rr, self.app_id, trial_label, spawn=is_first)
            if not is_first and not isolated:
                needs_static_clear = True
        else:
            target = Path(save_path) if save_path is not None else self.save_path
            assert target is not None
            target.parent.mkdir(parents=True, exist_ok=True)
            rr.init(f"{self.app_id}_{trial_label}", spawn=False)
            rr.save(str(target))
        self._initialized = True
        _send_default_blueprint(rr)

        _set_sim_time(rr, 0.0)
        if needs_static_clear and hasattr(rr, "Clear"):
            # Fallback for environments where init(..., recording_id=...) is unsupported:
            # clear at sim_time=0.0 with static=True so entities from the prior trial are reset cleanly.
            for root in ("world", "metrics", "logs"):
                rr.log(root, rr.Clear(recursive=True), static=True)
        if hasattr(rr, "TextLog"):
            rr.log("logs/events", rr.TextLog(f"[trial {self._trial_index}] {trial_label}"))

        # Static JEM wireframe.
        strips = _build_jem_wireframe_strips(esdf)
        if strips:
            rr.log(
                "world/jem/wireframe",
                rr.LineStrips3D(
                    strips,
                    colors=[_JEM_WIRE_COLOR] * len(strips),
                    radii=0.005,
                ),
                static=True,
            )

        # Start and goal markers.
        start = np.asarray(scenario.start, dtype=np.float32).reshape(1, 3)
        goal = np.asarray(scenario.goal, dtype=np.float32).reshape(1, 3)
        rr.log("world/start", rr.Points3D(start, colors=[_START_COLOR], radii=0.08), static=True)
        rr.log("world/goal", rr.Points3D(goal, colors=[_GOAL_COLOR], radii=0.10), static=True)

        # Look-at target marker (fixed --look-at-target only); the sight line is drawn per frame.
        target_pt = getattr(scenario, "look_at_target", None)
        self._look_at_target = None
        if getattr(scenario, "attitude_mode", None) == "look_at" and target_pt is not None:
            self._look_at_target = np.asarray(target_pt, dtype=np.float32).reshape(1, 3)
            rr.log(
                "world/look_at/target",
                rr.Points3D(
                    self._look_at_target, colors=[_LOOK_AT_COLOR], radii=0.06, labels=["look_at"]
                ),
                static=True,
            )

        # Cache downsampled obstacle base vertices for fast per-frame updates.
        self._obs_caches = []
        for idx, obs in enumerate(getattr(scenario, "obstacles", ())):
            slot = str(getattr(obs, "slot", f"obs_{idx}"))
            pts = np.asarray(obs.base_vertices, dtype=np.float64).reshape(-1, 3)
            if pts.shape[0] > 2000:
                stride = max(1, pts.shape[0] // 2000)
                pts = pts[::stride]
            self._obs_caches.append(_ObstacleCache(slot=slot, obs=obs, points=pts))

    def on_step(self, snapshot: Mapping[str, Any]) -> None:
        """Observe one simulation tick snapshot and log throttled 3D/2D updates."""
        sim_t = float(snapshot["sim_t"])
        if not should_emit_frame(sim_t, self._last_emit_sim_t, self.hz):
            return

        now_wall = self._monotonic_fn()
        if self._trial_sim_t0 is None or self._trial_wall_t0 is None:
            self._trial_sim_t0 = sim_t
            self._trial_wall_t0 = now_wall
        elapsed_wall = now_wall - self._trial_wall_t0
        sleep_s = compute_pace_sleep_s(
            sim_t,
            self._trial_sim_t0,
            elapsed_wall,
            mode=self.mode,
            speed=self.speed,
        )
        if sleep_s > 0.0:
            self._sleep_fn(sleep_s)

        self._last_emit_sim_t = sim_t
        self.emitted_frames += 1

        rr = self._rr
        _set_sim_time(rr, sim_t)

        pos = np.asarray(snapshot["pos"], dtype=np.float64).reshape(3)
        vel = np.asarray(snapshot["vel"], dtype=np.float64).reshape(3)
        quat = np.asarray(snapshot["quat"], dtype=np.float64).reshape(4)
        force_body = np.asarray(snapshot.get("force_body_cmd", np.zeros(3)), dtype=np.float64).reshape(3)
        torque_body = np.asarray(snapshot.get("torque_body_cmd", np.zeros(3)), dtype=np.float64).reshape(3)
        force_world = np.asarray(snapshot.get("force_world_act", np.zeros(3)), dtype=np.float64).reshape(3)
        duties = np.asarray(snapshot.get("duties", np.zeros(8)), dtype=np.float64).reshape(-1)
        gk_raw = str(snapshot.get("gk_state", "NOMINAL"))
        gk_bucket = classify_gk_state(gk_raw)
        gk_color = GK_COLORS[gk_bucket]
        phase = str(snapshot.get("phase", snapshot.get("active_mode", "track")))

        # 1. Robot body (sphere colored by Gatekeeper state).
        rr.log(
            "world/robot/body",
            rr.Ellipsoids3D(
                centers=[pos.astype(np.float32)],
                half_sizes=[[INTBALL2_RADIUS_M, INTBALL2_RADIUS_M, INTBALL2_RADIUS_M]],
                colors=[gk_color],
            ),
        )

        # 2. Body attitude axes (X=red, Y=green, Z=blue).
        axis_len = 0.28
        axes_dirs = np.array(
            [
                quat_rotate(quat, np.array([axis_len, 0.0, 0.0])),
                quat_rotate(quat, np.array([0.0, axis_len, 0.0])),
                quat_rotate(quat, np.array([0.0, 0.0, axis_len])),
            ],
            dtype=np.float32,
        )
        rr.log(
            "world/robot/axes",
            rr.Arrows3D(
                origins=np.repeat(pos.astype(np.float32)[None, :], 3, axis=0),
                vectors=axes_dirs,
                colors=[(231, 76, 60), (46, 204, 113), (52, 152, 219)],
            ),
        )

        # 3. Camera FOV cones (array structure supports single or multiple cameras).
        for cam in self._cameras:
            cam_name = str(getattr(cam, "source_id", getattr(cam, "name", "cam")))
            cone_strips = _camera_cone_strips(pos, quat, cam)
            rr.log(
                f"world/robot/cameras/{cam_name}/fov",
                rr.LineStrips3D(
                    cone_strips,
                    colors=[_CAMERA_FOV_COLOR] * len(cone_strips),
                    radii=0.006,
                ),
            )

        # Main camera (the one look_at aims): ideal sight line to the target, and where the
        # optical axis actually points, drawn as long as the target is far.
        if self._look_at_target is not None:
            mount_t = np.asarray(self._ssot.main_camera.mount_translation_body_m, dtype=np.float64)
            cam_pos = (pos + quat_rotate(quat, mount_t)).astype(np.float32)
            rr.log(
                "world/look_at/line",
                rr.LineStrips3D(
                    [np.vstack([cam_pos[None, :], self._look_at_target])],
                    colors=[_LOOK_AT_COLOR],
                    radii=0.008,
                ),
            )
            axis_w = quat_rotate(quat, np.asarray(self._ssot.main_camera.forward_axis, dtype=np.float64))
            dist = float(np.linalg.norm(self._look_at_target[0] - cam_pos))
            axis_tip = (cam_pos + dist * axis_w / np.linalg.norm(axis_w)).astype(np.float32)
            rr.log(
                "world/look_at/camera_axis",
                rr.LineStrips3D(
                    [np.vstack([cam_pos, axis_tip])], colors=[_CAMERA_AXIS_COLOR], radii=0.012
                ),
            )

        # 4. Thrust vector arrow (50 Hz commanded allocator output force_world_act, not sensed/disturbance force).
        thrust_scale = 0.8
        rr.log(
            "world/robot/thrust",
            rr.Arrows3D(
                origins=[pos.astype(np.float32)],
                vectors=[(force_world * thrust_scale).astype(np.float32)],
                colors=[_THRUST_COLOR],
            ),
        )

        # 5. Trail.
        self._trail_pts.append(pos.astype(np.float32))
        if len(self._trail_pts) >= 2:
            rr.log(
                "world/trail",
                rr.LineStrips3D(
                    [np.asarray(self._trail_pts, dtype=np.float32)],
                    colors=[gk_color],
                    radii=0.012,
                ),
            )

        # 6. Global route.
        global_route = snapshot.get("global_route")
        if global_route is not None:
            gr = np.asarray(global_route, dtype=np.float32).reshape(-1, 3)
            if gr.shape[0] >= 2 and gr.shape[0] != self._last_global_route_len:
                self._last_global_route_len = int(gr.shape[0])
                rr.log(
                    "world/global_route",
                    rr.LineStrips3D([gr], colors=[_GLOBAL_ROUTE_COLOR], radii=0.01),
                )

        # 7. Current local plan.
        local_plan = snapshot.get("local_plan")
        if local_plan is not None:
            lp = np.asarray(local_plan, dtype=np.float32).reshape(-1, 3)
            if lp.shape[0] >= 2:
                rr.log(
                    "world/local_plan",
                    rr.LineStrips3D([lp], colors=[_LOCAL_PLAN_COLOR], radii=0.015),
                )

        # 8. Dynamic obstacles + in-FOV highlight + closest obstacle distance line.
        eval_times = snapshot.get("obstacles_eval_t", ())
        min_human_clear: float | None = None
        closest_pt: np.ndarray | None = None
        for idx, cache in enumerate(self._obs_caches):
            t_eval = float(eval_times[idx]) if idx < len(eval_times) else max(0.0, sim_t)
            center = np.asarray(cache.obs.center_at(t_eval, robot_pos=pos), dtype=np.float64).reshape(3)
            pts_w = cache.points + center[None, :]
            if pts_w.shape[0] == 0:
                continue
            in_fov = _points_in_any_camera_fov(pts_w, pos, quat, self._cameras)
            colors = np.empty((pts_w.shape[0], 3), dtype=np.uint8)
            colors[:] = _OBS_BASE_COLOR
            if np.any(in_fov):
                colors[in_fov] = _OBS_FOV_COLOR
            rr.log(
                f"world/obstacles/{cache.slot}",
                rr.Points3D(pts_w.astype(np.float32), colors=colors, radii=0.02),
            )
            diff = pts_w - pos[None, :]
            d2 = np.einsum("ij,ij->i", diff, diff)
            j = int(np.argmin(d2))
            clear_m = float(math.sqrt(float(d2[j]))) - INTBALL2_RADIUS_M
            if min_human_clear is None or clear_m < min_human_clear:
                min_human_clear = clear_m
                closest_pt = pts_w[j].copy()

        if closest_pt is not None:
            rr.log(
                "world/closest_obstacle",
                rr.LineStrips3D(
                    [np.vstack([pos.astype(np.float32), closest_pt.astype(np.float32)])],
                    colors=[_CLOSEST_LINE_COLOR],
                    radii=0.012,
                ),
            )

        # 9. 2D scalar plots.
        speed_mps = float(np.linalg.norm(vel))
        _log_scalar(rr, "metrics/speed_mps", speed_mps)

        if self._esdf is not None:
            wall_clear = float(self._esdf.query(pos)) - INTBALL2_RADIUS_M
            _log_scalar(rr, "metrics/wall_clearance_m", wall_clear)

        if min_human_clear is not None:
            _log_scalar(rr, "metrics/human_clearance_m", min_human_clear)

        if self._ssot is not None:
            w = np.hstack([force_body, torque_body])
            wu = float(wrench_usage(self._ssot.wrench_H, self._ssot.wrench_g, w))
            _log_scalar(rr, "metrics/wrench_usage", wu)

        fan_sat = 1.0 if (duties.size > 0 and bool(np.any(duties >= DUTY_SATURATION))) else 0.0
        _log_scalar(rr, "metrics/fan_saturated", fan_sat)

        # 10. Phase / replan / Gatekeeper transition text logs.
        if hasattr(rr, "TextLog"):
            if phase != self._last_phase:
                self._last_phase = phase
                rr.log("logs/events", rr.TextLog(f"phase -> {phase} (t={sim_t:.2f}s)"))
            if gk_raw != self._last_gk_state:
                self._last_gk_state = gk_raw
                rr.log("logs/events", rr.TextLog(f"gatekeeper -> {gk_raw} [{gk_bucket}] (t={sim_t:.2f}s)"))
            for ev in snapshot.get("new_events", ()):
                ev_name = str(ev.get("event", ""))
                if "replan" in ev_name or "gatekeeper" in ev_name or ev_name in ("collision", "fallback", "abort"):
                    rr.log("logs/events", rr.TextLog(f"{ev_name}: {dict(ev)}"))

    def close(self) -> None:
        """No-op hook for symmetry with context managers."""
        return None
