#!/usr/bin/env python3
"""3D trajectory plot (PNG) and animated GIF generator for offline_eval trials."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import sys

import matplotlib
import mpl_toolkits

# An apt python3-matplotlib pins mpl_toolkits to its own (older) mplot3d through a
# namespace .pth, which cannot import against a newer pip matplotlib and makes
# projection="3d" fail. Prefer the mplot3d that ships with the matplotlib in use.
# This must run before pyplot is imported, which registers the 3d projection.
_mpl_toolkits_dir = Path(matplotlib.__file__).resolve().parents[1] / "mpl_toolkits"
if (_mpl_toolkits_dir / "mplot3d").is_dir() and str(_mpl_toolkits_dir) not in mpl_toolkits.__path__:
    mpl_toolkits.__path__.insert(0, str(_mpl_toolkits_dir))

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from sobits_intball2_gnc.control.utils.quat_math import quat_rotate

from offline_eval.core.scenarios import build_scenario
from offline_eval.core.ssot import load_ssot


def _camera_frustum_segments(
    pos: np.ndarray,
    quat: np.ndarray,
    hfov_rad: float,
    depth_m: float = 1.2,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return 3D line segments representing the main camera FOV pyramid."""
    half_w = float(np.tan(0.5 * hfov_rad)) * depth_m
    corners_b = np.array(
        [
            [depth_m, -half_w, -half_w],
            [depth_m, half_w, -half_w],
            [depth_m, half_w, half_w],
            [depth_m, -half_w, half_w],
        ],
        dtype=np.float64,
    )
    corners_w = np.array([pos + quat_rotate(quat, c) for c in corners_b], dtype=np.float64)
    segs: list[tuple[np.ndarray, np.ndarray]] = []
    for c in corners_w:
        segs.append((pos, c))
    for i in range(4):
        segs.append((corners_w[i], corners_w[(i + 1) % 4]))
    return segs


def _render_frame(
    *,
    pos: np.ndarray,
    quat: np.ndarray,
    t: np.ndarray,
    frame_idx: int,
    start: np.ndarray,
    goal: np.ndarray,
    global_route: np.ndarray | None,
    obstacles: list,
    hfov_rad: float,
    title: str,
    look_at_target: np.ndarray | None = None,
    elev: float = 24.0,
    azim: float = -55.0,
) -> Image.Image:
    fig = plt.figure(figsize=(7.5, 5.5), dpi=110)
    ax = fig.add_subplot(111, projection="3d")

    ti = float(t[frame_idx])
    trail = pos[: frame_idx + 1]

    if global_route is not None and global_route.shape[0] >= 2:
        ax.plot(
            global_route[:, 0],
            global_route[:, 1],
            global_route[:, 2],
            "--",
            color="#888888",
            linewidth=1.0,
            alpha=0.7,
            label="Global Route",
        )

    ax.plot(
        trail[:, 0],
        trail[:, 1],
        trail[:, 2],
        color="#1f77b4",
        linewidth=2.0,
        label="Trajectory",
    )
    ax.scatter([start[0]], [start[1]], [start[2]], color="#2ca02c", s=45, label="Start")
    ax.scatter([goal[0]], [goal[1]], [goal[2]], color="#d62728", s=55, marker="*", label="Goal")
    cur = pos[frame_idx]
    ax.scatter([cur[0]], [cur[1]], [cur[2]], color="#003f88", s=40)

    # Camera FOV frustum
    for p0, p1 in _camera_frustum_segments(cur, quat[frame_idx], hfov_rad, depth_m=1.1):
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]], color="#ff7f0e", linewidth=0.9, alpha=0.8)

    if look_at_target is not None:
        ax.scatter(
            [look_at_target[0]],
            [look_at_target[1]],
            [look_at_target[2]],
            color="#9467bd",
            s=50,
            marker="^",
            label="Look-at Target",
        )

    # Obstacles (point cloud subsample of surface vertices)
    for idx_o, obs in enumerate(obstacles):
        v = obs.vertices_at(ti)
        if v.shape[0] > 400:
            v = v[:: max(1, v.shape[0] // 400)]
        ax.scatter(
            v[:, 0],
            v[:, 1],
            v[:, 2],
            color="#e377c2",
            s=4,
            alpha=0.45,
            label="Human Obstacle" if idx_o == 0 else None,
        )

    # Axis limits around corridor
    all_pts = [pos, start.reshape(1, 3), goal.reshape(1, 3)]
    pts_cat = np.vstack(all_pts)
    pmin = pts_cat.min(axis=0) - 0.6
    pmax = pts_cat.max(axis=0) + 0.6
    ax.set_xlim(min(pmin[0], 10.0), max(pmax[0], 11.9))
    ax.set_ylim(min(pmin[1], -8.8), max(pmax[1], -2.6))
    ax.set_zlim(min(pmin[2], 4.2), max(pmax[2], 5.8))

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.view_init(elev=elev, azim=azim)
    ax.set_title(f"{title}  |  t = {ti:.1f} s", fontsize=10)
    ax.legend(loc="upper right", fontsize=7)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def plot_trial(
    trial_dir: Path,
    *,
    out_png: Path | None = None,
    out_gif: Path | None = None,
    max_frames: int = 40,
    fps: int = 8,
    mesh_dir: Path | None = None,
) -> tuple[Path, Path | None]:
    """Generate a static 3D PNG and optional animated GIF for a completed trial directory."""
    npz_path = trial_dir / "tracked_trajectory.npz"
    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing tracked_trajectory.npz in {trial_dir}")

    data = np.load(npz_path, allow_pickle=False)
    t = np.asarray(data["t"], dtype=np.float64)
    pos = np.asarray(data["pos"], dtype=np.float64)
    quat = np.asarray(data["quat"], dtype=np.float64)
    start = np.asarray(data["start"], dtype=np.float64)
    goal = np.asarray(data["goal"], dtype=np.float64)
    global_route = (
        np.asarray(data["global_route"], dtype=np.float64)
        if "global_route" in data
        else None
    )
    look_at_target = (
        np.asarray(data["look_at_target"], dtype=np.float64)
        if "look_at_target" in data
        else None
    )
    pattern = str(data["pattern"].item()) if "pattern" in data else "none"
    level = int(data["level"].item()) if "level" in data else 3
    method = str(data["method"].item()) if "method" in data else trial_dir.name

    ssot = load_ssot()
    scenario = build_scenario(
        ssot,
        pattern=pattern,
        level=level,
        start=start,
        goal=goal,
        mesh_dir=mesh_dir,
    )

    metrics_path = trial_dir / "metrics.json"
    status_tag = ""
    if metrics_path.is_file():
        with metrics_path.open("r", encoding="utf-8") as f:
            m = json.load(f)
        status_tag = " [OK]" if m.get("success") else " [FAIL]"
    title = f"{method} (pat={pattern}, L{level}){status_tag}"

    png_path = out_png if out_png is not None else trial_dir / "trajectory_3d.png"
    png_path.parent.mkdir(parents=True, exist_ok=True)
    final_img = _render_frame(
        pos=pos,
        quat=quat,
        t=t,
        frame_idx=len(t) - 1,
        start=start,
        goal=goal,
        global_route=global_route,
        obstacles=scenario.obstacles,
        hfov_rad=ssot.main_camera.horizontal_fov_rad,
        title=title,
        look_at_target=look_at_target,
    )
    final_img.save(png_path)

    gif_written: Path | None = None
    if out_gif is not None:
        out_gif.parent.mkdir(parents=True, exist_ok=True)
        n_frames = min(max(2, int(max_frames)), len(t))
        indices = np.linspace(0, len(t) - 1, n_frames, dtype=int)
        frames = [
            _render_frame(
                pos=pos,
                quat=quat,
                t=t,
                frame_idx=int(idx),
                start=start,
                goal=goal,
                global_route=global_route,
                obstacles=scenario.obstacles,
                hfov_rad=ssot.main_camera.horizontal_fov_rad,
                title=title,
                look_at_target=look_at_target,
            )
            for idx in indices
        ]
        duration_ms = max(40, int(round(1000.0 / max(fps, 1))))
        frames[0].save(
            out_gif,
            save_all=True,
            append_images=frames[1:],
            duration=duration_ms,
            loop=0,
        )
        gif_written = out_gif

    return png_path, gif_written


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Plot 3D trajectory PNG and GIF for an offline_eval trial.")
    p.add_argument("trial_dir", type=Path, help="Trial directory containing tracked_trajectory.npz.")
    p.add_argument("--png", type=Path, default=None, help="Output PNG path.")
    p.add_argument("--gif", type=Path, default=None, help="Output GIF path (default: <trial_dir>/trajectory_3d.gif).")
    p.add_argument("--no-gif", action="store_true", help="Skip GIF generation.")
    p.add_argument("--max-frames", type=int, default=30, help="Maximum GIF frames.")
    p.add_argument("--fps", type=int, default=8, help="GIF frames per second.")
    p.add_argument("--mesh-dir", type=Path, default=None, help="Optional override human .dae mesh dir.")
    args = p.parse_args(argv)

    gif_path = None if args.no_gif else (args.gif if args.gif is not None else args.trial_dir / "trajectory_3d.gif")
    png_out, gif_out = plot_trial(
        args.trial_dir,
        out_png=args.png,
        out_gif=gif_path,
        max_frames=args.max_frames,
        fps=args.fps,
        mesh_dir=args.mesh_dir,
    )
    print(f"PNG: {png_out}")
    if gif_out is not None:
        print(f"GIF: {gif_out} ({gif_out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
