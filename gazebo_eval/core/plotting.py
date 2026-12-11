"""Trial plots: path in the iss_body x-y plane with obstacle silhouettes, speed v(t), and fan duty."""

from __future__ import annotations

import csv
import functools
import json
import os

import numpy as np
from scipy.spatial.transform import Rotation

from gazebo_eval.metrics import mesh_distance as md
from gazebo_eval.metrics import trajectory
from gazebo_eval.recording import schema
from gazebo_eval.recording.csv_writer import load_humans_csv, load_numeric_csv

SILHOUETTE_FRAMES = 10
PATH_YLIM = (-9.0, -2.0)
SPEED_YLIM = (0.0, 0.17)
TIME_XMAX_S = 120.0
SILHOUETTE_ALPHA = 0.15


def _import_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    return plt, LineCollection, PolyCollection, Line2D, Patch


@functools.lru_cache(maxsize=None)
def _mesh(path):
    import trimesh

    return trimesh.load(path, force="mesh")


def draw_wall_section(ax, z, mesh_dir=None):
    import trimesh
    _, LineCollection, _, _, _ = _import_matplotlib()

    mesh = _mesh(os.path.join(mesh_dir or md.mesh_root(), md.WALL_MESH))
    segments = trimesh.intersections.mesh_plane(
        mesh, plane_normal=[0.0, 0.0, 1.0], plane_origin=[0.0, 0.0, z - md.JPM_LOCAL_OFFSET[2]]
    )
    if len(segments):
        ax.add_collection(
            LineCollection(
                (segments + md.JPM_LOCAL_OFFSET)[:, :, :2], colors="0.35", linewidths=1.0, zorder=1
            )
        )


def draw_human_silhouette(ax, mesh_path, human, world, i, color, alpha=0.35):
    _, _, PolyCollection, _, _ = _import_matplotlib()
    j = int(
        np.clip(np.searchsorted(world["sim_time"], human["sim_time"][i]), 0, len(world["sim_time"]) - 1)
    )
    iss_rot = Rotation.from_quat(
        [world["iss_qx"][j], world["iss_qy"][j], world["iss_qz"][j], world["iss_qw"][j]]
    )
    iss_p = np.array([world["iss_x"][j], world["iss_y"][j], world["iss_z"][j]])
    position, quat = md.human_pose(
        (
            [human["x"][i], human["y"][i], human["z"][i]],
            [human["qx"][i], human["qy"][i], human["qz"][i], human["qw"][i]],
        )
    )
    mesh = _mesh(mesh_path)
    world_v = Rotation.from_quat(quat).apply(mesh.vertices) + position
    v = iss_rot.inv().apply(world_v - iss_p)[:, :2]
    ax.add_collection(PolyCollection(v[mesh.faces], facecolors=color, edgecolors="none", alpha=alpha, zorder=2))


def draw_box_silhouette(ax, size, obstacle, world, i, color, alpha=0.35):
    import trimesh
    _, _, PolyCollection, _, _ = _import_matplotlib()

    j = int(
        np.clip(
            np.searchsorted(world["sim_time"], obstacle["sim_time"][i]),
            0,
            len(world["sim_time"]) - 1,
        )
    )
    iss_rot = Rotation.from_quat(
        [world["iss_qx"][j], world["iss_qy"][j], world["iss_qz"][j], world["iss_qw"][j]]
    )
    iss_p = np.array([world["iss_x"][j], world["iss_y"][j], world["iss_z"][j]])
    pos = np.array([obstacle["x"][i], obstacle["y"][i], obstacle["z"][i]])
    quat = np.array([obstacle["qx"][i], obstacle["qy"][i], obstacle["qz"][i], obstacle["qw"][i]])
    mesh = trimesh.creation.box(extents=size)
    world_v = Rotation.from_quat(quat).apply(mesh.vertices) + pos
    v = iss_rot.inv().apply(world_v - iss_p)[:, :2]
    ax.add_collection(PolyCollection(v[mesh.faces], facecolors=color, edgecolors="none", alpha=alpha, zorder=2))


STAR_COLORS = {"wall": "tab:blue", "obstacle": "tab:red"}


def draw_closest_points(ax, trial_dir, control):
    _, _, _, Line2D, _ = _import_matplotlib()
    path = os.path.join(trial_dir, "distance_timeseries.csv")
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        data = np.array([r for r in reader], dtype=float)
    handles = []
    for col, name in enumerate(header[1:], start=1):
        i = int(np.argmin(data[:, col]))
        j = int(np.argmin(np.abs(control["sim_time"] - data[i, 0])))
        kind = "wall" if name == "wall" else "obstacle"
        ax.plot(
            control["x"][j],
            control["y"][j],
            marker="*",
            markersize=15,
            color=STAR_COLORS[kind],
            markeredgecolor="k",
            linestyle="none",
            zorder=6,
        )
        handles.append(
            Line2D(
                [],
                [],
                marker="*",
                linestyle="none",
                markersize=13,
                markerfacecolor=STAR_COLORS[kind],
                markeredgecolor="k",
                label="closest to %s: %.2f m" % (kind, data[i, col]),
            )
        )
    return handles


def plot_trial(trial_dir, label="", mesh_dir=None):
    plt, _, _, Line2D, Patch = _import_matplotlib()
    control = load_numeric_csv(os.path.join(trial_dir, schema.CONTROL_CSV))
    world = load_numeric_csv(os.path.join(trial_dir, schema.WORLD_CSV))
    humans = load_humans_csv(os.path.join(trial_dir, schema.HUMANS_CSV))
    spawned_by_name = {}
    trial_json = os.path.join(trial_dir, "trial.json")
    if os.path.exists(trial_json):
        with open(trial_json, encoding="utf-8") as f:
            for rec in json.load(f).get("spawned", []):
                spawned_by_name[rec["name"]] = rec

    fig = plt.figure(figsize=(12, 7))
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 1.4])
    ax_path = fig.add_subplot(grid[:, 0])
    ax_speed = fig.add_subplot(grid[0, 1])
    ax_duty = fig.add_subplot(grid[1, 1], sharex=ax_speed)

    ax_path.plot(control["x"], control["y"], label="actual")
    ref_q = np.column_stack([control["ref_qx"], control["ref_qy"], control["ref_qz"], control["ref_qw"]])
    ref_ok = np.linalg.norm(ref_q, axis=1) > 0.5
    ax_path.plot(control["ref_x"][ref_ok], control["ref_y"][ref_ok], "--", label="setpoint")
    route_path = os.path.join(trial_dir, schema.GLOBAL_ROUTE_CSV)
    has_route = os.path.exists(route_path)
    if has_route:
        route = load_numeric_csv(route_path)
        ax_path.plot(route["x"], route["y"], ":", color="0.25", linewidth=1.5, zorder=3)
    draw_wall_section(ax_path, float(np.mean(control["z"])), mesh_dir)
    for name, human in humans.items():
        picks = sorted(
            set(np.linspace(0, len(human["sim_time"]) - 1, SILHOUETTE_FRAMES).round().astype(int))
        )
        rec = spawned_by_name.get(name, {})
        if rec.get("type") in ("box", "object"):
            for i in picks:
                draw_box_silhouette(ax_path, rec["size"], human, world, i, "tab:orange", alpha=SILHOUETTE_ALPHA)
        else:
            model = rec.get("model") or name.rsplit("_t", 1)[0]
            mesh_path = os.path.join(mesh_dir or md.mesh_root(), md.HUMAN_MESH_DIR, model + ".dae")
            for i in picks:
                draw_human_silhouette(ax_path, mesh_path, human, world, i, "tab:red", alpha=SILHOUETTE_ALPHA)
    star_handles = draw_closest_points(ax_path, trial_dir, control)
    start, end = (control["x"][0], control["y"][0]), (control["x"][-1], control["y"][-1])
    ax_path.annotate("start", start, xytext=(8, 4), textcoords="offset points", fontsize=8, fontweight="bold")
    ax_path.plot(*end, marker="x", color="k", markersize=9, zorder=5)
    ax_path.annotate("end", end, xytext=(8, -12), textcoords="offset points", fontsize=8, fontweight="bold")
    ax_path.set_xlabel("x [m] (iss_body)")
    ax_path.set_ylabel("y [m] (iss_body)")
    ax_path.autoscale_view()
    ax_path.set_ylim(*PATH_YLIM)
    ax_path.set_aspect("equal")
    handles = (
        [
            Line2D([], [], color="C0", label="actual"),
            Line2D([], [], color="C1", ls="--", label="setpoint"),
        ]
        + ([Line2D([], [], color="0.25", ls=":", label="route before departure")] if has_route else [])
        + [
            Line2D([], [], color="0.35", label="ISS wall (z section)"),
            Patch(color="tab:red", alpha=0.35, label="obstacle (%d frames over time)" % SILHOUETTE_FRAMES),
            Line2D([], [], marker="x", color="k", linestyle="none", label="end"),
        ]
        + star_handles
    )
    ax_path.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False)
    ax_path.set_title(label)

    t_rel = control["sim_time"] - control["sim_time"][0]
    ax_speed.plot(t_rel, trajectory.speeds(trajectory.truth_control(control, world)))
    ax_speed.set_ylim(*SPEED_YLIM)
    ax_speed.set_xlim(0, TIME_XMAX_S)
    ax_speed.set_ylabel("speed [m/s]")
    plt.setp(ax_speed.get_xticklabels(), visible=False)

    duty = np.column_stack([control["duty%d" % i] for i in range(schema.N_FANS)])
    duty[trajectory.duty_dropouts(duty)] = np.nan
    ax_duty.fill_between(
        t_rel,
        np.nan_to_num(duty.min(axis=1)),
        np.nan_to_num(duty.max(axis=1)),
        alpha=0.25,
        label="min-max over fans",
    )
    ax_duty.plot(t_rel, duty.mean(axis=1), label="mean over fans")
    ax_duty.set_ylim(-0.02, 1.02)
    ax_duty.set_xlabel("sim time [s]")
    ax_duty.set_ylabel("fan duty")
    ax_duty.legend(loc="upper right", fontsize=7, ncol=2)

    fig.tight_layout()
    path = os.path.join(trial_dir, "trial.png")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path
