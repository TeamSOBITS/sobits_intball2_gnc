#!/usr/bin/env python3
"""Run automated Gazebo batch trials with one command.

    python3 -m gazebo_eval.run_trial --pattern a b c \\
        --method replan_minco replan_gcopter direct_dial_mpc --speed 0.15 --repeat 3

    python3 gazebo_eval/run_trial.py --pattern a --method all --speed 0.15 --repeat 1

Needs Gazebo, control (gnc_bringup.launch.py), guidance (guidance.launch.py), and
virtual_camera.launch.py running. Each trial returns the vehicle to the start, spawns
obstacles (physics-enabled at a fixed ISS phase), sends the goal, records, deletes
the obstacles, and writes trial.json / summary.json / trial.png under
<out>/<run>/<label>_<n>/ (default <out>: <repo>/gazebo_eval/results), plus
all_summaries.json, aggregate.json, and summary_table.md.
"""

from __future__ import annotations

import argparse
import datetime
import itertools
import json
import os
from pathlib import Path
import sys

# Allow running directly via `python3 gazebo_eval/run_trial.py`
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from gazebo_eval.core import aggregate as aggregate_mod  # noqa: E402
from gazebo_eval.core import iss_phase  # noqa: E402
from gazebo_eval.core import scenario as scenario_module  # noqa: E402
from gazebo_eval.core.plotting import plot_trial  # noqa: E402
from gazebo_eval.core.scenario import Scenario, expand_methods  # noqa: E402
from gazebo_eval.metrics.summary import GOAL_TOLERANCE_M, summarize_trial  # noqa: E402
from gazebo_eval.recording import schema  # noqa: E402

DEPTH_WAIT_SIM_S = 10.0
RETURN_TIMEOUT_SIM_S = 120.0
START_ATTITUDE_TOL_DEG = 2.0
RETURN_SETTLE_SIM_S = 5.0
REORIENT_RETRIES = 2
MAX_FAILURES_IN_A_ROW = 2


def default_out_dir() -> str:
    return str(_REPO_ROOT / "gazebo_eval" / "results")


def run_dir_name(
    now,
    patterns,
    methods,
    speeds,
    depth,
    repeat,
    envelopes=("on",),
    depth_source="virtual",
    look_at_camera="main",
    attitude_mode="face_travel",
) -> str:
    envelope = "_env" + "-".join(envelopes) if "off" in envelopes else ""
    source = "_dstereo" if depth_source != "virtual" else ""
    camera = "_cstereo" if look_at_camera != "main" else ""
    att = "_lookat" if attitude_mode == "look_at" else ""
    pat_str = "-".join(str(p).lower() for p in patterns)
    meth_str = "all" if len(methods) == len(scenario_module.METHODS) else "-".join(methods)
    return "{}_p{}_{}_v{}_d{:g}_x{}{}{}{}{}".format(
        now.strftime("%Y%m%d_%H%M%S"),
        pat_str,
        meth_str,
        "-".join(f"{v:g}" for v in speeds),
        depth,
        repeat,
        envelope,
        source,
        camera,
        att,
    )


def build_scenarios(
    patterns,
    methods,
    speeds,
    depth,
    envelopes=("on",),
    depth_source="virtual",
    look_at_camera="main",
    attitude_mode="face_travel",
    look_at_frame="",
    look_at_pos=None,
    pattern_file=None,
):
    expanded_methods = expand_methods(methods)
    scenarios = []
    for p, m, s in itertools.product(patterns, expanded_methods, speeds):
        env_opts = [v == "on" for v in envelopes] if m == "replan_minco" else [None]
        for e in env_opts:
            scenarios.append(
                Scenario(
                    pattern=p,
                    method=m,
                    speed_mps=s,
                    max_depth_m=depth,
                    envelope=e,
                    depth_source=depth_source,
                    look_at_camera=look_at_camera,
                    attitude_mode=attitude_mode,
                    look_at_frame=look_at_frame,
                    look_at_pos=tuple(look_at_pos) if look_at_pos is not None else None,
                    pattern_file=str(pattern_file) if pattern_file is not None else None,
                )
            )
    return scenarios


def _current_pose(node):
    from gazebo_eval.ros.tf_cache import current_pose

    pos, quat = current_pose(node, "body")
    return np.asarray(pos), np.asarray(quat)


def _start_error(node, start_pos, start_quat):
    pos, quat = _current_pose(node)
    angle = (Rotation.from_quat(quat) * Rotation.from_quat(start_quat).inv()).magnitude()
    return float(np.linalg.norm(pos - start_pos)), float(np.degrees(angle))


def _wait_for_depth(node, topic):
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image

    from gazebo_eval.ros.spawner import spin_until

    got = []
    sub = node.create_subscription(Image, topic, lambda m: got.append(m), qos_profile_sensor_data)
    try:
        if not spin_until(node, DEPTH_WAIT_SIM_S, lambda: bool(got)):
            raise RuntimeError(f"no depth frame on {topic}")
    finally:
        node.destroy_subscription(sub)


def _return_to_start(node, scenario):
    from gazebo_eval.ros import goal_client, trial_setup
    from gazebo_eval.ros.spawner import spin_until

    start_pos, start_quat = (np.asarray(v) for v in goal_client.location_xyz(node, scenario.start))
    pos_err, att_err = _start_error(node, start_pos, start_quat)
    if pos_err > GOAL_TOLERANCE_M or att_err > START_ATTITUDE_TOL_DEG:
        trial_setup.apply_return_profile(node)
        goal_client.go_to(node, scenario.start, RETURN_TIMEOUT_SIM_S)
        for attempt in range(REORIENT_RETRIES + 1):
            errors = []

            def settled():
                errors[:] = _start_error(node, start_pos, start_quat)
                return errors[0] <= GOAL_TOLERANCE_M and errors[1] <= START_ATTITUDE_TOL_DEG

            spin_until(node, RETURN_SETTLE_SIM_S, settled)
            pos_err, att_err = errors
            if settled() or attempt == REORIENT_RETRIES:
                break
            goal_client.go_to(node, scenario.start, RETURN_TIMEOUT_SIM_S)
        if pos_err > GOAL_TOLERANCE_M or att_err > START_ATTITUDE_TOL_DEG:
            raise RuntimeError(f"could not return to the start: {pos_err:.3f} m, {att_err:.1f} deg")
    return start_pos, {"position_m": pos_err, "attitude_deg": att_err}


def run_one(node, spawner, scenario: Scenario, trial_dir, timeout_sim_s, spawn_wait_s, spawn_phase=None):
    from gazebo_eval.ros import goal_client, trial_setup
    from gazebo_eval.ros.motion_driver import ObstacleMotionDriver
    from gazebo_eval.ros.recorder import TrialRecorder
    from gazebo_eval.ros.spawner import spin_until

    os.makedirs(trial_dir)
    trial_id = os.path.basename(trial_dir).split("_")[-1]
    start_xyz, start_error = _return_to_start(node, scenario)
    applied_params = trial_setup.apply_method(node, scenario)
    depth_ranges = trial_setup.check_depth(node, scenario)
    goal_xyz = np.asarray(goal_client.location_xyz(node, scenario.goal)[0])
    _wait_for_depth(node, trial_setup.depth_topic(scenario.depth_source))
    spawned = []
    motion_driver = None
    recorder = None
    reached, result_type = False, None
    goal_sent = node.get_clock().now().nanoseconds * 1e-9
    try:
        spawned = spawner.spawn(scenario, "t" + trial_id, phase=spawn_phase)
        motion_driver = ObstacleMotionDriver(node, spawned, scenario.obstacles)
        recorder = TrialRecorder(
            node,
            trial_dir,
            [r["name"] for r in spawned],
            attitude_mode=scenario.attitude_mode,
            look_at_camera=scenario.look_at_camera,
            look_at_frame=scenario.look_at_frame,
            look_at_pos=scenario.look_at_pos,
        )
        spin_until(node, spawn_wait_s, lambda: False)
        goal_sent = node.get_clock().now().nanoseconds * 1e-9
        motion_driver.mark_departure(goal_sent)
        reached, result_type = goal_client.go_to(node, scenario.goal, timeout_sim_s)
    finally:
        if motion_driver is not None:
            motion_driver.stop()
        if recorder is not None:
            recorder.stop()
        if spawned:
            spawner.delete(spawned)
    with open(os.path.join(trial_dir, "trial.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "label": scenario.label,
                "scenario": scenario.to_dict(),
                "start_xyz": start_xyz.tolist(),
                "goal_xyz": goal_xyz.tolist(),
                "goal_sent_sim_time": goal_sent,
                "spawn_wait_s": spawn_wait_s,
                "spawn_phase_deg": spawn_phase,
                "reference_route": recorder.reference_route,
                "goal_reached": reached,
                "goal_result_type": result_type,
                "recording_version": schema.RECORDING_VERSION,
                "start_error": start_error,
                "applied_params": applied_params,
                "depth_ranges_m": depth_ranges,
                "spawned": spawned,
                "node_log": recorder.log_path,
            },
            f,
            indent=2,
        )
    summary = summarize_trial(trial_dir)
    plot_trial(trial_dir, scenario.label)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--pattern", nargs="+", default=["a", "b", "c"])
    parser.add_argument(
        "--pattern-file",
        default=None,
        help="Override obstacle pattern YAML path (default: offline_eval/configs/patterns.yaml)",
    )
    parser.add_argument(
        "--method",
        nargs="+",
        default=["replan_minco"],
        help="One or more of the 13 methods, or 'all'",
    )
    parser.add_argument("--speed", nargs="+", type=float, default=[0.15], help="[m/s]")
    parser.add_argument(
        "--envelope",
        nargs="+",
        choices=["on", "off"],
        default=["on"],
        help="MINCO wrench envelope (replan_minco only; other methods ignore it)",
    )
    parser.add_argument("--depth", type=float, default=3.0, help="[m]; must match running nodes")
    parser.add_argument(
        "--depth-source",
        choices=scenario_module.DEPTH_SOURCES,
        default="virtual",
        help="depth source mapped by guidance: virtual or stereo",
    )
    parser.add_argument(
        "--look-at-camera",
        choices=scenario_module.LOOK_AT_CAMERAS,
        default="main",
        help="camera axis aligned in face_travel or look_at mode (main or stereo)",
    )
    parser.add_argument(
        "--attitude-mode",
        choices=scenario_module.ATTITUDE_MODES,
        default="face_travel",
        help="attitude reference mode: face_travel or look_at",
    )
    parser.add_argument(
        "--look-at-frame",
        default="",
        help="TF frame to look at when --attitude-mode look_at",
    )
    parser.add_argument(
        "--look-at-pos",
        nargs=3,
        type=float,
        default=None,
        metavar=("X", "Y", "Z"),
        help="Fixed [x, y, z] target in iss_body when --attitude-mode look_at",
    )
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=300.0, help="per trial [sim s]")
    parser.add_argument(
        "--spawn-wait",
        type=float,
        default=3.0,
        help="sim seconds between spawning obstacles and sending the goal (depth map settle)",
    )
    parser.add_argument(
        "--spawn-phase",
        type=float,
        default=iss_phase.DEFAULT_SPAWN_PHASE_DEG,
        help="ISS oscillation phase [deg] to spawn obstacles at; negative spawns at once",
    )
    parser.add_argument("--out", default=None, help="output root (default: <repo>/gazebo_eval/results)")
    parser.add_argument("--preflight-only", action="store_true", help="run preflight checks and exit")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    scenarios = build_scenarios(
        args.pattern,
        args.method,
        args.speed,
        args.depth,
        envelopes=args.envelope,
        depth_source=args.depth_source,
        look_at_camera=args.look_at_camera,
        attitude_mode=args.attitude_mode,
        look_at_frame=args.look_at_frame,
        look_at_pos=args.look_at_pos,
        pattern_file=args.pattern_file,
    )

    import rclpy
    from rclpy.node import Node
    from rclpy.parameter import Parameter

    from gazebo_eval.ros.preflight import run_preflight
    from gazebo_eval.ros.spawner import HumanSpawner

    run_dir = os.path.join(
        os.path.expanduser(args.out or default_out_dir()),
        run_dir_name(
            datetime.datetime.now(),
            args.pattern,
            expand_methods(args.method),
            args.speed,
            args.depth,
            args.repeat,
            args.envelope,
            args.depth_source,
            args.look_at_camera,
            args.attitude_mode,
        ),
    )

    rclpy.init()
    node = Node(
        "gazebo_eval_trials",
        parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
    )
    spawner = HumanSpawner(node)
    results = []
    try:
        run_preflight(node, scenarios[0], spawner, all_scenarios=scenarios)
        if args.preflight_only:
            return 0
        failures_in_a_row = 0
        for n, scenario in enumerate(s for s in scenarios for _ in range(args.repeat)):
            trial_dir = os.path.join(run_dir, f"{scenario.label}_{n:03d}")
            try:
                summary = run_one(
                    node,
                    spawner,
                    scenario,
                    trial_dir,
                    args.timeout,
                    args.spawn_wait,
                    args.spawn_phase if args.spawn_phase >= 0 else None,
                )
            except Exception as error:
                os.makedirs(trial_dir, exist_ok=True)
                with open(os.path.join(trial_dir, "error.json"), "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "label": scenario.label,
                            "scenario": scenario.to_dict(),
                            "error": repr(error),
                        },
                        f,
                        indent=2,
                    )
                print(f"{scenario.label} #{n}: FAILED {error!r}", flush=True)
                failures_in_a_row += 1
                if failures_in_a_row >= MAX_FAILURES_IN_A_ROW:
                    print("stopping: consecutive failures", flush=True)
                    break
                continue
            failures_in_a_row = 0
            results.append(summary)
            print(
                f"{scenario.label} #{n}: reached={summary['goal_reached']} "
                f"collision={summary['collision']} success={summary['avoidance_success']}",
                flush=True,
            )
    finally:
        if not args.preflight_only:
            os.makedirs(run_dir, exist_ok=True)
            with open(os.path.join(run_dir, "all_summaries.json"), "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)
            if results:
                aggregate_mod.write_aggregate_outputs(run_dir)
        node.destroy_node()
        rclpy.shutdown()
    if not args.preflight_only:
        print("results:", run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
