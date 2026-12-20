#!/usr/bin/env python3
"""Run automated Gazebo batch trials with one command.

    python3 -m eval.gazebo.run_trial --pattern a b c \\
        --method replan_minco replan_gcopter direct_dial_mpc --speed 0.15 --repeat 3

    python3 eval/gazebo/run_trial.py --pattern a --method all --speed 0.15 --repeat 1

Needs Gazebo, control (gnc_bringup.launch.py), guidance (guidance.launch.py), and
virtual_camera.launch.py running. Each trial returns the vehicle to the start, spawns
obstacles (physics-enabled at a fixed ISS phase), sends the goal, records, deletes
the obstacles, and writes trial.json / summary.json / trial.png under
<out>/<run>/<label>_<n>/ (default <out>: <repo>/eval/gazebo/results), plus
all_summaries.json, aggregate.json, and summary_table.md.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys

# Allow running directly via `python3 eval/gazebo/run_trial.py`
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from eval.common.batch_control import (  # noqa: E402
    GracefulStopController,
    archive_path,
    atomic_write_json,
    check_graceful_stop,
    load_json_dict,
)
from eval.gazebo.core import aggregate as aggregate_mod  # noqa: E402
from eval.gazebo.core.capabilities import (  # noqa: E402
    format_capabilities_banner,
    get_cpp_capabilities,
)
from eval.gazebo.core import iss_phase  # noqa: E402
from eval.gazebo.core import scenario as scenario_module  # noqa: E402
from eval.gazebo.core.plotting import plot_trial  # noqa: E402
from eval.gazebo.core.scenario import Scenario, expand_methods  # noqa: E402
from eval.gazebo.metrics.summary import GOAL_TOLERANCE_M, summarize_trial  # noqa: E402
from eval.gazebo.recording import schema  # noqa: E402

DEPTH_WAIT_SIM_S = 10.0
RETURN_TIMEOUT_SIM_S = 120.0
START_ATTITUDE_TOL_DEG = 2.0
RETURN_SETTLE_SIM_S = 5.0
REORIENT_RETRIES = 2
MAX_FAILURES_IN_A_ROW = 2
PATTERN_CONTACT_TOLERANCE_M = 0.001
PATTERN_WARN_WALL_CLEARANCE_M = 0.10
DEFAULT_TIMEOUT_SIM_S = 300.0
LOW_SPEED_TIMEOUT_REF_MPS = 0.12
MAX_AUTO_TIMEOUT_SIM_S = 600.0
SFC_BACKEND_PARAMS = (
    "guidance.gcopter_sfc_backend",
    "guidance.ipc_mpc_sfc_backend",
)
CONTROL_CONFIG_PARAMS = (
    "control.optimal_thrust_allocation_enabled",
    "control.direct_fan_duty_topic",
    "trajectory_controller.trajectory_envelope_projection",
    "trajectory_controller.trajectory_envelope_rho",
    "trajectory_controller.trajectory_envelope_torque_rho",
    "trajectory_controller.trajectory_envelope_allocator_aware",
)


def resolve_code_commit(repo_root: Path | str | None = None) -> str:
    """Return current git HEAD commit hash, or ``"unknown"`` if unavailable."""
    cwd = str(repo_root or _REPO_ROOT)
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except Exception:
        return "unknown"
    commit = (proc.stdout or "").strip()
    return commit if proc.returncode == 0 and commit else "unknown"


def read_sfc_backend_params(node, node_name: str = "/guidance_node") -> dict[str, object]:
    """Best-effort read of live SFC backend parameters from ``/guidance_node``."""
    if node is None:
        return {name: None for name in SFC_BACKEND_PARAMS}
    try:
        from eval.gazebo.ros.params import get_parameters_best_effort

        return get_parameters_best_effort(node, node_name, SFC_BACKEND_PARAMS)
    except Exception:
        return {name: None for name in SFC_BACKEND_PARAMS}


def read_control_config(
    node,
    applied_params: dict[str, object] | None = None,
    node_name: str = "/jaxa_control_node",
) -> dict[str, object]:
    """Build ``control_config`` metadata for ``trial.json`` from ``/jaxa_control_node`` and ``applied_params``."""
    raw: dict[str, object] = {}
    if node is not None:
        try:
            from eval.gazebo.ros.params import get_parameters_best_effort

            raw = dict(get_parameters_best_effort(node, node_name, CONTROL_CONFIG_PARAMS))
        except Exception:
            raw = {}
    applied = dict(applied_params or {})

    def _pick(key: str, default: object = None) -> object:
        val = raw.get(key)
        if val is not None:
            return val
        val = applied.get(key)
        return default if val is None else val

    opt_alloc = _pick("control.optimal_thrust_allocation_enabled")
    opt_alloc_bool = None if opt_alloc is None else bool(opt_alloc)
    duty_topic = str(_pick("control.direct_fan_duty_topic", "/ctl/duty") or "/ctl/duty")
    if opt_alloc_bool is True:
        output_topic = duty_topic
    elif opt_alloc_bool is False:
        output_topic = "/ctl/wrench"
    else:
        output_topic = None

    return {
        "output_topic": output_topic,
        "optimal_thrust_allocation_enabled": opt_alloc_bool,
        "direct_fan_duty_topic": duty_topic,
        "trajectory_envelope_projection": _pick("trajectory_controller.trajectory_envelope_projection"),
        "trajectory_envelope_rho": _pick("trajectory_controller.trajectory_envelope_rho"),
        "trajectory_envelope_torque_rho": _pick("trajectory_controller.trajectory_envelope_torque_rho"),
        "trajectory_envelope_allocator_aware": _pick("trajectory_controller.trajectory_envelope_allocator_aware"),
    }


EXTERNAL_DEPTH_NODES = ("/stereo_node", "/depth_node")
DEFAULT_CONFIG_YAML_RELPATHS = (
    "gnc_py/config/gnc_params.yaml",
    "gnc_py/config/replan_space_gcopter_override.yaml",
    "gnc_py/config/v1_baseline_override.yaml",
)


def classify_goal_termination(
    reached: bool | None,
    result_type: object,
    failure_reason: str | None,
) -> str:
    """Classify what terminated a trial goal for ``trial.json['goal_terminated_by']``."""
    if reached is True:
        return "goal_reached"
    reason_low = (failure_reason or "").strip().lower()
    if "timeout" in reason_low:
        return "timeout"
    if "cancel" in reason_low:
        return "cancelled"
    if "abort" in reason_low or result_type == 1 or "abort" in str(result_type or "").lower():
        return "aborted"
    if reason_low:
        return f"failure:{(failure_reason or '').strip()}"
    return "unknown"


def compute_file_sha256(path: str | Path | None) -> str | None:
    """Return lowercase hex SHA-256 of ``path``, or ``None`` if unavailable."""
    if not path:
        return None
    try:
        p = Path(path)
        if not p.is_file():
            return None
        digest = hashlib.sha256()
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def collect_yaml_snapshots(
    yaml_paths: list[str | Path | None] | tuple[str | Path | None, ...],
) -> list[dict[str, str | None]]:
    """Return deduplicated ``[{path, sha256}, ...]`` snapshots for existing config YAML files."""
    seen: set[str] = set()
    out: list[dict[str, str | None]] = []
    for raw in yaml_paths:
        if not raw:
            continue
        p = Path(raw)
        key = str(p)
        if key in seen:
            continue
        seen.add(key)
        sha = compute_file_sha256(p)
        if sha is not None:
            out.append({"path": key, "sha256": sha})
    return out


def read_node_all_params(node, node_name: str) -> dict[str, object]:
    """Best-effort snapshot of all effective parameters from a ROS 2 node.

    Falls back safely to ``{}`` when ``node`` is ``None``, ROS 2 libraries are
    unavailable, or the target node does not respond.
    """
    if node is None:
        return {}
    try:
        from rcl_interfaces.srv import ListParameters
        from eval.gazebo.ros.params import _call, get_parameters_best_effort

        resp = _call(
            node,
            ListParameters,
            f"{node_name}/list_parameters",
            ListParameters.Request(),
        )
        names = sorted(getattr(getattr(resp, "result", None), "names", None) or [])
        if not names:
            return {}
        return dict(get_parameters_best_effort(node, node_name, names))
    except Exception:
        return {}


def build_reproducibility_snapshot(
    node,
    scenario: Scenario,
    *,
    repo_root: Path | None = None,
    extra_yaml_paths: list[str | Path | None] | None = None,
) -> dict[str, object]:
    """Build reproducibility snapshot for ``trial.json['reproducibility']``."""
    root = repo_root or _REPO_ROOT
    candidates: list[str | Path | None] = [
        getattr(scenario, "pattern_file", None),
        *(root / rel for rel in DEFAULT_CONFIG_YAML_RELPATHS),
        *(extra_yaml_paths or ()),
    ]
    external_depth_params: dict[str, dict[str, object]] = {}
    if node is not None:
        present_nodes: set[str] | None = None
        get_names_fn = getattr(node, "get_node_names", None)
        if callable(get_names_fn):
            try:
                present_nodes = {str(n).lstrip("/") for n in get_names_fn()}
            except Exception:
                present_nodes = None
        for ext_node in EXTERNAL_DEPTH_NODES:
            if present_nodes is not None and ext_node.lstrip("/") not in present_nodes:
                continue
            params = read_node_all_params(node, ext_node)
            if params and any(v is not None for v in params.values()):
                external_depth_params[ext_node] = params
    return {
        "config_yaml_snapshots": collect_yaml_snapshots(candidates),
        "guidance_params": read_node_all_params(node, "/guidance_node"),
        "jaxa_control_params": read_node_all_params(node, "/jaxa_control_node"),
        "external_depth_params": external_depth_params,
    }


def _positive_finite_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid float value: {value!r}") from exc
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError(
            f"value must be a positive finite number, got {value!r}"
        )
    return parsed


def resolve_trial_timeout(speed_mps: float, explicit_timeout: float | None = None) -> float:
    """Return per-trial timeout [sim s], auto-extending for low speeds when --timeout is omitted."""
    if explicit_timeout is not None:
        timeout = float(explicit_timeout)
        if not math.isfinite(timeout) or timeout <= 0.0:
            raise ValueError(
                f"explicit_timeout must be a positive finite number, got {explicit_timeout!r}"
            )
        return timeout
    speed = float(speed_mps)
    if math.isnan(speed):
        raise ValueError("speed_mps must not be NaN")
    if speed <= 0.0:
        return MAX_AUTO_TIMEOUT_SIM_S
    if speed < LOW_SPEED_TIMEOUT_REF_MPS:
        scaled = DEFAULT_TIMEOUT_SIM_S * (LOW_SPEED_TIMEOUT_REF_MPS / speed)
        return min(MAX_AUTO_TIMEOUT_SIM_S, max(DEFAULT_TIMEOUT_SIM_S, scaled))
    return DEFAULT_TIMEOUT_SIM_S


def default_out_dir() -> str:
    return str(_REPO_ROOT / "eval" / "gazebo" / "results")


def run_dir_name(
    now,
    patterns,
    methods,
    speeds,
    depth,
    repeat,
    envelopes=("on",),
    depth_source="virtual",
    look_at_camera=None,
    attitude_mode="face_travel",
) -> str:
    resolved_camera = (
        scenario_module.default_look_at_camera(depth_source)
        if look_at_camera is None
        else look_at_camera
    )
    envelope = "_env" + "-".join(envelopes) if "off" in envelopes else ""
    source = f"_d{depth_source}" if depth_source != "virtual" else ""
    camera = "_cstereo" if resolved_camera != "main" else ""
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
    look_at_camera=None,
    attitude_mode="face_travel",
    look_at_frame="",
    look_at_pos=None,
    pattern_file=None,
):
    resolved_camera = (
        scenario_module.default_look_at_camera(depth_source)
        if look_at_camera is None
        else look_at_camera
    )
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
                    look_at_camera=resolved_camera,
                    attitude_mode=attitude_mode,
                    look_at_frame=look_at_frame,
                    look_at_pos=tuple(look_at_pos) if look_at_pos is not None else None,
                    pattern_file=str(pattern_file) if pattern_file is not None else None,
                )
            )
    return scenarios


def _current_pose(node):
    from eval.gazebo.ros.tf_cache import current_pose

    pos, quat = current_pose(node, "body")
    return np.asarray(pos), np.asarray(quat)


def _start_error(node, start_pos, start_quat):
    pos, quat = _current_pose(node)
    angle = (Rotation.from_quat(quat) * Rotation.from_quat(start_quat).inv()).magnitude()
    return float(np.linalg.norm(pos - start_pos)), float(np.degrees(angle))


def _wait_for_depth(node, topic):
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image

    from eval.gazebo.ros.spawner import spin_until

    got = []
    sub = node.create_subscription(Image, topic, lambda m: got.append(m), qos_profile_sensor_data)
    try:
        if not spin_until(node, DEPTH_WAIT_SIM_S, lambda: bool(got)):
            raise RuntimeError(f"no depth frame on {topic}")
    finally:
        node.destroy_subscription(sub)


def _return_to_start(node, scenario):
    from eval.gazebo.ros import goal_client, trial_setup
    from eval.gazebo.ros.spawner import spin_until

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


def _try_cancel_active_goal(client) -> None:
    """Best-effort cancel of an in-flight action goal on KeyboardInterrupt."""
    cancel_fn = getattr(client, "cancel_active_goal", None)
    if callable(cancel_fn):
        try:
            cancel_fn()
        except Exception:
            pass


def _send_goal_with_reason(node, goal_name, timeout_sim_s):
    from ib2_msgs.action import CtlCommand
    from eval.gazebo.ros import goal_client

    pos, quat = goal_client.location_xyz(node, goal_name)
    client = goal_client.CtlCommandActionClient(node)
    try:
        result = client.send_goal(pos, quat, result_timeout_sec=timeout_sim_s)
    except KeyboardInterrupt:
        _try_cancel_active_goal(client)
        raise
    if result is None:
        reason = getattr(client, "last_failure_reason", None) or "result=None"
        return False, None, reason
    reached = result.type == CtlCommand.Result.TERMINATE_SUCCESS
    result_type = int(result.type)
    if reached:
        return True, result_type, None
    reason = getattr(client, "last_failure_reason", None) or f"result_type={result_type}"
    return False, result_type, reason


def check_patterns_preflight(
    scenarios,
    *,
    check_fn=None,
    contact_tol_m: float = PATTERN_CONTACT_TOLERANCE_M,
    warn_wall_m: float = PATTERN_WARN_WALL_CLEARANCE_M,
):
    """Validate unique patterns before ROS/Gazebo trials; block penetrations/overlaps/TF collisions."""
    if check_fn is None:
        from eval.gazebo.check_patterns import check_pattern as check_fn

    seen = set()
    errors = []
    warnings = []
    for sc in scenarios:
        key = (sc.pattern, sc.pattern_file)
        if key in seen:
            continue
        seen.add(key)
        try:
            report = check_fn(
                sc.pattern,
                pattern_file=sc.pattern_file,
                min_wall_clearance_m=warn_wall_m,
                strict_fcl=False,
            )
        except (ImportError, FileNotFoundError, OSError) as exc:
            msg = f"[WARN] pattern '{sc.pattern}' check skipped ({exc})"
            print(msg, flush=True)
            warnings.append(msg)
            continue

        for obs in report.obstacles:
            if obs.tf_frame_collision is not None:
                errors.append(f"{sc.pattern}.{obs.slot}: TF collision ({obs.tf_frame_collision})")
            if report.backend == "fcl":
                if obs.wall_clearance_m <= contact_tol_m:
                    errors.append(
                        f"{sc.pattern}.{obs.slot}: wall penetration ({obs.wall_clearance_m:.4f} m <= {contact_tol_m} m)"
                    )
                elif obs.wall_clearance_m < warn_wall_m:
                    msg = (
                        f"[WARN] pattern '{sc.pattern}' slot '{obs.slot}': "
                        f"wall_clearance_m={obs.wall_clearance_m:.3f} m < {warn_wall_m:.2f} m"
                    )
                    print(msg, flush=True)
                    warnings.append(msg)
                if obs.motion_wall_clearance_m is not None:
                    if obs.motion_wall_clearance_m <= contact_tol_m:
                        errors.append(
                            f"{sc.pattern}.{obs.slot}: motion wall penetration "
                            f"({obs.motion_wall_clearance_m:.4f} m <= {contact_tol_m} m)"
                        )
                    elif obs.motion_wall_clearance_m < warn_wall_m:
                        msg = (
                            f"[WARN] pattern '{sc.pattern}' slot '{obs.slot}': "
                            f"motion_wall_clearance_m={obs.motion_wall_clearance_m:.3f} m < {warn_wall_m:.2f} m"
                        )
                        print(msg, flush=True)
                        warnings.append(msg)
                if obs.min_obstacle_clearance_m is not None and obs.min_obstacle_clearance_m <= contact_tol_m:
                    errors.append(
                        f"{sc.pattern}.{obs.slot}: obstacle overlap ({obs.min_obstacle_clearance_m:.4f} m <= {contact_tol_m} m)"
                    )
                if obs.start_clearance_m <= contact_tol_m:
                    errors.append(
                        f"{sc.pattern}.{obs.slot}: start overlap ({obs.start_clearance_m:.4f} m <= {contact_tol_m} m)"
                    )
                if obs.goal_clearance_m <= contact_tol_m:
                    errors.append(
                        f"{sc.pattern}.{obs.slot}: goal overlap ({obs.goal_clearance_m:.4f} m <= {contact_tol_m} m)"
                    )
            else:
                if obs.wall_clearance_m < 0.0:
                    errors.append(
                        f"{sc.pattern}.{obs.slot}: wall penetration (fallback, {obs.wall_clearance_m:.4f} m < 0.0 m)"
                    )
                elif obs.wall_clearance_m < warn_wall_m:
                    msg = (
                        f"[WARN] pattern '{sc.pattern}' slot '{obs.slot}' (fallback): "
                        f"wall_clearance_m={obs.wall_clearance_m:.3f} m < {warn_wall_m:.2f} m"
                    )
                    print(msg, flush=True)
                    warnings.append(msg)
                if obs.motion_wall_clearance_m is not None:
                    if obs.motion_wall_clearance_m < 0.0:
                        errors.append(
                            f"{sc.pattern}.{obs.slot}: motion wall penetration "
                            f"(fallback, {obs.motion_wall_clearance_m:.4f} m < 0.0 m)"
                        )
                    elif obs.motion_wall_clearance_m < warn_wall_m:
                        msg = (
                            f"[WARN] pattern '{sc.pattern}' slot '{obs.slot}' (fallback): "
                            f"motion_wall_clearance_m={obs.motion_wall_clearance_m:.3f} m < {warn_wall_m:.2f} m"
                        )
                        print(msg, flush=True)
                        warnings.append(msg)
    if errors:
        print(
            "[ERROR] pattern interference check failed: " + "; ".join(errors),
            file=sys.stderr,
            flush=True,
        )
        raise SystemExit(2)
    return warnings


def run_one(node, spawner, scenario: Scenario, trial_dir, timeout_sim_s, spawn_wait_s, spawn_phase=None, *, v1_baseline=False):
    from eval.gazebo.ros import goal_client, trial_setup
    from eval.gazebo.ros.motion_driver import ObstacleMotionDriver
    from eval.gazebo.ros.recorder import TrialRecorder
    from eval.gazebo.ros.spawner import spin_until

    os.makedirs(trial_dir)
    trial_id = os.path.basename(trial_dir).split("_")[-1]
    start_xyz, start_error = _return_to_start(node, scenario)
    applied_params = dict(
        (trial_setup.apply_method(node, scenario, v1_baseline=True)
         if v1_baseline else trial_setup.apply_method(node, scenario)) or {}
    )
    for param_name, param_val in read_sfc_backend_params(node).items():
        if param_val is not None or param_name not in applied_params:
            applied_params[param_name] = param_val
    control_config = read_control_config(node, applied_params=applied_params)
    reproducibility = build_reproducibility_snapshot(node, scenario)
    depth_ranges = trial_setup.check_depth(node, scenario)
    goal_xyz = np.asarray(goal_client.location_xyz(node, scenario.goal)[0])
    depth_topics_fn = getattr(
        trial_setup,
        "depth_topics",
        lambda ds: (trial_setup.depth_topic(ds),),
    )
    for topic in depth_topics_fn(scenario.depth_source):
        _wait_for_depth(node, topic)
    spawned = []
    motion_driver = None
    recorder = None
    reached, result_type, failure_reason = False, None, None
    goal_sent = node.get_clock().now().nanoseconds * 1e-9
    events_jsonl_path = os.path.join(os.path.abspath(trial_dir), "events.jsonl")
    try:
        from eval.gazebo.ros import params as ros_params

        ros_params.set_parameters(
            node, "/guidance_node", {"guidance.events_jsonl_path": events_jsonl_path}
        )
    except Exception as exc:
        print(
            f"[WARN] failed to enable guidance.events_jsonl_path={events_jsonl_path!r}: {exc!r}",
            file=sys.stderr,
            flush=True,
        )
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
        reached, result_type, failure_reason = _send_goal_with_reason(
            node, scenario.goal, timeout_sim_s
        )
    finally:
        try:
            from eval.gazebo.ros import params as ros_params

            ros_params.set_parameters(
                node, "/guidance_node", {"guidance.events_jsonl_path": ""}
            )
        except Exception as exc:
            print(
                f"[WARN] failed to reset guidance.events_jsonl_path: {exc!r}",
                file=sys.stderr,
                flush=True,
            )
        if motion_driver is not None:
            try:
                motion_driver.stop()
            except Exception as exc:
                print(
                    f"[WARN] motion_driver.stop() failed: {exc!r}",
                    file=sys.stderr,
                    flush=True,
                )
        if recorder is not None:
            try:
                recorder.stop()
            except Exception as exc:
                print(
                    f"[WARN] recorder.stop() failed: {exc!r}",
                    file=sys.stderr,
                    flush=True,
                )
        if spawned:
            try:
                spawner.delete(spawned)
            except Exception as exc:
                print(
                    f"[WARN] spawner.delete() failed: {exc!r}",
                    file=sys.stderr,
                    flush=True,
                )
    atomic_write_json(
        os.path.join(trial_dir, "trial.json"),
        {
            "label": scenario.label,
            "scenario": scenario.to_dict(),
            "capabilities": get_cpp_capabilities(),
            "start_xyz": start_xyz.tolist(),
            "goal_xyz": goal_xyz.tolist(),
            "goal_sent_sim_time": goal_sent,
            "code_commit": resolve_code_commit(),
            "timeout_sim_s": timeout_sim_s,
            "spawn_wait_s": spawn_wait_s,
            "spawn_phase_deg": spawn_phase,
            "reference_route": recorder.reference_route,
            "goal_reached": reached,
            "goal_result_type": result_type,
            "goal_failure_reason": failure_reason,
            "goal_terminated_by": classify_goal_termination(reached, result_type, failure_reason),
            "recording_version": schema.RECORDING_VERSION,
            "start_error": start_error,
            "applied_params": applied_params,
            "control_config": control_config,
            "reproducibility": reproducibility,
            "depth_ranges_m": depth_ranges,
            "spawned": spawned,
            "node_log": recorder.log_path,
        },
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
        help="Override obstacle pattern YAML path (default: eval/headless/configs/patterns.yaml)",
    )
    parser.add_argument(
        "--method",
        "--planner",
        dest="method",
        nargs="+",
        default=["replan_minco"],
        help="One or more of the 9 methods, or 'all'",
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
        help="depth source mapped by guidance: virtual, stereo, da3, da3_stereo, or stereo_da3",
    )
    parser.add_argument(
        "--look-at-camera",
        choices=scenario_module.LOOK_AT_CAMERAS,
        default=None,
        help="camera axis aligned in face_travel or look_at mode (main or stereo; default: stereo for --depth-source stereo/stereo_da3, else main)",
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
    parser.add_argument(
        "--timeout",
        type=_positive_finite_float,
        default=None,
        help=(
            f"per trial [sim s] (default: {DEFAULT_TIMEOUT_SIM_S:g}, "
            f"auto-extended up to {MAX_AUTO_TIMEOUT_SIM_S:g} s for speed < {LOW_SPEED_TIMEOUT_REF_MPS:g} m/s)"
        ),
    )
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
    parser.add_argument("--out", default=None, help="output root (default: <repo>/eval/gazebo/results)")
    parser.add_argument("--preflight-only", action="store_true", help="run preflight checks and exit")
    parser.add_argument(
        "--v1-baseline",
        action="store_true",
        help="expect legacy v1.0 WLS-OFF mode (v1_baseline_override.yaml) for non-*_wls methods",
    )
    parser.add_argument(
        "--stop-file",
        default=None,
        help="path to sentinel file; if it exists before the next trial, stop gracefully",
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="resume an existing run directory (matches trials by scenario.label)",
    )
    parser.add_argument(
        "--retry-errors",
        action="store_true",
        help="with --resume, archive errored trial dirs and re-run them",
    )
    return parser


_check_graceful_stop = check_graceful_stop

_TRIAL_DIR_SUFFIX_RE = re.compile(r"^(?P<label>.+)_(?P<idx>[0-9]+)$")


def _load_all_summaries(run_dir: str) -> list:
    """Load all valid ``<run_dir>/<trial>/summary.json`` dicts (excluding ``_archived``)."""
    summaries = []
    root = Path(run_dir)
    if not root.is_dir():
        return summaries
    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or entry.name == "_archived":
            continue
        summary_path = entry / "summary.json"
        if not summary_path.is_file():
            continue
        data, _err = load_json_dict(summary_path)
        if data is not None:
            summaries.append(data)
    return summaries


def _plan_resume_schedule(
    run_dir: str,
    scenarios: list[Scenario],
    repeat: int,
    *,
    retry_errors: bool = False,
) -> tuple[list[tuple[int, Scenario]], list]:
    """Scan ``run_dir`` by ``scenario.label`` and return ``(schedule, existing_summaries)``.

    - Completed dirs (valid ``summary.json``) count toward ``repeat`` per scenario.
    - Incomplete dirs (missing/corrupt ``summary.json`` and no ``error.json``) are archived.
    - Errored dirs (``error.json`` without valid ``summary.json``) are archived when
      ``retry_errors=True``; otherwise they are left untouched and do not count as completed.
    - Fresh slot indices start at ``max_existing_numeric_suffix + 1`` across ``run_dir``.
    """
    root = Path(run_dir)
    archive_root = root / "_archived"
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    scenario_labels = {sc.label for sc in scenarios}
    completed_by_label: dict[str, int] = {lbl: 0 for lbl in scenario_labels}
    max_idx = -1
    existing_summaries: list = []

    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or entry.name == "_archived":
            continue
        m = _TRIAL_DIR_SUFFIX_RE.match(entry.name)
        label: str | None = None
        if m:
            idx = int(m.group("idx"))
            if idx > max_idx:
                max_idx = idx
            label = m.group("label")

        summary_path = entry / "summary.json"
        error_path = entry / "error.json"
        has_valid_summary = False
        if summary_path.is_file():
            data, _err = load_json_dict(summary_path)
            if data is not None:
                has_valid_summary = True
                existing_summaries.append(data)
                if label in completed_by_label:
                    completed_by_label[label] += 1

        if has_valid_summary:
            continue

        if label in scenario_labels:
            if error_path.is_file():
                if retry_errors:
                    archive_path(entry, archive_root, suffix=stamp)
            else:
                archive_path(entry, archive_root, suffix=stamp)

    next_idx = max_idx + 1
    schedule: list[tuple[int, Scenario]] = []
    for sc in scenarios:
        remaining = max(0, int(repeat) - completed_by_label.get(sc.label, 0))
        for _ in range(remaining):
            schedule.append((next_idx, sc))
            next_idx += 1
    return schedule, existing_summaries


def _init_rclpy(rclpy_mod) -> None:
    """Initialize rclpy without installing its SIGINT handler so cleanup can use ROS."""
    signals_mod = getattr(rclpy_mod, "signals", None)
    signal_options = getattr(signals_mod, "SignalHandlerOptions", None)
    no_opt = getattr(signal_options, "NO", None)
    if no_opt is not None:
        rclpy_mod.init(signal_handler_options=no_opt)
    else:
        rclpy_mod.init()


def _write_batch_outputs(run_dir: str, results: list) -> None:
    os.makedirs(run_dir, exist_ok=True)
    atomic_write_json(os.path.join(run_dir, "all_summaries.json"), results, indent=2)
    if results:
        aggregate_mod.write_aggregate_outputs(run_dir)


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.retry_errors and not args.resume:
        parser.error("--retry-errors requires --resume")
    if args.resume:
        resume_dir = os.path.expanduser(args.resume)
        if not os.path.isdir(resume_dir):
            parser.error(f"--resume directory does not exist: {resume_dir}")
    print(format_capabilities_banner(get_cpp_capabilities()), flush=True)
    resolved_look_at_camera = (
        scenario_module.default_look_at_camera(args.depth_source)
        if args.look_at_camera is None
        else args.look_at_camera
    )
    scenarios = build_scenarios(
        args.pattern,
        args.method,
        args.speed,
        args.depth,
        envelopes=args.envelope,
        depth_source=args.depth_source,
        look_at_camera=resolved_look_at_camera,
        attitude_mode=args.attitude_mode,
        look_at_frame=args.look_at_frame,
        look_at_pos=args.look_at_pos,
        pattern_file=args.pattern_file,
    )
    check_patterns_preflight(scenarios)

    import rclpy
    from rclpy.node import Node
    from rclpy.parameter import Parameter

    from eval.gazebo.ros.preflight import run_preflight
    from eval.gazebo.ros.spawner import HumanSpawner

    if args.resume:
        run_dir = os.path.expanduser(args.resume)
    else:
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
                resolved_look_at_camera,
                args.attitude_mode,
            ),
        )

    stop_ctrl = GracefulStopController(stop_file=args.stop_file)
    node = None
    rclpy_initialized = False
    preflight_ok = False
    results = []
    interrupted = False
    try:
        with stop_ctrl:
            _init_rclpy(rclpy)
            rclpy_initialized = True
            node = Node(
                "gazebo_eval_trials",
                parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
            )
            spawner = HumanSpawner(node)
            try:
                run_preflight(node, scenarios[0], spawner, all_scenarios=scenarios)
                preflight_ok = True
                if args.preflight_only:
                    return 0
                if args.resume:
                    schedule, results = _plan_resume_schedule(
                        run_dir,
                        scenarios,
                        args.repeat,
                        retry_errors=args.retry_errors,
                    )
                else:
                    schedule = [
                        (n, s)
                        for n, s in enumerate(sc for sc in scenarios for _ in range(args.repeat))
                    ]
                failures_in_a_row = 0
                for n, scenario in schedule:
                    stop_reason = stop_ctrl.check()
                    if stop_reason is not None:
                        print(
                            f"[graceful-stop] {stop_reason}; stopping before trial #{n} "
                            f"({len(results)} completed)",
                            flush=True,
                        )
                        break
                    trial_dir = os.path.join(run_dir, f"{scenario.label}_{n:03d}")
                    trial_timeout = resolve_trial_timeout(scenario.speed_mps, args.timeout)
                    try:
                        run_one_kwargs = {"v1_baseline": True} if args.v1_baseline else {}
                        summary = run_one(
                            node,
                            spawner,
                            scenario,
                            trial_dir,
                            trial_timeout,
                            args.spawn_wait,
                            args.spawn_phase if args.spawn_phase >= 0 else None,
                            **run_one_kwargs,
                        )
                    except Exception as error:
                        sfc_params = read_sfc_backend_params(node)
                        os.makedirs(trial_dir, exist_ok=True)
                        atomic_write_json(
                            os.path.join(trial_dir, "error.json"),
                            {
                                "label": scenario.label,
                                "scenario": scenario.to_dict(),
                                "error": repr(error),
                                "provenance": {
                                    "code_commit": resolve_code_commit(),
                                    "timeout_sim_s": trial_timeout,
                                    "gcopter_sfc_backend": sfc_params.get("guidance.gcopter_sfc_backend"),
                                    "ipc_mpc_sfc_backend": sfc_params.get("guidance.ipc_mpc_sfc_backend"),
                                },
                            },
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
                    cause = (
                        f" cause={summary['goal_failure_reason']}"
                        if not summary["goal_reached"] and summary.get("goal_failure_reason")
                        else ""
                    )
                    print(
                        f"{scenario.label} #{n}: reached={summary['goal_reached']} "
                        f"collision={summary['collision']} success={summary['avoidance_success']}{cause}",
                        flush=True,
                    )
            except KeyboardInterrupt:
                interrupted = True
                stop_ctrl.interrupted = True
                print(
                    f"[graceful-stop] KeyboardInterrupt received; "
                    f"preserving {len(results)} completed trial(s)",
                    flush=True,
                )
    finally:
        if preflight_ok and not args.preflight_only and (not interrupted or results):
            if args.resume:
                results = _load_all_summaries(run_dir)
            _write_batch_outputs(run_dir, results)
        try:
            if node is not None:
                node.destroy_node()
        finally:
            if rclpy_initialized and (not hasattr(rclpy, "ok") or rclpy.ok()):
                rclpy.shutdown()
    if interrupted:
        if not args.preflight_only and results:
            print("results:", run_dir)
        return 130
    if not args.preflight_only:
        print("results:", run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
