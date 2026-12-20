#!/usr/bin/env python3
"""Read-only one-shot diagnostic summary of the IntBall2 Gazebo simulation state.

Checks environment, expected ROS 2 nodes, who controls the vehicle (the GNC
control node, JAXA's ctl_only, or nobody), /clock rate and RTF, topic receive
rates, TF pose (iss_body <- body) and nearest named locations, guidance_node
parameters, and /gnc/move_to action server availability.

Usage:
    python3 tools/gazebo/sim_status.py [--duration 3.0] [--timeout 2.0]
"""
import argparse
import math
import os
from pathlib import Path
import sys
import time
import yaml

from sobits_intball2_gnc.common.utils.control_authority import (
    GNC,
    JAXA,
    NONE,
    UNKNOWN,
    has_control_node,
    judge_control_authority,
)

EXPECTED_ROS_DOMAIN_ID = "54"
DEFAULT_REFERENCE_FRAME = "iss_body"
DEFAULT_TARGET_FRAME = "body"
MOVE_TO_ACTION_NAME = "/gnc/move_to"
GUIDANCE_NODE_NAME = "/guidance_node"

SELF_NODE_NAME = "/sim_status_diag"
CONTROL_STATUS_MARKER_TOPIC = "/gnc/control_status_marker"

REQUIRED_NODES = (
    "/ros_bridge",
    "/jaxa_control_node",
    "/guidance_node",
    "/location_broadcaster",
    "/virtual_camera_node",
)
# The ros2 CLI daemon shows up as a node whenever any `ros2` command ran in this domain.
CLI_DAEMON_PREFIX = "/_ros2cli_"
CTL_STATUS_TOPIC = "/ctl/status"
WRENCH_TOPIC = "/ctl/wrench"

# (topic_name, is_sensor). All monitored topics are subscribed with BEST_EFFORT
# compatibility because sensor topics and /gnc/trajectory_setpoint publish
# BEST_EFFORT while control topics (/ctl/duty, /ctl/wrench) publish RELIABLE;
# in ROS 2 DDS a BEST_EFFORT subscriber matches both.
MONITORED_TOPICS = (
    ("/imu/imu", True),
    ("/tf", True),
    (WRENCH_TOPIC, False),
    ("/ctl/duty", False),
    ("/gnc/trajectory_setpoint", False),
    ("/gnc/direct_force_cmd", False),
    (CONTROL_STATUS_MARKER_TOPIC, False),
    ("/virtual_camera/main/depth", True),
)

GUIDANCE_PARAM_NAMES = (
    "guidance.motion_profile",
    "guidance.trajectory_tracking_mode",
    "guidance.attitude_reference_mode",
    "guidance.obstacle_source",
    "guidance.via_waypoints",
)

# Maps rcl_interfaces/msg/ParameterType integer codes to ParameterValue fields
# so pure parameter decoding does not require importing rcl_interfaces.
_PARAM_VALUE_ATTR = {
    1: ("bool_value", False),
    2: ("integer_value", False),
    3: ("double_value", False),
    4: ("string_value", False),
    5: ("byte_array_value", True),
    6: ("bool_array_value", True),
    7: ("integer_array_value", True),
    8: ("double_array_value", True),
    9: ("string_array_value", True),
}


def default_locations_path() -> Path:
    """Return the default maps/iss_location.yaml path relative to gnc_py."""
    return Path(__file__).resolve().parents[2] / "maps" / "iss_location.yaml"


def quat_to_rpy_deg(q):
    """Convert [x, y, z, w] quaternion to [roll, pitch, yaw] in degrees."""
    x, y, z, w = (float(v) for v in q)
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return [math.degrees(a) for a in (roll, pitch, yaw)]


def parse_locations(raw_data):
    """Extract {name: (x, y, z)} from parsed iss_location.yaml content."""
    if not isinstance(raw_data, dict):
        return {}
    poses = raw_data.get("location_pose")
    if not isinstance(poses, dict):
        return {}
    locations = {}
    for name, entry in poses.items():
        if not isinstance(entry, dict):
            continue
        tr = entry.get("translation")
        if not isinstance(tr, dict):
            continue
        try:
            locations[str(name)] = (
                float(tr["x"]),
                float(tr["y"]),
                float(tr["z"]),
            )
        except (KeyError, TypeError, ValueError):
            continue
    return locations


def load_locations(yaml_path):
    """Load iss_location.yaml safely, returning (locations_dict, error_or_none)."""
    path = Path(yaml_path)
    if not path.is_file():
        return {}, f"location file not found: {path}"
    try:
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        return parse_locations(raw), None
    except Exception as exc:
        return {}, f"failed to load {path}: {exc}"


def nearest_locations(pos, locations, k=3):
    """Return up to k nearest (name, distance_m) pairs sorted by distance."""
    if pos is None or not locations or k <= 0:
        return []
    px, py, pz = (float(v) for v in pos)
    distances = []
    for name, (lx, ly, lz) in locations.items():
        dist = math.sqrt((px - lx) ** 2 + (py - ly) ** 2 + (pz - lz) ** 2)
        distances.append((dist, name))
    distances.sort(key=lambda item: (item[0], item[1]))
    return [(name, dist) for dist, name in distances[:k]]


def format_full_node_name(name: str, namespace: str) -> str:
    """Normalize a ROS 2 (name, namespace) pair into '/ns/name' or '/name'."""
    ns = (namespace or "/").rstrip("/")
    clean_name = name.lstrip("/")
    if not ns:
        return f"/{clean_name}"
    return f"{ns}/{clean_name}"


def evaluate_domain_id(domain_id):
    """Evaluate ROS_DOMAIN_ID value against EXPECTED_ROS_DOMAIN_ID."""
    if domain_id is None or str(domain_id).strip() == "":
        return {
            "value": None,
            "status": "WARN",
            "warning_text": f"ROS_DOMAIN_ID 未設定 (推奨: {EXPECTED_ROS_DOMAIN_ID})",
        }
    val = str(domain_id).strip()
    if val != EXPECTED_ROS_DOMAIN_ID:
        return {
            "value": val,
            "status": "WARN",
            "warning_text": f"ROS_DOMAIN_ID={val} (期待値: {EXPECTED_ROS_DOMAIN_ID})",
        }
    return {
        "value": val,
        "status": "OK",
        "warning_text": None,
    }


def evaluate_nodes(
    discovered_nodes,
    expected_nodes=REQUIRED_NODES,
    self_node_name=SELF_NODE_NAME,
):
    """Evaluate presence of expected nodes and list the other active nodes."""
    discovered = set(discovered_nodes)
    expected_set = set(expected_nodes)
    present = {name: (name in discovered) for name in expected_nodes}
    self_names = {self_node_name, "/sim_status"}
    other_nodes = sorted(
        n for n in discovered
        if n not in expected_set and n not in self_names and not n.startswith(CLI_DAEMON_PREFIX)
    )
    return {
        "present": present,
        "control_node_present": has_control_node(discovered),
        "other_nodes": other_nodes,
    }


def evaluate_control(
    control_node_present,
    wrench_count,
    window_wall_sec,
    ctl_status_type,
    observable=True,
    duty_count=0,
    expect_direct_duty=False,
):
    """Who controls the vehicle, from the observed /ctl/wrench, /ctl/duty, and /ctl/status."""
    rate_hz = (
        (wrench_count / window_wall_sec) if observable and window_wall_sec > 0.0 else None
    )
    duty_hz = (
        (duty_count / window_wall_sec) if observable and window_wall_sec > 0.0 else 0.0
    )
    verdict = judge_control_authority(
        control_node_present,
        rate_hz,
        ctl_status_type,
        duty_hz=duty_hz,
        expect_direct_duty=bool(expect_direct_duty),
    )
    return {
        "authority": verdict.authority,
        "detail": verdict.detail,
        "wrench_rate_hz": rate_hz,
        "duty_rate_hz": duty_hz,
        "expect_direct_duty": bool(expect_direct_duty),
        "ctl_status_type": ctl_status_type,
    }


def compute_clock_stats(
    count,
    first_sim_sec,
    last_sim_sec,
    first_wall_sec,
    last_wall_sec,
    window_wall_sec,
):
    """Compute /clock rate, RTF over the observed clock span, and stall flag."""
    rate_hz = (count / window_wall_sec) if window_wall_sec > 0.0 else 0.0
    if count <= 0:
        return {
            "available": False,
            "count": 0,
            "rate_hz": 0.0,
            "rtf": None,
            "sim_elapsed_sec": None,
            "latest_sim_sec": None,
            "stalled": False,
        }

    sim_elapsed = None
    rtf = None
    stalled = False
    if (
        count >= 2
        and first_sim_sec is not None
        and last_sim_sec is not None
        and first_wall_sec is not None
        and last_wall_sec is not None
    ):
        wall_dt = last_wall_sec - first_wall_sec
        sim_elapsed = last_sim_sec - first_sim_sec
        if wall_dt > 0.0:
            rtf = sim_elapsed / wall_dt
            stalled = sim_elapsed <= 0.0

    return {
        "available": True,
        "count": int(count),
        "rate_hz": rate_hz,
        "rtf": rtf,
        "sim_elapsed_sec": sim_elapsed,
        "latest_sim_sec": last_sim_sec,
        "stalled": stalled,
    }


def compute_topic_rates(
    topic_counts,
    window_wall_sec,
    monitored_topics=MONITORED_TOPICS,
    topic_types=None,
    publisher_counts=None,
    topic_notes=None,
):
    """Compute receive rates (count / window_wall_sec) for monitored topics."""
    topic_types = topic_types or {}
    publisher_counts = publisher_counts or {}
    topic_notes = topic_notes or {}
    rows = []
    for topic, is_sensor in monitored_topics:
        count = int(topic_counts.get(topic, 0))
        rate_hz = (count / window_wall_sec) if window_wall_sec > 0.0 else 0.0
        rows.append(
            {
                "topic": topic,
                "is_sensor": is_sensor,
                "count": count,
                "rate_hz": rate_hz,
                "types": list(topic_types.get(topic, [])),
                "publishers": int(publisher_counts.get(topic, 0)),
                "note": topic_notes.get(topic),
            }
        )
    return rows


def extract_param_value(param_msg):
    """Extract a Python value from an rcl_interfaces/msg/ParameterValue-like object."""
    ptype = int(getattr(param_msg, "type", 0))
    spec = _PARAM_VALUE_ATTR.get(ptype)
    if spec is None:
        return None
    attr, is_array = spec
    raw = getattr(param_msg, attr, None)
    if raw is None:
        return None
    return list(raw) if is_array else raw


def evaluate_tf_status(
    latest_pose,
    first_stamp,
    last_stamp,
    sample_count,
    ref_frame,
    target_frame,
    locations,
    k=3,
    location_error=None,
):
    """Summarize TF pose, stamp advancement, and nearest named locations."""
    if latest_pose is None:
        return {
            "available": False,
            "reference_frame": ref_frame,
            "target_frame": target_frame,
            "pos": None,
            "quat": None,
            "rpy_deg": None,
            "stamp": None,
            "first_stamp": first_stamp,
            "last_stamp": last_stamp,
            "sample_count": int(sample_count),
            "stamp_advancing": False,
            "stamp_delta_sec": 0.0,
            "nearest": [],
            "location_error": location_error,
        }

    pos, quat, stamp = latest_pose
    delta = (
        (last_stamp - first_stamp)
        if (first_stamp is not None and last_stamp is not None)
        else 0.0
    )
    return {
        "available": True,
        "reference_frame": ref_frame,
        "target_frame": target_frame,
        "pos": [float(v) for v in pos],
        "quat": [float(v) for v in quat],
        "rpy_deg": quat_to_rpy_deg(quat),
        "stamp": float(stamp),
        "first_stamp": first_stamp,
        "last_stamp": last_stamp,
        "sample_count": int(sample_count),
        "stamp_advancing": delta > 0.0,
        "stamp_delta_sec": delta,
        "nearest": nearest_locations(pos, locations, k=k),
        "location_error": location_error,
    }


def evaluate_action_items(status):
    """Determine fatal issues, warnings, and process exit code (1 if fatal)."""
    fatal = []
    warnings = []

    if not status["clock"]["available"]:
        fatal.append("/clock が未受信")
    if not status["tf"]["available"]:
        tf_info = status["tf"]
        fatal.append(
            f"TF ({tf_info['reference_frame']} <- {tf_info['target_frame']}) が未取得"
        )
    control = status["control"]
    if control["authority"] == NONE:
        fatal.append(f"機体を制御する主体が見つからない: {control['detail']}")
    elif control["authority"] == UNKNOWN:
        warnings.append(f"制御主体を判定できない: {control['detail']}")

    domain = status["domain"]
    if domain["status"] != "OK" and domain["warning_text"]:
        warnings.append(domain["warning_text"])

    nodes = status["nodes"]

    clock = status["clock"]
    if clock["available"] and clock["stalled"]:
        warnings.append("/clock の sim 時刻が進んでいない (RTF=0.000; シミュレータ停止中?)")

    tf_info = status["tf"]
    if tf_info["available"] and not tf_info["stamp_advancing"]:
        warnings.append("TF stamp が観測中に進んでいない")

    for optional_node in (
        "/ros_bridge",
        "/guidance_node",
        "/location_broadcaster",
        "/virtual_camera_node",
    ):
        if not nodes["present"].get(optional_node, False):
            warnings.append(f"{optional_node} が不在")

    gparams = status["guidance_params"]
    if gparams["status"] == "error":
        warnings.append(f"guidance パラメータ取得失敗 ({gparams['error']})")

    if not status["action"]["available"]:
        warnings.append(f"アクション {status['action']['name']} が未検出")

    exit_code = 1 if fatal else 0
    return fatal, warnings, exit_code


def format_report(status) -> str:
    """Format the full diagnostic summary report."""
    lines = []
    window_sec = status["window_wall_sec"]

    lines.append(f"=== Sim Status Summary (observation: {window_sec:.2f}s) ===")

    # 1. Environment
    domain = status["domain"]
    if domain["status"] == "OK":
        domain_str = f"{domain['value']} (OK)"
    elif domain["value"] is None:
        domain_str = f"未設定 (WARN: 期待値 {EXPECTED_ROS_DOMAIN_ID})"
    else:
        domain_str = f"{domain['value']} (WARN: 期待値 {EXPECTED_ROS_DOMAIN_ID})"
    lines.append(f"[1. 環境] ROS_DOMAIN_ID: {domain_str}")

    # 2. Nodes
    nodes = status["nodes"]
    lines.append("[2. ノード]")
    for name in REQUIRED_NODES:
        tag = "OK" if nodes["present"].get(name, False) else "NG"
        lines.append(f"  {name:<24}: {tag}")
    control = status["control"]
    label = {
        GNC: "GNC (jaxa_control_node)",
        JAXA: "JAXA 制御器 (ctl_only / Navigation)",
        NONE: "NG なし (制御する主体が見つからない)",
        UNKNOWN: "不明",
    }[control["authority"]]
    lines.append(f"  制御主体                 : {label}")
    lines.append(f"    根拠                   : {control['detail']}")
    other_nodes = nodes.get("other_nodes", [])
    other_str = ", ".join(other_nodes) if other_nodes else "なし"
    lines.append(f"  その他ノード             : {other_str}")

    # 3. Clock
    clock = status["clock"]
    lines.append("[3. 時刻 (/clock)]")
    if not clock["available"]:
        lines.append("  NG (未受信, 0.0 Hz)")
    else:
        rtf_str = f"{clock['rtf']:.3f}" if clock["rtf"] is not None else "N/A (サンプル不足)"
        lines.append(
            f"  OK | rate={clock['rate_hz']:.1f} Hz ({clock['count']}件) | "
            f"RTF={rtf_str} | latest_sim={clock['latest_sim_sec']:.3f}s"
        )

    # 4. Topic rates
    lines.append(f"[4. トピックレート (受信数 / {window_sec:.2f}s)]")
    for row in status["topics"]:
        qos_tag = "SensorDataQoS" if row["is_sensor"] else "BestEffort"
        pub_note = "" if row["publishers"] > 0 else ", 未広告"
        extra_note = f", {row['note']}" if row.get("note") else ""
        lines.append(
            f"  {row['topic']:<28}: {row['rate_hz']:6.1f} Hz ({row['count']:4d}件, {qos_tag}{pub_note}{extra_note})"
        )

    # 5. Self-pose (TF)
    tf_info = status["tf"]
    lines.append(
        f"[5. 自己位置 (TF {tf_info['reference_frame']} <- {tf_info['target_frame']})]"
    )
    if not tf_info["available"]:
        lines.append("  NG (TF 未取得)")
    else:
        px, py, pz = tf_info["pos"]
        roll, pitch, yaw = tf_info["rpy_deg"]
        if tf_info["stamp_advancing"]:
            stamp_note = f"進んでいる (+{tf_info['stamp_delta_sec']:.3f}s)"
        elif tf_info["sample_count"] <= 1:
            stamp_note = "更新未確認 (1サンプルのみ)"
        else:
            stamp_note = "停止 (stamp 変化なし)"
        lines.append(f"  pos [m]   : x={px:.4f}  y={py:.4f}  z={pz:.4f}")
        lines.append(f"  rpy [deg] : roll={roll:.2f}  pitch={pitch:.2f}  yaw={yaw:.2f}")
        lines.append(f"  stamp     : {tf_info['stamp']:.3f}s ({stamp_note})")
        if tf_info["nearest"]:
            nearest_str = ", ".join(
                f"{name} ({dist:.3f}m)" for name, dist in tf_info["nearest"]
            )
            lines.append(f"  最寄り地点: {nearest_str}")
        elif tf_info["location_error"]:
            lines.append(f"  最寄り地点: 取得不可 ({tf_info['location_error']})")
        else:
            lines.append("  最寄り地点: 地点データなし")

    # 6. Guidance parameters
    gparams = status["guidance_params"]
    lines.append("[6. guidance パラメータ (/guidance_node)]")
    if gparams["status"] == "skipped":
        lines.append(f"  スキップ ({gparams['reason']})")
    elif gparams["status"] == "error":
        lines.append(f"  NG ({gparams['error']})")
    else:
        for pname in GUIDANCE_PARAM_NAMES:
            lines.append(f"  {pname:<34}: {gparams['values'].get(pname)}")

    # 7. Action
    action = status["action"]
    lines.append(f"[7. アクション ({action['name']})]")
    if action["available"]:
        lines.append("  OK (アクションサーバー検出)")
    else:
        detail = f" ({action['error']})" if action.get("error") else " (未検出)"
        lines.append(f"  NG{detail}")

    # Action items summary
    fatal, warnings, exit_code = evaluate_action_items(status)
    lines.append("[要対応]")
    if not fatal and not warnings:
        lines.append("  なし (全項目正常)")
    else:
        for item in fatal:
            lines.append(f"  [FATAL] {item}")
        for item in warnings:
            lines.append(f"  [WARN]  {item}")
    lines.append(f"終了コード: {exit_code}")

    return "\n".join(lines)


def _query_optimal_alloc_enabled(node, timeout_sec: float) -> bool:
    """Query control.optimal_thrust_allocation_enabled from /jaxa_control_node."""
    from rcl_interfaces.srv import GetParameters
    import rclpy
    client = node.create_client(GetParameters, "/jaxa_control_node/get_parameters")
    deadline = time.monotonic() + timeout_sec
    try:
        while time.monotonic() < deadline and not client.service_is_ready():
            rclpy.spin_once(node, timeout_sec=min(0.05, max(0.0, deadline - time.monotonic())))
        if not client.service_is_ready():
            return False
        req = GetParameters.Request()
        req.names = ["control.optimal_thrust_allocation_enabled"]
        fut = client.call_async(req)
        while time.monotonic() < deadline and not fut.done():
            rclpy.spin_once(node, timeout_sec=min(0.05, max(0.0, deadline - time.monotonic())))
        if not fut.done() or fut.result() is None or not fut.result().values:
            return False
        return bool(fut.result().values[0].bool_value)
    except Exception:
        return False
    finally:
        node.destroy_client(client)


def _query_guidance_parameters(node, timeout_sec: float):
    """Query GUIDANCE_PARAM_NAMES from /guidance_node via GetParameters."""
    from rcl_interfaces.srv import GetParameters

    service_name = f"{GUIDANCE_NODE_NAME}/get_parameters"
    client = node.create_client(GetParameters, service_name)
    deadline = time.monotonic() + timeout_sec
    try:
        while time.monotonic() < deadline:
            if client.service_is_ready():
                break
            step = min(0.05, max(0.0, deadline - time.monotonic()))
            if step <= 0.0:
                break
            import rclpy
            rclpy.spin_once(node, timeout_sec=step)

        if not client.service_is_ready():
            return {"status": "error", "values": {}, "error": f"{service_name} timeout ({timeout_sec:.1f}s)"}

        req = GetParameters.Request()
        req.names = list(GUIDANCE_PARAM_NAMES)
        future = client.call_async(req)

        import rclpy
        while time.monotonic() < deadline and not future.done():
            step = min(0.05, max(0.0, deadline - time.monotonic()))
            if step <= 0.0:
                break
            rclpy.spin_once(node, timeout_sec=step)

        if not future.done():
            return {"status": "error", "values": {}, "error": f"{service_name} response timeout ({timeout_sec:.1f}s)"}

        resp = future.result()
        if resp is None:
            return {"status": "error", "values": {}, "error": "empty GetParameters response"}

        values = {}
        for name, param_val in zip(GUIDANCE_PARAM_NAMES, resp.values):
            values[name] = extract_param_value(param_val)
        return {"status": "ok", "values": values, "error": None}
    except Exception as exc:
        return {"status": "error", "values": {}, "error": str(exc)}
    finally:
        node.destroy_client(client)


def collect_sim_status(
    duration_sec: float,
    timeout_sec: float,
    reference_frame: str,
    target_frame: str,
    locations_path: Path,
):
    """Run ROS 2 read-only observation and return the structured status dict."""
    import rclpy
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.qos import (
        DurabilityPolicy,
        HistoryPolicy,
        QoSProfile,
        ReliabilityPolicy,
        qos_profile_sensor_data,
    )
    from rosgraph_msgs.msg import Clock
    from rosidl_runtime_py.utilities import get_message
    from sobits_intball2_gnc.common.ros.tf_client import TfClient
    from sobits_intball2_gnc.common.ros.control_authority_probe import ControlAuthorityProbe

    locations, location_error = load_locations(locations_path)
    domain_status = evaluate_domain_id(os.environ.get("ROS_DOMAIN_ID"))

    rclpy.init()
    node = None
    action_client = None
    authority_probe = None
    subs = []
    try:
        node = Node(
            "sim_status_diag",
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )

        # BEST_EFFORT + VOLATILE with depth 50 matches both SensorDataQoS and RELIABLE publishers.
        stream_qos = QoSProfile(
            depth=50,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
        )

        clock_count = 0
        first_sim_sec = None
        last_sim_sec = None
        first_clock_wall = None
        last_clock_wall = None

        def _on_clock(msg: Clock):
            nonlocal clock_count, first_sim_sec, last_sim_sec, first_clock_wall, last_clock_wall
            sim_sec = msg.clock.sec + msg.clock.nanosec * 1e-9
            now_wall = time.monotonic()
            clock_count += 1
            if first_sim_sec is None:
                first_sim_sec = sim_sec
                first_clock_wall = now_wall
            last_sim_sec = sim_sec
            last_clock_wall = now_wall

        subs.append(node.create_subscription(Clock, "/clock", _on_clock, stream_qos))

        tf_client = TfClient(node, reference_frame=reference_frame, target_frame=target_frame)
        authority_probe = ControlAuthorityProbe(node, WRENCH_TOPIC, CTL_STATUS_TOPIC)

        action_error = None
        try:
            from ib2_msgs.action import CtlCommand
            from rclpy.action import ActionClient

            action_client = ActionClient(node, CtlCommand, MOVE_TO_ACTION_NAME)
        except Exception as exc:
            action_error = str(exc)

        topic_counts = {topic: 0 for topic, _ in MONITORED_TOPICS}
        topic_types = {}
        topic_notes = {}
        subscribed_topics = set()

        def _refresh_topic_subscriptions():
            available = dict(node.get_topic_names_and_types())
            for topic, is_sensor in MONITORED_TOPICS:
                if topic in available:
                    topic_types[topic] = list(available[topic])
                if topic in subscribed_topics or topic not in available:
                    continue
                types_list = available[topic]
                if not types_list:
                    continue
                try:
                    msg_cls = get_message(types_list[0])
                except Exception:
                    continue
                qos = qos_profile_sensor_data if is_sensor else stream_qos

                def _make_counter(topic_name):
                    def _on_msg(msg):
                        topic_counts[topic_name] += 1
                        if topic_name == CONTROL_STATUS_MARKER_TOPIC:
                            txt = str(getattr(msg, "text", "") or "").strip()
                            if txt:
                                topic_notes[topic_name] = f"mode={txt}"
                    return _on_msg

                sub = node.create_subscription(
                    msg_cls,
                    topic,
                    _make_counter(topic),
                    qos,
                )
                subs.append(sub)
                subscribed_topics.add(topic)

        latest_pose = None
        first_tf_stamp = None
        last_tf_stamp = None
        tf_sample_count = 0
        discovered_nodes = set()

        def _poll_tf():
            nonlocal latest_pose, first_tf_stamp, last_tf_stamp, tf_sample_count
            pose = tf_client.get_pose()
            if pose is None:
                return
            latest_pose = pose
            stamp = pose[2]
            if first_tf_stamp is None:
                first_tf_stamp = stamp
            if last_tf_stamp is None or stamp != last_tf_stamp:
                tf_sample_count += 1
                last_tf_stamp = stamp

        wall_start = time.monotonic()
        deadline = wall_start + duration_sec
        next_discovery_check = wall_start
        next_tf_check = wall_start

        while rclpy.ok():
            now = time.monotonic()
            if now >= deadline:
                break
            if now >= next_discovery_check:
                _refresh_topic_subscriptions()
                for n, ns in node.get_node_names_and_namespaces():
                    discovered_nodes.add(format_full_node_name(n, ns))
                next_discovery_check = now + 0.2

            step = min(0.05, max(0.0, deadline - now))
            rclpy.spin_once(node, timeout_sec=step)

            now_after = time.monotonic()
            if now_after >= next_tf_check:
                _poll_tf()
                next_tf_check = now_after + 0.05

        _poll_tf()
        window_wall_sec = max(1e-6, time.monotonic() - wall_start)

        # Final discovery snapshot after full observation window.
        _refresh_topic_subscriptions()
        for n, ns in node.get_node_names_and_namespaces():
            discovered_nodes.add(format_full_node_name(n, ns))
        publisher_counts = {
            topic: node.count_publishers(topic) for topic, _ in MONITORED_TOPICS
        }

        nodes_status = evaluate_nodes(discovered_nodes)
        clock_status = compute_clock_stats(
            count=clock_count,
            first_sim_sec=first_sim_sec,
            last_sim_sec=last_sim_sec,
            first_wall_sec=first_clock_wall,
            last_wall_sec=last_clock_wall,
            window_wall_sec=window_wall_sec,
        )
        expect_direct_duty = (
            _query_optimal_alloc_enabled(node, min(timeout_sec, 1.5))
            if nodes_status["control_node_present"]
            else False
        )
        control_status = evaluate_control(
            nodes_status["control_node_present"],
            authority_probe.wrench_count,
            window_wall_sec,
            authority_probe.status_type,
            observable=bool(nodes_status["present"].get("/ros_bridge"))
            and clock_status["available"]
            and not clock_status["stalled"],
            duty_count=topic_counts.get("/ctl/duty", 0),
            expect_direct_duty=expect_direct_duty,
        )
        topic_rows = compute_topic_rates(
            topic_counts=topic_counts,
            window_wall_sec=window_wall_sec,
            topic_types=topic_types,
            publisher_counts=publisher_counts,
            topic_notes=topic_notes,
        )
        tf_status = evaluate_tf_status(
            latest_pose=latest_pose,
            first_stamp=first_tf_stamp,
            last_stamp=last_tf_stamp,
            sample_count=tf_sample_count,
            ref_frame=reference_frame,
            target_frame=target_frame,
            locations=locations,
            location_error=location_error,
        )

        if nodes_status["present"].get(GUIDANCE_NODE_NAME, False):
            guidance_params = _query_guidance_parameters(node, timeout_sec)
        else:
            guidance_params = {
                "status": "skipped",
                "values": {},
                "reason": f"{GUIDANCE_NODE_NAME} 不在",
            }

        action_available = (
            bool(action_client.server_is_ready()) if action_client is not None else False
        )

        return {
            "window_wall_sec": window_wall_sec,
            "domain": domain_status,
            "nodes": nodes_status,
            "control": control_status,
            "clock": clock_status,
            "topics": topic_rows,
            "tf": tf_status,
            "guidance_params": guidance_params,
            "action": {
                "name": MOVE_TO_ACTION_NAME,
                "available": action_available,
                "error": action_error,
            },
        }
    finally:
        if authority_probe is not None:
            authority_probe.destroy()
        for sub in subs:
            try:
                node.destroy_subscription(sub)
            except Exception:
                pass
        if action_client is not None:
            try:
                action_client.destroy()
            except Exception:
                pass
        if node is not None:
            try:
                node.destroy_node()
            except Exception:
                pass
        if rclpy.ok():
            rclpy.shutdown()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--duration",
        type=float,
        default=3.0,
        help="observation duration in wall seconds (default: %(default)s)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=2.0,
        help="service query timeout in wall seconds (default: %(default)s)",
    )
    parser.add_argument("--reference-frame", default=DEFAULT_REFERENCE_FRAME)
    parser.add_argument("--target-frame", default=DEFAULT_TARGET_FRAME)
    parser.add_argument(
        "--locations-file",
        default=str(default_locations_path()),
        help="path to iss_location.yaml (default: %(default)s)",
    )
    args = parser.parse_args(argv)

    if args.duration <= 0.0:
        parser.error("--duration must be > 0")
    if args.timeout <= 0.0:
        parser.error("--timeout must be > 0")

    try:
        status = collect_sim_status(
            duration_sec=args.duration,
            timeout_sec=args.timeout,
            reference_frame=args.reference_frame,
            target_frame=args.target_frame,
            locations_path=Path(args.locations_file),
        )
    except Exception as exc:
        print(f"[sim_status] ERROR: {exc}", file=sys.stderr)
        return 1

    print(format_report(status))
    _, _, exit_code = evaluate_action_items(status)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
