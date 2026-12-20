"""Pure unit tests for tools/gazebo/sim_status.py (no rclpy required)."""

import importlib.util
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

SIM_STATUS_PATH = (
    Path(__file__).resolve().parents[1] / "tools" / "gazebo" / "sim_status.py"
)
ISS_LOCATIONS_PATH = (
    Path(__file__).resolve().parents[1] / "maps" / "iss_location.yaml"
)


def _load_sim_status():
    spec = importlib.util.spec_from_file_location("sim_status", SIM_STATUS_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_import_does_not_require_rclpy():
    had_rclpy = "rclpy" in sys.modules
    mod = _load_sim_status()
    assert hasattr(mod, "format_report")
    if not had_rclpy:
        assert "rclpy" not in sys.modules


def test_quat_to_rpy_deg():
    mod = _load_sim_status()
    assert mod.quat_to_rpy_deg([0.0, 0.0, 0.0, 1.0]) == pytest.approx([0.0, 0.0, 0.0])

    # +90 deg yaw around Z
    s = math.sin(math.pi / 4.0)
    c = math.cos(math.pi / 4.0)
    rpy = mod.quat_to_rpy_deg([0.0, 0.0, s, c])
    assert rpy == pytest.approx([0.0, 0.0, 90.0], abs=1e-6)

    # Numerical noise pushing sinp slightly beyond 1.0 must clamp safely.
    rpy_clamped = mod.quat_to_rpy_deg([0.0, 0.707107, 0.0, 0.707107])
    assert rpy_clamped[1] == pytest.approx(90.0, abs=1e-4)


def test_parse_and_nearest_locations():
    mod = _load_sim_status()
    raw = {
        "location_pose": {
            "a": {"translation": {"x": 1.0, "y": 0.0, "z": 0.0}},
            "b": {"translation": {"x": 0.0, "y": 2.0, "z": 0.0}},
            "c": {"translation": {"x": 0.0, "y": 0.0, "z": 3.0}},
            "d": {"translation": {"x": 10.0, "y": 10.0, "z": 10.0}},
            "bad": {"translation": {"x": "oops"}},
        }
    }
    parsed = mod.parse_locations(raw)
    assert set(parsed.keys()) == {"a", "b", "c", "d"}

    nearest = mod.nearest_locations([0.0, 0.0, 0.0], parsed, k=3)
    assert [name for name, _ in nearest] == ["a", "b", "c"]
    assert [dist for _, dist in nearest] == pytest.approx([1.0, 2.0, 3.0])
    assert mod.nearest_locations(None, parsed, k=3) == []


def test_load_real_iss_location_yaml():
    mod = _load_sim_status()
    locations, err = mod.load_locations(ISS_LOCATIONS_PATH)
    assert err is None
    assert "nav_entry" in locations
    nearest = mod.nearest_locations(locations["nav_entry"], locations, k=3)
    assert len(nearest) == 3
    assert nearest[0][0] == "nav_entry"
    assert nearest[0][1] == pytest.approx(0.0)


def test_load_missing_locations_file(tmp_path):
    mod = _load_sim_status()
    locations, err = mod.load_locations(tmp_path / "missing.yaml")
    assert locations == {}
    assert err is not None


def test_format_full_node_name():
    mod = _load_sim_status()
    assert mod.format_full_node_name("ros_bridge", "/") == "/ros_bridge"
    assert mod.format_full_node_name("cam", "/sensors") == "/sensors/cam"
    assert mod.format_full_node_name("/cam", "/sensors/") == "/sensors/cam"


@pytest.mark.parametrize(
    "domain_id,expected_status",
    [
        ("54", "OK"),
        (" 54 ", "OK"),
        (None, "WARN"),
        ("", "WARN"),
        ("99", "WARN"),
    ],
)
def test_evaluate_domain_id(domain_id, expected_status):
    mod = _load_sim_status()
    res = mod.evaluate_domain_id(domain_id)
    assert res["status"] == expected_status


def test_evaluate_nodes_reports_control_node_presence():
    mod = _load_sim_status()
    with_node = mod.evaluate_nodes(["/ros_bridge", "/jaxa_control_node"])
    assert with_node["control_node_present"] is True
    assert with_node["present"]["/jaxa_control_node"] is True

    without = mod.evaluate_nodes(["/ros_bridge", "/guidance_node"])
    assert without["control_node_present"] is False
    assert without["present"]["/jaxa_control_node"] is False

    # The retired sobits controller is not a control node any more.
    legacy = mod.evaluate_nodes(["/control_node"])
    assert legacy["control_node_present"] is False
    assert "/control_node" in legacy["other_nodes"]


@pytest.mark.parametrize(
    "node_present,count,status_type,authority",
    [
        (True, 570, 0, "gnc"),
        (True, 570, None, "gnc"),
        (True, 570, 10, "jaxa"),  # ctl_only active: GNC output is held
        (False, 570, 10, "jaxa"),
        (False, 570, 65, "jaxa"),  # DOCKING_STAND_BY also publishes a wrench
        (False, 570, None, "jaxa"),  # no status: inferred from the wrench
        (False, 0, 0, "none"),
        (False, 0, None, "none"),
        (True, 0, 0, "none"),  # node exists but nothing reaches /ctl/wrench
        (False, 2, 0, "none"),  # 0.67 Hz: below the flowing threshold
    ],
)
def test_evaluate_control(node_present, count, status_type, authority):
    mod = _load_sim_status()
    res = mod.evaluate_control(node_present, count, 3.0, status_type)
    assert res["authority"] == authority
    assert res["detail"]


def test_evaluate_control_unknown_when_observation_is_unreliable():
    mod = _load_sim_status()
    # A silent /ctl/wrench while the bridge is down or the sim is paused proves nothing.
    res = mod.evaluate_control(False, 0, 3.0, None, observable=False)
    assert res["authority"] == "unknown"


def test_ros2_cli_daemon_is_not_listed_as_another_node():
    mod = _load_sim_status()
    res = mod.evaluate_nodes(["/ros_bridge", "/_ros2cli_daemon_54_abc", "/teleop_node"])
    assert res["other_nodes"] == ["/teleop_node"]


def test_evaluate_control_unknown_without_a_window():
    mod = _load_sim_status()
    assert mod.evaluate_control(True, 10, 0.0, None)["authority"] == "unknown"


def test_control_authority_severity_and_report():
    mod = _load_sim_status()

    def status_with(**kwargs):
        st = _healthy_status(mod)
        st["control"] = mod.evaluate_control(**kwargs)
        return st

    # GNC node driving: nothing to act on.
    st = status_with(control_node_present=True, wrench_count=570,
                     window_wall_sec=3.0, ctl_status_type=0)
    assert mod.evaluate_action_items(st) == ([], [], 0)
    assert "GNC (jaxa_control_node)" in mod.format_report(st)

    # JAXA ctl_only driving with no GNC node: a normal state, neither fatal nor a warning.
    st = status_with(control_node_present=False, wrench_count=570,
                     window_wall_sec=3.0, ctl_status_type=10)
    st["nodes"] = mod.evaluate_nodes(["/ros_bridge"])
    fatal, warnings, code = mod.evaluate_action_items(st)
    assert fatal == [] and code == 0
    assert not any("制御" in w for w in warnings)
    assert "JAXA 制御器" in mod.format_report(st)

    # Nobody driving: fatal.
    st = status_with(control_node_present=False, wrench_count=0,
                     window_wall_sec=3.0, ctl_status_type=0)
    fatal, _, code = mod.evaluate_action_items(st)
    assert code == 1
    assert len(fatal) == 1 and "制御する主体が見つからない" in fatal[0]
    text = mod.format_report(st)
    assert "[FATAL]" in text and "制御する主体が見つからない" in text

    # Could not observe: a warning only.
    st = status_with(control_node_present=True, wrench_count=0,
                     window_wall_sec=0.0, ctl_status_type=None)
    fatal, warnings, code = mod.evaluate_action_items(st)
    assert fatal == [] and code == 0
    assert any("判定できない" in w for w in warnings)


def test_compute_clock_stats():
    mod = _load_sim_status()
    empty = mod.compute_clock_stats(0, None, None, None, None, 3.0)
    assert empty["available"] is False
    assert empty["rate_hz"] == 0.0
    assert empty["rtf"] is None

    single = mod.compute_clock_stats(1, 10.0, 10.0, 1.0, 1.0, 3.0)
    assert single["available"] is True
    assert single["rtf"] is None
    assert single["latest_sim_sec"] == 10.0

    half_rtf = mod.compute_clock_stats(150, 10.0, 11.5, 1.0, 4.0, 3.0)
    assert half_rtf["available"] is True
    assert half_rtf["rate_hz"] == pytest.approx(50.0)
    assert half_rtf["rtf"] == pytest.approx(0.5)
    assert half_rtf["stalled"] is False

    stalled = mod.compute_clock_stats(10, 5.0, 5.0, 1.0, 3.0, 3.0)
    assert stalled["rtf"] == pytest.approx(0.0)
    assert stalled["stalled"] is True


def test_compute_topic_rates():
    mod = _load_sim_status()
    rows = mod.compute_topic_rates(
        topic_counts={"/imu/imu": 300, "/tf": 150},
        window_wall_sec=3.0,
        publisher_counts={"/imu/imu": 1, "/tf": 2},
    )
    by_topic = {row["topic"]: row for row in rows}
    assert by_topic["/imu/imu"]["rate_hz"] == pytest.approx(100.0)
    assert by_topic["/imu/imu"]["is_sensor"] is True
    assert by_topic["/tf"]["rate_hz"] == pytest.approx(50.0)
    assert by_topic["/ctl/duty"]["count"] == 0
    assert by_topic["/ctl/duty"]["rate_hz"] == pytest.approx(0.0)
    assert by_topic["/ctl/duty"]["publishers"] == 0


def test_extract_param_value():
    mod = _load_sim_status()
    assert mod.extract_param_value(SimpleNamespace(type=0)) is None
    assert mod.extract_param_value(SimpleNamespace(type=1, bool_value=True)) is True
    assert mod.extract_param_value(SimpleNamespace(type=2, integer_value=42)) == 42
    assert mod.extract_param_value(SimpleNamespace(type=3, double_value=1.5)) == 1.5
    assert mod.extract_param_value(SimpleNamespace(type=4, string_value="avoidance")) == "avoidance"
    assert mod.extract_param_value(
        SimpleNamespace(type=9, string_array_value=["nav_entry", "above_dock"])
    ) == ["nav_entry", "above_dock"]


def _healthy_status(mod):
    return {
        "window_wall_sec": 3.0,
        "domain": mod.evaluate_domain_id("54"),
        "nodes": mod.evaluate_nodes(
            [
                "/ros_bridge",
                "/jaxa_control_node",
                "/guidance_node",
                "/location_broadcaster",
                "/virtual_camera_node",
            ]
        ),
        "control": mod.evaluate_control(True, 570, 3.0, 0),
        "clock": mod.compute_clock_stats(150, 10.0, 13.0, 1.0, 4.0, 3.0),
        "topics": mod.compute_topic_rates(
            {"/imu/imu": 300, "/tf": 150, "/ctl/duty": 30},
            3.0,
            publisher_counts={"/imu/imu": 1, "/tf": 1, "/ctl/duty": 1},
        ),
        "tf": mod.evaluate_tf_status(
            ([11.0, -4.3, 5.0], [0.0, 0.0, 0.0, 1.0], 13.0),
            10.0,
            13.0,
            60,
            "iss_body",
            "body",
            {"nav_entry": (11.0, -4.3, 5.0)},
        ),
        "guidance_params": {
            "status": "ok",
            "values": {name: "fast" for name in mod.GUIDANCE_PARAM_NAMES},
            "error": None,
        },
        "action": {"name": "/gnc/move_to", "available": True, "error": None},
    }


def test_evaluate_action_items_and_format_report():
    mod = _load_sim_status()

    ok_status = _healthy_status(mod)
    fatal, warnings, code = mod.evaluate_action_items(ok_status)
    assert fatal == []
    assert warnings == []
    assert code == 0
    ok_text = mod.format_report(ok_status)
    assert "[1. 環境]" in ok_text
    assert "[7. アクション (/gnc/move_to)]" in ok_text
    assert "終了コード: 0" in ok_text

    # Non-fatal warnings keep exit_code == 0.
    warn_status = _healthy_status(mod)
    warn_status["domain"] = mod.evaluate_domain_id(None)
    warn_status["action"] = {"name": "/gnc/move_to", "available": False, "error": None}
    fatal, warnings, code = mod.evaluate_action_items(warn_status)
    assert fatal == []
    assert code == 0
    assert any("/gnc/move_to" in w for w in warnings)
    assert any("ROS_DOMAIN_ID" in w for w in warnings)

    # Fatal cases produce exit_code == 1.
    for mutator in (
        lambda s: s.__setitem__("clock", mod.compute_clock_stats(0, None, None, None, None, 3.0)),
        lambda s: s.__setitem__(
            "tf",
            mod.evaluate_tf_status(None, None, None, 0, "iss_body", "body", {}),
        ),
        lambda s: s.__setitem__("control", mod.evaluate_control(False, 0, 3.0, 0)),
    ):
        bad_status = _healthy_status(mod)
        mutator(bad_status)
        fatal, _, code = mod.evaluate_action_items(bad_status)
        assert len(fatal) == 1
        assert code == 1
        bad_text = mod.format_report(bad_status)
        assert "[FATAL]" in bad_text
        assert "終了コード: 1" in bad_text


def test_phase4_required_nodes_other_nodes_and_new_topics():
    mod = _load_sim_status()

    # Deprecated /control_node is removed from REQUIRED_NODES (5 nodes only)
    assert "/control_node" not in mod.REQUIRED_NODES
    assert "/jaxa_control_node" in mod.REQUIRED_NODES
    assert len(mod.REQUIRED_NODES) == 5

    # Other active nodes listed cleanly, excluding self node (/sim_status_diag)
    res = mod.evaluate_nodes(
        [
            "/ros_bridge",
            "/jaxa_control_node",
            "/guidance_node",
            "/location_broadcaster",
            "/virtual_camera_node",
            "/teleop_node",
            "/spawn_obstacle",
            "/sim_status_diag",
        ]
    )
    assert res["control_node_present"] is True
    assert res["other_nodes"] == ["/spawn_obstacle", "/teleop_node"]

    # Monitored topics include /gnc/direct_force_cmd and /gnc/control_status_marker (BestEffort)
    monitored = dict(mod.MONITORED_TOPICS)
    assert "/gnc/direct_force_cmd" in monitored and monitored["/gnc/direct_force_cmd"] is False
    assert "/gnc/control_status_marker" in monitored and monitored["/gnc/control_status_marker"] is False

    rows = mod.compute_topic_rates(
        topic_counts={"/gnc/direct_force_cmd": 150, "/gnc/control_status_marker": 6},
        window_wall_sec=3.0,
        publisher_counts={"/gnc/direct_force_cmd": 1, "/gnc/control_status_marker": 1},
        topic_notes={"/gnc/control_status_marker": "mode=DIRECT_FORCE"},
    )
    by_topic = {r["topic"]: r for r in rows}
    assert by_topic["/gnc/direct_force_cmd"]["rate_hz"] == pytest.approx(50.0)
    assert by_topic["/gnc/control_status_marker"]["note"] == "mode=DIRECT_FORCE"

    st = _healthy_status(mod)
    st["nodes"] = res
    st["topics"] = rows
    report = mod.format_report(st)
    assert "その他ノード" in report
    assert "/teleop_node" in report
    assert "/sim_status_diag" not in report
    assert "mode=DIRECT_FORCE" in report


def test_evaluate_control_direct_duty_mode():
    ss = _load_sim_status()
    res = ss.evaluate_control(
        control_node_present=True,
        wrench_count=0,
        window_wall_sec=3.0,
        ctl_status_type=0,
        observable=True,
        duty_count=150,
        expect_direct_duty=True,
    )
    assert res["authority"] == ss.GNC
    assert res["expect_direct_duty"] is True
    assert res["duty_rate_hz"] == pytest.approx(50.0)
