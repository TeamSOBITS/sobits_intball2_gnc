"""control_authority (pure rule) and ControlAuthorityProbe (on isolated topics)."""
import threading
import time

import pytest

from sobits_intball2_gnc.common.utils import control_authority as ca


def test_idle_types_match_ctl_only_semantics():
    for idle in (0, 1, 2):  # STAND_BY, CAPTURED, DISTURBED
        assert ca.jaxa_ctl_idle_type(idle)
    for active in (10, 11, 20, 30, 40, 50, 60, 65, 70):
        assert not ca.jaxa_ctl_idle_type(active)


@pytest.mark.parametrize("names,expected", [
    (["/jaxa_control_node"], True),
    (["jaxa_control_node"], True),
    (["/ns/jaxa_control_node"], True),
    (["/jaxa_control_node/"], True),
    (["/control_node"], False),
    (["/not_jaxa_control_node"], False),
    (["/jaxa_control_node_2"], False),
    ([], False),
])
def test_has_control_node_matches_whole_names(names, expected):
    assert ca.has_control_node(names) is expected


def test_threshold_boundary():
    below = ca.judge_control_authority(False, ca.WRENCH_FLOWING_MIN_HZ - 0.01, 0)
    at = ca.judge_control_authority(False, ca.WRENCH_FLOWING_MIN_HZ, 0)
    assert below.authority == ca.NONE
    assert at.authority == ca.JAXA


def test_status_overrides_node_presence():
    # ctl_only active while the GNC node exists: the node holds its output, JAXA drives.
    verdict = ca.judge_control_authority(True, 188.0, ca.KEEP_POSE)
    assert verdict.authority == ca.JAXA
    assert "止められている" in verdict.detail


def test_unknown_when_not_observed():
    assert ca.judge_control_authority(True, None, 0).authority == ca.UNKNOWN


def _spin_in_thread(executor):
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    return thread


def test_probe_observes_isolated_topics():
    """Publishes only on test-private topic names, never on /ctl/*."""
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("ib2_msgs")
    from geometry_msgs.msg import WrenchStamped
    from ib2_msgs.msg import CtlStatus
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sobits_intball2_gnc.common.ros.control_authority_probe import ControlAuthorityProbe

    suffix = f"{int(time.time() * 1000) % 10**9}"
    wrench_topic = f"/test_authority_{suffix}/wrench"
    status_topic = f"/test_authority_{suffix}/status"
    rclpy.init()
    pub_node = Node(f"test_authority_pub_{suffix}")
    probe_node = Node(f"test_authority_probe_{suffix}")
    executor = SingleThreadedExecutor()
    executor.add_node(pub_node)
    wrench_pub = pub_node.create_publisher(WrenchStamped, wrench_topic, qos_profile_sensor_data)
    status_pub = pub_node.create_publisher(CtlStatus, status_topic, qos_profile_sensor_data)
    state = {"wrench": True, "status_type": 0}

    def tick():
        if state["wrench"]:
            wrench_pub.publish(WrenchStamped())
        msg = CtlStatus()
        msg.type.type = state["status_type"]
        status_pub.publish(msg)

    pub_node.create_timer(0.02, tick)
    thread = _spin_in_thread(executor)
    probe = ControlAuthorityProbe(probe_node, wrench_topic, status_topic)
    try:
        time.sleep(0.5)  # discovery
        window = probe.observe(1.0)
        assert probe.wrench_count > 20
        assert probe.status_type == 0
        assert probe.judge(["jaxa_control_node"], window).authority == ca.GNC
        assert probe.judge([], window).authority == ca.JAXA

        state["status_type"] = ca.KEEP_POSE
        time.sleep(0.2)
        window = probe.observe(1.0)
        assert probe.status_type == ca.KEEP_POSE
        assert probe.judge(["jaxa_control_node"], window).authority == ca.JAXA

        state["wrench"] = False
        state["status_type"] = 0
        time.sleep(0.2)
        window = probe.observe(1.0)
        assert probe.wrench_count == 0
        assert probe.judge(["jaxa_control_node"], window).authority == ca.NONE
        assert probe.judge([], window).authority == ca.NONE
    finally:
        probe.destroy()
        executor.shutdown()
        pub_node.destroy_node()
        probe_node.destroy_node()
        rclpy.shutdown()
        thread.join(timeout=2)
