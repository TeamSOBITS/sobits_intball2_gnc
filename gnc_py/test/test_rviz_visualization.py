#!/usr/bin/env python3
"""Unit tests for RViz visualization extensions and topic generalization."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from unittest.mock import MagicMock, patch

import types

import numpy as np
import pytest
import yaml


def _ensure_ros_msg_stubs() -> None:
    """Install minimal ROS 2 message stubs only when rclpy is unavailable."""
    try:
        import rclpy  # noqa: F401
        import visualization_msgs.msg  # noqa: F401
        return
    except ModuleNotFoundError:
        pass

    class _Time:
        def __init__(self, sec=0, nanosec=0):
            self.sec = sec
            self.nanosec = nanosec

    class _Header:
        def __init__(self):
            self.frame_id = ""
            self.stamp = _Time()

    class _Point:
        def __init__(self, x=0.0, y=0.0, z=0.0):
            self.x = float(x)
            self.y = float(y)
            self.z = float(z)

    class _Quaternion:
        def __init__(self, x=0.0, y=0.0, z=0.0, w=1.0):
            self.x = float(x)
            self.y = float(y)
            self.z = float(z)
            self.w = float(w)

    class _Pose:
        def __init__(self):
            self.position = _Point()
            self.orientation = _Quaternion()

    class _Vector3:
        def __init__(self, x=0.0, y=0.0, z=0.0):
            self.x = float(x)
            self.y = float(y)
            self.z = float(z)

    class _ColorRGBA:
        def __init__(self, r=0.0, g=0.0, b=0.0, a=0.0):
            self.r = float(r)
            self.g = float(g)
            self.b = float(b)
            self.a = float(a)

    class _Marker:
        ADD = 0
        DELETE = 2
        DELETEALL = 3
        CUBE = 1
        SPHERE = 2
        LINE_STRIP = 4
        LINE_LIST = 5
        CUBE_LIST = 6
        TEXT_VIEW_FACING = 9
        TRIANGLE_LIST = 11

        def __init__(self):
            self.header = _Header()
            self.ns = ""
            self.id = 0
            self.type = 0
            self.action = 0
            self.pose = _Pose()
            self.scale = _Vector3()
            self.color = _ColorRGBA()
            self.points = []
            self.colors = []
            self.text = ""

    class _MarkerArray:
        def __init__(self):
            self.markers = []

    rclpy_mod = types.ModuleType("rclpy")
    rclpy_node_mod = types.ModuleType("rclpy.node")
    rclpy_node_mod.Node = object
    rclpy_qos_mod = types.ModuleType("rclpy.qos")
    rclpy_qos_mod.QoSProfile = lambda **kwargs: kwargs
    rclpy_qos_mod.ReliabilityPolicy = types.SimpleNamespace(BEST_EFFORT=0, RELIABLE=1)
    rclpy_qos_mod.DurabilityPolicy = types.SimpleNamespace(VOLATILE=0, TRANSIENT_LOCAL=1)
    rclpy_qos_mod.HistoryPolicy = types.SimpleNamespace(KEEP_LAST=0, KEEP_ALL=1)
    rclpy_qos_mod.QoSDurabilityPolicy = rclpy_qos_mod.DurabilityPolicy
    rclpy_qos_mod.QoSReliabilityPolicy = rclpy_qos_mod.ReliabilityPolicy
    rclpy_qos_mod.qos_profile_sensor_data = {}

    bi_mod = types.ModuleType("builtin_interfaces")
    bi_msg_mod = types.ModuleType("builtin_interfaces.msg")
    bi_msg_mod.Time = _Time

    std_mod = types.ModuleType("std_msgs")
    std_msg_mod = types.ModuleType("std_msgs.msg")
    std_msg_mod.Header = _Header
    std_msg_mod.ColorRGBA = _ColorRGBA
    std_msg_mod.String = object
    std_msg_mod.Float64MultiArray = object
    std_msg_mod.MultiArrayDimension = object
    std_msg_mod.Bool = object

    geom_mod = types.ModuleType("geometry_msgs")
    geom_msg_mod = types.ModuleType("geometry_msgs.msg")
    geom_msg_mod.Point = _Point
    geom_msg_mod.Pose = _Pose
    geom_msg_mod.Quaternion = _Quaternion
    geom_msg_mod.Vector3 = _Vector3
    geom_msg_mod.PoseStamped = object
    geom_msg_mod.Twist = object
    geom_msg_mod.Accel = object
    geom_msg_mod.Transform = object
    geom_msg_mod.WrenchStamped = object
    geom_msg_mod.PoseArray = object
    geom_msg_mod.PointStamped = object

    vis_mod = types.ModuleType("visualization_msgs")
    vis_msg_mod = types.ModuleType("visualization_msgs.msg")
    vis_msg_mod.Marker = _Marker
    vis_msg_mod.MarkerArray = _MarkerArray

    nav_mod = types.ModuleType("nav_msgs")
    nav_msg_mod = types.ModuleType("nav_msgs.msg")
    nav_msg_mod.Path = object

    traj_mod = types.ModuleType("trajectory_msgs")
    traj_msg_mod = types.ModuleType("trajectory_msgs.msg")
    traj_msg_mod.MultiDOFJointTrajectory = object
    traj_msg_mod.MultiDOFJointTrajectoryPoint = object

    sensor_mod = types.ModuleType("sensor_msgs")
    sensor_msg_mod = types.ModuleType("sensor_msgs.msg")
    sensor_msg_mod.Image = object
    sensor_msg_mod.Imu = object

    ctl_msgs_mod = types.ModuleType("ib2_msgs")
    ctl_msgs_msg_mod = types.ModuleType("ib2_msgs.msg")
    ctl_msgs_msg_mod.CtlStatus = object
    ctl_msgs_msg_mod.CtlCommandResult = object
    ctl_msgs_act_mod = types.ModuleType("ib2_msgs.action")
    ctl_msgs_act_mod.CtlCommand = object

    rclpy_act_mod = types.ModuleType("rclpy.action")
    rclpy_act_mod.ActionClient = object
    rclpy_act_mod.ActionServer = object
    rclpy_act_mod.CancelResponse = object
    rclpy_act_mod.GoalResponse = object
    rclpy_dur_mod = types.ModuleType("rclpy.duration")
    rclpy_dur_mod.Duration = lambda **kwargs: kwargs
    ctl_msgs_srv_mod = types.ModuleType("ib2_msgs.srv")
    ctl_msgs_srv_mod.SetOperationType = object
    rclpy_cb_mod = types.ModuleType("rclpy.callback_groups")
    rclpy_cb_mod.MutuallyExclusiveCallbackGroup = object
    rclpy_cb_mod.ReentrantCallbackGroup = object

    for name, mod in (
        ("rclpy", rclpy_mod),
        ("rclpy.node", rclpy_node_mod),
        ("rclpy.qos", rclpy_qos_mod),
        ("builtin_interfaces", bi_mod),
        ("builtin_interfaces.msg", bi_msg_mod),
        ("std_msgs", std_mod),
        ("std_msgs.msg", std_msg_mod),
        ("geometry_msgs", geom_mod),
        ("geometry_msgs.msg", geom_msg_mod),
        ("visualization_msgs", vis_mod),
        ("visualization_msgs.msg", vis_msg_mod),
        ("nav_msgs", nav_mod),
        ("nav_msgs.msg", nav_msg_mod),
        ("trajectory_msgs", traj_mod),
        ("trajectory_msgs.msg", traj_msg_mod),
        ("sensor_msgs", sensor_mod),
        ("sensor_msgs.msg", sensor_msg_mod),
        ("ib2_msgs", ctl_msgs_mod),
        ("ib2_msgs.msg", ctl_msgs_msg_mod),
        ("ib2_msgs.action", ctl_msgs_act_mod),
        ("rclpy.action", rclpy_act_mod),
        ("rclpy.duration", rclpy_dur_mod),
        ("ib2_msgs.srv", ctl_msgs_srv_mod),
        ("rclpy.callback_groups", rclpy_cb_mod),
    ):
        sys.modules.setdefault(name, mod)


_ensure_ros_msg_stubs()

from sobits_intball2_gnc.control.ros.control_status_marker_publisher import (
    CONTROL_MODE_COLORS,
    CONTROL_STATUS_MARKER_NS,
    CONTROL_STATUS_MARKER_TOPIC,
    CONTROL_STATUS_Z_OFFSET_M,
    ControlStatusMarkerPublisher,
    build_control_status_marker,
)
from sobits_intball2_gnc.control.controllers.control_mode_manager import ControlMode
from sobits_intball2_gnc.guidance.executor.guidance_executor import (
    GuidanceExecutor,
    STATUS_SUCCESS,
)
from sobits_intball2_gnc.guidance.planners.common.local_plan import (
    LocalPlan,
    corridor_segments_to_halfspaces,
)
from sobits_intball2_gnc.guidance.ros.look_at_marker_publisher import (
    LOOK_AT_FRUSTUM_NS,
    LOOK_AT_LOS_NS,
    LOOK_AT_MARKERS_TOPIC,
    LOOK_AT_TARGET_NS,
    STATUS_COLORS,
    STATUS_IN_FOV,
    STATUS_OCCLUDED,
    STATUS_OUT_OF_FOV,
    LookAtMarkerPublisher,
    build_look_at_delete_all_array,
    build_look_at_geometry,
    build_look_at_marker_array,
)
from sobits_intball2_gnc.guidance.safety import (
    GatekeeperState,
    SafetyGatekeeper,
    SafetyGatekeeperConfig,
)
from sobits_intball2_gnc.guidance.ros.backup_trajectory_marker_publisher import (
    BACKUP_STOP_RGBA,
    BACKUP_TRAJECTORY_NS,
    BACKUP_TRAJECTORY_TOPIC,
    BackupTrajectoryMarkerPublisher,
)
from sobits_intball2_gnc.guidance.ros.sfc_marker_publisher import (
    SFC_EDGES_NS,
    SFC_FACES_NS,
    SFC_MARKERS_TOPIC,
    SfcMarkerPublisher,
    build_sfc_marker_array,
    halfspaces_to_polyhedron_mesh,
)
from sobits_intball2_gnc.guidance.trajectory_tracking.direct_force_tracker import (
    DirectForcePlan,
    DirectForceTracker,
)
from sobits_intball2_gnc.guidance.trajectory_tracking.replan_trajectory_tracker import (
    ReplanTrajectoryTracker,
)


def _box_halfspaces(lo, hi):
    lo_a = np.asarray(lo, dtype=float)
    hi_a = np.asarray(hi, dtype=float)
    A = np.array(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=float,
    )
    b = np.array([hi_a[0], -lo_a[0], hi_a[1], -lo_a[1], hi_a[2], -lo_a[2]], dtype=float)
    return A, b


class _FakeClock:
    def __init__(self):
        self.ns = 10 * 10**9

    def now(self):
        from builtin_interfaces.msg import Time

        ns = self.ns

        class _StampHolder:
            nanoseconds = ns

            def to_msg(self):
                t = Time()
                t.sec = ns // 10**9
                t.nanosec = ns % 10**9
                return t

        return _StampHolder()


class _FakePub:
    def __init__(self):
        self.messages = []

    def publish(self, msg):
        self.messages.append(msg)


class _FakeNode:
    def __init__(self):
        self.pubs = {}
        self._clock = _FakeClock()
        self._logger = MagicMock()

    def create_publisher(self, msg_type, topic, qos):
        pub = _FakePub()
        self.pubs[topic] = (msg_type, qos, pub)
        return pub

    def get_clock(self):
        return self._clock

    def get_logger(self):
        return self._logger


# ---------------------------------------------------------------------------
# 1. SFC halfspace conversion, mesh extraction, and rebuild-only gating
# ---------------------------------------------------------------------------


def test_sfc_unit_box_edges_and_triangles():
    A, b = _box_halfspaces([0.0, 0.0, 0.0], [1.0, 2.0, 3.0])
    mesh = halfspaces_to_polyhedron_mesh(A, b)
    assert mesh is not None
    assert mesh.vertices.shape == (8, 3)
    # 12 true cube edges (no coplanar face diagonals) and 12 triangulated faces (2 per face).
    assert mesh.edges.shape == (12, 2, 3)
    assert mesh.triangles.shape == (12, 3, 3)
    # Every vertex satisfies A @ x <= b within numerical tolerance.
    assert float(np.max(A @ mesh.vertices.T - b[:, None])) <= 1e-6


def test_sfc_cut_polyhedron_valid_and_feasible():
    A_box, b_box = _box_halfspaces([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    # Cut off the (1, 1, 1) corner with x + y + z <= 2.2
    A = np.vstack([A_box, [[1.0, 1.0, 1.0]]])
    b = np.concatenate([b_box, [2.2]])
    mesh = halfspaces_to_polyhedron_mesh(A, b)
    assert mesh is not None
    assert mesh.vertices.shape[0] == 10  # 7 original corners + 3 cut corners
    assert float(np.max(A @ mesh.vertices.T - b[:, None])) <= 1e-6


@pytest.mark.parametrize(
    "A,b",
    [
        # Empty / infeasible: x <= 0 and x >= 1
        (
            np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float),
            np.array([0.0, -1.0, 1.0, 1.0, 1.0, 1.0], float),
        ),
        # Degenerate zero-volume slab: x <= 0 and -x <= 0
        (
            np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float),
            np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0], float),
        ),
        # Unbounded (only 4 planes on +x, -x, +y, -y -> open along z)
        (
            np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], float),
            np.array([1.0, 1.0, 1.0, 1.0], float),
        ),
        # Too few planes
        (np.array([[1, 0, 0], [-1, 0, 0]], float), np.array([1.0, 1.0], float)),
        # Non-finite values
        (
            np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, np.nan]]),
            np.ones(6),
        ),
    ],
)
def test_sfc_degenerate_empty_unbounded_safe_fallback(A, b):
    assert halfspaces_to_polyhedron_mesh(A, b) is None


def test_corridor_segments_to_halfspaces_formats():
    # Format 1: (lo, hi, pls) with inward normal
    lo = np.array([0.0, 0.0, 0.0])
    hi = np.array([1.0, 1.0, 1.0])
    pls = [(np.array([0.5, 0.5, 0.5]), np.array([-1.0, 0.0, 0.0]))]
    hs1 = corridor_segments_to_halfspaces([(lo, hi, pls)])
    assert len(hs1) == 1
    A1, b1 = hs1[0]
    assert A1.shape == (7, 3) and b1.shape == (7,)
    # Inward normal (-1, 0, 0) at x=0.5 => x <= 0.5 => [1, 0, 0] @ x <= 0.5
    np.testing.assert_allclose(A1[-1], [1.0, 0.0, 0.0])
    np.testing.assert_allclose(b1[-1], 0.5)

    # Format 2: (M, 4) H-matrix where H[:, :3] @ x + H[:, 3] <= 0
    A_box, b_box = _box_halfspaces(lo, hi)
    H = np.hstack([A_box, -b_box[:, None]])
    hs2 = corridor_segments_to_halfspaces([H])
    assert len(hs2) == 1
    np.testing.assert_allclose(hs2[0][0], A_box)
    np.testing.assert_allclose(hs2[0][1], b_box)


def test_sfc_marker_array_and_rebuild_only_gating():
    from visualization_msgs.msg import Marker

    node = _FakeNode()
    pub = SfcMarkerPublisher(
        node, topic=SFC_MARKERS_TOPIC, reference_frame="iss_body", min_period_s=0.0)
    box = [_box_halfspaces([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])]

    with patch(
        "sobits_intball2_gnc.guidance.ros.sfc_marker_publisher.halfspaces_to_polyhedron_mesh",
        wraps=halfspaces_to_polyhedron_mesh,
    ) as spy:
        assert pub.publish(box, version=1) is True
        assert spy.call_count == 1
        # Same version must skip recomputation and publishing completely.
        assert pub.publish(box, version=1) is False
        assert spy.call_count == 1
        # New version recomputes and publishes.
        assert pub.publish(box, version=2) is True
        assert spy.call_count == 2
        # Clear resets cached version so re-publishing version=2 works.
        pub.clear()
        assert pub.publish(box, version=2) is True
        assert spy.call_count == 3

    _, _, fake_pub = node.pubs[SFC_MARKERS_TOPIC]
    assert len(fake_pub.messages) == 4  # v1, v2, clear, v2
    msg = fake_pub.messages[0]
    assert msg.markers[0].action == Marker.DELETEALL
    by_ns = {m.ns: m for m in msg.markers[1:]}
    assert set(by_ns) == {SFC_EDGES_NS, SFC_FACES_NS}
    assert by_ns[SFC_EDGES_NS].type == Marker.LINE_LIST
    assert len(by_ns[SFC_EDGES_NS].points) == 24  # 12 edges * 2
    assert by_ns[SFC_FACES_NS].type == Marker.TRIANGLE_LIST
    assert len(by_ns[SFC_FACES_NS].points) == 36  # 12 triangles * 3
    assert 0.0 < by_ns[SFC_FACES_NS].color.a < 0.5

    # Empty / degenerate build only produces DELETEALL without raising.
    empty_arr = build_sfc_marker_array([], "iss_body", _FakeClock().now().to_msg())
    assert len(empty_arr.markers) == 1
    assert empty_arr.markers[0].action == Marker.DELETEALL


# ---------------------------------------------------------------------------
# 2. Look-at marker builder (frustum, target, LOS color coding, DELETEALL)
# ---------------------------------------------------------------------------


def test_look_at_marker_builder_fov_and_occlusion_colors():
    from visualization_msgs.msg import Marker

    stamp = _FakeClock().now().to_msg()
    cam_pos = [0.0, 0.0, 0.0]
    cam_quat = [0.0, 0.0, 0.0, 1.0]  # +x forward

    # In-FOV target directly ahead
    g_in = build_look_at_geometry(cam_pos, cam_quat, [2.0, 0.0, 0.0], half_fov_deg=40.0)
    assert g_in is not None and g_in.in_fov and g_in.status == STATUS_IN_FOV
    assert g_in.frustum_segments.shape == (8, 2, 3)

    arr_in = build_look_at_marker_array(cam_pos, cam_quat, [2.0, 0.0, 0.0], "iss_body", stamp)
    by_ns = {m.ns: m for m in arr_in.markers}
    assert set(by_ns) == {LOOK_AT_FRUSTUM_NS, LOOK_AT_TARGET_NS, LOOK_AT_LOS_NS}
    assert by_ns[LOOK_AT_FRUSTUM_NS].type == Marker.LINE_LIST
    assert len(by_ns[LOOK_AT_FRUSTUM_NS].points) == 16  # 8 wireframe edges
    assert by_ns[LOOK_AT_TARGET_NS].type == Marker.SPHERE
    assert by_ns[LOOK_AT_LOS_NS].type == Marker.LINE_LIST
    assert len(by_ns[LOOK_AT_LOS_NS].points) == 2
    assert (
        by_ns[LOOK_AT_LOS_NS].color.r,
        by_ns[LOOK_AT_LOS_NS].color.g,
        by_ns[LOOK_AT_LOS_NS].color.b,
        by_ns[LOOK_AT_LOS_NS].color.a,
    ) == pytest.approx(STATUS_COLORS[STATUS_IN_FOV])

    # Out-of-FOV target behind robot
    arr_out = build_look_at_marker_array(cam_pos, cam_quat, [-2.0, 0.0, 0.0], "iss_body", stamp)
    los_out = {m.ns: m for m in arr_out.markers}[LOOK_AT_LOS_NS]
    assert (
        los_out.color.r,
        los_out.color.g,
        los_out.color.b,
        los_out.color.a,
    ) == pytest.approx(STATUS_COLORS[STATUS_OUT_OF_FOV])

    # Occluded target overrides color to occluded red
    arr_occ = build_look_at_marker_array(
        cam_pos, cam_quat, [2.0, 0.0, 0.0], "iss_body", stamp, occluded=True
    )
    los_occ = {m.ns: m for m in arr_occ.markers}[LOOK_AT_LOS_NS]
    assert (
        los_occ.color.r,
        los_occ.color.g,
        los_occ.color.b,
        los_occ.color.a,
    ) == pytest.approx(STATUS_COLORS[STATUS_OCCLUDED])


def test_look_at_line_follows_actual_optical_axis_not_target():
    stamp = _FakeClock().now().to_msg()
    target = [3.0, 4.0, 0.0]  # 5 m away, 53 deg off the +x optical axis

    arr = build_look_at_marker_array(
        [1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [4.0, 4.0, 0.0], "iss_body", stamp
    )
    start, tip = {m.ns: m for m in arr.markers}[LOOK_AT_LOS_NS].points
    assert (start.x, start.y, start.z) == pytest.approx((1.0, 0.0, 0.0))
    assert (tip.x, tip.y, tip.z) == pytest.approx((6.0, 0.0, 0.0))

    # Yawed onto the target, the tip lands on it.
    yaw = float(np.arctan2(target[1], target[0]))
    quat = [0.0, 0.0, float(np.sin(yaw / 2.0)), float(np.cos(yaw / 2.0))]
    arr = build_look_at_marker_array([0.0, 0.0, 0.0], quat, target, "iss_body", stamp)
    tip = {m.ns: m for m in arr.markers}[LOOK_AT_LOS_NS].points[1]
    assert (tip.x, tip.y, tip.z) == pytest.approx(tuple(target))


def test_look_at_marker_publisher_delete_all_when_inactive():
    from visualization_msgs.msg import Marker

    node = _FakeNode()
    pub = LookAtMarkerPublisher(node, topic=LOOK_AT_MARKERS_TOPIC, reference_frame="iss_body")
    pub.publish([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0])
    pub.publish([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], None)
    pub.clear()

    _, _, fake_pub = node.pubs[LOOK_AT_MARKERS_TOPIC]
    assert len(fake_pub.messages) == 3
    assert len(fake_pub.messages[0].markers) == 3
    assert fake_pub.messages[1].markers[0].action == Marker.DELETEALL
    assert fake_pub.messages[2].markers[0].action == Marker.DELETEALL

    del_arr = build_look_at_delete_all_array("iss_body", _FakeClock().now().to_msg())
    assert len(del_arr.markers) == 1 and del_arr.markers[0].action == Marker.DELETEALL


# ---------------------------------------------------------------------------
# 3. Control status marker builder (TEXT_VIEW_FACING, +0.25m Z, all 5 modes)
# ---------------------------------------------------------------------------


def test_control_status_marker_all_five_modes():
    from visualization_msgs.msg import Marker

    stamp = _FakeClock().now().to_msg()
    robot_pos = [1.2, -0.5, 0.8]
    seen_colors = set()

    for mode in (
        ControlMode.FREE_DRIFT,
        ControlMode.FAULT_STOP,
        ControlMode.DIRECT_FORCE,
        ControlMode.TRAJECTORY,
        ControlMode.HOLD,
    ):
        marker = build_control_status_marker(mode, robot_pos, "iss_body", stamp)
        assert marker.type == Marker.TEXT_VIEW_FACING
        assert marker.action == Marker.ADD
        assert marker.ns == CONTROL_STATUS_MARKER_NS
        assert marker.text == mode.name
        assert marker.pose.position.x == pytest.approx(robot_pos[0])
        assert marker.pose.position.y == pytest.approx(robot_pos[1])
        assert marker.pose.position.z == pytest.approx(robot_pos[2] + CONTROL_STATUS_Z_OFFSET_M)
        rgba = (
            round(marker.color.r, 4),
            round(marker.color.g, 4),
            round(marker.color.b, 4),
            round(marker.color.a, 4),
        )
        assert rgba == pytest.approx(CONTROL_MODE_COLORS[mode], abs=1e-4)
        seen_colors.add(rgba)

    # All 5 modes have distinct colors.
    assert len(seen_colors) == 5

    # Publisher wrapper smoke test
    node = _FakeNode()
    pub = ControlStatusMarkerPublisher(node, reference_frame="iss_body")
    pub.publish(ControlMode.DIRECT_FORCE, robot_pos)
    _, _, fake_pub = node.pubs[CONTROL_STATUS_MARKER_TOPIC]
    assert len(fake_pub.messages) == 1
    assert fake_pub.messages[0].text == "DIRECT_FORCE"


# ---------------------------------------------------------------------------
# 4. DirectForce predicted horizon publishing, SFC forwarding & topic names
# ---------------------------------------------------------------------------


def test_direct_force_predicted_horizon_and_sfc_publishing():
    class _FakeDirectForcePlanner:
        def solve(self, pos, vel, quat, a_prev, snapshot, shift_s, t_now, initial=False):
            p_seq = np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=float)
            v_seq = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.2, 0.0, 0.0]], dtype=float)
            a_seq = np.array([[0.05, 0.0, 0.0], [0.05, 0.0, 0.0]], dtype=float)
            return DirectForcePlan(
                p_seq=p_seq,
                v_seq=v_seq,
                a_seq=a_seq,
                dt=0.1,
                t_solve=float(t_now),
                sfc_halfspaces=[_box_halfspaces([-1, -1, -1], [2, 2, 2])],
                sfc_version=1,
            )

    tracker = DirectForceTracker(
        p0=[0.0, 0.0, 0.0],
        p_target=[1.0, 0.0, 0.0],
        pose_fn=lambda: ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], 1.0),
        tf_fresh_fn=lambda _s: True,
        q0=[0.0, 0.0, 0.0, 1.0],
        planner=_FakeDirectForcePlanner(),
        async_solve=False,
    )
    assert tracker.predicted_positions.shape == (3, 3)
    assert tracker.predicted_speeds.shape == (3,)
    assert tracker.sfc_version == 1
    assert len(tracker.sfc_halfspaces) == 1

    local_speed_pub = MagicMock()
    local_plan_pub = MagicMock()
    sfc_pub = MagicMock()
    executor = GuidanceExecutor(
        MagicMock(),
        MagicMock(),
        MagicMock(),
        clock_seconds_fn=lambda: 0.0,
        spin_fn=lambda _dt: None,
        logger=MagicMock(),
        local_speed_path_publisher=local_speed_pub,
        local_plan_path_publisher=local_plan_pub,
        sfc_marker_publisher=sfc_pub,
    )
    executor._publish_local_speed_path_preview(tracker)
    executor._publish_local_plan_path(tracker)
    executor._publish_sfc_markers(tracker)

    # DirectForce rollout goes to /gnc/trajectory_path_speed_local, NOT /gnc/local_plan_path.
    local_speed_pub.publish.assert_called_once()
    local_plan_pub.publish.assert_not_called()
    samples = local_speed_pub.publish.call_args[0][0]
    assert len(samples) == 3
    np.testing.assert_allclose(samples[0][0], [0.0, 0.0, 0.0])
    assert samples[2][1] == pytest.approx(0.2)

    sfc_pub.publish.assert_called_once()
    assert sfc_pub.publish.call_args.kwargs["version"] == 1


def test_replan_tracker_sfc_version_increments_only_on_new_plan():
    class _DummyTraj:
        duration = 1.0

        def sample(self, _t):
            return np.zeros(3), np.zeros(3), np.zeros(3)

        def sample_many(self, ts):
            n = len(ts)
            return np.zeros((n, 3)), np.zeros((n, 3)), np.zeros((n, 3))

    class _FakePlanner:
        def __init__(self):
            self.grid = None
            self.calls = 0

        def plan(self, p, v, static, depth, active=None, t_active=0.0):
            self.calls += 1
            if self.calls == 2:
                # Reused tail -> version must NOT increment
                return LocalPlan(
                    trajectory=_DummyTraj(),
                    waypoints=np.zeros((2, 3)),
                    v_tail=np.zeros(3),
                    reaches_goal=False,
                    reused=True,
                    replan_failure=False,
                    info={},
                    sfc_halfspaces=[_box_halfspaces([0, 0, 0], [1, 1, 1])],
                )
            return LocalPlan(
                trajectory=_DummyTraj(),
                waypoints=np.zeros((2, 3)),
                v_tail=np.zeros(3),
                reaches_goal=False,
                reused=False,
                replan_failure=False,
                info={},
                sfc_halfspaces=[_box_halfspaces([0, 0, 0], [1, 1, 1])],
            )

    class _FakeMap:
        static_points = np.empty((0, 3))
        sensor_fresh_fn = None

        def depth_occupied_cells(self):
            return np.empty((0, 3))

    tracker = ReplanTrajectoryTracker(
        p0=[0, 0, 0],
        p_target=[1, 0, 0],
        pose_fn=lambda: ([0, 0, 0], [0, 0, 0, 1], 1.0),
        tf_fresh_fn=lambda _s: True,
        q0=[0, 0, 0, 1],
        planner=_FakePlanner(),
        obstacle_map=_FakeMap(),
        replan_period=0.5,
        async_replan=False,
    )
    assert tracker.sfc_version == 1
    tracker.sample(0.0)
    assert tracker.sfc_version == 1
    tracker.sample(0.6)  # calls == 2 (reused=True) -> version stays 1
    assert tracker.sfc_version == 1
    tracker.sample(1.2)  # calls == 3 (reused=False) -> version increments to 2
    assert tracker.sfc_version == 2

    # ReplanTrajectoryTracker exposes local_speed_samples and routes to speed path only.
    assert len(tracker.local_speed_samples) >= 2
    local_speed_pub = MagicMock()
    local_plan_pub = MagicMock()
    executor = GuidanceExecutor(
        MagicMock(),
        MagicMock(),
        MagicMock(),
        clock_seconds_fn=lambda: 0.0,
        spin_fn=lambda _dt: None,
        logger=MagicMock(),
        local_speed_path_publisher=local_speed_pub,
        local_plan_path_publisher=local_plan_pub,
    )
    executor._publish_local_speed_path_preview(tracker)
    executor._publish_local_plan_path(tracker)
    local_speed_pub.publish.assert_called_once()
    local_plan_pub.publish.assert_not_called()


def test_geometric_only_tracker_routes_to_local_plan_path_only():
    class _GeometricOnlyTracker:
        def __init__(self):
            self.path = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [1.0, 0.0, 0.0]])

    local_speed_pub = MagicMock()
    local_plan_pub = MagicMock()
    executor = GuidanceExecutor(
        MagicMock(),
        MagicMock(),
        MagicMock(),
        clock_seconds_fn=lambda: 0.0,
        spin_fn=lambda _dt: None,
        logger=MagicMock(),
        local_speed_path_publisher=local_speed_pub,
        local_plan_path_publisher=local_plan_pub,
    )
    tracker = _GeometricOnlyTracker()
    executor._publish_local_speed_path_preview(tracker)
    executor._publish_local_plan_path(tracker)
    local_speed_pub.publish.assert_not_called()
    local_plan_pub.publish.assert_called_once()
    assert len(local_plan_pub.publish.call_args[0][0]) == 3


def test_genericized_topic_names_and_rviz_config():
    import ast

    guidance_path = (
        Path(__file__).resolve().parents[1]
        / "sobits_intball2_gnc"
        / "guidance"
        / "guidance.py"
    )
    tree = ast.parse(guidance_path.read_text())
    constants = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if isinstance(node.value, ast.Constant):
                constants[node.targets[0].id] = node.value.value

    assert constants["LOCAL_PLAN_PATH_TOPIC"] == "/gnc/local_plan_path"
    assert constants["TRACKING_POINT_TOPIC"] == "/gnc/tracking_point"
    assert "RRT_STAR_LOCAL_PATH_TOPIC" not in constants
    assert "RRT_STAR_TRACKING_POINT_TOPIC" not in constants

    rviz_path = Path(__file__).resolve().parents[1] / "rviz" / "gnc.rviz"
    rviz_text = rviz_path.read_text()
    assert "rrt_star_local_path" not in rviz_text
    assert "rrt_star_tracking_point" not in rviz_text
    assert "esdf_slice" not in rviz_text.lower()

    cfg = yaml.safe_load(rviz_text)
    displays = cfg["Visualization Manager"]["Displays"]
    by_topic = {}
    for disp in displays:
        topic = disp.get("Topic")
        if isinstance(topic, dict) and "Value" in topic:
            by_topic[topic["Value"]] = disp

    assert "/gnc/local_plan_path" in by_topic
    assert "/gnc/tracking_point" in by_topic
    assert "/gnc/trajectory_path_speed_local" in by_topic

    wrench = by_topic["/gnc/direct_force_cmd"]
    assert wrench["Class"] == "rviz_default_plugins/Wrench"
    assert wrench["Force Arrow Scale"] == pytest.approx(5.0)
    assert wrench["Enabled"] is True

    sfc = by_topic["/gnc/sfc_markers"]
    assert sfc["Class"] == "rviz_default_plugins/MarkerArray"
    assert sfc["Namespaces"][SFC_EDGES_NS] is True
    assert sfc["Namespaces"][SFC_FACES_NS] is False

    look_at = by_topic["/gnc/look_at_markers"]
    assert look_at["Class"] == "rviz_default_plugins/MarkerArray"
    assert look_at["Namespaces"][LOOK_AT_FRUSTUM_NS] is True
    assert look_at["Namespaces"][LOOK_AT_TARGET_NS] is True
    assert look_at["Namespaces"][LOOK_AT_LOS_NS] is True

    status = by_topic["/gnc/control_status_marker"]
    assert status["Class"] == "rviz_default_plugins/Marker"
    assert status["Namespaces"][CONTROL_STATUS_MARKER_NS] is True

    backup = by_topic[BACKUP_TRAJECTORY_TOPIC]
    assert backup["Class"] == "rviz_default_plugins/Marker"
    assert backup["Name"] == "Guidance: backup trajectory (Gatekeeper)"
    assert backup["Enabled"] is True
    assert backup["Namespaces"][BACKUP_TRAJECTORY_NS] is True


# ---------------------------------------------------------------------------
# 5. Strict ROS separation: planners & trackers import cleanly without rclpy
# ---------------------------------------------------------------------------


def test_planners_and_trackers_import_without_rclpy():
    script = """
import sys
sys.modules["rclpy"] = None
sys.modules["rclpy.node"] = None
sys.modules["visualization_msgs"] = None
sys.modules["geometry_msgs"] = None
sys.modules["nav_msgs"] = None

modules = [
    "sobits_intball2_gnc.guidance.planners.common.local_plan",
    "sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_local_planner",
    "sobits_intball2_gnc.guidance.planners.ipc_mpc.ipc_mpc_local_planner",
    "sobits_intball2_gnc.guidance.planners.dial_mpc.dial_mpc_local_planner",
    "sobits_intball2_gnc.guidance.planners.scp_gusto.gusto_local_planner",
    "sobits_intball2_gnc.guidance.planners.scvx.scvx_local_planner",
    "sobits_intball2_gnc.guidance.trajectory_tracking.direct_force_tracker",
    "sobits_intball2_gnc.guidance.trajectory_tracking.replan_trajectory_tracker",
]
for mod in modules:
    __import__(mod)
print("OK", len(modules))
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Import failed without rclpy:\n{proc.stderr}"
    assert "OK 8" in proc.stdout


def test_sfc_marker_publisher_rate_limits_rebuilds():
    node = _FakeNode()
    pub = SfcMarkerPublisher(node, topic=SFC_MARKERS_TOPIC, reference_frame="iss_body")
    box = [_box_halfspaces([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])]
    clock = node.get_clock()

    with patch(
        "sobits_intball2_gnc.guidance.ros.sfc_marker_publisher.halfspaces_to_polyhedron_mesh",
        wraps=halfspaces_to_polyhedron_mesh,
    ) as spy:
        assert pub.publish(box, version=1) is True
        # A new version inside the minimum period is deferred, not built.
        clock.ns += int(0.3e9)
        assert pub.publish(box, version=2) is False
        clock.ns += int(0.3e9)
        assert pub.publish(box, version=3) is False
        assert spy.call_count == 1
        # After the period the latest version goes out (v2 is never built).
        clock.ns += int(0.5e9)
        assert pub.publish(box, version=3) is True
        assert spy.call_count == 2
        # The same version stays skipped.
        clock.ns += int(2e9)
        assert pub.publish(box, version=3) is False
        # clear() resets the period, so the next publish is immediate.
        pub.clear()
        assert pub.publish(box, version=3) is True

    _, _, fake_pub = node.pubs[SFC_MARKERS_TOPIC]
    assert len(fake_pub.messages) == 4  # v1, v3, clear, v3


# ---------------------------------------------------------------------------
# 6. SafetyGatekeeper backup trajectory marker publisher & executor integration
# ---------------------------------------------------------------------------


class _DummyAuxTraj:
    def __init__(self, duration=1.5):
        self.duration = float(duration)

    def sample(self, t):
        return np.array([float(t), 0.0, 0.0]), np.array([0.1, 0.0, 0.0]), np.zeros(3)

    def sample_many(self, times):
        t = np.asarray(times, dtype=float)
        pos = np.column_stack([t, np.zeros_like(t), np.zeros_like(t)])
        vel = np.ones_like(pos) * 0.1
        acc = np.zeros_like(pos)
        return pos, vel, acc


def test_backup_trajectory_marker_publisher_colors_and_clear_gating():
    from visualization_msgs.msg import Marker

    node = _FakeNode()
    pub = BackupTrajectoryMarkerPublisher(node, reference_frame="iss_body")

    # Initially cleared: clear() and publish(None, ...) must not emit anything.
    assert pub.clear() is False
    assert pub.publish(None, GatekeeperState.NOMINAL) is False
    _, _, fake_pub = node.pubs[BACKUP_TRAJECTORY_TOPIC]
    assert len(fake_pub.messages) == 0

    traj = _DummyAuxTraj(duration=1.5)

    # BACKUP_STOP -> red (1.0, 0.15, 0.15, 0.95)
    assert pub.publish(traj, GatekeeperState.BACKUP_STOP) is True
    m_stop = fake_pub.messages[-1]
    assert m_stop.type == Marker.LINE_STRIP
    assert m_stop.action == Marker.ADD
    assert m_stop.ns == BACKUP_TRAJECTORY_NS
    assert 20 <= len(m_stop.points) <= 30
    assert (m_stop.color.r, m_stop.color.g, m_stop.color.b, m_stop.color.a) == pytest.approx(
        BACKUP_STOP_RGBA
    )

    # None / NOMINAL return -> DELETEALL sent once, then suppressed on repeat clears.
    assert pub.publish(None, GatekeeperState.NOMINAL) is True
    assert len(fake_pub.messages) == 2
    m_del = fake_pub.messages[-1]
    assert m_del.action == Marker.DELETEALL

    assert pub.publish(None, GatekeeperState.NOMINAL) is False
    assert pub.clear() is False
    assert len(fake_pub.messages) == 2


def test_replan_trajectory_tracker_active_aux_trajectory_gating():
    class _Plan:
        def __init__(self, traj):
            self.trajectory = traj
            self.reaches_goal = True
            self.info = {}

    class _Planner:
        grid = None

        def plan(self, p, v, static, depth, active=None, t_active=0.0):
            return _Plan(_DummyAuxTraj(duration=2.0))

    class _Map:
        static_points = np.zeros((0, 3), dtype=float)
        static_esdf = None

        def depth_occupied_cells(self):
            return np.zeros((0, 3), dtype=float)

    # Disabled Gatekeeper (default OFF) -> always None.
    gk_off = SafetyGatekeeper(SafetyGatekeeperConfig(enabled=False))
    gk_off._state = GatekeeperState.BACKUP_STOP
    gk_off._aux_traj = _DummyAuxTraj()
    tracker_off = ReplanTrajectoryTracker(
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        lambda: ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], 1.0),
        lambda _s: True,
        [0.0, 0.0, 0.0, 1.0],
        _Planner(),
        _Map(),
        safety_gatekeeper=gk_off,
    )
    assert tracker_off.active_aux_trajectory is None

    # Enabled Gatekeeper -> returns aux traj only in BACKUP_STOP.
    gk_on = SafetyGatekeeper(SafetyGatekeeperConfig(enabled=True))
    tracker_on = ReplanTrajectoryTracker(
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        lambda: ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], 1.0),
        lambda _s: True,
        [0.0, 0.0, 0.0, 1.0],
        _Planner(),
        _Map(),
        safety_gatekeeper=gk_on,
    )
    aux = _DummyAuxTraj()
    gk_on._aux_traj = aux
    gk_on._state = GatekeeperState.NOMINAL
    assert tracker_on.active_aux_trajectory is None
    gk_on._state = GatekeeperState.BACKUP_STOP
    assert tracker_on.active_aux_trajectory is aux
    gk_on._state = GatekeeperState.EMERGENCY_BRAKE
    assert tracker_on.active_aux_trajectory is None


def test_guidance_executor_backup_trajectory_lifecycle_and_finally_clear():
    backup_pub = MagicMock()
    executor = GuidanceExecutor(
        MagicMock(),
        MagicMock(),
        MagicMock(),
        clock_seconds_fn=lambda: 0.0,
        spin_fn=lambda _dt: None,
        logger=MagicMock(),
        backup_trajectory_publisher=backup_pub,
    )
    aux = _DummyAuxTraj()

    class _Tracker:
        total_duration = 1.0
        last_body_angular = (np.zeros(3), np.zeros(3))
        gatekeeper_state = GatekeeperState.BACKUP_STOP
        active_aux_trajectory = aux

        def sample(self, _t):
            return np.zeros(3), np.zeros(3), np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])

    tracker = _Tracker()
    executor._publish_backup_trajectory_marker(tracker)
    backup_pub.publish.assert_called_once_with(aux, GatekeeperState.BACKUP_STOP)

    tracker.gatekeeper_state = GatekeeperState.NOMINAL
    tracker.active_aux_trajectory = None
    executor._publish_backup_trajectory_marker(tracker)
    backup_pub.clear.assert_called_once()

    # Cancel during _run_trajectory still triggers finally clear, and clear() errors do not mask.
    backup_pub.reset_mock()
    backup_pub.clear.side_effect = RuntimeError("clear boom")
    status = executor._run_trajectory(
        tracker,
        np.array([1.0, 0.0, 0.0]),
        lambda *_args: None,
        lambda: True,
    )
    assert status == "canceled"
    backup_pub.clear.assert_called_once()


def test_backup_trajectory_marker_publisher_emergency_brake_sphere():
    from visualization_msgs.msg import Marker
    from sobits_intball2_gnc.guidance.ros.backup_trajectory_marker_publisher import (
        EMERGENCY_BRAKE_RGBA,
    )

    node = _FakeNode()
    pub = BackupTrajectoryMarkerPublisher(node, reference_frame="iss_body")
    pos = np.array([1.25, -0.35, 0.42], dtype=float)

    assert pub.publish(None, GatekeeperState.EMERGENCY_BRAKE, position=pos) is True
    _, _, fake_pub = node.pubs[BACKUP_TRAJECTORY_TOPIC]
    assert len(fake_pub.messages) == 1
    m = fake_pub.messages[-1]
    assert m.type == Marker.SPHERE
    assert m.action == Marker.ADD
    assert m.ns == BACKUP_TRAJECTORY_NS
    assert (m.pose.position.x, m.pose.position.y, m.pose.position.z) == pytest.approx(
        (1.25, -0.35, 0.42)
    )
    assert (m.color.r, m.color.g, m.color.b, m.color.a) == pytest.approx(EMERGENCY_BRAKE_RGBA)

    # Returning to NOMINAL clears the sphere marker once.
    assert pub.publish(None, GatekeeperState.NOMINAL) is True
    assert fake_pub.messages[-1].action == Marker.DELETEALL


def test_guidance_executor_publishes_emergency_brake_position_without_clearing():
    backup_pub = MagicMock()
    executor = GuidanceExecutor(
        MagicMock(),
        MagicMock(),
        MagicMock(),
        clock_seconds_fn=lambda: 0.0,
        spin_fn=lambda _dt: None,
        logger=MagicMock(),
        backup_trajectory_publisher=backup_pub,
    )

    class _Tracker:
        gatekeeper_state = GatekeeperState.EMERGENCY_BRAKE
        active_aux_trajectory = None

    pos = np.array([0.8, 0.2, -0.1], dtype=float)
    executor._publish_backup_trajectory_marker(_Tracker(), pos=pos)
    backup_pub.clear.assert_not_called()
    backup_pub.publish.assert_called_once()
    call_args, call_kwargs = backup_pub.publish.call_args
    assert call_args == (None, GatekeeperState.EMERGENCY_BRAKE)
    np.testing.assert_allclose(call_kwargs["position"], pos)
