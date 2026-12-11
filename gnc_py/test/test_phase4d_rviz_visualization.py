#!/usr/bin/env python3
"""Unit tests for Phase 4d RViz visualization extensions and topic generalization."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import yaml

from sobits_intball2_gnc.control.ros.control_status_marker_publisher import (
    CONTROL_MODE_COLORS,
    CONTROL_STATUS_MARKER_NS,
    CONTROL_STATUS_MARKER_TOPIC,
    CONTROL_STATUS_Z_OFFSET_M,
    ControlStatusMarkerPublisher,
    build_control_status_marker,
)
from sobits_intball2_gnc.control.utils.control_mode_manager import ControlMode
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
    "sobits_intball2_gnc.guidance.planners.corridor_qp.corridor_qp_local_planner",
    "sobits_intball2_gnc.guidance.planners.astrobee_qp.astrobee_qp_local_planner",
    "sobits_intball2_gnc.guidance.planners.dynus.dynus_local_planner",
    "sobits_intball2_gnc.guidance.planners.ipc_mpc.ipc_mpc_local_planner",
    "sobits_intball2_gnc.guidance.planners.dial_mpc.dial_mpc_local_planner",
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
    assert "OK 9" in proc.stdout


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
