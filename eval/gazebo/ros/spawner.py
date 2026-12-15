"""Spawn / delete physics-enabled obstacles (mesh & box) in Gazebo."""

from __future__ import annotations

import os
from typing import Sequence

import rclpy
from gazebo_msgs.msg import ModelStates
from gazebo_msgs.srv import DeleteModel, SpawnModel
from geometry_msgs.msg import Pose
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from scipy.spatial.transform import Rotation
from visualization_msgs.msg import Marker, MarkerArray

from eval.gazebo.core import iss_phase
from eval.gazebo.core.scenario import ObstacleSpec, Scenario, build_box_sdf
from eval.gazebo.core.spawn_pose import world_spawn_pose

WAIT_SIM_S = 10.0
ISS_MODEL = "iss"
# The topic intball2_programs' spawn node publishes its model markers on, so the same RViz
# display shows them; only "object" obstacles get one (humans come via the virtual camera).
OBJECT_MARKER_TOPIC = "/spawned_model_markers"
OBJECT_MARKER_NS = "gazebo_eval_objects"
OBJECT_MARKER_FRAME = "iss_body"
OBJECT_MARKER_RGBA = (0.2, 0.6, 1.0, 0.6)


def object_model_xml(model: str, name: str, size, collision_enabled: bool) -> str:
    """SDF of a portable object from the ``intball2_programs`` template ``models/<model>.sdf``.

    Expands the template the way ``intball2_programs.spawn.spawn.build_model_xml`` does, without
    importing that module (it pulls in cv_bridge and the rest of the ROS node stack).
    """
    from ament_index_python.packages import get_package_share_directory

    path = os.path.join(get_package_share_directory("intball2_programs"), "models", f"{model}.sdf")
    if not os.path.isfile(path):
        raise RuntimeError(f"no intball2_programs model template for {model!r}: {path}")
    with open(path, encoding="utf-8") as f:
        template = f.read()
    size_x, size_y, size_z = (float(v) for v in size)
    collision_block = (
        '      <collision name="collision">\n'
        "        <geometry>\n"
        f"          <box><size>{size_x} {size_y} {size_z}</size></box>\n"
        "        </geometry>\n"
        "      </collision>\n"
        if collision_enabled
        else ""
    )
    return template.format(
        model_name=name,
        size_x=size_x,
        size_y=size_y,
        size_z=size_z,
        collision_block=collision_block,
    )


def object_marker(obs: ObstacleSpec, marker_id: int) -> Marker:
    """Box marker of an "object" obstacle. With ``publish_tf`` it is attached to that frame
    and follows the real model; otherwise it sits at the spec pose in ``iss_body``."""
    assert obs.size is not None
    marker = Marker()
    marker.ns = OBJECT_MARKER_NS
    marker.id = int(marker_id)
    marker.type = Marker.CUBE
    marker.action = Marker.ADD
    marker.frame_locked = True
    marker.scale.x, marker.scale.y, marker.scale.z = (float(v) for v in obs.size)
    marker.color.r, marker.color.g, marker.color.b, marker.color.a = OBJECT_MARKER_RGBA
    if obs.publish_tf:
        marker.header.frame_id = obs.resolved_tf_frame
        marker.pose.orientation.w = 1.0
        return marker
    marker.header.frame_id = OBJECT_MARKER_FRAME
    marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = (
        float(v) for v in obs.position
    )
    qx, qy, qz, qw = Rotation.from_euler("xyz", [float(v) for v in obs.rotation_rpy]).as_quat()
    marker.pose.orientation.x, marker.pose.orientation.y = float(qx), float(qy)
    marker.pose.orientation.z, marker.pose.orientation.w = float(qz), float(qw)
    return marker


def spin_until(node, seconds, done):
    """Spin until ``done()``, or ``seconds`` of sim time pass (rclpy clock, not wall-clock)."""
    clock = node.get_clock()
    start = None
    while not done():
        rclpy.spin_once(node, timeout_sec=0.05)
        now = clock.now()
        if now.nanoseconds == 0:
            continue
        if start is None:
            start = now
        elif (now - start).nanoseconds * 1e-9 >= seconds:
            break
    return done()


class HumanSpawner:
    """Physics-enabled single-spawn obstacle manager for Gazebo (mesh + box)."""

    def __init__(self, node):
        self._node = node
        self._states = None
        node.create_subscription(ModelStates, "/gazebo/model_states", self._on_states, 1)
        self._spawn = node.create_client(SpawnModel, "/gazebo/spawn_sdf_model")
        self._delete = node.create_client(DeleteModel, "/gazebo/delete_model")
        # Transient local so an RViz opened mid-trial still gets the current markers.
        self._marker_pub = node.create_publisher(
            MarkerArray,
            OBJECT_MARKER_TOPIC,
            QoSProfile(
                depth=1,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            ),
        )
        self._object_markers = {}
        self._next_marker_id = 0

    def _on_states(self, msg):
        self._states = msg

    def _latest_states(self):
        self._states = None
        if not spin_until(self._node, WAIT_SIM_S, lambda: self._states is not None):
            raise RuntimeError("no /gazebo/model_states")
        return self._states

    def _call(self, client, request):
        if not client.wait_for_service(timeout_sec=5.0):
            raise RuntimeError(f"service {client.srv_name} unavailable")
        future = client.call_async(request)
        if not spin_until(self._node, WAIT_SIM_S, future.done):
            raise RuntimeError(f"{client.srv_name} timed out")
        return future.result()

    def spawn(self, scenario: Scenario, trial_id: str, phase=None):
        """Spawn all obstacles in ``scenario`` at a fixed ISS oscillation phase."""
        return self.spawn_obstacles(scenario.obstacles, trial_id, phase=phase)

    def spawn_obstacles(
        self,
        obstacles: Sequence[ObstacleSpec],
        trial_id: str,
        phase=None,
    ):
        """Spawn a list of ``ObstacleSpec`` (mesh and/or box) in Gazebo."""
        if not obstacles:
            return []

        has_mesh = any(o.type == "mesh" for o in obstacles)
        sim_models = None
        if has_mesh:
            from intball2_programs.spawn import sim_models as _sim_models

            sim_models = _sim_models

        clock = self._node.get_clock()
        if phase is not None:
            spin_until(self._node, 0.5, lambda: clock.now().nanoseconds > 0)
            target = iss_phase.next_time_at_phase(clock.now().nanoseconds * 1e-9, phase)
            spin_until(
                self._node,
                iss_phase.PERIOD_S + 5.0,
                lambda: clock.now().nanoseconds * 1e-9 >= target,
            )
        states = self._latest_states()
        spawn_time = clock.now().nanoseconds * 1e-9
        iss = states.pose[states.name.index(ISS_MODEL)]
        iss_twist = states.twist[states.name.index(ISS_MODEL)]
        if phase is not None:
            iss_phase.check_twist(spawn_time, iss_twist.angular.x)
        iss_position = [iss.position.x, iss.position.y, iss.position.z]
        iss_quat = [iss.orientation.x, iss.orientation.y, iss.orientation.z, iss.orientation.w]

        records = []
        used_names = set()
        try:
            for idx, obs in enumerate(obstacles):
                position, quat = world_spawn_pose(
                    iss_position, iss_quat, obs.position, obs.rotation_rpy
                )
                pose = Pose()
                pose.position.x, pose.position.y, pose.position.z = map(float, position)
                pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = map(
                    float, quat
                )

                if obs.type == "mesh":
                    assert obs.mesh is not None and sim_models is not None
                    model = os.path.splitext(os.path.basename(obs.mesh))[0]
                    name = f"{model}_{trial_id}"
                    if name in used_names:
                        name = f"{model}_{trial_id}_{idx}"
                    used_names.add(name)
                    xml = sim_models.build_sim_model_xml(
                        name, sim_models.SIM_MODELS[model], collision_enabled=True
                    )
                    rec = {
                        "type": "mesh",
                        "slot": obs.slot,
                        "name": name,
                        "model": model,
                    }
                elif obs.type == "object":
                    assert obs.model is not None and obs.size is not None
                    name = f"obj_{obs.model}_{trial_id}"
                    if name in used_names:
                        name = f"obj_{obs.model}_{trial_id}_{idx}"
                    used_names.add(name)
                    xml = object_model_xml(obs.model, name, obs.size, obs.collision)
                    rec = {
                        "type": "object",
                        "slot": obs.slot,
                        "name": name,
                        "model": obs.model,
                        "size": [float(v) for v in obs.size],
                        "collision": bool(obs.collision),
                    }
                else:
                    assert obs.size is not None
                    sx, sy, sz = obs.size
                    name = f"vbox_{sx:.3f}x{sy:.3f}x{sz:.3f}_{trial_id}_{idx}"
                    used_names.add(name)
                    xml = build_box_sdf(name, obs.size, mass=obs.mass)
                    rec = {
                        "type": "box",
                        "slot": obs.slot,
                        "name": name,
                        "size": [float(sx), float(sy), float(sz)],
                        "mass": float(obs.mass),
                    }

                result = self._call(
                    self._spawn,
                    SpawnModel.Request(
                        model_name=name,
                        model_xml=xml,
                        initial_pose=pose,
                        reference_frame="world",
                    ),
                )
                if not result.success:
                    raise RuntimeError(f"spawn {name} failed: {result.status_message}")

                rec.update(
                    {
                        "world_position": [float(v) for v in position],
                        "world_quat_xyzw": [float(v) for v in quat],
                        "iss_position": iss_position,
                        "iss_quat_xyzw": iss_quat,
                        "iss_linear_twist": [
                            iss_twist.linear.x,
                            iss_twist.linear.y,
                            iss_twist.linear.z,
                        ],
                        "iss_angular_twist": [
                            iss_twist.angular.x,
                            iss_twist.angular.y,
                            iss_twist.angular.z,
                        ],
                    }
                )
                records.append(rec)
                if obs.type == "object":
                    self._object_markers[name] = object_marker(obs, self._next_marker_id)
                    self._next_marker_id += 1
                    self._publish_object_markers()
        except BaseException:
            self.delete(records)
            raise

        for record in records:
            record["spawn_sim_time"] = spawn_time
            record["iss_phase_deg"] = iss_phase.phase_deg(spawn_time)
        return records

    def _publish_object_markers(self, removed=()):
        """Publish the live object markers plus DELETE for ``removed`` ones."""
        markers = list(self._object_markers.values())
        for marker in removed:
            marker.action = Marker.DELETE
            markers.append(marker)
        self._marker_pub.publish(MarkerArray(markers=markers))

    def delete(self, records):
        removed = [
            self._object_markers.pop(record["name"])
            for record in records
            if record["name"] in self._object_markers
        ]
        if removed:
            self._publish_object_markers(removed)
        for record in records:
            try:
                result = self._call(self._delete, DeleteModel.Request(model_name=record["name"]))
                if not result.success:
                    self._node.get_logger().warn(
                        f"delete {record['name']} failed: {result.status_message}"
                    )
            except Exception as exc:
                self._node.get_logger().warn(f"delete {record['name']} error: {exc!r}")
