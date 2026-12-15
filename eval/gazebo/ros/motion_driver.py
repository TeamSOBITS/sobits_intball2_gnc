"""Runtime Gazebo driver for dynamic obstacle motion and ``iss_body`` TF broadcasting.

Supports:
- ``motion.mode == "physics"``: one-shot initial world velocity impulse via
  ``/gazebo/set_model_state`` when the trigger fires, using the exact rotating-ISS
  velocity transform ``v_world = R_iss @ v_iss + v_iss_linear + omega_iss x (p_obs - p_iss)``.
- ``motion.mode == "kinematic"``: 20 Hz ``/gazebo/set_model_state`` trajectory updates
  after the trigger fires.
- ``publish_tf == True``: 20 Hz ``iss_body -> <tf_frame>`` transform broadcast from
  ``/gazebo/model_states`` stamped with simulation time.

Always call :meth:`ObstacleMotionDriver.stop` inside a ``finally`` block so timers,
subscriptions, and trigger states never leak across trials.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from eval.gazebo.core.spawn_pose import world_spawn_pose
from eval.headless.core.motion import (
    MotionController,
    iss_body_pose_from_world,
    world_velocity_from_iss_body,
)
from eval.headless.core.scenarios import ObstacleSpec, find_tf_frame_collisions

DEFAULT_UPDATE_HZ = 20.0
ISS_MODEL = "iss"
IB2_MODEL = "ib2"


@dataclass
class _DrivenObstacle:
    model_name: str
    spec: ObstacleSpec
    controller: Optional[MotionController]


class ObstacleMotionDriver:
    """Drives dynamic obstacles and obstacle TF frames for a single Gazebo trial."""

    def __init__(
        self,
        node: Any,
        spawned_records: Sequence[Dict[str, Any]],
        obstacle_specs: Sequence[ObstacleSpec],
        *,
        update_hz: float = DEFAULT_UPDATE_HZ,
        set_state_client: Any = None,
        tf_broadcaster: Any = None,
    ) -> None:
        self._node = node
        self._update_hz = float(update_hz)
        self._stopped = False
        self._departure_sim_time_s: Optional[float] = None
        self._latest_states: Any = None
        self._timer: Any = None
        self._states_sub: Any = None
        self._set_state_client: Any = set_state_client
        self._broadcaster: Any = tf_broadcaster
        self._entries: List[_DrivenObstacle] = []

        collisions = find_tf_frame_collisions(obstacle_specs)
        if collisions:
            detail = "; ".join(f"{slot}: {msg}" for slot, msg in collisions.items())
            raise ValueError(f"TF frame collision(s) in obstacle_specs: {detail}")

        # Match spawned records to ObstacleSpec by order (1:1 with spawner.spawn_obstacles)
        for rec, spec in zip(spawned_records, obstacle_specs):
            ctrl = MotionController(spec.position, spec.motion) if spec.motion is not None else None
            if ctrl is not None or spec.publish_tf:
                self._entries.append(
                    _DrivenObstacle(model_name=str(rec["name"]), spec=spec, controller=ctrl)
                )

        if not self._entries:
            return

        has_motion = any(e.controller is not None for e in self._entries)
        has_tf = any(e.spec.publish_tf for e in self._entries)

        from gazebo_msgs.msg import ModelStates
        from rclpy.qos import qos_profile_sensor_data

        self._states_sub = node.create_subscription(
            ModelStates, "/gazebo/model_states", self._on_states, qos_profile_sensor_data
        )
        if has_motion and self._set_state_client is None:
            from gazebo_msgs.srv import SetModelState

            self._set_state_client = node.create_client(SetModelState, "/gazebo/set_model_state")
        if has_tf and self._broadcaster is None:
            import tf2_ros

            self._broadcaster = tf2_ros.TransformBroadcaster(node)

        period = 1.0 / max(self._update_hz, 1.0)
        self._timer = node.create_timer(period, self.step)

    @property
    def active(self) -> bool:
        return bool(self._entries) and not self._stopped

    def mark_departure(self, sim_time_s: float) -> None:
        """Record the simulation timestamp when the vehicle departs for the goal."""
        self._departure_sim_time_s = float(sim_time_s)

    def _on_states(self, msg: Any) -> None:
        if not self._stopped:
            self._latest_states = msg

    def _extract_model_pose_twist(self, states: Any, model_name: str):
        try:
            idx = list(states.name).index(model_name)
        except ValueError:
            return None
        pose = states.pose[idx]
        twist = states.twist[idx]
        pos = np.array([pose.position.x, pose.position.y, pose.position.z], dtype=np.float64)
        quat = np.array(
            [pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w],
            dtype=np.float64,
        )
        lin = np.array([twist.linear.x, twist.linear.y, twist.linear.z], dtype=np.float64)
        ang = np.array([twist.angular.x, twist.angular.y, twist.angular.z], dtype=np.float64)
        return pos, quat, lin, ang

    def _send_model_state(
        self,
        model_name: str,
        world_pos: np.ndarray,
        world_quat: np.ndarray,
        world_lin_vel: np.ndarray,
    ) -> None:
        if self._set_state_client is None:
            return
        from gazebo_msgs.msg import ModelState
        from gazebo_msgs.srv import SetModelState

        req = SetModelState.Request()
        st = ModelState()
        st.model_name = model_name
        st.reference_frame = "world"
        st.pose.position.x, st.pose.position.y, st.pose.position.z = map(float, world_pos)
        (
            st.pose.orientation.x,
            st.pose.orientation.y,
            st.pose.orientation.z,
            st.pose.orientation.w,
        ) = map(float, world_quat)
        st.twist.linear.x, st.twist.linear.y, st.twist.linear.z = map(float, world_lin_vel)
        req.model_state = st
        self._set_state_client.call_async(req)

    def _broadcast_tf(
        self,
        child_frame: str,
        pos_iss: np.ndarray,
        quat_iss: np.ndarray,
        stamp_msg: Any,
    ) -> None:
        if self._broadcaster is None:
            return
        from geometry_msgs.msg import TransformStamped

        tf_msg = TransformStamped()
        tf_msg.header.stamp = stamp_msg
        tf_msg.header.frame_id = "iss_body"
        tf_msg.child_frame_id = child_frame
        tf_msg.transform.translation.x, tf_msg.transform.translation.y, tf_msg.transform.translation.z = (
            map(float, pos_iss)
        )
        (
            tf_msg.transform.rotation.x,
            tf_msg.transform.rotation.y,
            tf_msg.transform.rotation.z,
            tf_msg.transform.rotation.w,
        ) = map(float, quat_iss)
        self._broadcaster.sendTransform(tf_msg)

    def step(self) -> None:
        """Single 20 Hz tick: publish obstacle TFs and advance triggered obstacle motions."""
        if self._stopped or not self._entries or self._latest_states is None:
            return

        states = self._latest_states
        iss_data = self._extract_model_pose_twist(states, ISS_MODEL)
        if iss_data is None:
            return
        p_iss, q_iss, v_iss_lin, omega_iss = iss_data

        now_ros = self._node.get_clock().now()
        now_s = now_ros.nanoseconds * 1e-9
        stamp_msg = now_ros.to_msg()

        robot_pos_iss: Optional[np.ndarray] = None
        ib2_data = self._extract_model_pose_twist(states, IB2_MODEL)
        if ib2_data is not None:
            robot_pos_iss, _ = iss_body_pose_from_world(p_iss, q_iss, ib2_data[0], ib2_data[1])

        for entry in self._entries:
            obs_data = self._extract_model_pose_twist(states, entry.model_name)

            # 1. Broadcast iss_body -> <tf_frame> at 20 Hz with sim-time stamp
            if entry.spec.publish_tf and obs_data is not None:
                pos_rel, quat_rel = iss_body_pose_from_world(
                    p_iss, q_iss, obs_data[0], obs_data[1]
                )
                self._broadcast_tf(entry.spec.resolved_tf_frame, pos_rel, quat_rel, stamp_msg)

            # 2. Drive physics / kinematic motion after departure
            if entry.controller is None or self._departure_sim_time_s is None:
                continue

            elapsed = max(0.0, now_s - self._departure_sim_time_s)
            motion = entry.spec.motion
            assert motion is not None

            if motion.mode == "physics":
                if not entry.controller.physics_impulse_sent and entry.controller.check_trigger(
                    elapsed, robot_pos_iss=robot_pos_iss
                ):
                    if obs_data is None or motion.velocity is None:
                        continue
                    p_obs_world, q_obs_world, _, _ = obs_data
                    v_world = world_velocity_from_iss_body(
                        q_iss, p_iss, v_iss_lin, omega_iss, p_obs_world, motion.velocity
                    )
                    self._send_model_state(entry.model_name, p_obs_world, q_obs_world, v_world)
                    entry.controller.physics_impulse_sent = True
            elif motion.mode == "kinematic":
                pos_iss, vel_iss, triggered = entry.controller.evaluate(
                    elapsed, robot_pos_iss=robot_pos_iss
                )
                if triggered:
                    p_obs_world, q_obs_world = world_spawn_pose(
                        p_iss, q_iss, pos_iss, entry.spec.rotation_rpy
                    )
                    v_world = world_velocity_from_iss_body(
                        q_iss, p_iss, v_iss_lin, omega_iss, p_obs_world, vel_iss
                    )
                    self._send_model_state(entry.model_name, p_obs_world, q_obs_world, v_world)

    def stop(self) -> None:
        """Idempotently stop timers, destroy ROS handles, and reset all motion states."""
        self._stopped = True
        if self._timer is not None:
            try:
                self._timer.cancel()
            except Exception:
                pass
            try:
                self._node.destroy_timer(self._timer)
            except Exception:
                pass
            self._timer = None

        if self._states_sub is not None:
            try:
                self._node.destroy_subscription(self._states_sub)
            except Exception:
                pass
            self._states_sub = None

        if self._set_state_client is not None:
            try:
                self._node.destroy_client(self._set_state_client)
            except Exception:
                pass
            self._set_state_client = None

        self._broadcaster = None
        self._latest_states = None
        self._departure_sim_time_s = None
        for entry in self._entries:
            if entry.controller is not None:
                entry.controller.reset()
        self._entries.clear()
