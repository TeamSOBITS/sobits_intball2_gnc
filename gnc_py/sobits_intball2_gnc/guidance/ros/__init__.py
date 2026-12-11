"""ROS I/O wrappers for the guidance node (lazy imports to avoid optional msg deps)."""
from importlib import import_module

_EXPORTS = {
    "CheckpointPublisher": "sobits_intball2_gnc.guidance.ros.checkpoint_publisher",
    "CtlCommandActionServer": "sobits_intball2_gnc.guidance.ros.ctl_command_action_server",
    "CtlCommandActionClient": "sobits_intball2_gnc.guidance.ros.ctl_command_action_client",
    "DirectForcePublisher": "sobits_intball2_gnc.guidance.ros.direct_force_publisher",
    "LookAtMarkerPublisher": "sobits_intball2_gnc.guidance.ros.look_at_marker_publisher",
    "MultiDOFJointTrajectoryPublisher": "sobits_intball2_gnc.guidance.ros.multi_dof_joint_trajectory_publisher",
    "PathPublisher": "sobits_intball2_gnc.guidance.ros.path_publisher",
    "SfcMarkerPublisher": "sobits_intball2_gnc.guidance.ros.sfc_marker_publisher",
    "SpeedPathPublisher": "sobits_intball2_gnc.guidance.ros.speed_path_publisher",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(module_name), name)
