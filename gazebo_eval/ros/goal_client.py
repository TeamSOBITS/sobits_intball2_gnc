"""Send the trial's goal as a named TF location and report whether the live action succeeded."""

from __future__ import annotations

from ib2_msgs.action import CtlCommand

from gazebo_eval.ros.tf_cache import current_pose
from sobits_intball2_gnc.guidance.ros.ctl_command_action_client import CtlCommandActionClient


def location_xyz(node, name):
    """(position, quat) of the named location frame in iss_body."""
    return current_pose(node, name)


def go_to(node, name, timeout_sim_s):
    """Return ``(reached, result_type)``."""
    pos, quat = location_xyz(node, name)
    result = CtlCommandActionClient(node).send_goal(pos, quat, result_timeout_sec=timeout_sim_s)
    if result is None:
        return False, None
    return result.type == CtlCommand.Result.TERMINATE_SUCCESS, int(result.type)
