"""Launch the unified IntBall2 control node (``jaxa_control_node``).

Starts the single C++ JAXA-controller-backed control node:

    ros2 launch sobits_intball2_gnc control.launch.py
    ros2 launch sobits_intball2_gnc control.launch.py params_file:=/abs/path.yaml
    ros2 launch sobits_intball2_gnc control.launch.py override_params_file:=/abs/override.yaml

``gnc_params.yaml`` supplies the TF frames, timeouts and velocity-filter alpha;
``jaxa_control.yaml`` supplies the JAXA controller gains. JAXA's fsm allocates
the wrench, so JAXA ctl_only must stay in STAND_BY (Navigation OFF).
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _launch_setup(context, *args, **kwargs):
    params = [
        LaunchConfiguration("params_file").perform(context),
        LaunchConfiguration("jaxa_params_file").perform(context),
    ]
    override = LaunchConfiguration("override_params_file").perform(context).strip()
    if override:
        params.append(override)
    params.append({"use_sim_time": True})

    node = Node(
        package="sobits_intball2_gnc",
        executable="jaxa_control",
        name="jaxa_control_node",
        parameters=params,
        output="screen",
        emulate_tty=True,
    )
    return [node]


def generate_launch_description() -> LaunchDescription:
    config_dir = os.path.join(
        get_package_share_directory("sobits_intball2_gnc"), "config"
    )
    params_file_arg = DeclareLaunchArgument(
        "params_file",
        default_value=os.path.join(config_dir, "gnc_params.yaml"),
        description="Path to the ROS2 parameter file for the control node.",
    )
    jaxa_params_file_arg = DeclareLaunchArgument(
        "jaxa_params_file",
        default_value=os.path.join(config_dir, "jaxa_control.yaml"),
        description="JAXA controller parameters (copied from JAXA ctl_only/ctl.yaml).",
    )
    override_params_file_arg = DeclareLaunchArgument(
        "override_params_file",
        default_value="",
        description="Optional override YAML layered on top of params_file and jaxa_params_file.",
    )
    return LaunchDescription(
        [
            params_file_arg,
            jaxa_params_file_arg,
            override_params_file_arg,
            OpaqueFunction(function=_launch_setup),
        ]
    )
