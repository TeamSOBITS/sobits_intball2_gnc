"""Launch the IntBall2 guidance node with its ROS2 parameter file.

Loads ``config/gnc_params.yaml`` (installed to the package share directory) into
``guidance_node``, the same file ``control.launch.py`` gives
``control_node``, so both nodes read one set of shared physical constants
(``trajectory_controller.mass``, ``thrust_allocator.*``, ...). Started via
plain ``ros2 run`` the node silently fell back to its in-code defaults, which
had drifted from the yaml (e.g. mass 4.5 vs. 3.216).

    ros2 launch sobits_intball2_gnc guidance.launch.py
    ros2 launch sobits_intball2_gnc guidance.launch.py params_file:=/abs/path.yaml
    ros2 launch sobits_intball2_gnc guidance.launch.py override_params_file:=/abs/override.yaml
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _launch_setup(context, *args, **kwargs):
    params = [LaunchConfiguration("params_file").perform(context)]
    override = LaunchConfiguration("override_params_file").perform(context).strip()
    if override:
        params.append(override)
    params.append({"use_sim_time": True})

    guidance_node = Node(
        package="sobits_intball2_gnc",
        executable="guidance",
        # Must match the node name in code so the params file's `/**` (or a
        # named block) is applied to it.
        name="guidance_node",
        parameters=params,
        output="screen",
        emulate_tty=True,
    )
    return [guidance_node]


def generate_launch_description() -> LaunchDescription:
    default_params = os.path.join(
        get_package_share_directory("sobits_intball2_gnc"),
        "config",
        "gnc_params.yaml",
    )

    params_file_arg = DeclareLaunchArgument(
        "params_file",
        default_value=default_params,
        description="Path to the ROS2 parameter file for the guidance node.",
    )
    override_params_file_arg = DeclareLaunchArgument(
        "override_params_file",
        default_value="",
        description="Optional override YAML layered on top of params_file.",
    )

    return LaunchDescription(
        [params_file_arg, override_params_file_arg, OpaqueFunction(function=_launch_setup)]
    )
