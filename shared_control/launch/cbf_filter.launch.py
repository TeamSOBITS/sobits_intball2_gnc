"""Launch the CBF filter (shared control). Start the Joy-Con side with shared_control:=false:

    ros2 launch sobits_intball2_teleop joycon.launch.py shared_control:=false
    ros2 launch sobits_intball2_shared_control cbf_filter.launch.py log_csv:=/tmp/cbf.csv
    ros2 launch sobits_intball2_shared_control cbf_filter.launch.py enabled:=false   # plain teleop

An argument left empty keeps the value of the parameter file.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

PKG = "sobits_intball2_shared_control"
FLOATS = ("alpha", "robot_radius", "margin", "lag_time")


def _node(context):
    def value(name):
        return LaunchConfiguration(name).perform(context)

    override = {k: float(value(k)) for k in FLOATS if value(k)}
    if value("enabled"):
        if value("enabled").lower() not in ("true", "false"):
            raise ValueError("enabled must be true or false")
        override["enabled"] = value("enabled").lower() == "true"
    if value("log_csv"):
        override["log_csv"] = value("log_csv")
    return [Node(package=PKG, executable="cbf_filter", name="cbf_filter_node", output="screen",
                 parameters=[value("params_file"), override])]


def generate_launch_description() -> LaunchDescription:
    default = os.path.join(get_package_share_directory(PKG), "config", "cbf_filter_params.yaml")
    return LaunchDescription(
        [DeclareLaunchArgument("params_file", default_value=default)]
        + [DeclareLaunchArgument(n, default_value="") for n in (*FLOATS, "enabled", "log_csv")]
        + [OpaqueFunction(function=_node)])
