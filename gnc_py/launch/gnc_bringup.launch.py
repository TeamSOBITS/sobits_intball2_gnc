"""GNC bring-up launch: the unified control node plus everything needed to
observe/debug the GNC stack.

Starts ``jaxa_control_node`` via ``control.launch.py`` (unless
``use_control:=false``), the ISS and ib2 models (``robot_state_publisher`` for
each, so the ISS TF frames -- ``iss_body``, ``dock_body``, etc. -- and the ib2
mesh render), and unless disabled, RViz with a GNC-specific config.

    ros2 launch sobits_intball2_gnc gnc_bringup.launch.py
    ros2 launch sobits_intball2_gnc gnc_bringup.launch.py use_rviz:=false
    ros2 launch sobits_intball2_gnc gnc_bringup.launch.py use_control:=false
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

CONTROL_LAUNCH_FILES = {"jaxa": "control.launch.py"}


def _control_launch(context):
    controller = LaunchConfiguration("controller").perform(context)
    if controller not in CONTROL_LAUNCH_FILES:
        raise ValueError("controller:=%r: expected one of %s"
                         % (controller, ", ".join(sorted(CONTROL_LAUNCH_FILES))))
    return [IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory("sobits_intball2_gnc"), "launch",
            CONTROL_LAUNCH_FILES[controller])),
        launch_arguments={
            "params_file": LaunchConfiguration("params_file"),
            "override_params_file": LaunchConfiguration("override_params_file"),
        }.items(),
        condition=IfCondition(LaunchConfiguration("use_control")),
    )]


def generate_launch_description() -> LaunchDescription:
    use_rviz_arg = DeclareLaunchArgument(
        "use_rviz",
        default_value="true",
        description="Whether to start RViz alongside the ISS model.",
    )
    use_control_arg = DeclareLaunchArgument(
        "use_control",
        default_value="true",
        description="Whether to start the control node.",
    )
    controller_arg = DeclareLaunchArgument(
        "controller",
        default_value="jaxa",
        description="Control node: jaxa (control.launch.py).",
    )
    params_file_arg = DeclareLaunchArgument(
        "params_file",
        default_value=os.path.join(
            get_package_share_directory("sobits_intball2_gnc"), "config", "gnc_params.yaml"
        ),
        description="Path to the ROS2 parameter file for the control node.",
    )
    override_params_file_arg = DeclareLaunchArgument(
        "override_params_file",
        default_value="",
        description="Optional override YAML layered on top of params_file and jaxa_params_file.",
    )
    use_octomap_marker_arg = DeclareLaunchArgument(
        "use_octomap_marker",
        default_value="false",
        description="Launch octomap_marker_publisher for RViz visualization",
    )

    urdf_path = os.path.join(
        get_package_share_directory("intball2_programs"), "urdf", "iss.urdf"
    )
    with open(urdf_path, "r") as infp:
        robot_desc = infp.read()

    ib2_urdf_path = os.path.join(
        get_package_share_directory("intball2_programs"), "urdf", "ib2.urdf"
    )
    with open(ib2_urdf_path, "r") as infp:
        ib2_robot_desc = infp.read()

    rviz_config_path = os.path.join(
        get_package_share_directory("sobits_intball2_gnc"),
        "rviz",
        "gnc.rviz",
    )

    iss_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="iss_state_publisher",
        output="screen",
        parameters=[{"robot_description": robot_desc, "publish_frequency": 50.0}],
    )

    ib2_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="ib2_state_publisher",
        output="screen",
        parameters=[{"robot_description": ib2_robot_desc, "publish_frequency": 50.0}],
        remappings=[("robot_description", "ib2_description")],
    )

    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="gnc_rviz",
        arguments=["-d", rviz_config_path],
        output="screen",
        condition=IfCondition(LaunchConfiguration("use_rviz")),
    )

    location_broadcaster_node = Node(
        package="sobits_intball2_gnc",
        executable="location_broadcaster",
        name="location_broadcaster",
        output="screen",
        parameters=[{"use_sim_time": True}],
    )

    octomap_marker_node = Node(
        package="sobits_intball2_gnc",
        executable="octomap_marker_publisher",
        name="octomap_marker_publisher",
        output="screen",
        parameters=[{"use_sim_time": True}],
        condition=IfCondition(LaunchConfiguration("use_octomap_marker")),
    )

    return LaunchDescription(
        [
            use_rviz_arg,
            use_control_arg,
            controller_arg,
            params_file_arg,
            override_params_file_arg,
            use_octomap_marker_arg,
            OpaqueFunction(function=_control_launch),
            iss_state_publisher,
            ib2_state_publisher,
            rviz_node,
            location_broadcaster_node,
            octomap_marker_node,
        ]
    )
