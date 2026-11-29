"""Simulated dVRK PSM with RViz on ROS 2 Humble (used by `scripts/run.sh dvrk`).

Each file name has its own path segment because Humble drops trailing slashes.
Start the PSM state publisher directly to avoid the upstream SUJ xacro path.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    arm = LaunchConfiguration("arm")
    generation = LaunchConfiguration("generation")
    system_json = PathJoinSubstitution(
        [
            FindPackageShare("dvrk_config"),
            "system",
            ["system-", arm, "_", generation, "_KIN_SIMULATED.json"],
        ]
    )
    rviz_config = PathJoinSubstitution(
        [FindPackageShare("dvrk_model"), "rviz", generation, [arm, ".rviz"]]
    )
    arm_xacro = PathJoinSubstitution(
        [FindPackageShare("dvrk_model"), "urdf", generation, [arm, ".urdf.xacro"]]
    )
    return LaunchDescription(
        [
            DeclareLaunchArgument("arm", default_value="PSM1"),
            DeclareLaunchArgument("generation", default_value="Classic"),
            Node(
                package="dvrk_robot",
                executable="dvrk_system",
                arguments=["-j", system_json],
                output="both",
            ),
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                namespace=arm,
                parameters=[
                    {
                        "robot_description": ParameterValue(
                            Command([FindExecutable(name="xacro"), ' "', arm_xacro, '"']),
                            value_type=str,
                        ),
                        # TODO(T-35): verify on Ubuntu
                        "publish_frequency": 50.0,
                    }
                ],
            ),
            # Publishes zeros until dVRK sends measured joints (before homing measured_js is
            # empty), so RViz shows the arm at once; merges the jaw joints as well.
            Node(
                package="joint_state_publisher",
                executable="joint_state_publisher",
                namespace=arm,
                parameters=[
                    {
                        # TODO(T-35): verify on Ubuntu: topic names relative to the arm.
                        "source_list": ["measured_js", "jaw/measured_js"],
                        "rate": 50,
                    }
                ],
            ),
            Node(
                package="rviz2",
                executable="rviz2",
                name="rviz2",
                arguments=["-d", rviz_config],
                output="both",
            ),
        ]
    )
