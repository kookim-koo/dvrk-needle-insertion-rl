from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

from common.task_spec import SceneSpec


def generate_launch_description() -> LaunchDescription:
    """Launch the UDP bridge, scene publisher, and RViz."""
    package = "needle_assist_ros"
    defaults = {
        "liver_mesh": "",
        "imaging_profile": "us_fast",
        "udp_port": SceneSpec().udp_port,
        "shared": False,
    }
    arguments = [DeclareLaunchArgument(key, default_value=str(v)) for key, v in defaults.items()]
    values = {
        key: ParameterValue(LaunchConfiguration(key), value_type=type(v))
        for key, v in defaults.items()
    }
    rviz = PathJoinSubstitution(
        [FindPackageShare(package), "rviz", LaunchConfiguration("rviz_config")]
    )
    return LaunchDescription(
        [
            *arguments,
            DeclareLaunchArgument("rviz_config", default_value="scene.rviz"),
            Node(
                package=package,
                executable="hand_udp_bridge",
                parameters=[{"udp_port": values.pop("udp_port")}],
            ),
            Node(package=package, executable="tissue_scene", parameters=[values]),
            Node(package="rviz2", executable="rviz2", arguments=["-d", rviz]),
        ]
    )
