"""Launch the simulated PSM1 and the live webcam procedure."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

from common.task_spec import PSMSpec, SceneSpec


def generate_launch_description() -> LaunchDescription:
    """Start the T-15 scene, PSM1 simulation, and shared controller."""
    package = "needle_assist_ros"
    scene = PathJoinSubstitution([FindPackageShare(package), "launch", "scene.launch.py"])
    xacro = PathJoinSubstitution(
        [FindPackageShare("dvrk_model"), "urdf", "Classic", "PSM1.urdf.xacro"]
    )
    defaults = dict(
        liver_mesh="",
        udp_port=SceneSpec().udp_port,
        policy="outputs/ppo_tcn_us_fast_seed0.onnx",
        imaging_profile="us_fast",
        csv_dir="outputs/shared_control",
        tool_tip_offset_m=PSMSpec().tool_tip_offset_m,
        dvrk_package="dvrk_robot",
        dvrk_executable="dvrk_system",
    )
    parameters = {
        name: ParameterValue(LaunchConfiguration(name), value_type=str)
        for name in (
            "controller",
            "policy",
            "imaging_profile",
            "joint_names",
            "joint_signs",
            "csv_dir",
        )
    }
    parameters["tool_tip_offset_m"] = ParameterValue(
        LaunchConfiguration("tool_tip_offset_m"), value_type=float
    )
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "controller", default_value="onnx", choices=["onnx", "pid_kalman", "follow"]
            ),
            *(
                DeclareLaunchArgument(name, default_value=str(value))
                for name, value in defaults.items()
            ),
            *(
                DeclareLaunchArgument(name)
                for name in ("console_json", "joint_names", "joint_signs", "rcm_parent")
            ),
            # TODO(T-16): Verify the console package, executable and -j flag on Ubuntu dVRK 2.4.
            Node(
                package=LaunchConfiguration("dvrk_package"),
                executable=LaunchConfiguration("dvrk_executable"),
                arguments=["-j", LaunchConfiguration("console_json")],
                output="screen",
            ),
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                namespace="PSM1",
                parameters=[
                    {
                        "robot_description": ParameterValue(
                            Command([FindExecutable(name="xacro"), ' "', xacro, '"']),
                            value_type=str,
                        )
                    }
                ],
            ),
            Node(
                package="joint_state_publisher",
                executable="joint_state_publisher",
                namespace="PSM1",
                parameters=[{"source_list": ["measured_js", "jaw/measured_js"]}],
            ),
            # TODO(T-16): Verify the identity RCM-to-model transform and root frame on Ubuntu.
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                arguments=[
                    "--frame-id",
                    LaunchConfiguration("rcm_parent"),
                    "--child-frame-id",
                    "rcm",
                ],
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(scene),
                launch_arguments={
                    "rviz_config": "demo.rviz",
                    "shared": "true",
                    "liver_mesh": LaunchConfiguration("liver_mesh"),
                    "udp_port": LaunchConfiguration("udp_port"),
                    "imaging_profile": LaunchConfiguration("imaging_profile"),
                }.items(),
            ),
            Node(
                package=package,
                executable="shared_controller",
                parameters=[parameters],
                output="screen",
            ),
        ]
    )
