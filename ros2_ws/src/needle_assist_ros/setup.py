from setuptools import find_namespace_packages, setup

name = "needle_assist_ros"
setup(
    name=name,
    version="0.1.0",
    packages=find_namespace_packages(include=[name, f"{name}.*"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{name}"]),
        (f"share/{name}", ["package.xml"]),
        (f"share/{name}/launch", ["launch/scene.launch.py", "launch/demo.launch.py"]),
        (f"share/{name}/rviz", ["rviz/scene.rviz", "rviz/demo.rviz"]),
    ],
    entry_points={
        "console_scripts": [
            f"{node} = {name}.nodes.{node}:main"
            for node in ("hand_udp_bridge", "tissue_scene", "shared_controller")
        ]
    },
)
