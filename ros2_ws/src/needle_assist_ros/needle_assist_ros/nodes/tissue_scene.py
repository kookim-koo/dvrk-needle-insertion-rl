"""Publish tissue transforms and RViz markers."""

from pathlib import Path

import rclpy
from geometry_msgs.msg import Point, Quaternion, TransformStamped
from rclpy.node import Node
from std_msgs.msg import String, UInt64
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

from common.scenario import load_scenario
from common.task_spec import MotionSpec, SceneSpec

from ..logic.liver import place_liver, read_stl
from ..logic.scene import ESTIMATED, TRUE, HandParser, Scene


class TissueScene(Node):
    def __init__(self) -> None:
        super().__init__("tissue_scene")
        mesh = self.declare_parameter("liver_mesh", "").value
        profile = self.declare_parameter("imaging_profile", "us_fast").value
        scenario = self.declare_parameter("scenario", "scenarios/liver_biopsy.yaml").value
        path = Path(mesh).resolve() if mesh else None
        self.scene = Scene(
            load_scenario(scenario),
            MotionSpec.imaging(profile),
            mesh_uri=path.as_uri() if path else "",
            mesh_to_tissue=place_liver(read_stl(path)) if path else None,
        )
        self.broadcaster = TransformBroadcaster(self)
        self.publisher = self.create_publisher(MarkerArray, "/tissue/markers", 1)
        self.ticks = self.create_publisher(UInt64, "/tissue/step", 1)
        self.parser = HandParser()
        self.shared = self.declare_parameter("shared", False).value
        self.create_subscription(String, "/hand/frame", self.hand, SceneSpec().hand_queue_depth)
        self.create_timer(self.scene.dt, self.publish)
        self.previous: set[str] = set()

    def hand(self, message: String) -> None:
        """Forward a valid hand frame to the scene."""
        frame = self.parser.parse(message.data.encode())
        if frame is not None:
            if not self.shared or not (
                self.scene.procedure.selection and self.scene.procedure.selection.accepted
            ):
                self.scene.hand(frame)

    def publish(self) -> None:
        """Publish matching TF and marker timestamps and delete expired markers."""
        self.scene.advance()
        self.ticks.publish(UInt64(data=self.scene.step))
        stamp = self.get_clock().now().to_msg()
        transforms = []
        for frame, origin_rcm in (
            (TRUE, self.scene.true_rcm),
            (ESTIMATED, self.scene.estimated_rcm),
        ):
            tf = TransformStamped(child_frame_id=frame)
            tf.header.frame_id, tf.header.stamp = "rcm", stamp
            tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = (
                map(float, origin_rcm)
            )
            tf.transform.rotation.w = 1.0
            transforms.append(tf)
        self.broadcaster.sendTransform(transforms)

        messages = []
        for item in self.scene.markers():
            marker = Marker(ns=item.name, type=getattr(Marker, item.kind), frame_locked=True)
            marker.header.frame_id, marker.header.stamp = item.frame, stamp
            x, y, z = map(float, item.position)
            marker.pose.position = Point(x=x, y=y, z=z)
            x, y, z, w = item.quaternion
            marker.pose.orientation = Quaternion(x=x, y=y, z=z, w=w)
            marker.scale.x, marker.scale.y, marker.scale.z = map(float, item.scale)
            marker.color.r, marker.color.g, marker.color.b, marker.color.a = item.rgba
            marker.points = [Point(x=float(x), y=float(y), z=float(z)) for x, y, z in item.points]
            marker.mesh_resource = item.mesh_uri
            marker.mesh_use_embedded_materials = False
            messages.append(marker)
        current = {marker.ns for marker in messages}
        for name in sorted(self.previous - current):
            marker = Marker(ns=name, action=Marker.DELETE)
            marker.header.frame_id, marker.header.stamp = "rcm", stamp
            messages.append(marker)
        self.publisher.publish(MarkerArray(markers=messages))
        self.previous = current


def main() -> None:
    """Run the tissue scene until ROS shuts down."""
    rclpy.init()
    try:
        rclpy.spin(TissueScene())
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.try_shutdown()
