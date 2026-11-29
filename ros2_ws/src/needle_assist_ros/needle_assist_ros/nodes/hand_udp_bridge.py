"""Relay validated UDP datagrams to /hand/frame."""

import socket

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from common.task_spec import ControlSpec, SceneSpec
from hand_tracker.messages import encode

from ..logic.scene import HandParser


class HandBridge(Node):
    def __init__(self, udp: socket.socket) -> None:
        super().__init__("hand_udp_bridge")
        self.udp = udp
        spec = SceneSpec()
        port = self.declare_parameter("udp_port", spec.udp_port).value
        udp.bind(("", port))
        udp.setblocking(False)
        self.publisher = self.create_publisher(String, "/hand/frame", spec.hand_queue_depth)
        self.parser = HandParser()
        self.create_timer(ControlSpec().dt, self.poll)

    def poll(self) -> None:
        """Drain a bounded batch so UDP traffic cannot starve the executor."""
        for _ in range(SceneSpec().hand_queue_depth):
            try:
                payload = self.udp.recv(65535)
            except BlockingIOError:
                break
            message = self.parser.parse(payload)
            if message is not None:
                self.publisher.publish(String(data=encode(message).decode()))


def main() -> None:
    """Run the UDP bridge until ROS shuts down."""
    rclpy.init()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
            rclpy.spin(HandBridge(udp))
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.try_shutdown()
