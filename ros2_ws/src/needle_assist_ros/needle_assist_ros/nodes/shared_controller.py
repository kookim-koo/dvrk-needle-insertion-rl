"""Connect shared control to the scene clock and PSM1 CRTK topics."""

import csv
import time
from collections import deque
from dataclasses import replace
from pathlib import Path

import rclpy
from geometry_msgs.msg import Point, PointStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, String, UInt64

from common.scenario import load_scenario
from common.task_spec import MotionSpec, PSMSpec, SceneSpec, TaskSpec

from ..logic.scene import HandParser
from ..logic.shared_control import JointMap, SharedControl, load_agent


class SharedController(Node):
    def __init__(self) -> None:
        super().__init__("shared_controller")

        def param(name: str, default: str | float) -> str | float:
            return self.declare_parameter(name, default).value

        profile = param("imaging_profile", "us_fast")
        spec = replace(TaskSpec(), motion=MotionSpec.imaging(profile))
        controller = param("controller", "onnx")
        policy = param("policy", "")
        scenario = load_scenario(param("scenario", "scenarios/liver_biopsy.yaml"))
        # TODO(T-16): Verify CRTK name/order/signs and tip offset on the Ubuntu PSM1 simulation.
        self.mapping = JointMap(
            param("joint_names", "").split(","), param("joint_signs", "").split(",")
        )
        psm = replace(
            PSMSpec(), tool_tip_offset_m=param("tool_tip_offset_m", PSMSpec().tool_tip_offset_m)
        )
        self.core = SharedControl(
            scenario, spec, load_agent(controller, policy, profile, spec), psm
        )
        self.csv_dir = Path(param("csv_dir", "outputs/shared_control"))
        self.controller, self.profile = controller, profile
        self.frames = deque(maxlen=SceneSpec().hand_queue_depth)
        self.parser = HandParser()
        self.joints = self.received_s = None
        self.written = False
        self.servo = self.create_publisher(JointState, "/PSM1/servo_jp", 1)
        self.phase = self.create_publisher(String, "/shared_control/phase", 1)
        self.fault = self.create_publisher(String, "/shared_control/fault", 1)
        self.error = self.create_publisher(Float64, "/shared_control/target_error_mm", 1)
        self.measured = self.create_publisher(PointStamped, "/shared_control/measured_tip", 1)
        self.commanded = self.create_publisher(PointStamped, "/shared_control/commanded_tip", 1)
        self.create_subscription(
            JointState, "/PSM1/measured_js", self.measure, qos_profile_sensor_data
        )
        self.create_subscription(String, "/hand/frame", self.hand, SceneSpec().hand_queue_depth)
        self.create_subscription(UInt64, "/tissue/step", self.tick, 1)

    def measure(self, message: JointState) -> None:
        """Cache named measurements in logical joint order (rad, m)."""
        try:
            self.joints = self.mapping.decode(message.name, message.position)
            self.received_s = time.monotonic()
        except ValueError as exc:
            self.joints = None
            self.fault.publish(String(data=str(exc)))
            self.get_logger().error(str(exc), throttle_duration_sec=1.0)

    def hand(self, message: String) -> None:
        """Queue a validated hand frame."""
        frame = self.parser.parse(message.data.encode())
        if frame is not None:
            self.frames.append(frame)

    def tick(self, message: UInt64) -> None:
        """Send one safety-filtered command and publish telemetry in rcm."""
        if (
            self.joints is None
            or time.monotonic() - self.received_s > self.core.proc.spec.feedback_timeout_s
        ):
            self.frames.clear()
            reason = "Waiting for fresh PSM1 joint measurements"
            self.fault.publish(String(data=reason))
            if self.received_s is not None and self.core.finished_s is None:
                self.core.stop(reason, message.data)
                self.phase.publish(String(data="FAULT"))
                if self.core.finished_s is not None:
                    self.write_summary()
            return
        sample = self.core.tick(message.data, self.joints, self.frames)
        self.frames.clear()
        stamp = self.get_clock().now().to_msg()
        self.phase.publish(String(data=sample.phase))
        self.error.publish(Float64(data=sample.target_error_mm))
        for publisher, tip_rcm in (
            (self.measured, sample.measured_rcm),
            (self.commanded, sample.commanded_rcm),
        ):
            if tip_rcm is not None:
                point = PointStamped(
                    point=Point(**dict(zip("xyz", map(float, tip_rcm), strict=True)))
                )
                point.header.frame_id, point.header.stamp = "rcm", stamp
                publisher.publish(point)
        if sample.joints is not None:
            names, positions = self.mapping.encode(sample.joints)
            command = JointState(name=names, position=positions)
            command.header.stamp = stamp
            self.servo.publish(command)
        if self.core.fault:
            self.fault.publish(String(data=self.core.fault))
            self.get_logger().error(self.core.fault, throttle_duration_sec=1.0)
        if self.core.finished_s is not None:
            self.write_summary()

    def write_summary(self) -> None:
        """Write one CSV row for the accepted procedure."""
        selection = self.core.proc.selection
        if self.written or not selection or not selection.accepted:
            return
        self.csv_dir.mkdir(parents=True, exist_ok=True)
        row = dict(controller=self.controller, imaging=self.profile, **self.core.summary())
        with (self.csv_dir / f"procedure_{time.time_ns()}.csv").open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=row.keys())
            writer.writeheader()
            writer.writerow(row)
        self.written = True


def main() -> None:
    """Run the ROS adapter and flush metrics on shutdown."""
    rclpy.init()
    node = None
    try:
        node = SharedController()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.write_summary()
            node.destroy_node()
        rclpy.try_shutdown()
