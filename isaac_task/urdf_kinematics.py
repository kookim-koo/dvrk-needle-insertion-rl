"""NumPy forward kinematics for flattened URDF trees."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def _rotation(axis: Array, angle_rad: float) -> Array:
    x, y, z = axis
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle_rad) * cross + (1 - np.cos(angle_rad)) * (cross @ cross)


@dataclass(frozen=True)
class Joint:
    """URDF joint with child-to-parent origin and local axis. Limits use URDF SI units."""

    name: str
    kind: str
    parent: str
    child: str
    origin: Array
    axis: Array
    limits: dict[str, float]
    mimic: tuple[str, float, float] | None


def _read_joint(node: ET.Element) -> Joint:
    name, kind = node.attrib["name"], node.attrib["type"]
    if kind not in {"fixed", "revolute", "continuous", "prismatic"}:
        raise ValueError(f"Unsupported joint type {kind!r} for {name!r}")
    origin = np.eye(4)
    origin_node = node.find("origin")
    if origin_node is not None:
        origin[:3, 3] = np.array(origin_node.get("xyz", "0 0 0").split(), dtype=float)
        roll, pitch, yaw = map(float, origin_node.get("rpy", "0 0 0").split())
        x, y, z = np.eye(3)
        origin[:3, :3] = _rotation(z, yaw) @ _rotation(y, pitch) @ _rotation(x, roll)
    axis_node = node.find("axis")
    axis = np.array(("1 0 0" if axis_node is None else axis_node.attrib["xyz"]).split(), float)
    norm = np.linalg.norm(axis)
    if axis.shape != (3,) or not np.isfinite(norm) or norm == 0:
        raise ValueError(f"Invalid axis for joint {name!r}")
    limit = node.find("limit")
    limits = {} if limit is None else {key: float(value) for key, value in limit.attrib.items()}
    mimic_node = node.find("mimic")
    mimic = None
    if mimic_node is not None:
        mimic = (
            mimic_node.attrib["joint"],
            float(mimic_node.get("multiplier", "1")),
            float(mimic_node.get("offset", "0")),
        )
    return Joint(
        name,
        kind,
        node.find("parent").attrib["link"],
        node.find("child").attrib["link"],
        origin,
        axis / norm,
        limits,
        mimic,
    )


class URDFKinematics:
    """A flattened URDF with one base (root) link."""

    def __init__(self, path: str | Path) -> None:
        robot = ET.parse(path).getroot()
        self.links = {node.attrib["name"] for node in robot.findall("link")}
        joints = [_read_joint(node) for node in robot.findall("joint")]
        self.joints = {joint.name: joint for joint in joints}
        self._by_child = {joint.child: joint for joint in joints}
        roots = self.links - self._by_child.keys()
        if (
            len(roots) != 1
            or len(self.joints) != len(joints)
            or len(self._by_child) != len(joints)
            or any({joint.parent, joint.child} - self.links for joint in joints)
        ):
            raise ValueError("URDF must have a single root and unique joints with valid links")
        self.root_link = roots.pop()
        self.actuated_joints = tuple(
            joint.name for joint in joints if joint.kind != "fixed" and joint.mimic is None
        )

    def chain(self, link: str) -> tuple[Joint, ...]:
        """Return joints from the base link to the named link."""
        if link not in self.links:
            raise ValueError(f"Unknown URDF link {link!r}")
        joints = []
        visited = set()
        while link != self.root_link:
            if link in visited:
                raise ValueError(f"URDF link cycle at {link!r}")
            visited.add(link)
            joint = self._by_child[link]
            joints.append(joint)
            link = joint.parent
        return tuple(reversed(joints))

    def forward_kinematics(self, link: str, values: Mapping[str, float]) -> Array:
        """Return a 4x4 link-to-base transform. Joint values are rad or m and default to zero."""

        def value(joint: Joint, visited: frozenset[str] = frozenset()) -> float:
            if joint.name in visited:
                raise ValueError(f"URDF mimic cycle at joint {joint.name!r}")
            if joint.mimic is None:
                return values.get(joint.name, 0.0)
            master, multiplier, offset = joint.mimic
            if master not in self.joints:
                raise ValueError(f"Unknown URDF mimic master {master!r} for {joint.name!r}")
            return multiplier * value(self.joints[master], visited | {joint.name}) + offset

        transform = np.eye(4)
        for joint in self.chain(link):
            motion = np.eye(4)
            if joint.kind == "prismatic":
                motion[:3, 3] = joint.axis * value(joint)
            elif joint.kind != "fixed":
                motion[:3, :3] = _rotation(joint.axis, value(joint))
            transform = transform @ joint.origin @ motion
        return transform
