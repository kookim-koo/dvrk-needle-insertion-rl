"""ROS-independent webcam scene state and marker geometry."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from numpy.typing import NDArray

from common.scenario import Scenario
from common.task_spec import ControlSpec, MotionSpec, SceneSpec
from hand_tracker.messages import decode

from .incision import guide_circles, select_incision
from .liver import STL_M_TO_MM, rotation_quaternion
from .motion import DelayedNoisyObserver, RespiratoryMotion
from .procedure import Procedure, State

_DEFAULT_SPEC = SceneSpec()
TRUE, ESTIMATED = "tissue_true", "tissue_estimated"


@dataclass
class HandParser:
    invalid: int = 0

    def parse(self, payload: bytes) -> dict | None:
        """Decode a hand datagram and count invalid payloads."""
        try:
            message = decode(payload)
            # Reject JSON integers too large for scene arithmetic.
            float(message["timestamp"])
            if message["index_tip"] is not None:
                tuple(map(float, message["index_tip"]))
            return message
        except (ValueError, OverflowError, RecursionError):
            self.invalid += 1
            return None


@dataclass(frozen=True)
class Marker:
    """Position and points in frame, in meters. Orientation is an (x, y, z, w) quaternion."""

    name: str
    frame: str
    kind: str
    rgba: tuple[float, ...]
    scale: tuple[float, ...]
    position: tuple[float, ...] = (0, 0, 0)
    points: tuple[tuple[float, ...], ...] = ()
    mesh_uri: str = ""
    quaternion: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)


class Scene:
    """Run the visual procedure with a stationary placeholder tip in rcm."""

    dt = ControlSpec().dt

    def __init__(
        self,
        scenario: Scenario,
        motion: MotionSpec,
        spec: SceneSpec = _DEFAULT_SPEC,
        mesh_uri: str = "",
        mesh_to_tissue: NDArray | None = None,
    ) -> None:
        self.scenario, self.spec = scenario, spec
        self.mesh_uri, self.mesh_to_tissue = mesh_uri, mesh_to_tissue
        rng = np.random.default_rng(spec.seed)
        self.motion = RespiratoryMotion(motion, rng)
        self.observer = DelayedNoisyObserver(motion, 3, rng, self.dt)
        self.procedure = Procedure(scenario)
        self.step = 0
        self.true_rcm = self.estimated_rcm = np.asarray(scenario.surface_center_rcm)
        self.observer.reset(self.true_rcm)

    def advance(self) -> None:
        """Advance one control step and update both frame origins in rcm meters."""
        # TODO(T-15): stitch motion horizons continuously for extended RViz sessions.
        time_s = (self.step * self.dt) % self.motion.max_time_s
        self.true_rcm = self.scenario.surface_center_rcm + self.motion.offset(time_s)
        self.estimated_rcm = self.observer.observe(self.true_rcm)
        self.step += 1

    def hand(self, message: dict) -> None:
        """Apply one validated hand frame to the visualization procedure."""
        if "clear" in message["events"] and message["gesture"] == "fist":
            if self.procedure.selection and self.procedure.selection.accepted:
                self.procedure = Procedure(self.scenario)
        self.procedure.update(message, np.zeros(3), self.estimated_rcm)

    def markers(self) -> list[Marker]:
        """Build marker descriptions in their named tissue frames."""
        spec, proc = self.spec, self.procedure
        width = (spec.line_width_m, 0, 0)
        x, y, z = self.scenario.tissue_size_m
        corners_tissue = list(product((-x / 2, x / 2), (-y / 2, y / 2), (0, z)))
        edges_tissue = tuple(
            corners_tissue[index]
            for i in range(8)
            for end in (1, 2, 4)
            if not i & end
            for index in (i, i ^ end)
        )
        markers = [Marker("block", TRUE, "LINE_LIST", spec.guide_rgba, width, points=edges_tissue)]
        stroke_tissue = proc.line_tissue
        if proc.state == State.DRAW:
            stroke_tissue = select_incision(proc.stroke_image, self.scenario).line_tissue

        def line(name: str, points_tissue: NDArray) -> Marker:
            return Marker(
                name,
                ESTIMATED,
                "LINE_STRIP",
                spec.guide_rgba,
                width,
                points=tuple(map(tuple, points_tissue)),
            )

        if len(stroke_tissue) >= 2:
            markers.append(line("stroke", stroke_tissue))
        angle = np.linspace(0, 2 * np.pi, spec.circle_segments + 1)
        unit_tissue = np.column_stack((np.cos(angle), np.sin(angle), np.zeros_like(angle)))
        for circle in guide_circles(self.scenario):
            ring_tissue = circle.center_tissue + circle.radius_m * unit_tissue
            markers.append(line(f"guide_{circle.lesion_id}", ring_tissue))
        if proc.selection and proc.selection.accepted:
            for frame, rgba in ((TRUE, spec.true_rgba), (ESTIMATED, spec.estimated_rgba)):
                if self.mesh_to_tissue is not None:
                    mesh_position = tuple(self.mesh_to_tissue[:3, 3])
                    markers.append(
                        Marker(
                            f"{frame}_liver",
                            frame,
                            "MESH_RESOURCE",
                            rgba,
                            (1 / STL_M_TO_MM,) * 3,
                            mesh_position,
                            mesh_uri=self.mesh_uri,
                            quaternion=rotation_quaternion(self.mesh_to_tissue[:3, :3]),
                        )
                    )
                for lesion in self.scenario.lesions:
                    size = (lesion.diameter_m,) * 3
                    name = f"{frame}_lesion_{lesion.id}"
                    markers.append(Marker(name, frame, "SPHERE", rgba, size, lesion.center_tissue))
        return markers
