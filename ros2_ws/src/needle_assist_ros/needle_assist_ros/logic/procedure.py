"""Webcam procedure and emergency withdrawal using meters in rcm and tissue frames."""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum

import numpy as np
from numpy.typing import ArrayLike

from common.scenario import Scenario, plan_paths
from common.task_spec import IncisionSpec, PhaseSpec, ProcedureSpec

from .incision import GuideCircle, guide_circles, select_incision, tissue_to_rcm

_DEFAULT_PROCEDURE, _DEFAULT_INCISION, _DEFAULT_PHASE = (
    ProcedureSpec(),
    IncisionSpec(),
    PhaseSpec(),
)


class State(str, Enum):
    GUIDE = "GUIDE"
    DRAW = "DRAW"
    CONFIRM = "CONFIRM"
    APPROACH = "APPROACH"
    ARMED = "ARMED"
    AUTO = "AUTO"
    DONE = "DONE"
    ABORTED = "ABORTED"


@dataclass(frozen=True)
class FrameOutput:
    """Manual delta and emergency target in rcm meters, plus overlay geometry."""

    state: State
    delta_rcm: np.ndarray
    auto_active: bool
    circles: list[GuideCircle]
    canvas_rect: tuple[float, float, float, float]
    centers_rcm: np.ndarray
    stroke_image: tuple[tuple[float, ...], ...]
    line_tissue: np.ndarray
    reason: str | None
    retract_target_rcm: np.ndarray | None


class Procedure:
    """Consume one version-1 hand message per frame and log state/phase changes."""

    def __init__(
        self,
        scenario: Scenario,
        spec: ProcedureSpec = _DEFAULT_PROCEDURE,
        incision: IncisionSpec = _DEFAULT_INCISION,
        phase: PhaseSpec = _DEFAULT_PHASE,
    ) -> None:
        self.scenario, self.spec, self.incision, self.phase = scenario, spec, incision, phase
        self.paths = {path.lesion_id: path for path in plan_paths(scenario)}
        self.state = State.GUIDE
        self.transitions: list[dict] = []
        self.ignored: list[dict] = []
        self.metrics = dict(
            drawing_time_s=0.0,
            line_distance_mm=None,
            redraws=0,
            handover_time_s=None,
            unintended_gesture_triggers=0,
            aborts=0,
        )
        self.selection = None
        self.line_tissue = np.empty((0, 3))
        self.stroke_image: list[list[float]] = []
        self.draw_since = self.armed_since = None
        self.last_image = None
        self.retract_target_tissue = None
        self.auto_phase = None
        self.last_time_s = None

    def start_phase(self, phase: str, now_s: float) -> None:
        """Record an automatic or emergency phase transition at the given time in seconds."""
        if phase != self.auto_phase:
            self.auto_phase = phase
            self.transitions.append(dict(time_s=now_s, phase=phase))

    def update(
        self,
        message: dict,
        tip_rcm: ArrayLike,
        origin_rcm: ArrayLike,
        phase: str = "ALIGN",
        *,
        estimated_entries_tissue: Mapping[int, ArrayLike] | None = None,
        retracted: bool = False,
        failed: bool = False,
    ) -> FrameOutput:
        """Advance with tip and tissue origin in rcm meters and the current environment phase."""
        now = message["timestamp"]
        dt = 0 if self.last_time_s is None else now - self.last_time_s
        self.last_time_s = now
        if not self.transitions:
            self.transitions.append(dict(time_s=now, state=self.state))
        previous = self.state
        events = set(message["events"])
        accepted: set[str] = set()
        image = message["index_tip"]
        pinching = message["hand_present"] and message["gesture"] == "pinch"
        stops = events & {"pinch_end", "hand_lost", "jump"}
        delta_rcm = np.zeros(3)
        tip_tissue = np.asarray(tip_rcm) - origin_rcm
        retract_target_rcm = None

        if previous in {State.GUIDE, State.DRAW, State.CONFIRM}:
            if previous != State.GUIDE and "clear" in events:
                accepted.add("clear")
                self.stroke_image.clear()
                self.selection = None
                self.line_tissue = np.empty((0, 3))
                self.metrics["redraws"] += 1
                self.state = State.DRAW
            elif previous in {State.DRAW, State.CONFIRM} and "confirm" in events:
                accepted.add("confirm")
                self.selection = select_incision(
                    self.stroke_image,
                    self.scenario,
                    self.incision,
                    estimated_entries_tissue=estimated_entries_tissue,
                )
                self.line_tissue = self.selection.line_tissue
                if self.selection.accepted:
                    self.metrics["line_distance_mm"] = self.selection.distance_to_entry_m * 1000
                    self.state = State.APPROACH
                else:
                    self.metrics["redraws"] += 1
                    self.stroke_image.clear()
                    self.state = State.DRAW
            elif pinching and not stops:
                if "pinch_start" in events:
                    accepted.add("pinch_start")
                    if previous == State.CONFIRM:
                        self.stroke_image.clear()
                        self.metrics["redraws"] += 1
                    self.selection = None
                    self.line_tissue = np.empty((0, 3))
                    self.state = State.DRAW
                if self.state == State.DRAW:
                    self.stroke_image.append(image[:2])
                    if self.draw_since is None:
                        self.draw_since = now
            elif previous == State.DRAW and self.draw_since is not None:
                accepted.update(stops)
                self.state = State.CONFIRM
                self.line_tissue = select_incision(
                    self.stroke_image,
                    self.scenario,
                    self.incision,
                    estimated_entries_tissue=estimated_entries_tissue,
                ).line_tissue
            if self.draw_since is not None and (
                self.state != State.DRAW or "clear" in accepted or "confirm" in accepted
            ):
                self.metrics["drawing_time_s"] += now - self.draw_since
                self.draw_since = None
        elif previous in {State.APPROACH, State.ARMED}:
            accepted.update(stops | (events & {"pinch_start"}))
            if pinching and not stops:
                if self.last_image is not None and "pinch_start" not in events:
                    delta_rcm = (np.asarray(image) - self.last_image) * self.spec.approach_scale
                self.last_image = np.asarray(image)
            else:
                self.last_image = None
            entry_rcm = tissue_to_rcm(self.selection.entry_tissue, origin_rcm)
            if np.linalg.norm(tip_rcm - entry_rcm) > self.spec.arm_distance_m:
                self.state = State.APPROACH
            elif previous == State.APPROACH:
                self.state, self.armed_since = State.ARMED, now
            elif "start" in events:
                accepted.add("start")
                self.state = State.AUTO
                self.metrics["handover_time_s"] = now - self.armed_since
                delta_rcm.fill(0)
        elif previous == State.AUTO:
            self.start_phase(phase, now)
            if "abort" in events:
                accepted.add("abort")
                self.metrics["aborts"] += 1
                self.state = State.ABORTED
                if tip_tissue[2] > 0:
                    self.retract_target_tissue = tip_tissue.copy()
            elif retracted or failed:
                self.state = State.DONE if retracted else State.ABORTED

        if self.state != previous or "confirm" in accepted:
            self.transitions.append(dict(time_s=now, state=self.state))
        if "confirm" in accepted and not self.selection.accepted:
            self.transitions[-1]["reason"] = self.selection.reason
        elif failed and not retracted:
            self.transitions[-1]["reason"] = "retract_incomplete"
        if self.state == State.AUTO:
            self.start_phase(phase, now)
        if self.retract_target_tissue is not None:
            self.start_phase("RETRACT", now)
            direction_tissue = np.asarray(self.paths[self.selection.lesion_id].direction_tissue)
            # Keep the current lateral offset instead of steering sideways onto the path.
            remaining_m = self.retract_target_tissue[2] / direction_tissue[2]
            remaining_m += self.phase.retract_clearance_m
            travel_m = min(
                remaining_m, self.phase.retract_speed_mps * (dt if previous == State.ABORTED else 0)
            )
            self.retract_target_tissue -= travel_m * direction_tissue
            retract_target_rcm = tissue_to_rcm(self.retract_target_tissue, origin_rcm)
            if travel_m >= remaining_m - np.finfo(float).eps:
                self.retract_target_tissue = None

        for event in sorted(events - accepted):
            self.ignored.append(dict(time_s=now, state=previous, event=event))
            self.metrics["unintended_gesture_triggers"] += event in {
                "start",
                "confirm",
                "clear",
                "abort",
            }
        circles = guide_circles(
            self.scenario, self.incision, estimated_entries_tissue=estimated_entries_tissue
        )
        return FrameOutput(
            self.state,
            delta_rcm,
            self.state == State.AUTO,
            circles,
            self.incision.canvas_rect,
            tissue_to_rcm(
                np.array([circle.center_tissue for circle in circles]).reshape(-1, 3), origin_rcm
            ),
            tuple(map(tuple, self.stroke_image)),
            self.line_tissue,
            None if self.selection is None else self.selection.reason,
            retract_target_rcm,
        )
