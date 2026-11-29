"""Shared control and per-procedure measurements, independent of ROS."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from numpy.typing import NDArray

from common.scenario import Scenario
from common.task_spec import HandSpec, PSMSpec, SceneSpec, TaskSpec

from .auto_core import AutoCore
from .controllers import PIDKalman
from .motion import DelayedNoisyObserver
from .procedure import State
from .psm_joints import joints_to_tip
from .safety import filter_command
from .scene import Scene

_PSM = PSMSpec()
_NO_HAND = dict(index_tip=None, hand_present=False, gesture="none", events=[])
Agent = Callable[[NDArray, NDArray], NDArray]


def load_agent(controller: str, policy: str, profile: str, spec: TaskSpec) -> Agent | None:
    """Load a controller returning normalized RCM displacement from history and tip (m)."""
    if controller == "follow":
        return None
    if controller == "onnx":
        from .policy_runner import PolicyRunner

        runner = PolicyRunner(policy)
        return lambda history, tip_rcm: runner.act(history)
    if controller == "pid_kalman":
        gains = yaml.safe_load(Path("baselines/gains.yaml").read_text())
        selected = gains.get(profile, gains["realistic"])["pid_kalman"].copy()
        selected["measurement_noise"] = float(np.mean(spec.motion.observation_noise_std_m)) ** 2
        pid = PIDKalman(spec, **selected)
        return lambda history, tip_rcm: pid.act(history, {"tip_rcm": tip_rcm})
    raise ValueError(f"Unknown controller {controller!r}")


@dataclass(frozen=True)
class Command:
    """Sampled phase, RCM tips (m), lesion error (mm) and optional joint command (rad, m)."""

    phase: str
    measured_rcm: NDArray
    commanded_rcm: NDArray | None = None
    joints: NDArray | None = None
    target_error_mm: float = float("nan")


class SharedControl:
    def __init__(
        self, scenario: Scenario, spec: TaskSpec, agent: Agent | None, psm: PSMSpec = _PSM
    ) -> None:
        self.scene = Scene(scenario, spec.motion)
        self.proc = self.scene.procedure
        self.proc.phase = spec.phase
        self.spec, self.agent, self.psm = spec, agent, psm
        self.wrists = self.clutch = self.hold_rcm = self.auto = self.pending = None
        self.abort_goal_tissue = None
        self.last_frame, self.last_hand_s = _NO_HAND, -np.inf
        self.fault = ""
        self.metrics = dict(entry_error_mm=None, damage_mm=0.0)
        self.hold_errors_mm: list[float] = []
        self.previous_tissue = self.started_s = self.finished_s = None

    def tick(self, step: int, joints: NDArray, frames: Iterable[dict] = ()) -> Command:
        """Process a scene step, measured yaw/pitch/insertion/wrists (rad, m), and hand frames."""
        while self.scene.step < step:
            self.scene.advance()
        dt = self.spec.control.dt
        now_s = (step - 1) * dt
        motion_s = now_s % self.scene.motion.max_time_s
        tip_rcm = joints_to_tip(joints, self.psm)
        phase = self.proc.state.value

        if self.fault and self.finished_s is not None:
            return Command("FAULT", tip_rcm)
        try:
            filter_command(tip_rcm, tip_rcm, self.spec, self.psm)
            self.fault = ""
            if self.wrists is None:
                self.wrists = joints[3:].copy()
            if self.pending is not None:
                previous_rcm, action, elapsed_s = self.pending
                _, _, phase, _, _ = self.auto.step(
                    previous_rcm,
                    action,
                    elapsed_s,
                    measured_endpoint_rcm=tip_rcm,
                    motion_time_s=motion_s,
                )
                self.pending = None

            proc = self.proc
            tip_tissue = tip_rcm - self.scene.true_rcm
            error_mm = self._measure(tip_tissue, phase)
            retract_rcm = None
            batch = list(frames)
            update_clutch = bool(batch) or now_s - self.last_hand_s > HandSpec().lost_timeout_s
            if batch:
                self.last_frame, self.last_hand_s = dict(batch[-1], events=[]), now_s
            elif now_s - self.last_hand_s <= HandSpec().lost_timeout_s:
                if proc.state not in {State.GUIDE, State.DRAW, State.CONFIRM}:
                    batch = [self.last_frame]
            else:
                batch = [_NO_HAND]
            for frame in batch:
                # Gesture hold events come from the tracker. Use scene time for procedure durations.
                frame = dict(frame, timestamp=now_s)
                if self.agent is None:
                    frame["events"] = [event for event in frame["events"] if event != "start"]
                output = proc.update(
                    frame,
                    tip_rcm,
                    self.scene.true_rcm
                    if proc.state in {State.AUTO, State.ABORTED}
                    else self.scene.estimated_rcm,
                    self.auto.phase if self.auto else "ALIGN",
                    retracted=bool(self.auto and self.auto.retracted),
                    failed=bool(
                        proc.state == State.AUTO
                        and self.auto
                        and self.auto.done
                        and not self.auto.retracted
                    ),
                )
                if output.retract_target_rcm is not None:
                    retract_rcm = output.retract_target_rcm
                if update_clutch and proc.state in {State.APPROACH, State.ARMED}:
                    self._follow(frame, tip_rcm)
            if retract_rcm is not None and proc.retract_target_tissue is None:
                self.abort_goal_tissue = retract_rcm - self.scene.true_rcm
            if self.abort_goal_tissue is not None:
                if (
                    np.linalg.norm(tip_tissue - self.abort_goal_tissue)
                    <= self.spec.phase.align_tol_m
                    and tip_tissue[2] < 0
                ):
                    self.abort_goal_tissue = None
                    retract_rcm = None
                else:
                    retract_rcm = self.abort_goal_tissue + self.scene.true_rcm
            if proc.state == State.AUTO:
                if self.auto is None:
                    observer = DelayedNoisyObserver(
                        self.spec.motion, 6, np.random.default_rng(SceneSpec().seed), dt
                    )
                    self.auto = AutoCore(
                        self.scene.scenario,
                        self.spec,
                        proc.selection.lesion_id,
                        self.scene.motion,
                        observer,
                    )
                    self.started_s = now_s
                    self.auto.reset(tip_rcm, motion_time_s=motion_s)
                    self.previous_tissue = tip_tissue
                phase = self.auto.phase
                action = self.agent(self.auto.history.get(), tip_rcm)
                target_rcm = tip_rcm + action * self.spec.control.step_limit_m
            else:
                target_rcm = retract_rcm if retract_rcm is not None else self.hold_rcm
                phase = "RETRACT" if retract_rcm is not None else proc.state.value
                if (
                    proc.state in {State.DONE, State.ABORTED}
                    and proc.retract_target_tissue is None
                    and retract_rcm is None
                ):
                    self.finished_s = now_s if self.finished_s is None else self.finished_s
                if proc.state not in {State.APPROACH, State.ARMED} and retract_rcm is None:
                    return Command(phase, tip_rcm, target_error_mm=error_mm)
            if retract_rcm is not None:
                if now_s - self.started_s >= self.spec.motion.horizon_s:
                    raise ValueError("Emergency retract did not reach clearance before timeout")
                if retract_rcm[2] - self.scene.true_rcm[2] > tip_tissue[2]:
                    target_rcm = tip_rcm
            if target_rcm is None:
                return Command(phase, tip_rcm, target_error_mm=error_mm)
            command_rcm, command_joints, _, _ = filter_command(
                tip_rcm, target_rcm, self.spec, self.psm
            )
        except ValueError as exc:
            self.stop(str(exc), step)
            return Command("FAULT", tip_rcm)

        command_joints[3:] = self.wrists
        if self.proc.state == State.AUTO:
            self.pending = (
                tip_rcm,
                (command_rcm - tip_rcm) / self.spec.control.step_limit_m,
                now_s - self.started_s,
            )
        return Command(phase, tip_rcm, command_rcm, command_joints, error_mm)

    def stop(self, reason: str, step: int) -> None:
        """Record a fault and latch the hold if a procedure is underway."""
        self.fault = reason
        if self.proc.state in {State.APPROACH, State.ARMED, State.AUTO, State.ABORTED}:
            self.finished_s = (step - 1) * self.spec.control.dt

    def _follow(self, frame: dict, tip_rcm: NDArray) -> None:
        events = set(frame["events"])
        if frame["gesture"] != "pinch" or events & {"pinch_end", "jump", "hand_lost"}:
            if self.clutch is not None or self.hold_rcm is None:
                self.hold_rcm = tip_rcm.copy()
            self.clutch = None
            return
        image = np.asarray(frame["index_tip"])
        if self.clutch is None or "pinch_start" in events:
            self.clutch = image, tip_rcm.copy()
        anchor_image, anchor_rcm = self.clutch
        self.hold_rcm = anchor_rcm + (image - anchor_image) * self.proc.spec.approach_scale

    def _measure(self, tip_tissue: NDArray, phase: str) -> float:
        selection = self.proc.selection
        if not selection or not selection.accepted:
            return float("nan")
        path = self.proc.paths[selection.lesion_id]
        lesion = next(item for item in self.scene.scenario.lesions if item.id == path.lesion_id)
        error_mm = float(np.linalg.norm(tip_tissue - lesion.center_tissue) * 1000)
        if phase == "HOLD":
            self.hold_errors_mm.append(error_mm)
        if self.previous_tissue is not None and self.finished_s is None:
            previous = self.previous_tissue
            delta_tissue = tip_tissue - previous
            size = self.scene.scenario.tissue_size_m
            if (
                np.all(np.abs(tip_tissue[:2]) <= np.asarray(size[:2]) / 2)
                and 0 <= tip_tissue[2] <= size[2]
            ):
                self.metrics["damage_mm"] += float(
                    np.linalg.norm(np.cross(delta_tissue, path.direction_tissue)) * 1000
                )
            if self.metrics["entry_error_mm"] is None and previous[2] < 0 <= tip_tissue[2]:
                crossing_tissue = previous - delta_tissue * (previous[2] / delta_tissue[2])
                self.metrics["entry_error_mm"] = float(
                    np.linalg.norm(crossing_tissue - path.entry_tissue) * 1000
                )
            self.previous_tissue = tip_tissue
        return error_mm

    def summary(self) -> dict:
        """Return CSV-ready tissue metrics in millimeters and seconds."""
        selection = self.proc.selection
        errors = self.hold_errors_mm
        lesion = next(
            (
                item
                for item in self.scene.scenario.lesions
                if selection and item.id == selection.lesion_id
            ),
            None,
        )
        return dict(
            state="FAULT" if self.fault else self.proc.state.value,
            lesion_id=lesion.id if lesion else None,
            **self.proc.metrics,
            **self.metrics,
            interventions=self.proc.metrics["aborts"],
            time_s=None
            if self.started_s is None
            else (
                (
                    self.finished_s
                    if self.finished_s is not None
                    else (self.scene.step - 1) * self.spec.control.dt
                )
                - self.started_s
            ),
            target_error_mm=float(np.mean(errors)) if errors else None,
            success=bool(
                self.proc.state == State.DONE and errors and max(errors) <= lesion.diameter_m * 500
            ),
            retract_complete=bool(self.auto and self.auto.retracted)
            or bool(
                self.proc.metrics["aborts"]
                and self.proc.auto_phase == "RETRACT"
                and self.finished_s is not None
                and not self.fault
            ),
            fault=self.fault,
        )


class JointMap:
    """Map named CRTK joint positions (rad, m) into yaw, pitch, insertion, then wrists."""

    def __init__(self, names: list[str], signs: list[str]) -> None:
        self.names = [name.strip() for name in names]
        self.signs = np.asarray(signs, dtype=float)
        if (
            len(set(self.names)) != 6
            or len(self.names) != 6
            or not all(self.names)
            or self.signs.shape != (6,)
            or not np.isin(self.signs, (-1, 1)).all()
        ):
            raise ValueError(
                "Provide six unique joint names and six signs (+1 or -1) in logical order"
            )

    def decode(self, names: Iterable[str], positions: Iterable[float]) -> NDArray:
        """Reorder and sign-correct a named measurement in radians and meters."""
        try:
            names = list(names)
            measured = dict(zip(names, positions, strict=True))
            if len(measured) != len(names):
                raise ValueError("duplicate joint names")
            joints = np.array([measured[name] for name in self.names]) * self.signs
        except (KeyError, ValueError) as exc:
            raise ValueError(
                "PSM1 measured_js does not match the configured joint mapping"
            ) from exc
        if not np.isfinite(joints).all():
            raise ValueError("PSM1 measured_js contains a non-finite position")
        self.wire_order = sorted(
            range(len(self.names)), key=lambda index: names.index(self.names[index])
        )
        return joints

    def encode(self, joints: NDArray) -> tuple[list[str], list[float]]:
        """Return names and CRTK positions (rad, m) in measured wire order."""
        return [self.names[index] for index in self.wire_order], (joints * self.signs)[
            self.wire_order
        ].tolist()
