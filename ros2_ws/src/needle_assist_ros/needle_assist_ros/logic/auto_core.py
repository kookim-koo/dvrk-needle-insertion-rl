"""One automatic episode using the light environment's step ordering."""

import numpy as np
from numpy.typing import NDArray

from common.scenario import Scenario, plan_paths
from common.task_spec import TaskSpec

from .motion import DelayedNoisyObserver, RespiratoryMotion
from .observation import HistoryBuffer, build_step_obs
from .safety import bound_workspace


class AutoCore:
    def __init__(
        self,
        scenario: Scenario,
        spec: TaskSpec,
        lesion_id: int,
        motion: RespiratoryMotion,
        observer: DelayedNoisyObserver,
    ) -> None:
        paths = {path.lesion_id: path for path in plan_paths(scenario)}
        if lesion_id not in paths:
            raise ValueError("lesion_id must select an existing lesion")
        path = paths[lesion_id]
        self.spec, self.motion, self.observer = spec, motion, observer
        self.surface_rcm = np.array(scenario.surface_center_rcm, dtype=np.float32)
        self.size_tissue = np.asarray(scenario.tissue_size_m)
        self.entry_tissue = np.array(path.entry_tissue, dtype=np.float32)
        self.direction_tissue = np.array(path.direction_tissue, dtype=np.float32)
        self.depth_m = np.float32(path.depth_m)
        self.history = HistoryBuffer(spec.control.history_len, spec.control.obs_dim)
        self._reset_phase()
        self._started = False

    def _reset_phase(self) -> None:
        self.phase = "ALIGN"
        self.progress = self.phase_time_s = self.align_time_s = np.float32(0)
        self.clamp_steps, self.done, self.retracted = 0, False, False

    def _entry_rcm(self, now_s: float) -> NDArray:
        return self.surface_rcm + self.motion.offset(now_s).astype(np.float32) + self.entry_tissue

    def _points_rcm(self, entry_rcm: NDArray) -> NDArray:
        waypoint_rcm = entry_rcm + self.direction_tissue * (self.progress * self.depth_m)
        return np.r_[waypoint_rcm, waypoint_rcm + self.direction_tissue * self.depth_m]

    def _observe(
        self,
        points_rcm: NDArray,
        tip_rcm: NDArray,
        velocity_rcm: NDArray,
        action_norm: NDArray,
        now_s: float,
    ) -> tuple[NDArray, NDArray]:
        measured_rcm, ahead_rcm = np.split(self.observer.observe(points_rcm, now_s), 2)
        direction_rcm = ahead_rcm - measured_rcm
        direction_rcm /= max(np.linalg.norm(direction_rcm), 1e-12)  # Torch normalize epsilon.
        return build_step_obs(
            measured_rcm, tip_rcm, direction_rcm, velocity_rcm, action_norm, self.progress
        ), measured_rcm

    def reset(
        self, tip_measured_rcm: NDArray, now_s: float = 0, *, motion_time_s: float | None = None
    ) -> NDArray:
        """Prime history from a measured RCM tip (m) at motion time now_s (s)."""
        self._reset_phase()
        points_rcm = self._points_rcm(
            self._entry_rcm(now_s if motion_time_s is None else motion_time_s)
        )
        self.observer.reset(points_rcm)
        zeros = np.zeros_like(tip_measured_rcm)
        obs, _ = self._observe(points_rcm, tip_measured_rcm, zeros, zeros, now_s)
        self.observer.cursor = 0  # Reset imaging samples without advancing the delay ring.
        self.history.reset(obs)
        self._started = True
        return obs

    def step(
        self,
        tip_measured_rcm: NDArray,
        action_norm: NDArray,
        now_s: float,
        insert_gate: float | None = None,
        *,
        measured_endpoint_rcm: NDArray | None = None,
        motion_time_s: float | None = None,
    ) -> tuple[NDArray, NDArray, str, NDArray, bool]:
        """Return RCM command (m), step observation, sampled phase, RCM waypoint (m), and done.

        now_s is the motion time (s) before this command. The observation describes the
        command endpoint one control tick later. Live callers can supply that measured
        endpoint (m) and its scene motion time (s), independent of episode time.
        """
        if self.done:
            raise RuntimeError("reset the completed episode before stepping")
        if not self._started:
            self.reset(tip_measured_rcm, now_s)
        c, p = self.spec.control, self.spec.phase
        dt = np.float32(c.dt)
        tip_rcm = np.asarray(tip_measured_rcm, dtype=np.float32)
        action = np.clip(np.asarray(action_norm, dtype=np.float32), -1, 1)
        action /= max(np.linalg.norm(action), 1)
        proposed_rcm = tip_rcm + action * np.float32(c.step_limit_m)
        bounded_rcm = bound_workspace(proposed_rcm, self.spec.workspace)
        if measured_endpoint_rcm is not None:
            bounded_rcm = np.asarray(measured_endpoint_rcm, dtype=np.float32)
        self.clamp_steps = (
            self.clamp_steps + 1
            if measured_endpoint_rcm is None and np.any(bounded_rcm != proposed_rcm)
            else 0
        )
        horizon_s = np.float32(self.motion.spec.horizon_s - c.dt)
        time_s = min(np.float32(now_s) + dt, horizon_s)
        entry_rcm = self._entry_rcm(time_s if motion_time_s is None else motion_time_s)
        obs, measured_rcm = self._observe(
            self._points_rcm(entry_rcm), bounded_rcm, (bounded_rcm - tip_rcm) / dt, action, time_s
        )
        self.history.push(obs)
        phase = self.phase
        self.phase_time_s += dt
        relative_rcm = bounded_rcm - entry_rcm
        tolerance_m = np.float32(p.align_tol_m)
        near = np.linalg.norm(relative_rcm) <= tolerance_m
        self.align_time_s = self.align_time_s + dt if near else np.float32(0)
        if phase == "ALIGN":
            if self.align_time_s >= p.align_hold_s or self.phase_time_s >= p.align_timeout_s:
                self.phase = "INSERT"
        elif phase == "INSERT":
            speed, gate = (
                (p.insert_speed_mps, 1)
                if insert_gate is None
                else (p.gated_insert_speed_mps, insert_gate)
            )
            self.progress = min(
                np.float32(1), self.progress + np.float32(gate * speed) * dt / self.depth_m
            )
            if self.progress >= 1:
                self.phase = "HOLD"
        elif phase == "HOLD" and self.phase_time_s >= p.hold_s:
            self.phase = "RETRACT"
        clearance = np.float32(-p.retract_clearance_m) / self.depth_m
        retracted = False
        if phase == "RETRACT":
            self.progress = max(
                clearance, self.progress - np.float32(p.retract_speed_mps) * dt / self.depth_m
            )
            tip_tissue = relative_rcm + self.entry_tissue
            inside = np.all(np.abs(tip_tissue[:2]) <= self.size_tissue[:2] / 2) and (
                0 <= tip_tissue[2] <= self.size_tissue[2]
            )
            clearance_rcm = entry_rcm - np.float32(p.retract_clearance_m) * self.direction_tissue
            retracted = self.progress <= clearance and (
                np.linalg.norm(bounded_rcm - clearance_rcm) <= tolerance_m and not inside
            )
        if phase != self.phase:
            self.phase_time_s = np.float32(0)
        self.retracted = bool(retracted)
        self.done = bool(
            retracted
            or time_s >= horizon_s
            or (self.clamp_steps >= self.spec.workspace.clamp_termination_steps)
        )
        return bounded_rcm, obs, phase, measured_rcm, self.done
