"""Respiratory gating from filtered imaging, excluding scripted insertion motion."""

from math import ceil

import torch

from baselines.pid_kalman import PIDKalmanController
from common.observation import OBS_LAYOUT
from common.task_spec import TaskSpec


class GatingController(PIDKalmanController):
    uses_gate = True

    def __init__(
        self, spec: TaskSpec, speed_threshold_mps: float, displacement_band_m: float, **gains: float
    ) -> None:
        super().__init__(spec, **gains)
        self.speed_threshold_mps = speed_threshold_mps
        self.displacement_band_m = displacement_band_m
        self.window_steps = ceil(spec.motion.period_s[1] / spec.control.dt)
        self.history = self.insertion_x = self.last_progress = self.gate_valid = None
        self.cursor = 0

    def reset(self, env_ids: torch.Tensor | None) -> None:
        super().reset(env_ids)
        if self.gate_valid is not None:
            rows = slice(None) if env_ids is None else env_ids
            self.gate_valid[rows] = False
            self.history[rows] = float("inf")
            self.insertion_x[rows] = self.last_progress[rows] = 0

    def act(self, obs: torch.Tensor, info: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Return normalized RCM action and end-exhale gate.

        Tracking feedforward is contained in the (delay+1)-step waypoint prediction.
        """
        position_rcm, velocity_rcm = self.estimate(obs, info)
        progress = obs[:, -1, OBS_LAYOUT["progress"]].flatten()
        if self.last_progress is None or self.last_progress.shape != progress.shape:
            self.history = progress.new_full((len(progress), self.window_steps), float("inf"))
            self.insertion_x = torch.zeros_like(progress)
            self.cursor = 0
            self.last_progress = torch.zeros_like(progress)
            self.gate_valid = torch.zeros_like(progress, dtype=torch.bool)
        # Subtract known scripted advancement, never integrate noisy tissue velocity.
        advancing = self.gate_valid & (progress > self.last_progress)
        path_rcm = obs[:, -1, OBS_LAYOUT["path_dir_obs_rcm"]]
        insertion_velocity_rcm = (
            advancing[:, None] * self.spec.phase.gated_insert_speed_mps * path_rcm
        )
        self.insertion_x += insertion_velocity_rcm[:, 0] * self.spec.control.dt
        displacement = position_rcm[:, 0] - self.insertion_x
        self.history[:, self.cursor] = displacement
        self.cursor = (self.cursor + 1) % self.window_steps
        minimum = self.history.amin(dim=1)
        tissue_velocity_rcm = velocity_rcm - insertion_velocity_rcm
        gate = (tissue_velocity_rcm.norm(dim=1) <= self.speed_threshold_mps) & (
            displacement <= minimum + self.displacement_band_m
        )
        self.last_progress.copy_(progress)
        self.gate_valid.fill_(True)
        error_rcm = self.filter.predict(self.delay_steps + 1) - info["tip_rcm"]
        action = self.command(error_rcm, torch.zeros_like(error_rcm))
        return action, gate
