"""Delay-compensated PID with feedforward contained in the (delay+1)-step prediction."""

import torch

from baselines.kalman import ConstantVelocityKalman
from baselines.pid import PIDController
from common.observation import OBS_LAYOUT
from common.task_spec import TaskSpec


class PIDKalmanController(PIDController):
    def __init__(
        self, spec: TaskSpec, process_noise: float, measurement_noise: float, **pid_gains: float
    ) -> None:
        super().__init__(spec, **pid_gains)
        self.filter = ConstantVelocityKalman(spec.control.dt, process_noise, measurement_noise)
        self.delay_steps = round(sum(spec.motion.delay_steps) / len(spec.motion.delay_steps))

    def reset(self, env_ids: torch.Tensor | None) -> None:
        super().reset(env_ids)
        self.filter.reset(env_ids)

    def estimate(self, obs: torch.Tensor, info: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct noisy RCM waypoint (m) using only tip proprioception and observation."""
        delta_rcm = obs[:, -1, OBS_LAYOUT["waypoint_delta_rcm"]] * self.spec.control.pos_scale_m
        return self.filter.update(info["tip_rcm"] + delta_rcm)

    def act(self, obs: torch.Tensor, info: dict) -> torch.Tensor:
        """Track predicted RCM waypoint (m); feedforward is in the (delay+1)-step prediction."""
        self.estimate(obs, info)
        error_rcm = self.filter.predict(self.delay_steps + 1) - info["tip_rcm"]
        return self.command(error_rcm, torch.zeros_like(error_rcm))
