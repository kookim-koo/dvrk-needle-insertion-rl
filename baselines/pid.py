"""Batched PID tracking in the RCM frame."""

import torch

from common.observation import OBS_LAYOUT
from common.task_spec import TaskSpec


class PIDController:
    uses_gate = False

    def __init__(
        self, spec: TaskSpec, kp: float, ki: float, kd: float, integral_limit_m_s: float
    ) -> None:
        self.spec, self.kp, self.ki, self.kd = spec, kp, ki, kd
        self.integral_limit_m_s = integral_limit_m_s
        self.integral = self.previous = self.valid = None

    def reset(self, env_ids: torch.Tensor | None) -> None:
        """Clear integral and derivative history for selected environment slots."""
        if self.integral is not None:
            rows = slice(None) if env_ids is None else env_ids
            self.integral[rows] = self.previous[rows] = 0
            self.valid[rows] = False

    def command(self, error_rcm: torch.Tensor, feedforward_rcm: torch.Tensor) -> torch.Tensor:
        """Map error (m) and feedforward (m/s) to normalized RCM displacement."""
        if self.integral is None or self.integral.shape != error_rcm.shape:
            self.integral = torch.zeros_like(error_rcm)
            self.previous = torch.zeros_like(error_rcm)
            self.valid = torch.zeros_like(error_rcm, dtype=torch.bool)
        c = self.spec.control
        self.integral = (self.integral + error_rcm * c.dt).clamp(
            -self.integral_limit_m_s, self.integral_limit_m_s
        )
        derivative = torch.where(self.valid, (error_rcm - self.previous) / c.dt, 0)
        velocity_rcm = (
            self.kp * error_rcm + self.ki * self.integral + self.kd * derivative + feedforward_rcm
        )
        self.previous.copy_(error_rcm)
        self.valid.fill_(True)
        return (velocity_rcm * c.dt / c.step_limit_m).clamp(-1, 1)

    def act(self, obs: torch.Tensor, info: dict) -> torch.Tensor:
        """Track newest observed waypoint error in meters in RCM."""
        error_rcm = obs[:, -1, OBS_LAYOUT["waypoint_delta_rcm"]] * self.spec.control.pos_scale_m
        return self.command(error_rcm, torch.zeros_like(error_rcm))
