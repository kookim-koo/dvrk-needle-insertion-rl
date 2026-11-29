"""Fixed constant-velocity Kalman features for normalized RCM history."""

import torch
from torch import nn

from baselines.kalman import ConstantVelocityKalman
from common.observation import OBS_LAYOUT
from common.task_spec import ControlSpec

KALMAN_FEATURE_DIM = 9


class KalmanFeatures(nn.Module):
    def __init__(
        self,
        control: ControlSpec,
        *,
        dt: float,
        process_noise: float,
        measurement_noise: float,
        delay_steps: int,
    ) -> None:
        super().__init__()
        self.control = control
        self.dt = dt
        self.prediction_s = dt * (delay_steps + 1)
        kalman = ConstantVelocityKalman(dt, process_noise, measurement_noise)
        matrices = kalman.matrices(torch.empty((), dtype=torch.float64))
        covariance = matrices[0]
        gains = []
        # Covariance depends only on the window index and fixed noise parameters.
        for _ in range(control.history_len):
            gain, covariance = kalman.covariance_step(covariance, *matrices)
            gains.append(gain)
        self.register_buffer("gains", torch.stack(gains), persistent=False)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        """Return [N, L, 9] normalized RCM estimates, oldest first.

        Approximate each past tip relative to the newest tip by integrating the
        observed endpoint velocities (m/s) with a right-endpoint sum at the control dt.
        Add each waypoint delta (m) to its reconstructed tip before filtering.
        """
        c = self.control
        tip_vel_rcm = history[:, :, OBS_LAYOUT["tip_vel_rcm"]] * c.vel_scale_mps
        tip_path_rcm = (tip_vel_rcm * self.dt).cumsum(dim=1)
        tip_relative_rcm = tip_path_rcm - tip_path_rcm[:, -1:]
        waypoint_rcm = history[:, :, OBS_LAYOUT["waypoint_delta_rcm"]] * c.pos_scale_m
        measurements_rcm = (waypoint_rcm + tip_relative_rcm).unbind(dim=1)
        position_rcm = measurements_rcm[0]
        velocity_rcm = torch.zeros_like(position_rcm)
        features = []
        for measurement_rcm, gain in zip(
            measurements_rcm, self.gains.to(dtype=history.dtype).unbind(), strict=True
        ):
            predicted_rcm = position_rcm + velocity_rcm * self.dt
            innovation_rcm = measurement_rcm - predicted_rcm
            position_rcm = predicted_rcm + gain[0] * innovation_rcm
            velocity_rcm = velocity_rcm + gain[1] * innovation_rcm
            future_rcm = position_rcm + velocity_rcm * self.prediction_s
            features.append(
                torch.cat(
                    (
                        position_rcm / c.pos_scale_m,
                        velocity_rcm / c.vel_scale_mps,
                        future_rcm / c.pos_scale_m,
                    ),
                    dim=-1,
                )
            )
        return torch.stack(features, dim=1)
