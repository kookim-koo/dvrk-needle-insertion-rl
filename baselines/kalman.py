"""Independent constant-velocity Kalman filters for batched RCM axes."""

import torch


class ConstantVelocityKalman:
    def __init__(self, dt: float, process_noise: float, measurement_noise: float) -> None:
        self.dt, self.process_noise, self.measurement_noise = dt, process_noise, measurement_noise
        self.state = self.covariance = self.valid = None

    def reset(self, env_ids: torch.Tensor | None) -> None:
        """Invalidate selected slots so their next measurement initializes the filter."""
        if self.valid is not None:
            self.valid[slice(None) if env_ids is None else env_ids] = False

    def update(self, position_rcm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Filter positions [N, 3] in meters; return position (m) and velocity (m/s)."""
        if self.state is None or self.state.shape[:-1] != position_rcm.shape:
            self.state = torch.zeros(
                (*position_rcm.shape, 2), device=position_rcm.device, dtype=position_rcm.dtype
            )
            self.covariance = torch.zeros(
                (*position_rcm.shape, 2, 2), device=position_rcm.device, dtype=position_rcm.dtype
            )
            self.valid = torch.zeros(
                len(position_rcm), device=position_rcm.device, dtype=torch.bool
            )
        fresh = ~self.valid
        self.state[fresh, :, 0] = position_rcm[fresh]
        self.state[fresh, :, 1] = 0
        identity, transition, process = self.matrices(position_rcm)
        self.covariance[fresh] = identity
        predicted = self.state @ transition.T
        gain, self.covariance = self.covariance_step(self.covariance, identity, transition, process)
        self.state = predicted + gain * (position_rcm - predicted[..., 0])[..., None]
        self.valid.fill_(True)
        return self.state[..., 0], self.state[..., 1]

    def matrices(self, reference: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build SI model matrices on the reference tensor's device and dtype."""
        identity = torch.eye(2, device=reference.device, dtype=reference.dtype)
        transition = identity.clone()
        transition[0, 1] = self.dt
        acceleration = reference.new_tensor([self.dt**2 / 2, self.dt])
        process = acceleration[:, None] * acceleration[None, :] * self.process_noise
        return identity, transition, process

    def covariance_step(
        self,
        covariance: torch.Tensor,
        identity: torch.Tensor,
        transition: torch.Tensor,
        process: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the gain and posterior covariance for [position (m), velocity (m/s)]."""
        covariance = transition @ covariance @ transition.T + process
        variance = covariance[..., 0, 0] + self.measurement_noise
        if self.measurement_noise == 0:
            # Once the noiseless state is known exactly, no correction is needed.
            variance = torch.where(variance == 0, 1, variance)
        gain = covariance[..., :, 0] / variance[..., None]
        # Joseph form preserves positive covariance under float32 roundoff.
        correction = identity.expand_as(covariance).clone()
        correction[..., :, 0] -= gain
        return gain, (
            correction @ covariance @ correction.transpose(-1, -2)
            + self.measurement_noise * gain[..., :, None] * gain[..., None, :]
        )

    def predict(self, steps: int = 1) -> torch.Tensor:
        """Predict RCM position in meters without advancing filter state."""
        return self.state[..., 0] + self.state[..., 1] * self.dt * steps
