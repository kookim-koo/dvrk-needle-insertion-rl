"""NumPy baselines accepting resolved gains from baselines/gains.yaml."""

from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from common.task_spec import TaskSpec

from .observation import OBS_LAYOUT


class PID:
    def __init__(
        self, spec: TaskSpec, kp: float, ki: float, kd: float, integral_limit_m_s: float
    ) -> None:
        self.spec, self.kp, self.ki, self.kd = spec, kp, ki, kd
        self.integral_limit_m_s = integral_limit_m_s
        self.reset()

    def reset(self) -> None:
        """Clear integral (m s) and previous RCM error (m)."""
        self.integral = 0
        self.previous = None

    def _error_rcm(self, observation: NDArray) -> NDArray:
        return (
            observation[..., OBS_LAYOUT["waypoint_delta_rcm"]].reshape(
                -1, self.spec.control.action_dim
            )[-1]
            * self.spec.control.pos_scale_m
        )

    def _command(self, error_rcm: NDArray) -> NDArray:
        c = self.spec.control
        limit = self.integral_limit_m_s
        self.integral = np.clip(self.integral + error_rcm * c.dt, -limit, limit)
        derivative = 0 if self.previous is None else (error_rcm - self.previous) / c.dt
        self.previous = error_rcm.copy()
        velocity_rcm = self.kp * error_rcm + self.ki * self.integral + self.kd * derivative
        return np.clip(velocity_rcm * c.dt / c.step_limit_m, -1, 1)

    def act(self, observation: NDArray, info: Mapping[str, NDArray]) -> NDArray:
        """Return a normalized RCM displacement from a step observation or its history."""
        return self._command(self._error_rcm(observation))


class ConstantVelocityKalman:
    def __init__(self, dt: float, process_noise: float, measurement_noise: float) -> None:
        self.dt, self.measurement_noise = dt, measurement_noise
        acceleration = np.array([dt**2 / 2, dt])
        self.process_noise = process_noise
        self.acceleration = acceleration

        self.reset()

    def reset(self) -> None:
        """Clear the RCM position (m) and velocity (m/s) estimate."""
        self.state = None
        self.covariance = None

    def update(self, position_rcm: NDArray) -> tuple[NDArray, NDArray]:
        """Filter the RCM measurement (m) and return position (m) and velocity (m/s)."""
        if self.state is None:
            self.state = np.stack((position_rcm, np.zeros_like(position_rcm)), axis=-1)
            dtype = position_rcm.dtype
            self.transition = np.array([[1, self.dt], [0, 1]], dtype=dtype)
            acceleration = self.acceleration.astype(dtype)
            self.process = np.outer(acceleration, acceleration) * self.process_noise
            self.covariance = np.eye(2, dtype=dtype)
        predicted = self.state @ self.transition.T
        covariance = self.transition @ self.covariance @ self.transition.T + self.process
        noise = position_rcm.dtype.type(self.measurement_noise)
        variance = covariance[0, 0] + noise
        gain = covariance[:, 0] / (variance or 1)
        correction = np.eye(2, dtype=position_rcm.dtype)
        correction[:, 0] -= gain
        self.covariance = correction @ covariance @ correction.T + noise * np.outer(gain, gain)
        self.state = predicted + (position_rcm - predicted[:, 0])[:, None] * gain
        return self.state[:, 0], self.state[:, 1]


class PIDKalman(PID):
    def __init__(
        self, spec: TaskSpec, process_noise: float, measurement_noise: float, **pid_gains: float
    ) -> None:
        self.filter = ConstantVelocityKalman(spec.control.dt, process_noise, measurement_noise)
        self.delay_steps = round(sum(spec.motion.delay_steps) / len(spec.motion.delay_steps))
        super().__init__(spec, **pid_gains)

    def reset(self) -> None:
        """Clear the PID and Kalman histories."""
        super().reset()
        self.filter.reset()

    def act(self, observation: NDArray, info: Mapping[str, NDArray]) -> NDArray:
        """Return normalized displacement using info['tip_rcm'] in meters."""
        tip_rcm = info["tip_rcm"]
        position_rcm, velocity_rcm = self.filter.update(tip_rcm + self._error_rcm(observation))
        predicted_rcm = position_rcm + velocity_rcm * self.filter.dt * (self.delay_steps + 1)
        return self._command(predicted_rcm - tip_rcm)
