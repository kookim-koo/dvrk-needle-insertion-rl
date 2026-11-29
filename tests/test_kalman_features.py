"""Kalman window reconstruction and SI estimates in the newest-tip RCM frame."""

import pytest
import torch

from baselines.kalman import ConstantVelocityKalman
from common.kalman_features import KalmanFeatures
from common.observation import OBS_LAYOUT
from common.task_spec import ControlSpec


@pytest.mark.parametrize("noiseless", [True, False])
def test_kalman_features(noiseless):
    control = ControlSpec()
    dt = control.dt
    process, noise = (0.0, 0.0) if noiseless else (0.001, 4.225e-7)
    delay = 2
    model = KalmanFeatures(
        control, dt=dt, process_noise=process, measurement_noise=noise, delay_steps=delay
    )
    generator = torch.Generator().manual_seed(38)
    history = torch.zeros(4, control.history_len, control.obs_dim)
    tip_vel_rcm = torch.randn(4, control.history_len, 3, generator=generator) * 0.01
    tip_rcm = (tip_vel_rcm * dt).cumsum(1)
    velocity_rcm = torch.tensor([0.004, -0.003, 0.001])
    times = torch.arange(control.history_len) * dt
    waypoint_rcm = torch.tensor([0.01, -0.02, 0.03]) + times[:, None] * velocity_rcm
    if not noiseless:
        waypoint_rcm = waypoint_rcm + torch.randn(tip_rcm.shape, generator=generator) * noise**0.5
    history[..., OBS_LAYOUT["waypoint_delta_rcm"]] = (waypoint_rcm - tip_rcm) / control.pos_scale_m
    history[..., OBS_LAYOUT["tip_vel_rcm"]] = tip_vel_rcm / control.vel_scale_mps
    scales = history.new_tensor([control.pos_scale_m, control.vel_scale_mps, control.pos_scale_m])
    actual = model(history).unflatten(-1, (3, 3)) * scales[:, None]
    assert actual.shape == (4, control.history_len, 3, 3)
    tip_latest_rcm = tip_rcm[:, -1]
    if noiseless:
        positions_rcm = waypoint_rcm[1:] - tip_latest_rcm[:, None]
        future_rcm = positions_rcm + velocity_rcm * dt * (delay + 1)
        expected = torch.stack(
            (positions_rcm, velocity_rcm.expand_as(positions_rcm), future_rcm), 2
        )
        torch.testing.assert_close(actual[:, 1:], expected, rtol=0, atol=1e-6)
    else:
        baseline = ConstantVelocityKalman(dt, process, noise)
        for measurement_rcm in (waypoint_rcm - tip_latest_rcm[:, None]).unbind(1):
            position_rcm, velocity_rcm = baseline.update(measurement_rcm)
        expected = torch.stack((position_rcm, velocity_rcm, baseline.predict(delay + 1)), 1)
        torch.testing.assert_close(actual[:, -1], expected, rtol=0, atol=1e-6)
