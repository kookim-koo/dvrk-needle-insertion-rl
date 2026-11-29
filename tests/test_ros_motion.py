"""Compare single-environment NumPy motion and observations to the Torch originals."""

from dataclasses import fields, replace

import numpy as np
import pytest
import torch
from needle_assist_ros.logic.motion import DelayedNoisyObserver, MotionParameters, RespiratoryMotion
from needle_assist_ros.logic.observation import HistoryBuffer, build_step_obs

from common.observation import HistoryBuffer as TorchHistoryBuffer
from common.observation import build_step_obs as torch_build_step_obs
from common.scenario import load_scenario
from common.target_motion import DelayedNoisyObserver as TorchObserver
from common.target_motion import RespiratoryMotion as TorchMotion
from common.task_spec import ControlSpec, MotionSpec, PortPlacementSpec


@pytest.mark.parametrize("condition", ["fast_breath", "cough"])
@pytest.mark.parametrize("lateral_offset_m", PortPlacementSpec().offsets_m[:2])
def test_motion_matches_torch(condition, lateral_offset_m):
    scenario = load_scenario("scenarios/liver_biopsy.yaml")
    x_m, y_m, z_m = scenario.surface_center_rcm
    scenario = replace(scenario, surface_center_rcm=(x_m + lateral_offset_m, y_m, z_m))
    spec = MotionSpec.heldout(condition)
    reference = TorchMotion(spec, 1, "cpu", torch.Generator().manual_seed(42))
    sampled = {}
    for field in fields(MotionParameters):
        value = getattr(reference, field.name)[0]
        sampled[field.name] = value.item() if value.ndim == 0 else value.numpy().copy()
    motion = RespiratoryMotion(
        spec, np.random.default_rng(42), scenario, parameters=MotionParameters(**sampled)
    )
    times = torch.linspace(0, spec.horizon_s, 200)
    expected_rcm = np.stack([reference.offset(t[None])[0].numpy() for t in times])
    actual_rcm = np.stack([motion.offset(t.item()) for t in times])
    np.testing.assert_allclose(actual_rcm, expected_rcm, atol=1e-6, rtol=0)
    for lesion in scenario.lesions:
        center_rcm = np.add(scenario.surface_center_rcm, lesion.center_tissue)
        np.testing.assert_allclose(
            center_rcm + actual_rcm, center_rcm + expected_rcm, atol=1e-6, rtol=0
        )


@pytest.mark.parametrize(
    ("profile", "delay_s"),
    [
        ("em", (0, 0.04)),
        ("us_fast", (0.12, 0.16)),
        ("us_standard", (0.24, 0.40)),
        ("us_3d", (0.32, 0.48)),
    ],
)
def test_observer_matches_torch(profile, delay_s):
    control = ControlSpec()
    spec = MotionSpec.imaging(profile)
    rng = np.random.default_rng(42)
    dim, dt = control.action_dim, control.dt
    observer = DelayedNoisyObserver(spec, dim, rng)
    reference = TorchObserver(spec, 1, dim, "cpu", torch.Generator().manual_seed(42))
    initial_rcm = rng.random(dim, dtype=np.float32)
    observer.reset(initial_rcm)
    reference.reset(value=torch.from_numpy(initial_rcm[None]))
    assert spec.delay_steps == tuple(round(delay / dt) for delay in delay_s)
    assert spec.delay_steps[0] <= observer.delay <= spec.delay_steps[1]
    reference.delay.fill_(observer.delay)
    reference.noise_std.fill_(observer.noise_std)
    if not observer.every_step:
        reference.interval.fill_(observer.interval)
        reference.next_frame.fill_(observer.next_frame)

    noise_generator = torch.Generator().manual_seed(6)
    reference_noise = noise_generator.clone_state()
    for step in range(200):
        point_rcm = rng.random(dim, dtype=np.float32)
        time_s = (step - 1) * dt if step % 2 else None
        time = None if time_s is None else torch.tensor([time_s])
        noise = torch.randn(1, dim, generator=noise_generator)[0].numpy()
        expected_rcm = reference.observe(
            torch.from_numpy(point_rcm[None]), time, step_generator=reference_noise
        )[0]
        actual_rcm = observer.observe(point_rcm, time_s, noise=noise)
        np.testing.assert_allclose(actual_rcm, expected_rcm.numpy(), atol=1e-6, rtol=0)


def test_observation_and_history_match_torch():
    control = ControlSpec()
    length, dim = control.history_len, control.obs_dim
    history = HistoryBuffer(length, dim)
    reference = TorchHistoryBuffer(1, length, dim, "cpu")
    rng = torch.Generator().manual_seed(42)
    fill = torch.randn(1, dim, generator=rng)
    history.reset(fill[0].numpy())
    reference.reset(fill=fill)
    np.testing.assert_array_equal(history.get(), reference.get()[0].numpy())
    for _ in range(2 * length):
        fields_rcm = torch.randn(5, 1, control.action_dim, generator=rng)
        progress = torch.rand(1, generator=rng)
        expected = torch_build_step_obs(*fields_rcm, progress)
        actual = build_step_obs(*(field[0].numpy() for field in fields_rcm), progress.item())
        np.testing.assert_allclose(actual, expected[0].numpy(), atol=1e-6, rtol=0)
        history.push(expected[0].numpy())
        reference.push(expected)
        np.testing.assert_array_equal(history.get(), reference.get()[0].numpy())
