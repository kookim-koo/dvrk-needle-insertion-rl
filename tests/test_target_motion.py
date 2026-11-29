"""CPU contracts for respiratory displacement and imaging observations."""

from dataclasses import replace

import pytest
import torch

from common.target_motion import DelayedNoisyObserver, RespiratoryMotion
from common.task_spec import MotionSpec


def motion(seed=12, **changes):
    return RespiratoryMotion(
        replace(MotionSpec(), **changes),
        4,
        "cpu",
        torch.Generator().manual_seed(seed),
        max_time_s=60,
    )


def observer(seed=12, **changes):
    return DelayedNoisyObserver(
        replace(MotionSpec(), **changes), 4, 3, "cpu", torch.Generator().manual_seed(seed)
    )


def test_seed_and_independent_environments():
    a, b = motion(), motion()
    for name, value in vars(a).items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(value, getattr(b, name))
    assert a.amplitude.unique().numel() == 4
    times = torch.ones(4)
    assert torch.equal(a.offset(times), b.offset(times))
    assert not torch.equal(a.offset(times), motion(13).offset(times))
    a, b = observer(), observer()
    for _ in range(5):
        assert torch.equal(a.observe(torch.ones(4, 3)), b.observe(torch.ones(4, 3)))
    assert a.noise_std.unique().numel() == 4


@pytest.mark.parametrize("factory", [motion, observer])
def test_partial_reset(factory):
    model = factory()
    if isinstance(model, DelayedNoisyObserver):
        model.observe(torch.ones(4, 3))
    before = {
        name: value.clone()
        for name, value in vars(model).items()
        if isinstance(value, torch.Tensor)
    }
    model.reset(torch.tensor([1, 3]))
    for name, previous in before.items():
        current = getattr(model, name)
        if name == "buffer":
            assert torch.equal(current[:, [0, 2]], previous[:, [0, 2]])
            assert torch.count_nonzero(current[:, [1, 3]]) == 0
        else:
            assert torch.equal(current[[0, 2]], previous[[0, 2]])
    name = "amplitude" if isinstance(model, RespiratoryMotion) else "noise_std"
    assert torch.all(getattr(model, name)[[1, 3]] != before[name][[1, 3]])


def test_waveform_ranges_and_fft():
    model = motion(variation=(0, 0), cardiac_amplitude_m=(0, 0))
    times = torch.arange(0, 60, 0.02)
    samples = torch.stack([model.offset(t.expand(4)) for t in times])
    ranges = samples.amax(0) - samples.amin(0)
    torch.testing.assert_close(ranges[:, 0], model.amplitude, rtol=0.01, atol=0)
    for axis, bounds in [(2, model.spec.secondary_ratio), (1, model.spec.tertiary_ratio)]:
        ratio = ranges[:, axis] / ranges[:, 0]
        assert torch.all((ratio >= bounds[0]) & (ratio <= bounds[1]))
    assert samples.abs().amin(0).max() < 1e-6
    spectrum = torch.fft.rfft(samples[:, :, 0] - samples[:, :, 0].mean(0), dim=0).abs()
    frequency = torch.fft.rfftfreq(len(times), d=0.02)[spectrum.argmax(0)]
    torch.testing.assert_close(1 / frequency, model.period, rtol=0.05, atol=0)


def test_variable_cycles_and_horizon():
    model = motion()
    assert torch.all((model.cycle_period / model.period[:, None] - 1).abs() <= 0.25)
    assert torch.all((model.cycle_amplitude / model.amplitude[:, None] - 1).abs() <= 0.25)
    assert model.cycle_period.std(dim=1).min() > 0
    assert torch.isfinite(model.offset(torch.full((4,), 60.0))).all()
    with pytest.raises(ValueError, match="horizon"):
        model.offset(torch.full((4,), 61.0))


@pytest.mark.parametrize("delay", [0, 1, 3])
def test_exact_delay_and_reset_value(delay):
    model = observer(delay_steps=(delay, delay), observation_noise_std_m=(0, 0))
    initial = torch.full((4, 3), -1.0)
    model.reset(value=initial)
    for step in range(12):
        actual = model.observe(torch.full((4, 3), float(step)))
        expected = max(-1, step - delay)
        assert torch.equal(actual, torch.full((4, 3), float(expected)))
    model.reset(torch.tensor([1]), value=torch.full((1, 3), 99.0))
    assert torch.all(model.buffer[:, 1] == 99)


def test_noise_standard_deviation():
    model = observer()
    samples = torch.stack([model.observe(torch.zeros(4, 3)) for _ in range(5000)])
    torch.testing.assert_close(
        samples.std(dim=0), model.noise_std[:, None].expand(4, 3), rtol=0.1, atol=0
    )


def test_cough_single_step():
    baseline = motion()
    coughing = motion(cough_enabled=True)
    times = torch.linspace(0, 10, 1001)
    difference = torch.stack(
        [coughing.offset(t.expand(4)) - baseline.offset(t.expand(4)) for t in times]
    )
    assert torch.count_nonzero(difference[:, :, 1:]) == 0
    jumps = torch.diff(difference[:, :, 0], dim=0)
    assert torch.all((jumps.abs() > 1e-7).sum(0) == 1)
    torch.testing.assert_close(jumps.sum(0), torch.full((4,), coughing.spec.cough_step_m))
    assert torch.count_nonzero(difference[0]) == 0
    low, high = coughing.spec.cough_time_s
    assert torch.all((coughing.cough_time_s >= low) & (coughing.cough_time_s <= high))
    baseline_x_rcm = torch.stack([baseline.offset(t.expand(4))[:, 0] for t in times])
    assert torch.diff(baseline_x_rcm, dim=0).abs().max() < 0.1 * baseline.spec.cough_step_m
    no_respiration = motion(main_peak_to_peak_m=(0, 0), cardiac_amplitude_m=(0, 0))
    assert torch.count_nonzero(no_respiration.offset(torch.full((4,), 10.0))) == 0


def test_low_frame_rate_hold_delay_and_partial_clock():
    a = observer(frame_rate_hz=(10, 10), delay_steps=(3, 3), observation_noise_std_m=(0, 0))
    b = observer(frame_rate_hz=(10, 10), delay_steps=(3, 3), observation_noise_std_m=(0, 0))
    changes = [[] for _ in range(4)]
    previous = torch.zeros(4, 3)
    assert a.next_frame.unique().numel() > 1
    for step in range(20):
        truth = torch.full((4, 3), float(step + 1))
        actual = a.observe(truth)
        assert torch.equal(actual, b.observe(truth))
        for env in range(4):
            if not torch.equal(actual[env], previous[env]):
                changes[env].append(step)
                assert actual[env, 0] == max(0, step + 1 - 3)
        previous = actual
    assert all(
        min(y - x for x, y in zip(c, c[1:], strict=False)) >= round(25 / 10) for c in changes
    )
    saved = a.next_frame.clone()
    a.reset(torch.tensor([1]), torch.full((1, 3), -1.0))
    assert torch.equal(a.next_frame[[0, 2, 3]], saved[[0, 2, 3]])
    assert a.clock[1] == 0 and (a.output[1] == -1).all()


def test_default_trajectory_matches_legacy_observer():
    from types import MethodType

    from common.scenario import load_scenario
    from common.task_spec import TaskSpec
    from light_env.needle_env import NeedleInsertionEnv
    from light_env.oracle import OracleController

    def legacy_observe(self, true_value, time_s=None):
        self.buffer[self.cursor] = true_value
        rows = (self.cursor - self.delay) % len(self.buffer)
        delayed = self.buffer[rows, torch.arange(self.num_envs)]
        self.cursor = (self.cursor + 1) % len(self.buffer)
        noise = torch.randn(delayed.shape, generator=self.generator)
        return delayed + noise * self.noise_std[:, None]

    scenario, spec = load_scenario("scenarios/liver_biopsy.yaml"), TaskSpec()
    a, b = [NeedleInsertionEnv(scenario, spec, 4, seed=12, retract=True) for _ in range(2)]
    b.observer.observe = MethodType(legacy_observe, b.observer)
    oracle = OracleController(spec)
    completed = 0
    for _ in range(round(spec.motion.horizon_s / spec.control.dt)):
        action = oracle.act(a.history.get(), a.state_info())
        first, second = a.step(action), b.step(action)
        for x, y in zip(first[:4], second[:4], strict=True):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
        for key, value in first[-1]["final_metrics"].items():
            torch.testing.assert_close(
                value, second[-1]["final_metrics"][key], rtol=0, atol=0, equal_nan=True
            )
        completed += first[-1]["final_metrics"]["env_ids"].numel()
        if completed >= a.num_envs:
            break
    assert completed >= a.num_envs
