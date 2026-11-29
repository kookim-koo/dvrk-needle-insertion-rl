"""Plan defaults and immutable specification contracts."""

from dataclasses import FrozenInstanceError, asdict, fields

import pytest

from common.task_spec import MotionSpec, TaskSpec


def test_plan_defaults():
    spec = TaskSpec.default()
    assert spec == TaskSpec()
    assert tuple(asdict(spec.control).values()) == (0.04, 0.002, 25, 13, 3, 0.01, 0.05)
    assert tuple(asdict(spec.phase).values()) == (
        0.020,
        0.005,
        (0.005, 0.020),
        0.0015,
        0.5,
        3.0,
        0.003,
        0.015,
        2.0,
        0.003,
        0.005,
        0.010,
    )
    assert asdict(spec.motion) == {
        "horizon_s": 90.0,
        "main_peak_to_peak_m": (0.005, 0.020),
        "secondary_ratio": (0.20, 0.40),
        "tertiary_ratio": (0.10, 0.25),
        "period_s": (3.0, 6.0),
        "variation": (0.15, 0.25),
        "waveform_exponents": (1, 2, 3),
        "cardiac_amplitude_m": (0.0005, 0.001),
        "cardiac_frequency_hz": (1.0, 1.3),
        "observation_noise_std_m": (0.0003, 0.001),
        "delay_steps": (1, 3),
        "frame_rate_hz": (25.0, 25.0),
        "cough_enabled": False,
        "cough_step_m": 0.010,
        "cough_time_s": (3.0, 8.0),
    }
    assert tuple(asdict(spec.reward).values()) == (1.0, 0.01, 0.5, 0.001, 0.01, 0.05, 1.0, 1000.0)
    assert tuple(asdict(spec.workspace).values()) == (
        10,
        (-0.06, 0.06),
        (-0.06, 0.06),
        (0.03, 0.20),
        (0.0, 0.24),
    )


def test_specs_are_frozen():
    spec = TaskSpec.default()
    for obj in (
        spec,
        spec.control,
        spec.phase,
        spec.motion,
        spec.reward,
        spec.workspace,
        spec.encoder,
    ):
        for item in fields(obj):
            with pytest.raises(FrozenInstanceError):
                setattr(obj, item.name, getattr(obj, item.name))


@pytest.mark.parametrize(
    ("name", "field_name", "value"),
    [
        ("fast_breath", "period_s", (2.5, 2.5)),
        ("large", "main_peak_to_peak_m", (0.025, 0.025)),
        ("irregular", "variation", (0.40, 0.40)),
        ("cough", "cough_enabled", True),
    ],
)
def test_heldout_changes_only_intended_field(name, field_name, value):
    expected = asdict(MotionSpec())
    expected[field_name] = value
    assert asdict(MotionSpec.heldout(name)) == expected


def test_unknown_heldout():
    with pytest.raises(ValueError, match="Unknown held-out motion"):
        MotionSpec.heldout("unknown")


@pytest.mark.parametrize(
    "name,noise,delay,rate",
    [
        ("optimistic", (0.0003, 0.001), (1, 3), (25.0, 25.0)),
        ("realistic", (0.0005, 0.0015), (2, 5), (10.0, 25.0)),
        ("degraded", (0.0025, 0.0025), (10, 10), (6.0, 6.0)),
    ],
)
def test_imaging_profiles(name, noise, delay, rate):
    from common.task_spec import spec_hash

    profile = MotionSpec.imaging(name)
    assert (profile.observation_noise_std_m, profile.delay_steps, profile.frame_rate_hz) == (
        noise,
        delay,
        rate,
    )
    assert MotionSpec.imaging("optimistic") == MotionSpec()
    assert (
        spec_hash(TaskSpec()) == "ec6d3c82f7211e0fff4386528240cf5a45482da322350de35e6de37c5ed98498"
    )
    for condition in ("fast_breath", "large", "irregular", "cough"):
        combined = MotionSpec.heldout(condition, profile)
        assert combined.frame_rate_hz == rate and combined.delay_steps == delay
        assert combined.observation_noise_std_m == noise
    with pytest.raises(ValueError, match="Unknown imaging"):
        MotionSpec.imaging("unknown")
