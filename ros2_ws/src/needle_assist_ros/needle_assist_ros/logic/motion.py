"""Single-environment tissue translation and delayed imaging."""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from common.scenario import Scenario
from common.task_spec import ControlSpec, MotionSpec


@dataclass(frozen=True)
class MotionParameters:
    """Sampled breath, cardiac and cough parameters (meters, seconds, Hz, radians)."""

    amplitude: float
    period: float
    ratios_rcm: NDArray
    exponents: int
    cycle_amplitude: NDArray
    cycle_period: NDArray
    cycle_starts: NDArray
    phase_s: float
    cardiac_direction_rcm: NDArray
    cardiac_amplitude: float
    cardiac_frequency: float
    cardiac_phase: float
    cough_time_s: float


class RespiratoryMotion:
    """Translate the scenario's tissue and all its lesions together in rcm."""

    def __init__(
        self,
        spec: MotionSpec,
        generator: np.random.Generator,
        scenario: Scenario | None = None,
        *,
        parameters: MotionParameters | None = None,
        max_time_s: float | None = None,
    ) -> None:
        self.spec, self.generator, self.scenario = spec, generator, scenario
        self.max_time_s = spec.horizon_s if max_time_s is None else max_time_s
        self.reset(parameters)

    def reset(self, parameters: MotionParameters | None = None) -> None:
        """Use supplied parameters or sample a new trajectory for the horizon."""
        if parameters is not None:
            self.parameters = parameters
            return
        spec, rng = self.spec, self.generator
        cycles = math.ceil(self.max_time_s / (spec.period_s[0] * (1 - spec.variation[1]))) + 2
        amplitude = rng.uniform(*spec.main_peak_to_peak_m)
        period = rng.uniform(*spec.period_s)
        variation = rng.uniform(*spec.variation)
        cycle_amplitude = amplitude * (1 + variation * rng.uniform(-1, 1, cycles))
        cycle_period = period * (1 + variation * rng.uniform(-1, 1, cycles))
        direction_rcm = rng.standard_normal(ControlSpec().action_dim)
        self.parameters = MotionParameters(
            amplitude=amplitude,
            period=period,
            ratios_rcm=np.array(
                [
                    rng.choice((-1, 1)),
                    rng.uniform(*spec.tertiary_ratio),
                    rng.uniform(*spec.secondary_ratio),
                ]
            ),
            exponents=int(rng.choice(spec.waveform_exponents)),
            cycle_amplitude=cycle_amplitude,
            cycle_period=cycle_period,
            cycle_starts=np.r_[0, cycle_period.cumsum()],
            phase_s=rng.uniform(0, cycle_period[0]),
            cardiac_direction_rcm=direction_rcm / np.linalg.norm(direction_rcm),
            cardiac_amplitude=rng.uniform(*spec.cardiac_amplitude_m),
            cardiac_frequency=rng.uniform(*spec.cardiac_frequency_hz),
            cardiac_phase=rng.uniform(0, 2 * math.pi),
            cough_time_s=rng.uniform(*spec.cough_time_s),
        )

    def offset(self, t_s: float) -> NDArray:
        """Return tissue origin displacement in rcm meters at time t_s in seconds."""
        if not 0 <= t_s <= self.max_time_s:
            raise ValueError("time outside precomputed motion horizon")
        p = self.parameters
        time_s = t_s + p.phase_s
        cycle = np.searchsorted(p.cycle_starts, time_s, side="right") - 1
        phase = (time_s - p.cycle_starts[cycle]) / p.cycle_period[cycle]
        waveform = np.sin(math.pi * phase) ** (2 * p.exponents)
        offset_rcm = p.cycle_amplitude[cycle] * waveform * p.ratios_rcm
        cardiac = p.cardiac_amplitude * np.sin(
            2 * math.pi * p.cardiac_frequency * t_s + p.cardiac_phase
        )
        offset_rcm += cardiac * p.cardiac_direction_rcm
        if self.spec.cough_enabled and t_s >= p.cough_time_s:
            offset_rcm[0] += self.spec.cough_step_m
        return offset_rcm


class DelayedNoisyObserver:
    """Observe delayed points in meters, preserving the input frame."""

    def __init__(
        self,
        spec: MotionSpec,
        dim: int,
        generator: np.random.Generator,
        dt: float = ControlSpec().dt,
    ) -> None:
        if dt <= 0 or not 0 < spec.frame_rate_hz[0] <= spec.frame_rate_hz[1]:
            raise ValueError("dt and ordered frame rates must be positive")
        self.spec, self.generator, self.dt = spec, generator, dt
        self.buffer = np.empty((spec.delay_steps[1] + 1, dim))
        self.every_step = spec.frame_rate_hz[0] * dt >= 1
        self.reset()

    def reset(self, value: NDArray | None = None) -> None:
        """Resample imaging parameters and fill the delay buffer with a point in meters."""
        spec, rng = self.spec, self.generator
        self.delay = int(rng.integers(*spec.delay_steps, endpoint=True))
        self.noise_std = rng.uniform(*spec.observation_noise_std_m)
        self.buffer[:] = 0 if value is None else value
        self.output = self.buffer[0].copy()
        self.cursor = self.clock = 0
        if not self.every_step:
            rate = rng.uniform(*spec.frame_rate_hz)
            self.interval = max(1, round(1 / (rate * self.dt)))
            self.next_frame = int(rng.integers(self.interval))

    def observe(
        self, true_value: NDArray, time_s: float | None = None, *, noise: NDArray | None = None
    ) -> NDArray:
        """Observe an input-frame point (m) at time_s (s), with optional unit-normal noise."""
        self.buffer[self.cursor] = true_value
        delayed = self.buffer[(self.cursor - self.delay) % len(self.buffer)]
        self.cursor = (self.cursor + 1) % len(self.buffer)
        steps = self.clock if time_s is None else round(time_s / self.dt)
        if self.every_step or steps >= self.next_frame:
            if noise is None:
                noise = self.generator.standard_normal(delayed.shape)
            self.output = delayed + noise * self.noise_std
            if not self.every_step:
                self.next_frame = steps + self.interval
        self.clock = steps + 1
        return self.output.copy()
