"""Batched tissue translation in rcm (meters) and delayed point observations."""

import math

import torch

from common.task_spec import ControlSpec, MotionSpec


class RespiratoryMotion:
    """Precomputed variable breaths, cardiac motion and an optional persistent cough."""

    def __init__(
        self,
        spec: MotionSpec,
        num_envs: int,
        device,
        generator: torch.Generator,
        max_time_s: float | None = None,
    ):
        self.spec, self.num_envs = spec, num_envs
        self.device, self.generator = torch.device(device), generator
        max_time_s = spec.horizon_s if max_time_s is None else max_time_s
        self.max_time_s = max_time_s
        # One extra cycle covers the random starting phase.
        self.num_cycles = math.ceil(max_time_s / (spec.period_s[0] * (1 - spec.variation[1]))) + 2
        self.reset()

    def _uniform(self, bounds: tuple[float, float], shape: tuple[int, ...]) -> torch.Tensor:
        return (
            torch.rand(shape, device=self.device, generator=self.generator)
            * (bounds[1] - bounds[0])
            + bounds[0]
        )

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Resample all parameters, or only the selected environment rows."""
        ids = torch.arange(self.num_envs, device=self.device) if env_ids is None else env_ids
        count = ids.numel()
        spec = self.spec
        amplitude = self._uniform(spec.main_peak_to_peak_m, (count,))
        period = self._uniform(spec.period_s, (count,))
        variation = self._uniform(spec.variation, (count, 1))
        ratios = torch.stack(
            (
                torch.ones_like(amplitude),
                self._uniform(spec.tertiary_ratio, (count,)),
                self._uniform(spec.secondary_ratio, (count,)),
            ),
            dim=1,
        )
        sign = torch.randint(2, (count,), device=self.device, generator=self.generator) * 2 - 1
        ratios[:, 0] *= sign
        choices = torch.tensor(spec.waveform_exponents, device=self.device)
        exponents = choices[
            torch.randint(len(choices), (count,), device=self.device, generator=self.generator)
        ]
        cycle_amplitude = amplitude[:, None] * (
            1 + variation * self._uniform((-1, 1), (count, self.num_cycles))
        )
        cycle_period = period[:, None] * (
            1 + variation * self._uniform((-1, 1), (count, self.num_cycles))
        )
        cycle_starts = torch.cat(
            (torch.zeros(count, 1, device=self.device), cycle_period.cumsum(1)), dim=1
        )
        phase_s = self._uniform((0, 1), (count,)) * cycle_period[:, 0]
        cardiac_direction_rcm = torch.randn(count, 3, device=self.device, generator=self.generator)
        cardiac_direction_rcm /= cardiac_direction_rcm.norm(dim=1, keepdim=True)
        values = dict(
            amplitude=amplitude,
            period=period,
            ratios_rcm=ratios,
            exponents=exponents,
            cycle_amplitude=cycle_amplitude,
            cycle_period=cycle_period,
            cycle_starts=cycle_starts,
            phase_s=phase_s,
            cardiac_direction_rcm=cardiac_direction_rcm,
            cardiac_amplitude=self._uniform(spec.cardiac_amplitude_m, (count,)),
            cardiac_frequency=self._uniform(spec.cardiac_frequency_hz, (count,)),
            cardiac_phase=self._uniform((0, 2 * math.pi), (count,)),
            cough_time_s=self._uniform(spec.cough_time_s, (count,)),
        )
        for name, value in values.items():
            if not hasattr(self, name):
                setattr(
                    self,
                    name,
                    torch.empty(
                        (self.num_envs, *value.shape[1:]), dtype=value.dtype, device=self.device
                    ),
                )
            getattr(self, name)[ids] = value

    def offset(self, t: torch.Tensor) -> torch.Tensor:
        """Return [N, 3] tissue displacement in rcm, meters, at [N] times in seconds.

        Times must lie in the precomputed interval [0, max_time_s]. Breaths join
        at end of exhale, where the waveform and its first derivative are zero.
        """
        if torch.any((t < 0) | (t > self.max_time_s)):
            raise ValueError("time outside precomputed motion horizon")
        time = t + self.phase_s
        cycle = torch.searchsorted(self.cycle_starts.contiguous(), time[:, None], right=True) - 1
        start = self.cycle_starts.gather(1, cycle).squeeze(1)
        period = self.cycle_period.gather(1, cycle).squeeze(1)
        amplitude = self.cycle_amplitude.gather(1, cycle).squeeze(1)
        waveform = torch.sin(math.pi * (time - start) / period).pow(2 * self.exponents)
        offset_rcm = (amplitude * waveform)[:, None] * self.ratios_rcm
        cardiac = self.cardiac_amplitude * torch.sin(
            2 * math.pi * self.cardiac_frequency * t + self.cardiac_phase
        )
        offset_rcm += cardiac[:, None] * self.cardiac_direction_rcm
        if self.spec.cough_enabled:
            offset_rcm[:, 0] += (t >= self.cough_time_s) * self.spec.cough_step_m
        return offset_rcm


class DelayedNoisyObserver:
    """Delayed noisy imaging (meters), held for rounded control-step frame intervals."""

    def __init__(
        self,
        spec: MotionSpec,
        num_envs: int,
        dim: int,
        device,
        generator: torch.Generator,
        dt: float = ControlSpec().dt,
    ):
        if dt <= 0 or not 0 < spec.frame_rate_hz[0] <= spec.frame_rate_hz[1]:
            raise ValueError("dt and ordered frame rates must be positive")
        self.spec, self.num_envs = spec, num_envs
        self.device, self.generator = torch.device(device), generator
        self.buffer = torch.zeros(spec.delay_steps[1] + 1, num_envs, dim, device=self.device)
        self.delay = torch.empty(num_envs, dtype=torch.long, device=self.device)
        self.noise_std = torch.empty(num_envs, device=self.device)
        self.cursor = 0
        self.dt = dt
        self.every_step = spec.frame_rate_hz[0] * dt >= 1
        self.interval = torch.ones(num_envs, device=self.device)
        self.next_frame = torch.zeros(num_envs, device=self.device)
        self.clock = torch.zeros(num_envs, device=self.device)
        self.output = torch.zeros(num_envs, dim, device=self.device)
        self.reset()

    def reset(self, env_ids: torch.Tensor | None = None, value: torch.Tensor | None = None) -> None:
        """Resample selected rows; fill their history with value [selected N, dim] or zero."""
        ids = torch.arange(self.num_envs, device=self.device) if env_ids is None else env_ids
        self.delay[ids] = torch.randint(
            *(self.spec.delay_steps[0], self.spec.delay_steps[1] + 1),
            (ids.numel(),),
            device=self.device,
            generator=self.generator,
        )
        low, high = self.spec.observation_noise_std_m
        self.noise_std[ids] = low + (high - low) * torch.rand(
            ids.numel(), device=self.device, generator=self.generator
        )
        self.buffer[:, ids] = 0 if value is None else value
        self.output[ids] = 0 if value is None else value
        self.clock[ids] = 0
        if not self.every_step:
            low, high = self.spec.frame_rate_hz
            rate = low + (high - low) * torch.rand(
                ids.numel(), device=self.device, generator=self.generator
            )
            self.interval[ids] = (1 / (rate * self.dt)).round().clamp_min(1)
            self.next_frame[ids] = torch.floor(
                torch.rand(ids.numel(), device=self.device, generator=self.generator)
                * self.interval[ids]
            )

    def observe(
        self,
        true_value: torch.Tensor,
        time_s: torch.Tensor | None = None,
        *,
        step_generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Observe points (m, input frame) at per-environment times (s), or advance one step."""
        self.buffer[self.cursor] = true_value
        rows = (self.cursor - self.delay) % len(self.buffer)
        delayed = self.buffer[rows, torch.arange(self.num_envs, device=self.device)]
        self.cursor = (self.cursor + 1) % len(self.buffer)
        if self.every_step:
            noise = torch.randn(
                delayed.shape, device=self.device, generator=step_generator or self.generator
            )
            return delayed + noise * self.noise_std[:, None]
        steps = self.clock if time_s is None else (time_s / self.dt).round()
        due = steps >= self.next_frame
        if step_generator is None:
            noise = torch.randn(delayed[due].shape, device=self.device, generator=self.generator)
        else:
            noise = torch.randn(delayed.shape, device=self.device, generator=step_generator)[due]
        self.output[due] = delayed[due] + noise * self.noise_std[due, None]
        self.next_frame = torch.where(due, steps + self.interval, self.next_frame)
        self.clock = steps + 1
        return self.output.clone()
