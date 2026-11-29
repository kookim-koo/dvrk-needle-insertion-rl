# T-03: Respiratory motion and observation model

Branch: `codex/T-03-motion-model`. Stage 1. Plan section 4. Depends on T-02.

## Goal
Batched PyTorch generators for tissue motion and for the noisy, delayed observation of
a moving point.

## Files
- `common/target_motion.py`, `tests/test_target_motion.py`
- `analysis/plot_motion.py` (saves a 20 s plot of 4 environments to `outputs/`; not tested)

## Interface
```python
class RespiratoryMotion:
    def __init__(self, spec: MotionSpec, num_envs: int, device, generator: torch.Generator,
                 max_time_s: float = 30.0): ...
    def reset(self, env_ids: torch.Tensor | None = None) -> None   # resample parameters
    def offset(self, t: torch.Tensor) -> torch.Tensor               # [N] seconds -> [N, 3] m, rcm
class DelayedNoisyObserver:
    def __init__(self, spec: MotionSpec, num_envs: int, dim: int, device,
                 generator: torch.Generator): ...
    def reset(self, env_ids=None, value: torch.Tensor | None = None) -> None
    def observe(self, true_value: torch.Tensor) -> torch.Tensor     # [N, dim] -> [N, dim]
```
Motion per environment: tissue translation relative to the end-of-exhale pose.
- Respiratory waveform (Lujan model): `d(t) = A * cos(pi * t / T - phi) ** (2 n)`, so the
  tissue dwells near end of exhale (`d = 0`) and peaks at `A` (peak to peak).
- Main axis `+-x`, secondary `z`, tertiary `y`, with amplitude ratios sampled per plan.
- Breath-to-breath variation: precompute per-cycle amplitude and period multipliers for
  `max_time_s` and evaluate piecewise (vectorized; no Python loop over environments).
- Cardiac term: sinusoid on all three axes, random direction, amplitude and frequency.
- Cough (if enabled): one step of `cough_step_m` along `x` at a random time in 3 to 8 s.
- Observer: per-environment delay `k` in the spec range (ring buffer), then Gaussian
  noise with a per-environment std in the spec range. With `value` given, `reset` fills the
  buffer with it.

## Tests
- Same seed gives identical output; different environments get different parameters.
- `reset(env_ids)` changes only those environments.
- Over 60 s with variation disabled: main-axis peak to peak equals the sampled `A`
  (1 % tolerance), secondary and tertiary ratios within range, minimum close to 0.
- Dominant period from FFT within the sampled period (5 % tolerance).
- Observer with noise std 0: output equals the input exactly `k` steps earlier.
- Observer noise std estimated over 5000 steps within 10 % of the sampled std.
- Cough: exactly one jump of `cough_step_m` when enabled, none otherwise.

## Out of scope
Rotations of the tissue (stretch goal).

## Amendments (decided during review)
- 2026-11-11 (human, during T-05): the motion horizon is `MotionSpec.horizon_s = 90.0`;
  `RespiratoryMotion(max_time_s=None)` defaults to it (no hard-coded 30 s).
- 2026-11-11 (review): the cough time range lives in `MotionSpec.cough_time_s = (3.0, 8.0)`.
