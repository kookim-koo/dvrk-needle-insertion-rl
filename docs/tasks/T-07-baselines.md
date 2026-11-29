# T-07: Classical baselines (PID, PID plus Kalman filter, respiratory gating)

Branch: `codex/T-07-baselines`. Stage 1. Plan section 9. Depends on T-05, T-06.

## Files
- `baselines/__init__.py`, `baselines/pid.py`, `baselines/kalman.py`,
  `baselines/pid_kalman.py`, `baselines/gating.py`, `baselines/tune_gains.py`
- `baselines/gains.yaml` (written by the tuner, committed)
- `tests/test_baselines.py`

## Requirements
All controllers implement `evaluation.controller.Controller`, use only the observation
(newest step of the history) and never `info` ground truth, and are batched.
- `PIDController`: per-axis PID on the observed waypoint error, `dt` from `ControlSpec`,
  output converted to normalized action and clipped to `[-1, 1]`. Integrator with
  anti-windup clamp. Reset clears state per environment.
- `ConstantVelocityKalman` (`baselines/kalman.py`): per-axis state `[position, velocity]`,
  batched; process and measurement noise as constructor arguments.
- `PIDKalmanController`: filters the observed waypoint position (tip plus observed error),
  predicts it `delay_steps + 1` ahead (`delay_steps` = 2, the nominal delay) and adds the
  predicted waypoint velocity as feedforward.
- `GatingController` (`uses_gate = True`): tracks with PID+Kalman, and returns a gate that
  is true when the estimated tissue speed is below a threshold and the estimated
  displacement is within a band of its running minimum (end of exhale). During INSERT the
  environment then advances quickly only while gated.
- `tune_gains.py`: grid search over `kp` and `kd` (and the gate thresholds) with
  `evaluate` on 32 environments, objective `target_error_mm` mean plus a penalty for
  failures; writes `baselines/gains.yaml`. Registers all three controllers in the
  evaluation registry, loading gains from that file.

## Tests
- PID drives a static target error below 0.5 mm.
- Kalman: after convergence on a noiseless constant-velocity signal, velocity estimate
  error under 1 % and one-step prediction error under 1e-6 m.
- Gating: gate is false while the simulated tissue moves fast, true near end of exhale.
- Each controller reaches success rate above 0 in the `train` condition (sanity only).

## Acceptance (human, not CI)
`summarize` table for `pid`, `pid_kalman`, `gating`, `oracle` under `train`; expected
ordering on target error: oracle < pid_kalman < pid. Paste it in the pull request.

## Amendments (decided during review)
- 2026-11-11 (human): baselines may read `info["tip_rcm"]` (robot proprioception) but never
  target ground truth such as `info["waypoint_true_rcm"]`.
- 2026-11-11 (human): PID plus Kalman tracks the `delay_steps + 1` prediction with no separate
  velocity feedforward (the feedforward is contained in the prediction; adding it again
  double-counts one step). The nominal delay is `round(mean(MotionSpec.delay_steps))`.
- 2026-11-11 (review): the tuner objective is NaN-safe and also searches the Kalman process
  noise; the measurement noise comes from the spec.
- 2026-11-11 (review): gating estimates tissue displacement from the filtered waypoint minus
  the scripted insertion, with a running minimum over one longest breathing period.
- 2026-11-11 (result): the expected ordering on target error was a tie (pid_kalman 1.323 mm,
  pid 1.319 mm); pid_kalman is better on success (80 % vs 68 %) and damage.
