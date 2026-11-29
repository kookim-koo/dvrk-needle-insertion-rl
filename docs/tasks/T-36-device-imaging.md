# T-36: Device-based imaging profiles

Branch: `codex/T-36-device-imaging`. Stage 3. Plan sections 4, 9, 9a, 10. Depends on T-31.

## Goal
E3 showed that the best controller depends on imaging noise and delay (PID-Kalman wins with
short delay, PPO+GRU with about 150 ms or more). The profiles `optimistic`, `realistic` and
`degraded` are not tied to real devices. Add profiles named after measurement devices so the
results become a device-level recommendation (decided with the human, 2026-11-27). The old
profiles stay for comparison with earlier results.

## Profiles (per-axis noise std, delay in 25 Hz control steps, frame rate) *(tune)*

| name | noise std per axis | delay | frame rate | basis (plan section 4) |
|---|---|---|---|---|
| `em` | 0.2 to 0.45 mm | 0 to 1 step (0 to 40 ms) | 25 Hz | EM tracker (NDI Aurora): 0.3 to 0.7 mm error, 40 to 68 Hz |
| `us_fast` | 0.7 to 1.1 mm | 3 to 4 steps (120 to 160 ms) | 15 to 25 Hz | fast 2D ultrasound tracker (41 ms, 1.4 mm) plus system latency about 150 ms |
| `us_standard` | 0.4 to 0.7 mm | 6 to 10 steps (240 to 400 ms) | 10 to 20 Hz | accurate 2D ultrasound tracker (228 ms, 0.9 mm) plus system latency up to 400 ms |
| `us_3d` | 1.6 to 2.9 mm | 8 to 12 steps (320 to 480 ms) | 4 to 8 Hz | 3D ultrasound tracking (2.6 to 4.6 mm, CLUST 2014); evaluation only |

Mean 3D error is about 1.6 times the per-axis std. Values come from the human-approved table
above; keep them in `MotionSpec.imaging` only.

## Files
- `common/task_spec.py` (`MotionSpec.imaging` profiles; a tuple of trainable profiles and
  of all profiles, so other code does not repeat names)
- `analysis/session_a.py` (training profiles: `optimistic`, `realistic`, `em`, `us_fast`,
  `us_standard`; new option `--eval-imaging` with default `optimistic,realistic,degraded`
  for backward compatibility; the manifest records it)
- `evaluation/evaluate.py` (CLI choices from the spec tuple)
- `analysis/imaging_map.py` only if it hard-codes profile names
- `tests/` (new and updated)

## Requirements
1. Each new profile returns the table values exactly (SI units in code).
2. `us_3d` cannot be used for training (clear error); it can be evaluated.
3. `session_a` evaluates every trained combo on the `--eval-imaging` list; resume and
   manifest rules unchanged otherwise.
4. No change to existing profiles, results or tests.

## Tests
- Values of all four new profiles (noise in meters, delay steps, frame rate).
- `us_3d` rejected as a training profile; accepted for evaluation.
- `session_a --imaging em --eval-imaging em,us_3d` (dry run, fakes) trains once and
  evaluates exactly those profiles.
- Evaluate CLI accepts every profile name from the spec tuple.

## Acceptance (reviewer)
Tests and ruff pass; small diff.

## Out of scope
New encoders (T-37), Kalman input (T-38), Colab (T-39).
