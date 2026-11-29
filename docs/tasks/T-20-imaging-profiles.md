# T-20: Imaging profiles (optimistic, realistic, degraded)

Branch: `codex/T-20-imaging-profiles`. Stage 2. Plan section 4 (observation model).
Depends on T-10, T-11.

## Goal
The observation assumptions were optimistic compared with ultrasound tracking literature
(plan section 4). Make the imaging quality a named, selectable profile so that policies and
baselines are trained and evaluated under `optimistic` and `realistic` imaging, and
evaluated under `degraded`.

## Files
- `common/task_spec.py`, `common/target_motion.py` (`DelayedNoisyObserver`)
- `light_env/needle_env.py` (only to pass the profile through, if needed)
- `evaluation/evaluate.py`, `training/train.py`, `training/configs/*.yaml`
- `baselines/tune_gains.py`, `baselines/gains.yaml` (one section per profile), baseline
  registration
- `cloud/session_a/*.sh`, `analysis/summarize_runs.py`
- tests: `tests/test_target_motion.py`, `tests/test_task_spec.py`, `tests/test_evaluate.py`,
  `tests/test_baselines.py`, `tests/test_training.py`, `tests/test_session_a.py` (extend)

## Requirements
- New `MotionSpec` field `frame_rate_hz: tuple[float, float]` (default `(25.0, 25.0)`, so the
  default `TaskSpec` and its `spec_hash` are unchanged) and a classmethod
  `MotionSpec.imaging(name)` returning the defaults with the profile's noise, delay and frame
  rate from plan section 4: `optimistic` (= current defaults), `realistic`, `degraded`.
  Held-out motion conditions combine with any profile (`MotionSpec.heldout(name)` applied on
  top of the profile).
- `DelayedNoisyObserver`: per-environment frame rate sampled in the range; a new noisy,
  delayed measurement is produced only when a frame is due (frame interval measured in
  control steps from the environment's own clock, with a random initial phase); otherwise
  the previous output is held. Vectorized, no loops over environments.
- `evaluate(..., imaging="optimistic")` and CLI `--imaging`; rows get an `imaging` column;
  `summarize` groups by it.
- Training config key `imaging` (default `optimistic`); configs exist for both training
  profiles (16 files, or 8 files plus a CLI override — say which).
- Baseline gains tuned per profile; `pid`, `pid_kalman`, `gating` load the section for the
  evaluated profile. The Kalman measurement noise follows the profile.
- Session A: `run_all.sh --imaging optimistic,realistic` trains both profiles; evaluation
  covers profiles {optimistic, realistic, degraded} x the five motion conditions, with and
  without RETRACT (RETRACT primary). The summary has one table per (imaging, condition) and
  marks the training profile of each policy.
- No new numbers outside `common/task_spec.py`, configs and `gains.yaml`.

## Tests
- Profiles return the plan values; `optimistic` equals the defaults; default `spec_hash`
  unchanged.
- Observer at 25 Hz behaves exactly as before (existing tests unchanged).
- Observer at 10 Hz: the output changes at most once every `round(25 / 10)` steps per
  environment (hold), and the measured value equals the delayed truth when noise is 0.
- `evaluate` with each profile runs and labels rows; baselines load per-profile gains.

## Output for the reviewer
Baseline table (oracle, pid, pid_kalman, gating; 100 episodes, `train` motion, RETRACT) under
each of the three profiles.

## Out of scope
Camera fusion, non-rigid tissue, new reward terms.

## Amendments (decided during review)
- 2026-11-17 (human): the default `spec_hash` may change when `MotionSpec.frame_rate_hz` is
  added (no kept artifacts depend on the old hash). The requirement that the default hash
  stays unchanged is dropped; the default behavior (observations every step) must still be
  unchanged.
