# T-40: Per-step trajectory recording

Branch: `codex/T-40-trajectory-record`. Stage 4. Plan section 9 (item 8). Depends on nothing.

## Goal
The Isaac comparison (plan section 9, item 8) needs a same-seed side-by-side video of
pid_kalman, MLP, TCN and TCN + Kalman input, with an error graph. Define one per-step
trajectory format and record it from the shared evaluator, so the light environment
(on the Mac) and Isaac (through `isaac_task.needle_task.EvaluationAdapter`, T-42) write
the same files. T-41 composes videos from these files.

## Design
- New module `evaluation/trajectory.py` with a `TrajectoryRecorder` that `evaluate()`
  accepts as an optional keyword argument `recorder=None` (default behaviour unchanged).
  It records only the **first episode** of each environment slot in `env_ids` (default:
  slots `0 .. episodes_to_record - 1`). Only first episodes are same-seed comparable:
  later episodes start at different steps for different controllers, so the shared
  environment generator has advanced differently.
- Per control step and recorded slot, store (SI units, frames named):
  `step`, `time_s`, `phase` (int, ALIGN/INSERT/HOLD/RETRACT as in the env),
  `tip_rcm` (true tip, 3), `waypoint_true_rcm` (3), `tip_measured_rcm` and
  `waypoint_measured_rcm` (3 each: the noisy, delayed imaging values the newest
  observation was built from; expose them from the light env's imaging model as extra
  `state_info()` keys, additive only),
  `error_m` (‖tip − true waypoint‖), `action_norm` (action_dim), `damage_m` and
  `retract_damage_m` (cumulative, from the env state), `inside_tissue` (bool), and
  `joint_pos` (6, from `isaac_task.psm_mapping.tip_to_joints` on `tip_rcm`; that module is
  pure PyTorch and must stay importable without Isaac).
- Episode boundaries: a recorded episode ends at its auto-reset; also store the episode's
  final metrics row (the same row `evaluate()` returns) so files are self-describing.
- Output: one `.npz` per episode plus a small JSON sidecar (controller name, imaging
  profile, condition, seed, slot, lesion id, `spec_hash`, final metrics, field units).
  Writer and loader functions `save_trajectory(path, ...)` / `load_trajectory(path)`.
- Same-seed matching: two controllers evaluated with the same `seed`, `imaging`,
  `condition` and `num_envs` must give the recorded slots the same initial state, lesion
  tissue motion **and imaging noise/delay draws for the whole first episode**. Caution: the
  env draws from one shared generator, so when any slot auto-resets (at a different step
  for each controller) later draws for every other slot shift. Fix this only in recording
  mode (results with `recorder=None` must stay bit-identical to today, so batch 13 numbers
  remain valid), batched, without per-environment Python loops in the step path; e.g. a
  separate generator stream for reset draws, or pre-drawing the recorded slots'
  first-episode noise. State the chosen approach in the pull request.
- CLI: `python -m evaluation.evaluate ... --record DIR [--record-episodes K]`.
- Recording constants (default episodes to record) go in `common/task_spec.py`
  (new small `VideoSpec` dataclass; T-41 adds fields to it).

## Files
- `evaluation/trajectory.py` (new), `evaluation/evaluate.py` (recorder hook, CLI flags)
- `common/task_spec.py` (`VideoSpec`), `light_env/needle_env.py` only if needed for the
  measured tip or generator separation
- `tests/test_trajectory.py` (new)

## Tests
- Round trip: save then load gives identical arrays and metadata.
- Same seed, two controllers whose episodes end at different steps (e.g. oracle and a
  controller that never moves, `num_envs=4`, record 4 slots): for every recorded slot the
  initial `tip_rcm`, lesion id, the whole `waypoint_true_rcm` sequence and the measurement
  noise (`waypoint_measured_rcm` minus the delayed true waypoint) agree over the steps both
  episodes cover, even after other slots have reset.
- Consistency: the last recorded `damage_m * 1000` equals the episode's `damage_mm` in
  the metrics row (within 1e-4 mm); `success` recomputed from the recorded HOLD-phase
  errors with the same rule as the env equals the metrics row.
- `evaluate()` without a recorder returns exactly the same DataFrame as before.
- `joint_pos` within `PSMSpec` limits for an oracle episode.

## Acceptance (reviewer)
Tests and ruff pass; diff under about 400 lines; a recorded pid_kalman episode on
`us_fast` loads and has a monotonically non-decreasing `damage_m`.

## Out of scope
Video composition (T-41), Isaac camera recording (T-42), ROS / RViz replay.
