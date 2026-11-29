# T-18: RETRACT phase in the light environment and evaluation

Branch: `codex/T-18-retract`. Stage 1 follow-up. Plan section 5 (phase 5), section 8.
Depends on T-05, T-06, T-07 (merged first).

## Goal
Measure the whole needle cycle, including withdrawal, in evaluation. Withdrawing while the
tissue breathes also causes lateral travel inside the tissue, so tissue damage and time are
underestimated while episodes stop at the end of HOLD. Training keeps ending after HOLD.

## Files
- `light_env/needle_env.py`, `common/task_spec.py`, `evaluation/evaluate.py`
- `tests/test_needle_env.py`, `tests/test_evaluate.py` (extend), `tests/test_task_spec.py`

## Requirements
- `NeedleInsertionEnv(..., retract: bool = False)`. With `False` the behavior is exactly as
  now (all existing tests unchanged and passing).
- With `retract=True`, after HOLD the phase becomes `RETRACT` (new phase id after `HOLD`).
  The waypoint moves back along the planned path, fixed in the `tissue` frame (so it keeps
  moving with the tissue, like INSERT and HOLD), at `PhaseSpec.retract_speed_mps`
  (new field, `0.003` *(tune)*), until it is `PhaseSpec.retract_clearance_m` above the entry
  point along the path. The episode then ends (`truncated`).
- RETRACT is not gated: `insert_gate` affects INSERT only.
- Success is unchanged (decided during HOLD). The 90 s horizon timeout still applies; a
  timeout during RETRACT keeps the HOLD-based success but is counted in a new boolean
  metric `retract_complete` (false if the episode ended before the clearance point).
- Metrics: `damage_mm` and `time_s` include RETRACT. Add `retract_damage_mm` (lateral travel
  inside tissue during RETRACT only) and `retract_complete` to `info["final_metrics"]`
  (with `retract=False`: `retract_damage_mm = 0`, `retract_complete = False`).
- Reward during RETRACT uses the same formula without the HOLD bonus.
- `evaluate(..., retract: bool = False)`, CLI flag `--retract`; output rows gain the
  `retract_damage_mm` and `retract_complete` columns; `summarize` reports their mean and
  the completion rate.
- No Python loops over environments in `step`; no new numbers outside `common/task_spec.py`.

## Tests
- Oracle with `retract=True`: phase sequence ALIGN, INSERT, HOLD, RETRACT, then reset.
- At the end of RETRACT the tip is outside the tissue, within `align_tol_m` of the point
  `retract_clearance_m` above the entry point along the path.
- Oracle, static motion, `retract=True`: success 100 %, total damage 0 (float tolerance),
  `retract_complete` true for all, and `time_s` longer than with `retract=False` by about
  `(depth + clearance) / retract_speed_mps`.
- `retract=False` gives identical trajectories and metrics to the current code.
- `evaluate(..., retract=True)` has the new columns; the CSV round-trips.

## Output for the reviewer
The T-07 comparison table rerun with `--retract` (oracle, pid, pid_kalman, gating; 100
episodes, `train`, seed 0), next to the existing table without retract.

## Out of scope
Training with RETRACT; changing controllers or gains.

## Amendments (decided during review)
- 2026-11-11 (human): with `retract=True`, `time_s` runs to the end of RETRACT; plan section 8
  amended accordingly. With `retract=False` it stays ALIGN start to HOLD end.
- 2026-11-14 (human): evaluation with RETRACT is the default for comparison tables from
  stage 2 on; `full_success` (T-09) reports insertion success and complete withdrawal.
- 2026-11-14 (human): "Training with RETRACT" moves into scope through T-19.
