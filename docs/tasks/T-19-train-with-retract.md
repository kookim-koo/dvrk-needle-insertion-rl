# T-19: Train with the RETRACT phase

Branch: `codex/T-19-train-with-retract`. Stage 2. Plan sections 5, 7. Depends on T-09, T-18.

## Goal
Comparison tables use evaluation with RETRACT as the primary result (2026-11-14). Learned
policies trained only up to the end of HOLD withdraw poorly (smoke run: 23 % complete
withdrawals). Train on the full cycle so the policies see RETRACT.

## Files
- `training/train.py`, `training/configs/*.yaml` (8 files)
- `tests/test_training.py`

## Requirements
- New config key `retract` (bool), passed to `NeedleInsertionEnv(..., retract=...)` for
  training. Set `retract: true` in all 8 configs; within one algorithm the configs still
  differ only in the encoder kind.
- Reward during RETRACT stays as T-18 defines it (same formula, no HOLD bonus); no new
  reward terms in this task.
- The resolved config written to the run directory records `retract`.
- End-of-training evaluation is unchanged (both modes, RETRACT primary).
- If the default step count must grow because episodes are about 10 s longer, change it
  in the configs (marked *(tune)*) and say so in the pull request.

## Tests
- A run with `retract: true` builds the environment with RETRACT (the phase id `RETRACT`
  appears during a short smoke run) and still trains and evaluates.
- `retract: false` remains supported (same smoke test passes).

## Output for the reviewer
The local smoke run of T-09 (`ppo_mlp`, seed 0, CPU, 200 000 transitions) repeated with
`retract: true`, next to the T-09 result: success, full success, retract completion,
target error.

## Out of scope
Reward shaping for withdrawal; changing environment, evaluation or baselines.
