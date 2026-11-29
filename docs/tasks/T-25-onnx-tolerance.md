# T-25: ONNX equivalence tolerance in the task spec

Branch: `codex/T-25-onnx-tolerance`. Stage 2. Plan section 9. Depends on T-22 (#44).

## Goal
The Mac session A run stopped after SAC+GRU (optimistic) trained for 5.7 h: ONNX export
check failed with `random_max_abs_diff` 2.13e-5 against a hard-coded 1e-5 (recorded
episodes: 8.2e-7). Actions are normalized to [-1, 1] and scaled by a 2 mm step limit, so
2e-5 is about 4e-5 mm of tip motion. Move the tolerance into `common/task_spec.py` and set
it to 1e-4 (decided by the human, 2026-11-23).

## Files
- `common/task_spec.py`, `export/check_equivalence.py`, `tests/test_export.py`

## Requirements
1. Add the tolerance (dimensionless, maximum absolute difference of normalized actions)
   to an existing or new spec in `common/task_spec.py`, value `1e-4`, marked *(tune)*.
2. `check_equivalence` reads it from the spec it receives; the error message and docstring
   name the value from the spec. No other hard-coded copy in `export/`.
3. Test tolerances in `tests/` may stay at 1e-5 where they compare MLP graphs; any test
   that checks `check_equivalence` itself uses the spec value.

## Tests
- `check_equivalence` raises when the difference exceeds the spec tolerance and passes
  when it is below (patch or construct a case; no long training).
- Existing export tests still pass.

## Acceptance (reviewer)
`ruff check . && ruff format --check . && pytest -m "not slow"` pass; the diff touches only
the files above and is small. Afterwards the human runs SAC+MLP session A on the Mac.

## Out of scope
SAC training settings, recurrent SAC combos (dropped from the Mac pilot: about 5.7 h per
combo on the CPU and SAC+GRU 13 to 17 % success).
