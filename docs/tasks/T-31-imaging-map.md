# T-31: Imaging requirement map (plan 9a, E3)

Branch: `codex/T-31-imaging-map`. Stage 3. Plan sections 4, 8, 9a E3. Runs on the Mac CPU.
No training.

## Goal
Show how success and damage of each controller depend on imaging noise and latency, and
how good imaging must be to reach a target success rate (research question 6).

## Design
- Grid *(tune)*: observation noise std per axis {0, 0.5, 1.0, 1.5, 2.0, 2.5} mm (fixed
  value, not a range) x delay {0, 1, 2, 3, 5, 7, 10} steps at 25 Hz frame rate. Built from
  `MotionSpec` with `replace`, so no new imaging profile names are needed in the spec.
- Controllers: `pid_kalman` and any number of `policy:` checkpoints given on the command
  line (default: Mac `ppo_gru_realistic_seed0`; later the T-29 gated policy). Gated
  checkpoints work through `uses_gate`.
- Evaluation per cell: RETRACT on, `train` motion, episodes and seed *(tune)*, same for all
  controllers.
- Target success rate *(tune)*, default 50 %.

## Files
- `analysis/imaging_map.py` (command line; grid evaluation, CSV, heat maps, summary)
- `evaluation/evaluate.py` only if it needs to accept an explicit `MotionSpec`
- `common/task_spec.py` (grid, episodes, target rate, `# (tune)`)
- `tests/test_imaging_map.py`

## Requirements
1. Output `outputs/imaging_map/`: `cells.csv` (controller, noise_mm, delay_steps,
   success, full_success, damage_mm, target_error_mm, time_s), one heat map PNG per
   controller and metric (success, damage), and `summary.md` listing per controller the
   largest noise and latency (ms) cells that reach the target success rate.
2. Resume: skip cells already in `cells.csv`.
3. Policies trained on `realistic` imaging are out of distribution far from it; the summary
   says so.

## Tests
- Grid construction gives the expected `MotionSpec` values (noise fixed, delay fixed).
- Zero noise and zero delay make the observed waypoint equal the true one for a few steps
  (light environment check).
- Summary region extraction on a small synthetic table.
- A tiny run (2x2 grid, 1 episode, `pid_kalman`) writes all outputs.

## Acceptance (reviewer)
Tests and ruff pass; diff under about 400 lines. Full run after merge.

## Out of scope
Retraining per cell, frame-rate axis (later option), Isaac.
