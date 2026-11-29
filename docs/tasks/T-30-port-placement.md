# T-30: RCM (port) placement aligned with breathing (plan 9a, E2)

Branch: `codex/T-30-port-placement`. Stage 3. Plan sections 2, 3, 4, 9a E2. Runs on the
Mac CPU. No training.

## Goal
Test whether choosing the port (RCM) so that the needle path is aligned with the dominant
breathing direction reduces tissue damage, and recommend a port per lesion (research
question 5).

## Design
- Moving the port is equivalent to translating the tissue relative to the RCM:
  candidates are lateral offsets `(dx, dy)` of `surface_center_rcm` *(tune grid)*, written
  as scenario variants (in memory or under `outputs/`; not committed).
- Reachability: keep a candidate only if every lesion's planned path, including breathing
  excursions over the training motion ranges, stays inside the workspace box, insertion
  range and joint limits (`WorkspaceSpec`, `PSMSpec`); report rejected candidates.
- Predicted lateral motion per (candidate, lesion): sample the training motion model and
  compute the mean and RMS of `|m - (m . d) d|` in mm, where `m` is tissue displacement
  and `d` the unit path direction (both `tissue` frame). Pure computation.
- Measured: evaluate `pid_kalman` and the Mac `ppo_gru_realistic_seed0` checkpoint (path
  given on the command line) per candidate, RETRACT on, `train` motion, `realistic`
  imaging, per-lesion episodes *(tune)*, fixed seed. The policy was trained at the default
  port; mark those results out of distribution.

## Files
- `analysis/port_placement.py` (command line; candidates, reachability, prediction,
  evaluation, tables and a figure)
- `common/task_spec.py` (candidate grid, episodes, `# (tune)`)
- `tests/test_port_placement.py`
- `common/scenario.py` only if a helper is needed to build a translated scenario

## Requirements
1. Output `outputs/port_placement/`: `candidates.csv` (offset, reachable, reason),
   `prediction.csv`, `measured.csv`, `summary.md` with per-lesion Spearman rank correlation
   between predicted lateral motion and measured damage, and the recommended offset per
   lesion (lowest measured damage among candidates whose success is not worse than the
   default port by more than a margin *(tune)*).
2. Resume: skip evaluations whose CSV exists.
3. Units SI in code, mm only in outputs with `_mm` names; frames named.

## Tests
- Predicted lateral motion is zero for motion parallel to the path and equals `|m|` for
  perpendicular motion (synthetic directions).
- Translating the tissue changes the path direction as expected (`d = center / |center|`).
- Reachability rejects an offset that pushes a path outside the workspace.
- Summary picks the recommended candidate from a small synthetic measured table.

## Acceptance (reviewer)
Tests and ruff pass; diff under about 400 lines; a tiny run (2 candidates, few episodes)
produces all output files. Full run after merge.

## Out of scope
Webcam display of the recommendation, retraining at new ports, Isaac.
