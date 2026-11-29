# T-52: Show the liver in fixed-scenario recordings

Branch: `codex/T-52-fixed-liver`. Stage 3/4. Plan sections 5a, 9. Depends on T-51.

## Goal
Liver visuals work only with liver-table resets (`--liver`). The fixed scenario (Session C/D
policies, start on the RCM-to-lesion axis, scenario lesions) must also be recordable with
the liver, as a 16-env grid and as single-env views, so the slides can compare fixed and
randomized starts on the same liver.

## Design
- Fixed placement: the liver sits so that its table anchor (`anchor_liver_m`, rotated by
  `rotation_liver_to_tissue`) is at the scenario tissue surface center, i.e. entry offset zero
  for every env. The scenario lesions lie inside the liver there (checked on the Mac with the
  real mesh: signed distances 7.9 to 31.7 mm for lesions 1 to 4).
- CLI (`check_psm.py` / `record_isaac.py`): `--liver-table` and `--liver-mesh` without
  `--liver` (and without `--rand`) now mean "fixed resets, liver drawn at the anchor".
  `--liver-table` alone stays an error without `--liver`. `--liver` keeps today's meaning.
  `--rand` with `--liver-mesh` stays an error.
- `isaac_task/needle_task.py` / `NeedleTaskCfg`: a `liver_table` field separate from
  `randomization`, so the visual can use the table's rotation and anchor while
  `randomization` is `None`. In fixed mode `LiverVisual.update` gets zero entry offsets
  (shape `(N, 3)`); in `--liver` mode it gets `core.entry_offset_rcm_m` as today. The box
  wireframe stays hidden whenever the liver is drawn (T-51).
- `record_isaac`: `--isaac-out` checkpoint selection follows the policy family, not the
  reset mode. Add `--checkpoints {cd,rand,liver}` (default: `rand` with `--rand`, `liver`
  with `--liver`, else `cd`) so `--liver --isaac-out outputs/session_rand --checkpoints rand`
  records the T-48 policies on liver resets.

## Tests
- Argument validation: the accepted and rejected flag combinations above.
- Fixed-mode layout: with zero entry offsets, `liver_instance_translations` places the anchor
  at the scenario surface center (synthetic mesh/table).
- `--checkpoints` selects the expected `policy.pt` paths for each family (fake directory tree).

## Human check (cloud)
`record_isaac --isaac-out outputs/session_cd --liver-table ... --liver-mesh ... --grid
--preview`: 16 livers at the same place under each tool, no box lines.

## Out of scope
Liver transparency, training changes.
