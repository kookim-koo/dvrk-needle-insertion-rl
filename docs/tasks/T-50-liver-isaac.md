# T-50: Liver in Isaac, liver-sampled training run and grid shot

Branch: `codex/T-50-liver-isaac`. Stage 3/4. Plan sections 5a, 9. Depends on T-49.

## Goal
Train `ppo_tcn_liver` in Isaac with the T-49 table and show the real liver in the 16-env grid
shot, so the slides show that training covered varied entry points on a liver.

## Design
- `isaac_task/needle_task.py`: optional `liver_mesh_path` (STL, from a CLI flag; never a
  default under the repository). When set together with a liver table, build one
  `UsdGeom.Mesh` prototype from `common.liver_mesh.load_stl` triangles (no external
  converter) and a point instancer with one instance per env, translated so that the env's
  sampled entry lies on the liver surface (table rotation and anchor). Opaque,
  `VideoSpec.tissue_color_rgb`. Remove it with `/Visuals` as today. Block wireframe and
  lesion sphere unchanged.
- `cloud/session_b/check_psm.py` / `record_isaac.py`: `--liver-table PATH`,
  `--liver-mesh PATH`; `--grid --liver` uses the `ppo_tcn_liver` checkpoint from
  `--isaac-out outputs/session_liver`.
- Session: `SessionLiverSpec(SessionCDSpec)` with combos `("ppo_tcn_liver",)`, imaging
  `("us_fast", "em")`, seeds `(0, 1, 2)`; `train_isaac.py --liver` and
  `run_all.sh --liver` write `outputs/session_liver/`, evaluate each job on the fixed
  scenario and on liver resets, plus PID-Kalman on liver resets. `run_all.sh --liver`
  needs `LIVER_TABLE` and `LIVER_MESH` set and fails early otherwise.

## Tests
- Visual layout helper (pure NumPy): instance translations put each env's entry on the
  liver surface within 1e-6 m, for a synthetic mesh and table.
- CLI parsing: `--liver` without the table path fails; `run_all.sh --liver` without the
  variables exits non-zero before training.

## Human check (cloud)
`record_isaac --grid --liver --preview`: the liver is upright (confirms
`LiverSpec.up_axis_liver`), the block sits under its surface, and the 16 livers sit at
visibly different heights and positions under the tool.

## Out of scope
Transparent liver rendering, ROS and RViz changes.
