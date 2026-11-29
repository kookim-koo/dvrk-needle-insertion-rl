# T-49: Liver-shaped reset sampling for training

Branch: `codex/T-49-liver-sampling`. Stage 3/4. Plan sections 5, 5a, 9. Depends on T-48
(merged or stacked). Isaac visuals and the cloud run are T-50.

## Goal
T-48 randomizes the block position, lesions and start tip, but entry points and lesions are
spread uniformly in a flat-topped box. Sample them from the real liver instead: entry points
on the liver's upper surface (so the surface height varies per env) and lesions that lie fully
inside the liver. The physics stays the 60 x 60 x 40 mm block (plan 5a), placed per env as
the local procedure region with its top at the sampled entry point.

## Design
- The mesh is `outputs/assets/liver/liver_a.stl` (real size, units mm, never committed, nor
  anything derived from it). Code takes paths as arguments; nothing under `outputs/` is read
  by default.
- `common/liver_mesh.py` (NumPy only, Python 3.10): `load_stl(path) -> (F, 3, 3)` float64
  triangles in meters (ASCII and binary STL; `LiverSpec.stl_unit_m` scales); no new
  dependency. `signed_distance(points, triangles)` (positive inside, closed mesh; parity ray
  test plus nearest-triangle distance), chunked so 43k triangles x a few thousand points runs
  in under a minute on a laptop.
- New `LiverSpec` in `common/task_spec.py` (standalone like `RandomizationSpec`, every value
  *(tune)*, so `spec_hash` is unchanged):
  - `stl_unit_m: float = 0.001`.
  - `up_axis_liver: tuple = (0.0, 0.0, 1.0)`: liver-frame axis that points out of the body
    (rcm `-z`). `TODO(T-49)`: the human confirms it on the T-50 preview.
  - `max_surface_tilt_rad: float = 0.35`: candidate entry triangles have their outward normal
    within this angle of `up_axis_liver`.
  - `patch_radius_m: float = 0.030`: candidates lie within this horizontal distance of the
    anchor (below).
  - `lesions_per_entry: int = 8`, `table_seed: int = 0`.
  - Lesion depth, diameter and margin come from `RandomizationSpec` (reuse, do not copy).
- `analysis/liver_table.py --mesh PATH --out PATH.npz`: builds the reset table once, offline.
  1. Rotate the liver frame so `up_axis_liver` maps to tissue `-z` (rcm axes otherwise
     aligned, rotation about the up axis = identity). Anchor = the highest point of the
     upward-facing surface nearest the mesh's horizontal centroid.
  2. Entry candidates: area-weighted points on upward-facing triangles within
     `patch_radius_m` of the anchor; keep only the topmost hit along the vertical (no
     points on overhangs).
  3. Per entry, rejection-sample `lesions_per_entry` lesions: center depth below the entry in
     `RandomizationSpec.lesion_depth_m`, horizontal offset inside the block half-width minus
     clearance (so the block physics still contains it), diameter in
     `lesion_diameter_m`; accept only if `signed_distance(center) >= radius + lesion_margin_m`.
  4. Save `entry_offset_m (M, 3)` (entry minus anchor, tissue axes), `center_tissue (M, 3)`
     (lesion center relative to its entry, tissue frame), `radius_m (M,)`, and the rotation
     and anchor (liver frame, meters) for T-50 visuals. Print M and the z spread in mm.
- `light_env/needle_env.py`: `randomization` also accepts a `LiverTable` (a small frozen
  dataclass of tensors loaded from the `.npz`, holding the `RandomizationSpec` it was built
  with). At each reset, per env: pick one row uniformly (explicit generator), set
  `surface_rcm = nominal + entry_offset_m` (now z varies too), use the row's lesion, compute
  the path with `path_geometry` exactly as T-48, and sample the start tip as T-48. No
  per-env Python loops. `None` and `RandomizationSpec` behave exactly as on T-48.
- Training: `training/configs/ppo_tcn_liver.yaml` = `ppo_tcn_rand.yaml` with
  `liver_table: <path>` instead of `randomize: true`; the trainer loads it. Evaluation gains
  `--liver-table PATH` (CSV column `randomized` = `liver`).

## Tests (synthetic mesh only; the real liver is never in tests)
- `load_stl` reads ASCII and binary STL of the same mesh to the same triangles.
- `signed_distance` on a generated closed ellipsoid matches the analytic sign for inside,
  outside and near-surface points.
- Table on the ellipsoid: every lesion satisfies the clearance, the depth range and the block
  bounds; every entry is upward-facing within `max_surface_tilt_rad` and within
  `patch_radius_m` of the anchor; entry z offsets are not all equal; same seed gives the same
  table.
- Env with the table: `surface_rcm` z differs across envs; lesion and path invariants from
  T-48 hold (`cross(direction, lesion_center_rcm) ~ 0`, start tip outside the tissue within
  `start_radius_m`); same seed, same draws; `None` and `RandomizationSpec` unchanged.

## Human check (Mac)
`python -m analysis.liver_table --mesh outputs/assets/liver/liver_a.stl --out
outputs/assets/liver/liver_table.npz` prints M (expect hundreds or more) and a surface
height spread of a few mm to about 20 mm. If M is tiny, `up_axis_liver` is wrong.

## Out of scope
Tilted local surfaces (the block stays axis-aligned with rcm), liver physics or contact,
Isaac visuals and the cloud run (T-50), ROS changes.
