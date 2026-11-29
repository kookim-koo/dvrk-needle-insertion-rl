# T-02: Task specification and scenario geometry

Branch: `codex/T-02-task-spec`. Stage 1. Plan sections: 2, 3, 5, 6, 7.

## Goal
Single source of all task numbers, a scenario loader, and planned-path geometry.

## Files
- `common/__init__.py`, `common/task_spec.py`, `common/scenario.py`
- `scenarios/liver_biopsy.yaml`
- `tests/test_task_spec.py`, `tests/test_scenario.py`

## Interface
`common/task_spec.py` (frozen dataclasses, defaults = plan values):
- `ControlSpec`: `dt=0.04`, `step_limit_m=0.002`, `history_len=25`, `obs_dim=13`,
  `action_dim=3`.
- `PhaseSpec`: `assist_radius_m=0.020`, `full_auto_radius_m=0.005`,
  `align_tol_m=0.0015`, `align_hold_s=0.5`, `align_timeout_s=3.0`,
  `insert_speed_mps=0.003`, `gated_insert_speed_mps=0.015`, `hold_s=2.0`,
  `retract_clearance_m=0.005`, `takeover_jump_m=0.010`.
- `MotionSpec`: ranges from plan section 4 as `(low, high)` tuples in SI units
  (peak-to-peak main 0.005 to 0.020 m, period 3.0 to 6.0 s, and so on), waveform exponent
  choices `(1, 2, 3)`, cardiac amplitude and frequency ranges, observation noise std range
  0.0003 to 0.001 m, delay range 1 to 3 steps, `cough_enabled=False`, `cough_step_m=0.010`.
- `RewardSpec`: weights and scales from plan section 7.
- `WorkspaceSpec`: box in `rcm` `x, y in [-0.06, 0.06]`, `z in [0.03, 0.20]` and
  `insertion_range_m=(0.0, 0.24)`; mark all with `TODO(T-02): verify on dVRK`.
- `TaskSpec` aggregating the above; `TaskSpec.default()`.
- `MotionSpec.heldout(name)` returning modified specs for `"fast_breath"` (period 2.5 s),
  `"large"` (25 mm), `"irregular"` (variation 40 %), `"cough"` (`cough_enabled=True`).

`common/scenario.py`:
- `Lesion(id: int, center_tissue: tuple[float,float,float], diameter_m: float)`
- `Scenario(name, tissue_size_m, surface_center_rcm, lesions)`; `load_scenario(path)`
  from YAML (use `yaml.safe_load`).
- `PlannedPath(lesion_id, entry_tissue, direction_tissue, depth_m)`;
  `plan_paths(scenario) -> list[PlannedPath]`: the line from the RCM (origin of `rcm`) to
  the lesion center at end of exhale, intersected with the tissue top surface. Tissue axes
  are parallel to `rcm`, so a point `p_tissue` is `surface_center_rcm + p_tissue` in `rcm`.
- Plain Python and NumPy only in this file (it is imported by ROS nodes later).

## Tests
- Defaults equal the plan numbers; dataclasses are frozen.
- Held-out specs differ only in the intended fields.
- YAML loads into the expected lesions; every lesion sphere lies inside the tissue block.
- For every planned path: entry `z == 0` in `tissue`; RCM, entry and lesion center are
  collinear (cross product norm < 1e-9); `direction_tissue` is a unit vector pointing to
  `+z`; `depth_m` equals the entry-to-center distance.

## Out of scope
Motion, environments, ROS.
