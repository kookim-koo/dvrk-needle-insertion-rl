# T-47: Isaac grid shot of parallel environments

Branch: `codex/T-47-grid-shot`. Stage 4. Plan section 9 (item 8). Depends on T-46
(merged).

## Goal
A short clip for the talk that shows many PSM environments running the trained policy at
once, as during training, so the audience sees what parallel simulation means.

## Files
- `common/task_spec.py`, `VideoSpec` (*(tune)*): `grid_num_envs: int = 16`,
  `grid_env_spacing_m: float = 0.3`, `grid_camera_eye_offset_world_m =
  (0.9, 0.9, 0.8)` and `grid_camera_target_offset_world_m = (0.0, 0.0, 0.0)`, both
  relative to the mean of the environment origins in world meters.
- `cloud/session_b/check_psm.py`: `open_task(..., env_spacing_m=None)` sets
  `cfg.scene.env_spacing` when given.
- `cloud/session_b/visual_check.py`: `setup_camera` can frame the grid center (mean of
  `scene.env_origins`) instead of slot 0's tissue (keyword argument, default unchanged).
- `cloud/session_b/record_isaac.py`: `--grid` mode. Opens one task with `grid_num_envs`
  environments and `grid_env_spacing_m`, runs one controller (the first `--policy` or the
  `ppo_tcn` checkpoint from `--isaac-out`; error if none) for one episode per environment
  with `evaluate(...)`, every environment on its own lesion and motion as `evaluate`
  already assigns, and saves one RGB frame per control step to
  `<out>/grid/frames/step_00000.png`. `--preview --grid` saves `grid_preview.png` and
  exits. `--eye`/`--target` override the grid camera offsets in this mode.
- `cloud/session_b/README.md`: one paragraph and example command.
- `tests/test_record_isaac.py`.

## Tests
- With the existing fake task: `--grid` opens the task with `grid_num_envs` and the grid
  spacing, writes one PNG per step under `grid/frames`, and records only the one
  controller.
- `setup_camera` in grid mode targets the mean of the fake env origins plus the offset.
- `--grid` without any policy exits with a parser error.

## Human check (cloud)
`--preview --grid`: all 16 PSMs and tissues are in frame and do not overlap. Then record and
send the frames.

## Out of scope
Per-environment cameras, video composition (T-41 composes the frames on the Mac).
