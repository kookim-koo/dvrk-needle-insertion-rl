# T-45: Configurable Isaac camera framing for recording

Branch: `codex/T-45-camera-framing`. Stage 4. Plan section 9 (item 8). Depends on T-42
(merged).

## Goal
The human checks the camera view with `record_isaac --preview` on a paid cloud instance.
Today `setup_camera` places the eye at `center + |size_tissue|` on every world axis, so
changing the view needs a code change and a push. Make the framing a spec value with a
command-line override, so a new preview is one command.

## Files
- `common/task_spec.py`: in `VideoSpec`, add
  - `camera_eye_offset_world_m: tuple[float, float, float] | None = None` *(tune)*:
    eye position relative to the tissue top-surface center, world frame, meters.
    `None` keeps today's rule (tissue diagonal length on each axis).
  - `camera_target_offset_world_m: tuple[float, float, float] = (0.0, 0.0, 0.0)`
    *(tune)*: look-at point relative to the same center.
- `cloud/session_b/visual_check.py`: `setup_camera(task, resolution=None, *, eye_offset_world_m=None,
  target_offset_world_m=(0, 0, 0))` uses them; defaults reproduce today's view exactly.
  `main` passes the `VideoSpec` values.
- `cloud/session_b/record_isaac.py`:
  - `--eye DX DY DZ` and `--target DX DY DZ` (floats, meters, world frame, relative to the
    tissue top-surface center), defaulting to the `VideoSpec` values; passed to
    `setup_camera` for both `--preview` and recording (`FrameRecorder`).
  - `--isaac-out` currently selects checkpoints with `VideoSpec.record_imaging`; use
    `args.imaging` instead so `--isaac-out ... --imaging em` picks the em-trained policies.
  - `--preview` writes `preview.png` and also prints the eye and target in world meters.
- `cloud/session_b/README.md`: a short "camera framing" paragraph with an example
  preview loop.
- `tests/test_record_isaac.py`.

## Tests
- `setup_camera` with a fake task (fake `sim.set_camera_view`, `scene.env_origins`,
  `core`, `psm`; patch `transform_points` and the dome-light import if needed): default
  arguments give exactly today's eye and target; explicit offsets give center + offset.
- `record_isaac` parses `--eye`/`--target` and passes them to `setup_camera` in both
  preview and recording mode (extend the existing fake-task test).
- `--isaac-out` with `--imaging em` selects the `*_em_seed<record_seed>` jobs.

## Out of scope
Per-slot cameras, lighting changes, video composition (T-41).
