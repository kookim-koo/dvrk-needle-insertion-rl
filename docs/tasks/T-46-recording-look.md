# T-46: Readable Isaac recording (semi-transparent tissue, shading, side view)

Branch: `codex/T-46-recording-look`. Stage 4. Plan section 9 (item 8). Depends on T-45
(merged).

## Goal
The first cloud previews (driver 580, T-45 framing) show an opaque, flat-shaded tissue
block seen from above: the yellow lesion spheres inside it and the needle depth are
invisible, and the three faces have one color. Make the recording show the needle entering
the tissue and reaching the lesion.

## Files
- `common/task_spec.py`, `VideoSpec` (every value *(tune)*):
  - `tissue_color_rgb: tuple[float, float, float] = (0.6, 0.3, 0.3)` and
    `lesion_color_rgb = (1.0, 0.8, 0.0)` (moved from `isaac_task/needle_task.py`).
  - `tissue_opacity: float = 0.35` (1.0 is opaque).
  - `key_light_intensity: float = 3000.0`, `key_light_angles_rad: tuple[float, float] =
    (0.6, 0.8)` (elevation from the horizontal, azimuth about world `+z`), and
    `dome_light_intensity: float = 500.0`.
  - Default camera: the framing the human picked from the T-45 previews,
    `camera_eye_offset_world_m = (0.12, 0.12, 0.10)`,
    `camera_target_offset_world_m = (0.0, 0.0, 0.0)`. World `+z` is up (a larger `dz`
    looks more from above).
- `isaac_task/needle_task.py`: tissue and lesion marker materials take their colors and
  the tissue opacity from `VideoSpec` (`PreviewSurfaceCfg(..., opacity=...)`).
- `cloud/session_b/visual_check.py`, `setup_camera`:
  - Dome light with `dome_light_intensity`, plus one distant key light from
    `key_light_angles_rad` with `key_light_intensity`, so faces shade differently.
  - Turn on the carb render settings RTX real-time needs for fractional opacity
    (`/rtx/raytracing/fractionalCutoutOpacity`, and translucency if Isaac Sim 5.1 needs
    it). Leave `TODO(T-46): verify on cloud` next to them.
  - Keep the T-45 `--eye`/`--target` overrides working.
- `tests/test_record_isaac.py` (and any test that pinned the old default view).

## Tests
- Default `VideoSpec` framing: `setup_camera` with the fake task gives center + the new
  offsets; explicit `None` still gives the old diagonal rule.
- The key light direction computed from `key_light_angles_rad` is a unit vector pointing
  down (negative world `z`); unit test the pure helper that computes it.
- Spec sanity: `0 < tissue_opacity <= 1`, colors in [0, 1].

## Human check (cloud)
`record_isaac --preview` with defaults: the lesion is visible through the tissue, the
faces have different shades, the needle sits above the tissue in a side view. Send the
PNG.

## Out of scope
Per-slot cameras, video composition (T-41), training changes.
