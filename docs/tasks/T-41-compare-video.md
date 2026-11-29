# T-41: Side-by-side comparison video (Mac)

Branch: `codex/T-41-compare-video`. Stage 4. Plan section 9 (item 8). Depends on T-40.

## Goal
Compose the plan section 9 item 8 comparison video on the Mac from four T-40 trajectories
(pid_kalman, MLP, TCN, TCN + Kalman input; same seed, slot and imaging profile), so the
layout can be iterated without the cloud. Isaac frames (T-42) are optional; without them
each panel is drawn from the trajectory alone, so the tool works today on light-env
recordings.

## Design
- `analysis/compare_video.py`, CLI:
  `python -m analysis.compare_video TRAJ1 TRAJ2 TRAJ3 TRAJ4 --out video.mp4 [--labels ...]`
  where each `TRAJ` is a T-40 `.npz` path. If a directory `<traj stem>_frames/` with
  `step_00000.png ...` exists next to the trajectory (written by T-42), the panel shows
  those frames; otherwise it shows a side view drawn from the trajectory: tissue block
  outline and lesion (from the scenario), true waypoint, measured waypoint (faded), needle
  tip and needle shaft from the RCM. Axes in mm, `rcm` frame, fixed limits shared by all
  four panels. The tissue moves with respiration, so add one field to the T-40 recording:
  `tissue_origin_rcm` (3, the moving tissue-frame origin, from the env's `_geometry()`),
  exposed additively in `state_info()` and listed in `FIELD_UNITS`; trajectories without
  it (older files) draw the tissue at the scenario's rest position.
- Layout: 2 x 2 panels on top, one error graph below (all four `error_mm` curves vs time,
  phase bands shaded, a vertical cursor at the current time). Each panel overlays the
  label, current phase, `error_mm`, cumulative `damage_mm`; after the episode ends the panel
  freezes on its last frame with the final result (success / fail, `target_error_mm`,
  `damage_mm`).
- The four trajectories must share `seed`, `imaging`, `condition`, `slot` and `spec_hash`
  in their sidecars; refuse with a clear message otherwise. Duration = longest episode.
- Rendering: matplotlib only (Agg), frames written through `matplotlib.animation.FFMpegWriter`
  (`ffmpeg` on PATH; error message if missing). Also `--still STEP out.png` to save a single
  composed frame for quick layout checks.
- Constants (fps = 1 / control dt by default, figure size, dpi, colours per controller,
  playback speed) go in `VideoSpec` in `common/task_spec.py`.
- Keep frame composition a pure function `compose_frame(trajectories, step) -> Figure`
  so tests need no ffmpeg.

## Files
- `analysis/compare_video.py` (new), `common/task_spec.py` (`VideoSpec` fields)
- `evaluation/trajectory.py`, `light_env/needle_env.py` (the `tissue_origin_rcm` field only)
- `tests/test_compare_video.py` (new)

## Tests
- Four small synthetic trajectories (written with `save_trajectory`): `compose_frame` returns a
  figure with 5 axes; the overlay texts contain the right phase name and `error_mm` value
  for the given step; a finished episode shows its final result.
- Mismatched seed or imaging between inputs raises `ValueError`.
- A frames directory is used when present (synthetic 4 x 4 PNGs), the drawn view otherwise.
- `--still` writes a PNG of the expected pixel size.
- Video writing: a 5-step video is written when `ffmpeg` is on PATH
  (`pytest.mark.skipif(shutil.which("ffmpeg") is None)`).

## Acceptance (reviewer + human)
Tests and ruff pass; diff under about 400 lines. Reviewer runs the four light-env
recordings (pid_kalman, `ppo_mlp_us_fast`, `ppo_tcn_us_fast`, `ppo_tcn_kf_us_fast`, seed 0,
`us_fast`, train condition, slot 0) and sends the still and the video to the human, who
accepts the layout.

## Out of scope
Isaac frame capture (T-42), ROS / RViz replay, audio, titles beyond the overlays.
