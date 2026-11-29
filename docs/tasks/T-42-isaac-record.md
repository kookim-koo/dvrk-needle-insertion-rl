# T-42: Session B update and Isaac comparison recording

Branch: `codex/T-42-isaac-record`. Stage 4. Plan section 9 (item 8). Depends on T-40 and
T-43 (rebase onto `main` after both merge; T-43 adds `SessionCDSpec` and touches
`cloud/session_b/evaluate_isaac.py`).

## Goal
1. Session B still evaluates on the old `optimistic`/`realistic` profiles with the old
   PPO+GRU checkpoint. Move it to the device profiles and the item 8 comparison set.
2. Record the item 8 comparison in Isaac: the same seed and slot for pid_kalman,
   `ppo_mlp`, `ppo_tcn`, `ppo_tcn_kf`, one camera frame per control step plus the T-40
   trajectory, so T-41 composes the video on the Mac. Nothing here runs on the Mac.

## Design
- `cloud/session_b/evaluate_isaac.py`: evaluation profiles from
  `SessionCDSpec.evaluation_profiles` (no profile tuple in the module). Session B's
  `run_all.sh` default policies: the light-env `ppo_mlp_us_fast`, `ppo_tcn_us_fast`,
  `ppo_tcn_kf_us_fast` seed-0 checkpoints under `$LIGHT_OUT` (default
  `outputs/batch13`; document the expected layout in the README).
- `cloud/session_b/record_isaac.py`: for each controller (pid_kalman plus `--policy`
  checkpoints, light-env or Isaac-trained), open the calibrated task with `num_envs` equal
  to `VideoSpec.record_num_envs` (tune; small), run `evaluate(..., recorder=...)`
  with the T-40 `TrajectoryRecorder` on the chosen imaging profile, condition and seed,
  and save an RGB frame every control step for the recorded slots to
  `<out>/<controller>/slot_<k>_frames/step_00000.png`, next to `slot_<k>.npz`. Reuse the
  camera placement and annotator warm-up from `cloud/session_b/visual_check.py` (factor
  the camera setup into a function both call). One camera view per environment slot: if
  Isaac Lab 2.3 only renders the viewer camera, record slot 0 only and say so in a
  `TODO(T-42)`.
- `--preview`: save one PNG of the camera view at reset and exit, so the human can check
  the angle before a full recording.
- Add `record_isaac` as an optional last step of `cloud/session_cd/run_all.sh`, using the
  Isaac-trained seed-0 checkpoints, and include the frames and trajectories in the
  archive.
- Constants (record imaging profile `us_fast`, condition `train`, seed 0, slots, frame
  size) in `VideoSpec`.

## Files
- `cloud/session_b/{evaluate_isaac.py,visual_check.py,record_isaac.py,run_all.sh,README.md}`
- `cloud/session_cd/run_all.sh`, `common/task_spec.py`
- `tests/test_session_b.py` or a new `tests/test_record_isaac.py`

## Tests (no Isaac)
- Evaluation profiles come from `SessionCDSpec` (no `optimistic`/`realistic` left in
  session B code).
- With a fake task whose `render()` returns a small array, `record_isaac` writes one PNG
  per recorded step and the frame count equals the trajectory length, for two controllers
  with the same seed (mock `open_task`).
- `--preview` writes exactly one PNG and no trajectory.
- `bash -n` on both run scripts.

## Acceptance (reviewer + human)
Tests and ruff pass; diff under about 400 lines. On the cloud host the human runs
`--preview` first and accepts the camera angle, then the recording; the archive opens
with T-41 on the Mac.

## Out of scope
The video compositor (T-41), training (T-43), multi-camera layouts.
