# T-35: dVRK joint names in PSM calibration; launch PSM without the SUJ include

Branch: `codex/T-35-dvrk-names-launch`. Stage 2/3. Plan section 2. Depends on T-26, T-01.

## Goal
Two small fixes found with the real dVRK 2.4.0 files on Ubuntu (2026-11-26).

1. The flattened PSM1 Classic URDF (`urdf/Classic/PSM1.urdf.xacro`, 17 joints) names the
   first three joints `yaw`, `pitch`, `insertion` (mimic joints `pitch_1`..`pitch_5` follow
   `pitch`); links are prefixed `PSM1_`, the needle tip link is `PSM1_tool_tip_link`.
   `analysis/psm_calibration.py` only matches `outer_yaw`, `outer_pitch`,
   `outer_insertion` (or names ending with them), so it fails on the real file. With the
   joints renamed by hand the calibration gave an RCM fit RMS of 0.001 mm and a mapping error
   of 0.003 mm.
2. `./scripts/run.sh dvrk` still fails: dVRK's `arm_state_publishers.launch.py` builds
   `urdf/ClassicSUJ.urdf.xacro` (missing slash, same Humble `PathJoinSubstitution` issue as
   T-01) although `suj` is false.

## Files
- `analysis/psm_calibration.py`, `tests/test_urdf_kinematics.py`
- `scripts/dvrk_psm.launch.py`, `tests/test_ubuntu_scripts.py` (static checks only),
  `docs/setup_ubuntu.md` (one paragraph)

## Requirements
1. Role matching accepts, per role, the names `outer_yaw`/`yaw`, `outer_pitch`/`pitch`,
   `outer_insertion`/`insertion`, exactly or after a `_` or `/` prefix (for example
   `PSM1_yaw`). Actuated (non-mimic, non-fixed) joints only. Still fail clearly when a role
   matches zero or several joints, listing the candidates. Do not match `pitch_1` etc.
   (they are mimic joints) or `wrist_pitch` (a different role).
2. `scripts/dvrk_psm.launch.py` no longer includes `arm_state_publishers.launch.py`.
   Instead it starts `robot_state_publisher` itself in the arm namespace with
   `robot_description` from `xacro` on `<dvrk_model share>/urdf/<generation>/<arm>.urdf.xacro`
   (each path part its own segment, as in T-01) and remaps `joint_states` to the dVRK joint
   state topic of the arm (`measured_js`). Mark the topic name and any rate parameter
   `TODO(T-35): verify on Ubuntu`. Keep `dvrk_system` and RViz as they are.
3. `docs/setup_ubuntu.md`: how to export the flattened URDF with `xacro` (the command that
   worked) and that `TOOL_LINK` is `PSM1_tool_tip_link`.

## Tests
- Calibration on a synthetic URDF with dVRK-style names (`yaw`, `pitch` with mimic
  `pitch_1`, `insertion`, `wrist_pitch`) succeeds and maps roles correctly; a URDF with two
  joints ending in `_yaw` that are both actuated fails with both names in the message.
- Existing calibration tests unchanged.
- `dvrk_psm.launch.py` parses with Python and contains no `arm_state_publishers` include
  (static check; ROS is not available in CI).

## Acceptance
Reviewer: tests and ruff pass, small diff. Human (Ubuntu): `./scripts/run.sh dvrk` shows
PSM1 in RViz and the arm follows Power On / Home in the dVRK console; the Mac calibration
runs on the unmodified `psm1.urdf`.

## Out of scope
Changing `PSMSpec` defaults (follow-up after session B), SUJ, other arms.

## Amendments (decided during review)
- 2026-11-26, Ubuntu check: the launch ran without the SUJ error, but RViz showed a white
  model. Before homing, `/PSM1/measured_js` is empty, so `robot_state_publisher` had no
  joints; the old dVRK include filled this gap with a joint state publisher. Added
  `joint_state_publisher` in the arm namespace (sources `measured_js`, `jaw/measured_js`,
  zeros until data arrives). The second terminal could not see the nodes because the user
  shell sets `ROS_LOCALHOST_ONLY=1` while `run.sh` starts with a clean environment; `run.sh`
  now forwards `ROS_DOMAIN_ID` and `ROS_LOCALHOST_ONLY`. Homing in the simulated console
  (empty tool list) is still open.
- 2026-11-26, Ubuntu result after #58: `./scripts/run.sh dvrk` starts dVRK, the state
  publishers and RViz; the arm is shown in color before homing; a second terminal sees 56
  `/PSM1/` topics. Needed on this machine: stop leftover `SUJ_joint_state_publisher`
  processes from earlier failed launches, and turn off `ROS_LOCALHOST_ONLY=1` in
  `~/.bashrc` (with it, other terminals could not discover `dvrk_system`). Homing in the
  simulated console (empty tool list) remains open for the ROS demo stage (T-14 to T-16).
