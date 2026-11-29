# T-26: PSM calibration from the dVRK URDF (CPU, no Isaac)

Branch: `codex/T-26-psm-calibration`. Stage 2. Plan sections 2 and 10. Depends on T-12.

## Goal
Every `PSMSpec` value in `common/task_spec.py` is a placeholder (`TODO(T-12)`): identity
`rcm` -> base transform, zero tool-tip offset, guessed joint limits. Session B on a paid
cloud GPU should not be the first place they are checked. Compute them on the Mac from the
flattened PSM URDF that the human exports on Ubuntu, so session B only confirms that the
Isaac conversion matches.

## Inputs
- A flattened URDF (`robot_description` of the running dVRK PSM1 Classic simulation,
  exported by the human) under `outputs/psm_urdf/` (gitignored). Meshes are not needed here.
- The URDF may contain fixed, revolute, continuous and prismatic joints and `<mimic>`
  joints (the PSM pitch parallelogram).

## Files
- `isaac_task/urdf_kinematics.py` (pure NumPy; no Isaac, no ROS, no PyTorch requirement)
- `analysis/psm_calibration.py` (command line)
- `tests/test_urdf_kinematics.py`

## Requirements
1. `urdf_kinematics.py`: parse a URDF with the standard library XML parser; forward
   kinematics from the root link to any link for a dict of actuated joint values (meters,
   radians), honoring joint origin xyz/rpy, axis, joint type and mimic
   (`value = multiplier * master + offset`). Return 4x4 homogeneous transforms in the root
   frame. Report joint limits from the URDF.
2. `analysis/psm_calibration.py --urdf PATH [--tool-link NAME] [--out DIR]`:
   - Use the actuated joints `outer_yaw`, `outer_pitch`, `outer_insertion` (or the names
     present in the file; print the actuated joint list and fail clearly if a role cannot
     be matched; do not guess silently) with wrists at zero.
   - Find the RCM in the base frame as the least-squares intersection of the shaft lines
     (tool link z axis, or the axis the data shows, through the tool origin) over a grid of
     yaw/pitch/insertion within limits. Report the residual (mm).
   - Derive the `rcm` frame per `AGENTS.md`: origin at the RCM, `+z` along the shaft into
     the body at yaw = pitch = 0, `+x` toward positive yaw. Report `rcm_to_base_rotation`,
     `rcm_to_base_translation_m`, the yaw/pitch signs relative to `psm_mapping.tip_to_joints`,
     insertion zero (distance from RCM to tool origin at insertion 0) and URDF joint limits.
   - Compare `psm_mapping.joints_to_tip` (with the derived values) against URDF forward
     kinematics on the grid; report max position error (mm).
   - Write `calibration.json` and a short Markdown report to `--out`
     (default `outputs/psm_calibration/`). Do not edit `common/task_spec.py`; the reviewer
     proposes the new values in a follow-up after the human looks at the report.
3. Python 3.10 compatible; type hints; units in names and docstrings.

## Tests (synthetic URDF written in the test, no dVRK files)
- Forward kinematics of a small chain with known answer (revolute, prismatic, fixed, rpy
  origins) within 1e-9.
- Mimic joint follows multiplier and offset.
- A synthetic spherical RCM arm with a known RCM offset and rotation: the calibration
  recovers translation within 1e-6 m and rotation within 1e-6, and the mapping error is
  below 1e-6 m.
- Missing joint role raises a clear error.

## Acceptance
Reviewer: tests and ruff pass, diff under about 400 lines. Human: export the URDF on
Ubuntu, run the script on the Mac, paste the report into the pull request.

## Out of scope
Changing `PSMSpec` values, Isaac code, ROS code.
