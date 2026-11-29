# T-27: Session B setup, PSM conversion and visual check scripts

Branch: `codex/T-27-session-b-setup`. Stage 2. Plan sections 2, 10, 11. Depends on T-12,
T-26. Code runs only on an RTX cloud host; CI tests use fakes.

## Goal
Turn `cloud/session_b/checklist.md` items 1 to 5 into scripts so a paid cloud session is
short and repeatable: install, convert the PSM URDF to USD, check the converted robot
against the T-26 calibration, and record a visual run.

## Files
- `cloud/session_b/setup.sh` (install and version record)
- `cloud/session_b/convert_psm.py` (URDF -> USD)
- `cloud/session_b/check_psm.py` (Isaac tip vs `psm_mapping`)
- `cloud/session_b/visual_check.py` (one environment, video and screenshots)
- `cloud/session_b/README.md` (replaces the manual steps of `checklist.md`; keep the
  checklist as the acceptance list and tick-boxes)
- `tests/test_session_b_scripts.py` (no Isaac import)
- `isaac_task/needle_task_cfg.py` only if needed to accept the USD path, joint names and tool
  body name from the conversion output instead of hard-coded guesses.

## Requirements
1. `setup.sh`: idempotent; Python 3.11 virtual environment; Isaac Sim 5.1 and Isaac Lab
   2.3 pinned exactly, installed by their documented pip method; then
   `requirements/train.txt`. Refuse to run on a GPU without RT cores (A100, H100) with a
   clear message. Write `nvidia-smi`, driver, CUDA, Python, Isaac Sim, Isaac Lab, torch
   versions to `outputs/session_b/versions.json`. Mark any command or version you could not
   verify with `TODO(T-27): verify on cloud`.
2. `convert_psm.py --urdf PATH --meshes DIR --out DIR`: launch `AppLauncher` headless
   first; use Isaac Lab's URDF converter with fixed base, gravity off, self collision off,
   position drives; write USD and `psm_asset.json` (joint names in order, body names, joint
   limits, drive gains). Meshes resolve from the copied `dvrk_model` share directory.
3. `check_psm.py`: one environment; for a grid of yaw/pitch/insertion (wrists zero) set
   joint targets, settle, read the tool body pose and the needle tip as `NeedleTask` does;
   compare with `psm_mapping.joints_to_tip` under the calibrated `PSMSpec` from T-26's
   `calibration.json` (loaded at run time, `common/task_spec.py` unchanged). Report max and
   mean error (mm) and the steady-state tracking error of the position drives. Pass
   threshold *(tune)* in `common/task_spec.py`.
4. `visual_check.py`: one visible environment (headless with a camera is fine), oracle
   controller, RETRACT on, one episode per lesion; save MP4 or PNG frames and a CSV of the
   phase timeline and errors to `outputs/session_b/visual/`. No tissue contact physics.
5. Every script writes to `outputs/session_b/` (gitignored), skips steps whose outputs exist,
   and exits non-zero with a clear message on failure.

## Tests
- Shell syntax (`bash -n`) and argument parsing of each Python script with Isaac modules
  faked (`sys.modules`), checking that `AppLauncher` is created before `isaac_task.needle_task`
  is imported.
- `check_psm.py` comparison math on synthetic poses (known error is reported in mm).
- Loading T-26 `calibration.json` into a `PSMSpec` without changing defaults.

## Acceptance (human, cloud session B)
`versions.json`, `psm_asset.json`, the `check_psm` report and visual evidence pasted in the
pull request or a follow-up comment.

## Out of scope
Evaluation of controllers and training throughput (T-28).
