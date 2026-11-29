# T-12: Isaac Lab task (code only; runs in cloud session B)

Branch: `codex/T-12-isaac-task`. Stage 2. Plan sections 2, 10, 11. Depends on T-05.
Isaac Sim 5.1 + Isaac Lab 2.3; never run locally.

## Goal
An Isaac Lab direct-workflow task that reproduces the light environment with the dVRK PSM
model: same observation, action, phases, reward and metrics, so the light-environment
policies and evaluation carry over (research question 3).

## Files
- `isaac_task/__init__.py`, `isaac_task/needle_task_cfg.py`, `isaac_task/needle_task.py`,
  `isaac_task/psm_mapping.py`, `isaac_task/README.md`
- `cloud/session_b/checklist.md` (Korean is fine)
- `tests/test_psm_mapping.py` (pure PyTorch, runs in CI without Isaac)

## Requirements
- `psm_mapping.py` (pure PyTorch, no Isaac imports): `tip_rcm` <-> first three PSM joints
  (outer yaw, outer pitch, insertion) by spherical coordinates, wrist joints zero; joint
  limits and the `rcm` -> PSM base transform come from `common/task_spec.py`
  (`TODO(T-12)` values marked *(verify)*).
- The Isaac task reuses `common/` modules (motion, observation, reward) and the phase logic
  of `light_env` (factor shared pieces out of `light_env/needle_env.py` only if needed, with
  light-environment tests unchanged). The robot is driven by joint position targets from
  `psm_mapping`; the needle tip is a fixed offset frame on the tool.
- Tissue block and lesion markers are visual only (kinematic, no contact physics).
- Same `evaluate` interface: an adapter so `evaluation.evaluate` can run controllers on the
  Isaac task in the cloud.
- `README.md` and `checklist.md`: how to install, convert the dVRK PSM URDF (from
  `dvrk_model`) to USD, run a visual check and a 3-minute training smoke test.
- Isaac imports only inside `isaac_task/needle_task*.py`, so CI never imports Isaac.

## Tests
- Mapping round trip `tip -> joints -> tip` within 1e-9 m (float64) over the workspace.
- Joints of the planned path of each lesion are within the configured limits.
- Mapping agrees with `NeedleInsertionEnv` geometry (direction `tip / |tip|`).

## Acceptance (human, cloud session B)
Visual check video or screenshots, smoke-test throughput, and the oracle success rate on
the Isaac task, pasted in the pull request.

## Out of scope
Main Isaac experiment (sessions C and D), ROS.

## Amendments (decided during review)
- 2026-11-14 (review): `PSMSpec` is a standalone dataclass in `common/task_spec.py`, not a
  field of `TaskSpec`; all its values are provisional until verified on dVRK.
- 2026-11-14 (review): the Isaac task reuses the light environment by subclassing it; the
  light environment exposes `_move_tip` and `_is_clamped` hooks, and `evaluate` takes an
  optional `env_factory`.
- 2026-11-14 (human, recommended): merged before cloud session B; the session B results
  (visual check, throughput, oracle success) are added later as a pull request comment.
