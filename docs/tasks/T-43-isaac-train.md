# T-43: Isaac Lab training runner (sessions C/D)

Branch: `codex/T-43-isaac-train`. Stage 4. Plan section 9 (item 8). Depends on T-28
(session B code, merged). Independent of T-40 to T-42.

## Goal
Plan section 9, item 8, compares four controllers in Isaac: pid_kalman, MLP, the
representative temporal encoder and that encoder with Kalman input. The human picked
**TCN** as the representative (batch 13). Sessions C/D train `ppo_mlp`, `ppo_tcn` and
`ppo_tcn_kf` in Isaac Lab with 3 seeds each, export ONNX and run the 100-episode
evaluation, in one resumable command on a rented RTX Linux host. Nothing here runs on
the Mac; local tests cover only the pure logic.

## Design
- `cloud/session_cd/train_isaac.py`: train one `(combo, imaging, seed)` on the calibrated
  Isaac task. Reuse `cloud.session_b.check_psm.open_task`/`task_arguments` and the skrl
  PPO loop already written in `cloud/session_b/throughput.py` (factor the shared loop
  into a function both use instead of copying it; keep throughput's behaviour the same).
  Same config files as the light env (`training/configs/ppo_<combo>.yaml`), same
  `training.models.make_models`, same checkpoint layout as `training/train.py`
  (`policy.pt`, `config.yaml`, `training.json`, `trained.done`), so `export.export_onnx`,
  `export.check_equivalence` and `evaluation` work unchanged on the result. Record the
  Isaac and skrl versions in `training.json`.
- `cloud/session_cd/run_all.sh`: environment variables as in `cloud/session_b/run_all.sh`
  (`PSM_URDF`, `TOOL_LINK`, `DVRK_MODEL_SHARE`), reuses session B setup/calibration/
  conversion outputs if present (runs them otherwise), then for every job: train ->
  export -> equivalence -> 100-episode evaluation with `cloud/session_b/evaluate_isaac.py`
  on the evaluation profiles -> archive `outputs/session_cd/session_cd.tgz` (checkpoints,
  ONNX, CSVs, logs; no USD or meshes). Step markers make reruns skip finished work.
- Job list and settings in `common/task_spec.py` (new `SessionCDSpec`): combos
  (`ppo_mlp`, `ppo_tcn`, `ppo_tcn_kf`), training imaging (`us_fast`; one profile keeps the
  bill small, the light results showed `us_fast` training transfers best for TCN),
  seeds (0, 1, 2), `num_envs` (tune), steps scale (tune), evaluation episodes 100.
  Mark guesses `(tune)`.
- `--estimate`: before training, run a timed 2-minute probe (reuse the throughput loop)
  and print the projected wall time for the whole job list, so the human can stop before
  paying for a long run. `--smoke`: tiny steps for a first end-to-end check.
- GPU host only: `--device cuda` default; fail fast with a clear message if no CUDA.

## Files
- `cloud/session_cd/{__init__.py,train_isaac.py,run_all.sh,README.md,checklist.md}` (new;
  README in Korean like `cloud/colab/README.md`, short)
- `cloud/session_b/throughput.py` (use the shared loop), `common/task_spec.py`
- `tests/test_session_cd.py` (new)

## Tests (no Isaac, no GPU)
- Job expansion: 3 combos x 1 profile x 3 seeds = 9 jobs with distinct output dirs.
- Resume: a job with `trained.done`, `export.done` and its evaluation CSV is skipped;
  a job missing only the evaluation reruns only evaluation (mock the step functions).
- Estimate arithmetic: given a measured transition rate and the spec, the projected time
  equals the hand-computed value.
- Imports: `cloud.session_cd.train_isaac` imports without Isaac installed (Isaac imports
  inside functions, as in session B).
- `bash -n cloud/session_cd/run_all.sh` passes.

## Acceptance (reviewer)
Tests and ruff pass; diff under about 400 lines; throughput behaviour unchanged (its
existing tests pass). Human acceptance on the cloud host: `--smoke` completes end to end,
then `--estimate` output is reported before the full run.

## Out of scope
Video recording (T-42), comparison video (T-41), SAC, training on other imaging profiles.
