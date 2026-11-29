# T-09: skrl models, environment wrapper and train.py

Branch: `codex/T-09-training`. Stage 2. Plan sections 6, 7, 9, 10. Depends on T-05, T-06,
T-08.

## Goal
Train PPO and SAC policies with any of the four encoders on the light environment, with
the same code path on CPU, a local GPU and the cloud.

## Files
- `training/__init__.py`, `training/env_wrapper.py`, `training/models.py`,
  `training/train.py`, `training/policy_controller.py`
- `training/configs/{ppo,sac}_{mlp,lstm,gru,transformer}.yaml` (8 files, generated from
  two base files is fine)
- `tests/test_training.py`; add `skrl` to `requirements/ci.txt`

## Requirements
- `env_wrapper.py`: a skrl `Wrapper` around `NeedleInsertionEnv` (torch tensors, no Gym
  copies). Observation space is the flattened history (`25 * 13`); action space `[-1, 1]^3`.
  Pass `terminated` and `truncated` separately (timeout and HOLD end are truncation).
- `models.py`: policy (Gaussian, state-independent log std, tanh-free; actions clipped by
  the environment), value (PPO), and two Q critics (SAC) — each reshapes the flat input to
  `[N, 25, 13]` and uses `make_encoder(kind)`; heads are small MLPs.
- Within one algorithm, all encoders use the same hyperparameters and the same total
  environment steps (from the config). Numbers live in the YAML configs (marked *(tune)*).
- `train.py --config <yaml> --seed <int> --device <str> [--num-envs N] [--steps N]
  [--out outputs/runs/<name>]`: writes checkpoints, TensorBoard logs, the resolved config
  and, at the end, an evaluation CSV via `evaluation.evaluate` (100 episodes, `train`).
- Deterministic given seed on CPU.
- `policy_controller.py`: registers `policy:<checkpoint path>` in the evaluation registry;
  acts with the deterministic (mean) action, `uses_gate = False`.

## Tests
- Wrapper: spaces, shapes, dtypes; auto-reset passes through; reward finite.
- Every model for every encoder: forward shapes for N in {1, 4}.
- Smoke training: PPO and SAC with `mlp`, 4 environments, about 2 000 steps on CPU, under
  about 20 s each; checkpoint written; reloaded policy acts through the registry and
  `evaluate` returns rows. Longer runs marked `slow`.
- Same seed twice on CPU gives identical first-iteration losses.

## Out of scope
Cloud scripts (T-11), ONNX (T-10), Isaac (T-12).

## Amendments (decided during review)
- 2026-11-14 (human): the end-of-training evaluation runs both modes, with RETRACT
  (primary) and without (reference): 100 episodes each, `train` condition, two CSVs.
- 2026-11-14 (human): add `full_success` to evaluation rows (`success` and
  `retract_complete`; false without RETRACT) and `full_success_rate` to `summarize`, in
  `evaluation/evaluate.py`, with a test. `success` keeps its meaning (insertion success).
- 2026-11-14 (result): the smoke run (PPO+MLP, 200 000 transitions) reached 40 % insertion
  success but only 23 % complete withdrawals and 5 % full success, because training ended
  at HOLD; T-19 adds RETRACT to training.
