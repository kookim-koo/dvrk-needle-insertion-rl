# T-33: Privileged (asymmetric) critic for PPO and a jitter metric (plan 9a, E4a)

Branch: `codex/T-33-privileged-critic`. Stage 3. Plan sections 7, 8, 9a E4. Depends on
T-29, T-32. Runs on the Mac CPU.

## Goal
Give the PPO value function the true state during training so the policy learns that
reacting to imaging noise does not pay. The deployed policy, its observation `[N, 25, 13]`,
ONNX export and ROS code stay unchanged (research question 7).

## Design
- The light environment exposes a privileged state per environment (rcm frame, SI units,
  scaled like the observation): true waypoint minus tip (3), true tissue velocity (3),
  true path direction (3), phase one-hot (ALIGN, INSERT, HOLD, RETRACT; 4), insertion
  progress (1). Document the layout and scaling in a docstring.
- skrl 2.1.1 PPO supports a separate `state_space` and passes `states` to the models. With
  config key `privileged_critic: true`, the wrapper reports the state space and `state()`
  returns the privileged state; the value model input is the encoded observation history
  plus the privileged state. The policy model ignores `states`. Verify the skrl call path
  (`act`, `record_transition`, `_update`) and the auto-reset order so the stored state
  matches its observation.
- Without the key, everything is exactly as before (existing configs, checkpoints, tests).
- New config `training/configs/ppo_gru_priv.yaml` = `ppo_gru.yaml` + `privileged_critic: true`.
- New metric `jitter_mm`: mean norm of the change in applied tip displacement between
  consecutive steps while the tip is inside tissue, in mm, per episode; add it to the
  terminal metrics and the evaluation CSV columns (NaN if never inside). Isaac shares the
  core and gets it for free.

## Files
- `light_env/needle_env.py` (privileged state, jitter metric)
- `training/env_wrapper.py`, `training/models.py`, `training/train.py`
- `evaluation/evaluate.py` (new column), `analysis/summarize_runs.py` only if needed
- `training/configs/ppo_gru_priv.yaml`
- `tests/` (new and updated)

## Tests
- Privileged state shape and values on a hand-built case (zero noise: true waypoint error
  equals the observed one; phase one-hot matches `env.phase`).
- After auto-reset the privileged state belongs to the new episode (same rule as the
  observation history).
- `privileged_critic` builds a value model whose input width grows by the state width;
  policy width and ONNX export unchanged; default configs unchanged.
- `jitter_mm` on a scripted action sequence equals the hand-computed value; NaN when the
  tip never enters tissue.
- Smoke training with `ppo_gru_priv` under about 20 s.

## Acceptance (reviewer)
Tests and ruff pass; diff under about 400 lines. After merge: 2M runs of `ppo_gru_priv` on
the Mac (both imaging profiles) compared with `ppo_gru` on success, damage, target error
and jitter (existing runs are re-evaluated for jitter).

## Out of scope
Auxiliary loss (T-34), SAC, reward changes, Isaac task changes.

## Amendments (decided during review)
- 2026-11-26, results (2M, seed 0, RETRACT, `train`, 100 episodes, realistic imaging):
  `ppo_gru_priv` realistic-trained: full success 35 %, damage 143 mm, jitter 0.41 mm, target
  error 2.13 mm; `ppo_gru` realistic-trained: 38 %, 144 mm, 0.32 mm, 1.96 mm; PID-Kalman:
  35 %, 259 mm, 0.52 mm. Optimistic imaging: 69 % vs 76 %. The privileged critic did not
  reduce damage or jitter on seed 0; learned policies already jitter less than PID-Kalman.
