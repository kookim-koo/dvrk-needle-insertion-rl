# T-38: Kalman-filter input for any encoder

Branch: `codex/T-38-kalman-input`. Stage 3. Plan section 9 (item 7). Depends on T-37.

## Goal
E3 showed that PID-Kalman tolerates delay (its constant-velocity Kalman filter predicts
`delay + 1` steps ahead) while PPO+GRU tolerates noise. Give every learned policy the
Kalman estimate as extra input, as a switch that works with any encoder, so the batch 13
comparison can measure the effect of the Kalman input per encoder (with/without pairs).
This is a Kalman-informed policy, not the original KalmanNet (which learns the Kalman gain
inside the filter); name it `kalman_input` in code and configs.

## Design
- Config key `kalman_input: true` (default false). The policy and value networks then see,
  per history step, the 13 observation values plus 9 Kalman features (all dimensionless,
  scaled like the observation, frames named): filtered waypoint position relative to the
  newest tip (3), filtered waypoint velocity (3), and the `(delay + 1)`-step prediction
  relative to the newest tip (3), all in `rcm`.
- The filter runs inside the model over the 25-step window (stateless, unrolled, oldest
  first), so the exported ONNX graph still takes only the `[N, 25, 13]` history and the ROS
  runtime needs no change. Reuse the model and the noise parameters of
  `baselines/kalman.py` / `baselines/pid_kalman.py` (process and measurement noise from
  `baselines/gains.yaml` for PID-Kalman, the same delay rule: rounded mean of the training
  imaging profile's delay range). Waypoint positions within the window are expressed
  relative to the newest tip using the observed tip velocities (dt from `ControlSpec`);
  state the approximation in a docstring.
- Fixed filter parameters (no learned gain). Record them in `config.yaml` at training time
  and in the ONNX metadata JSON.
- New configs `ppo_<encoder>_kf.yaml` for `mlp`, `gru`, `transformer`, `tcn`, `cfc`, each
  equal to `ppo_<encoder>.yaml` plus `kalman_input: true`.

## Files
- `common/kalman_features.py` (new, PyTorch, batched, no Python loops over environments;
  a loop over the 25 window steps is fine)
- `training/models.py` (input width when `kalman_input`), `training/configs/ppo_*_kf.yaml`
- `export/` only if the metadata needs the filter parameters
- `tests/test_kalman_features.py` (new), existing export/training tests extended

## Tests
- With zero noise and a constant-velocity waypoint, the filtered position and velocity
  converge to the truth within the window and the prediction matches the true future
  position (values checked).
- Equivalence with `baselines/kalman.py`: for the same measurement sequence the unrolled
  filter gives the same final estimate within 1e-6.
- `kalman_input` grows the encoder input width by 9 for every encoder kind; default configs
  unchanged; ONNX input still `[N, 25, 13]` and the equivalence check passes.
- Smoke PPO training with one `_kf` config under about 20 s.

## Acceptance (reviewer)
Tests and ruff pass; diff under about 400 lines; a short run (about 100k transitions, seed 0,
`optimistic`) of `ppo_gru_kf` is finite.

## Out of scope
Learned Kalman gain (KalmanNet proper), SAC, Colab (T-39).
