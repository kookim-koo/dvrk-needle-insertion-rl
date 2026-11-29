# T-37: TCN and CfC encoders

Branch: `codex/T-37-tcn-cfc`. Stage 3. Plan section 9 (item 7). Depends on T-10, T-25.

## Goal
Add two history encoders for the batch 13 comparison (decided 2026-11-27):
- **TCN** (temporal convolutional network): dilated causal 1D convolutions over the 25-step
  history, as used for respiratory motion prediction (JMIR 2021; Frontiers in Oncology
  2022).
- **CfC** (closed-form continuous-time network, Hasani et al., Nature Machine Intelligence
  2022, arXiv 2106.13898): a recurrent cell whose gates depend on the elapsed time between
  inputs.

## Design
- Same interface as the existing encoders in `common/networks.py`: input `[N, 25, 13]`
  (oldest first), output `[N, feature_dim]` (128), about `EncoderSpec.param_budget`
  parameters (within the same tolerance the existing parameter-budget test uses).
- TCN: causal (no future leakage), dilations chosen so the receptive field covers all 25
  steps; residual blocks; features from the newest step. Sizes in `EncoderSpec`, `# (tune)`.
- CfC: implement the closed-form cell in plain PyTorch (no new dependency, no `ncps`
  install). The elapsed time per step is the control period `ControlSpec.dt` (constant);
  feeding the time since the last imaging measurement is out of scope because it would
  change the observation, ONNX input and ROS code. Hidden size in `EncoderSpec`, `# (tune)`.
- Both export to ONNX (opset 17) and pass the existing equivalence check; no custom ops.
- New configs `training/configs/ppo_tcn.yaml` and `ppo_cfc.yaml`, identical to `ppo_gru.yaml`
  except `encoder`. `ENCODER_KINDS` includes `tcn` and `cfc`.

## Files
- `common/networks.py`, `common/task_spec.py` (`EncoderSpec` fields)
- `training/configs/ppo_tcn.yaml`, `training/configs/ppo_cfc.yaml`
- `tests/` (existing parameterized encoder, export and smoke-training tests extended)

## Requirements
1. Python 3.10 compatible; type hints; docstrings state shapes and units.
2. TCN is causal: changing a later time step does not change features computed from
   earlier steps only (test), and the output depends on the oldest step (receptive field).
3. CfC output changes when `dt` changes (time actually enters the cell) and is finite for
   long sequences.
4. No changes to other encoders, results or ONNX inputs.

## Tests
- Output shape and parameter budget for `tcn` and `cfc` (parameterized with the others).
- TCN causality and receptive-field tests; CfC `dt` test.
- ONNX export and equivalence for both; smoke PPO training for both under about 20 s.

## Acceptance (reviewer)
Tests and ruff pass; diff under about 400 lines; a short run (about 100k transitions, seed 0,
`optimistic`) for each new encoder trains without NaN.

## Out of scope
Kalman input (T-38), Colab (T-39), SAC configs for the new encoders.
