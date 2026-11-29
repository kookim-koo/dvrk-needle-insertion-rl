# T-32: Insertion gate speed cap and per-config time cost (follow-up to T-29)

Branch: `codex/T-32-gate-speed-cap`. Stage 3. Plan section 9a E1. Depends on T-29.

## Goal
The T-29 gated policy (2M transitions, both imaging profiles) learned to insert as fast as
possible: the gate rose to 0.6-1.0 at once (never below 0.1), insertion took 1-2 s at up to
15 mm/s, damage fell (realistic 86 vs 144 mm) but success halved (18 vs 38 %). It never
paused with breathing. Cap the gated speed near the fixed insertion speed so the policy
can only choose between advancing at a normal pace and pausing, and make the time cost a
per-config setting.

## Design
- New optional gated-config keys: `gate_max_speed_mps` (default
  `PhaseSpec.gated_insert_speed_mps`, so `ppo_gru_gated.yaml` and its checkpoints behave as
  before) and `gate_time_cost` (default `RewardSpec.gated_time_cost`).
- The environment and the gating baseline are unchanged. The policy gate in [0, 1] is
  scaled before it reaches the environment:
  `insert_gate = gate * gate_max_speed_mps / PhaseSpec.gated_insert_speed_mps`, so the
  waypoint advances at `gate * gate_max_speed_mps`.
- The same scaling is used in training, `PolicyController`, the ONNX controller and the
  equivalence check (read from the checkpoint's `config.yaml` or the ONNX metadata JSON).
- New config `training/configs/ppo_gru_gated_slow.yaml`: `ppo_gru_gated.yaml` plus
  `gate_max_speed_mps: 0.006` *(tune)* (twice the fixed 3 mm/s, so a policy can pause and
  catch up) and `gate_time_cost: 0.01` *(tune)*.

## Files
- `training/insertion_gate.py`, `training/env_wrapper.py`, `training/train.py`,
  `training/policy_controller.py`, `evaluation/onnx_controller.py`, `export/`
- `training/configs/ppo_gru_gated_slow.yaml`
- `tests/test_insertion_gate.py`

## Tests
- Default gated config keeps the T-29 mapping (bit-identical gate to environment).
- With `gate_max_speed_mps = 0.006`, gate 1 advances INSERT progress at 6 mm/s and gate 0.5
  at 3 mm/s (checked over a few steps).
- Time cost from the config is applied (reward difference equals the configured value).
- `PolicyController` and the ONNX controller apply the same scaling (tiny checkpoint).

## Acceptance (reviewer)
Tests and ruff pass; small diff. Then 2M runs of `ppo_gru_gated_slow` on the Mac (both
imaging profiles) with the gate histogram and plot.

## Out of scope
Environment, reward weights, gating baseline, SAC.

## Amendments (decided during review)
- 2026-11-26, results (2M, seed 0, RETRACT, `train`): with the 6 mm/s cap the gate stayed
  between 0.1 and 0.9 on almost every INSERT step (mean 0.74, about 4.4 mm/s), never
  paused (0 % of steps below 0.1) and did not follow breathing (correlation with tissue
  speed 0.08). Realistic imaging: full success 17 % vs 38 % for fixed-speed PPO+GRU,
  damage 123 vs 144 mm. Learned gating did not emerge in either T-29 or T-32.
