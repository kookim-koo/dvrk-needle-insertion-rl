# T-29: Learned insertion gate (plan 9a, E1)

Branch: `codex/T-29-insertion-gate`. Stage 3. Plan sections 5, 9 (item 6), 9a E1.
Depends on T-22, T-25. Runs on the Mac CPU.

## Goal
One PPO+GRU policy that both tracks the moving waypoint and decides when to advance during
INSERT, so it can combine respiratory gating with tracking (research question 4).

## Design
- A gated policy outputs 4 values: the 3 normalized tip displacements (unchanged meaning)
  and a gate value `a_g` in [-1, 1], mapped to `gate = (a_g + 1) / 2` in [0, 1].
- The light environment already accepts `step(action, insert_gate)`: during INSERT the
  waypoint advances at `gate x PhaseSpec.gated_insert_speed_mps`. Reuse it. ALIGN, HOLD,
  RETRACT and the observation are unchanged.
- Training of the gated variant adds a per-step time cost `RewardSpec`-style constant
  *(tune)*, applied only when the gate is in use, so the policy cannot wait forever. The
  default reward of every existing configuration is unchanged.
- The existing 3-action path stays the default everywhere (`TaskSpec().control.action_dim`
  remains 3; existing checkpoints, ONNX files and tests keep working).

## Files
- `common/task_spec.py` (time cost and any new constants, `# (tune)`)
- `training/configs/ppo_gru_gated.yaml` (same as `ppo_gru.yaml` plus `gated: true`)
- `training/train.py`, `training/models.py` (action dimension from the config)
- `training/policy_controller.py` (`uses_gate` from the checkpoint's `config.yaml`, returns
  `(action, gate)` for gated checkpoints)
- `export/` (ONNX output of size 4 for gated policies; equivalence check covers the gate)
- `analysis/session_a.py` only if needed so `--only ppo_gru_gated` runs
- `tests/` (new and updated tests)

## Requirements
1. Config key `gated: true` selects 4 actions for model construction, training, evaluation
   and export; absent or false keeps 3. No hard-coded 3 or 4 outside the spec/config.
2. Training wrapper splits the action and passes `insert_gate` to the environment; the
   time cost is added to the reward only for gated configs.
3. `PolicyController` reads `gated` from `config.yaml`; `evaluation.evaluate` already calls
   `env.step(*action)` when `uses_gate` is true.
4. A diagnostic plot script or function: for one evaluation episode per lesion, plot gate,
   insertion progress and tissue speed over time (`analysis/plot_gate.py`), saved under
   `outputs/`.
5. Python 3.10 compatible in `common/`; type hints; docstrings state units.

## Tests
- Gated config builds a policy with 4 outputs; default configs still 3 (parameterized).
- Gate mapping: `a_g = -1` freezes INSERT progress, `+1` advances at the gated speed
  (values checked over a few steps).
- Time cost appears only for gated training (reward difference equals the constant).
- `PolicyController` on a tiny gated checkpoint returns `(action[N,3], gate[N])` in range.
- ONNX export and equivalence for a tiny gated policy; existing export tests unchanged.
- Gated smoke training under about 20 s.

## Acceptance (reviewer)
Tests and ruff pass; diff under about 400 lines. A short gated run (about 200k transitions,
seed 0, optimistic) shows gate values that change within episodes (not stuck at 0 or 1);
report the gate histogram. The full 2M runs and comparison table follow after merge.

## Out of scope
SAC gating, ROS runtime changes, Isaac task changes (session C/D).

## Amendments (decided during review)
- 2026-11-26, review: the time cost is `RewardSpec.gated_time_cost = 0.05` (class constant,
  not part of the serialized spec). Short run (200k, seed 0, optimistic, RETRACT): success
  69 %, damage 87 mm, time 21.7 s; the gate moved within every episode but only between
  0.34 and 0.46, so it has not yet learned to switch. Accepted as meeting the acceptance
  wording; the 2M runs after merge decide whether gating emerges. If it does not, a later
  change may tune the time cost or the gate's initial noise.
