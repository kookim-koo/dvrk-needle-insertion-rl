# T-05: Lightweight batched environment and oracle controller

Branch: `codex/T-05-light-env`. Stage 1. Plan sections 2, 5, 6, 7, 8. Depends on T-02 to T-04.

## Goal
A fast PyTorch environment (CPU or GPU) with the RCM constraint, scripted phases,
simulated imaging, reward and metric accumulation. It is the reference that the Isaac task
and the ROS controller must match.

## Files
- `light_env/__init__.py`, `light_env/needle_env.py`, `light_env/oracle.py`
- `tests/test_needle_env.py`, `tests/test_oracle.py`

## Interface
```python
class NeedleInsertionEnv:
    observation_shape = (25, 13); action_shape = (3,)   # from TaskSpec
    def __init__(self, scenario, spec: TaskSpec, num_envs: int, device="cpu", seed: int = 0,
                 lesion_ids: list[int] | None = None, motion_spec: MotionSpec | None = None): ...
    def reset(self, env_ids=None) -> torch.Tensor                       # [N, 25, 13]
    def step(self, action: torch.Tensor, insert_gate: torch.Tensor | None = None
             ) -> tuple[obs, reward, terminated, truncated, info]
```
- Action in `[-1, 1]^3`, multiplied by `step_limit_m`, then norm-clipped to `step_limit_m`.
- State: `tip_rcm [N,3]`. Update `tip += delta`, then clamp to `WorkspaceSpec` and the
  insertion range (`|tip_rcm|`). Needle direction is `tip_rcm / |tip_rcm|` (RCM constraint).
- Per episode: random lesion (from `lesion_ids`), motion parameters resampled, tip starts
  5 to 20 mm from the entry point on the RCM side of the surface (outside tissue).
- Waypoint and phases exactly as plan section 5 (ALIGN, INSERT, HOLD; no RETRACT in
  training). The episode ends (`truncated`) after HOLD. `terminated` if the workspace clamp
  was active for 10 consecutive steps.
- `insert_gate`: if given, INSERT progress advances only where the gate is true, at
  `gated_insert_speed_mps` instead of `insert_speed_mps` (used by the gating baseline).
- Observation: true waypoint and path direction in `rcm` (moved by the tissue offset) go
  through `DelayedNoisyObserver`, then `build_step_obs`, then `HistoryBuffer`.
- Reward via `compute_reward`; `lateral_inside` uses the tip expressed in the `tissue`
  frame and is zero while the tip is outside the tissue.
- Done environments auto-reset inside `step`; the returned `info` contains, for every
  environment that finished this step, a final-metrics record: `lesion_id`,
  `target_error_mm`, `success`, `entry_error_mm`, `damage_mm`, `time_s`.
- `info` also has per-step tensors: `phase` (int), `tip_rcm`, `waypoint_true_rcm`,
  `waypoint_obs_rcm`, `inside_tissue`.
- No Python loops over environments in `step`.

`light_env/oracle.py`: `OracleController.act(obs, info)` reads the true waypoint from
`info` and steps toward it (perfect information). Used only to validate the environment.

## Tests
- Shapes, dtypes, device; no NaN after 1000 random steps on 64 environments.
- Same seed gives identical trajectories.
- RCM constraint and workspace clamp hold every step.
- Phase sequence with the oracle: ALIGN, then INSERT, then HOLD, then reset.
- Oracle on 64 environments, static motion (amplitudes 0): success 100 %, target error
  under 0.5 mm. With default motion: success at least 95 % (mark `slow` if over 20 s).
- `insert_gate` all false keeps progress at 0; all true finishes INSERT faster.
- `damage_mm` is 0 for the oracle with static motion.

## Out of scope
Learning, evaluation CLI (T-06), baselines (T-07).

## Amendments (decided during review)
- 2026-11-11 (human): each episode ends (`truncated`) at `MotionSpec.horizon_s` (90 s) minus
  one step and counts as a failure, so an all-false `insert_gate` cannot run forever.
- 2026-11-11 (review): new numbers in `common/task_spec.py`: `PhaseSpec.start_distance_m`,
  `WorkspaceSpec.clamp_termination_steps`.
- 2026-11-11 (review): the path direction is observed as the difference of two observed
  points on the path (waypoint and one planned depth further), not a unit vector with
  meter noise.
- 2026-11-14 (human): training now includes RETRACT (T-19); "no RETRACT in training"
  no longer holds once T-19 is merged.
