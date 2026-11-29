# T-22: SAC exploration and critic training (follow-up to T-21)

Branch: `codex/T-22-sac-exploration`. Stage 2. Plan section 9. Depends on T-21 (#34).

## Goal
After T-21, SAC actions are bounded and leaving the workspace costs `termination_penalty`,
yet SAC+MLP still exits after about 2.4 s with 0 % success. Round 3 of T-21 found no code
bug: shapes, replay alignment, actor gradients and action scaling are correct, but the
critic ranks wall-directed actions above waypoint-directed ones on 87.5 % of sampled states.
The likely cause is a replay buffer filled almost only with short exit episodes, so the
critic never sees what staying near the waypoint is worth. Make SAC learn, or show with
evidence that it cannot in this environment.

## Files
- `training/configs/sac_*.yaml` (SAC keys only), `training/models.py` (SAC only),
  `training/train.py` (only if needed for SAC), `tests/test_training.py`
- Evidence and scripts under `outputs/T-22/` (gitignored)

## Requirements
1. Test, with short runs (200k to 300k transitions, seed 0, CPU) and logged episode length,
   Q for policy / waypoint / wall actions, entropy coefficient and saturation, in this order,
   stopping at the first that makes episode length grow clearly:
   a. longer uniform random exploration (`random_timesteps`, `learning_starts`) and a larger
      replay (`memory_size`) and batch (`batch_size` 256);
   b. a lower initial entropy coefficient or a fixed one;
   c. a demonstration warm start: prefill the replay with transitions from `pid_kalman`
      (no target ground truth enters the policy's observation; only the replay is seeded).
      Only if a and b fail; report it as a different method in the comparison.
2. Keep the four SAC configs identical except the encoder kind. All numbers in configs,
   marked *(tune)*. No PPO, reward, environment or encoder changes.

## Tests
- SAC smoke training still under about 20 s; PPO regression unchanged.
- If replay prefill is used: prefilled transitions have the replay's shapes and the
  terminated flags of the source episodes.

## Acceptance (reviewer, in the pull request)
SAC+MLP and PPO+MLP, 2 000 000 transitions, seed 0, CPU, `optimistic` imaging, evaluation
with RETRACT on `train` (100 episodes): SAC episodes no longer end early and SAC success is
clearly above 0 %, next to PPO+MLP and pid_kalman. If no option works, report the evidence
for each and recommend whether to drop SAC from the comparison.

## Out of scope
PPO, reward, environment, encoder and imaging changes.

## Amendments (decided during review)

- 2026-11-22, Mac session A pilot (2 000 000 transitions, seed 0, CPU): SAC+MLP still ends
  every episode after about 2.1 s at the workspace wall, 0 % success under both training
  profiles. Over training, mean Q1 sits near -930 for all actions while PPO+MLP and
  PPO+GRU improve steadily, so the critic stays dominated by the termination penalty.
- Replay size: skrl's `memory_size` counts steps per environment, so the current replay
  holds 4096 x 32 = 131 072 transitions. Its size is not the main problem; its content
  (almost only short exit episodes) is. `random_timesteps` and `learning_starts` also
  count steps per environment: 64 steps is about 2.6 s of random actions per environment.
- New option, tried after a and before b: **reward scaling inside SAC only**, through
  skrl's `rewards_shaper` (for example multiplying rewards by a constant *(tune)* in the
  SAC configs). The environment reward, `RewardSpec` and the PPO configs stay unchanged,
  so this does not break the "no reward changes" rule. Order becomes a, d (scaling), b, c.
  Log the same quantities as for the other options.
- `analysis/session_a.py` may change in this work order: when an output directory exists
  and only the combo selection (`--only`, `--combo`) differs, resume instead of raising
  "Output settings differ". Any other difference in settings still raises. Add a test.
  This lets the deferred SAC GRU, LSTM and Transformer combos run into
  `outputs/mac_pilot` after SAC learns.
- 2026-11-22, review result: option a alone did not help (240k transitions: episodes 2.2 s,
  every episode ends at the wall, waypoint Q above wall Q on 1.9 % of states). Option d
  (`agent.reward_scale: 0.01`, SAC only) fixed it (25.6 s, no wall endings, 73.1 %);
  b and c were not needed. Acceptance (2M, optimistic, RETRACT, `train`): SAC+MLP full
  success 25 %, PPO+MLP 23 %, pid_kalman 79 %. SAC peaked at 66 % after 240k transitions
  and declined with more training on seed 0; checkpoint selection or training length is
  left for later tuning, not this work order.
