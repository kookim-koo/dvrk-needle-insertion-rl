# T-21: Make SAC learn (diagnose and fix)

Branch: `codex/T-21-sac-fix`. Stage 2. Plan section 9 (item 5). Depends on T-09, T-19.

## Goal
SAC+MLP trained for the default 2 000 000 transitions reaches 0 % success in every
condition and its episodes end after about 2.2 s (workspace termination), while PPO learns.
Find the cause and fix SAC so the SAC versus PPO comparison is meaningful.

## Files
- `training/models.py` (SAC policy only; PPO must behave exactly as before)
- `training/configs/sac_*.yaml` (only the SAC-specific keys: `agent`, `memory_size`,
  `log_std`, `gaussian`, and any new SAC keys)
- `training/train.py` (only if needed for SAC)
- `tests/test_training.py`

## Requirements
1. Diagnose first and report in the pull request, with evidence from short runs (logged
   entropy coefficient, Q values, policy mean and std, action saturation, episode length):
   candidate causes include an unsquashed Gaussian policy with state-independent log std
   (SAC's entropy term assumes a bounded, usually tanh-squashed action), the update ratio
   (`gradient_steps: 1` per vectorized step of 32 environments), batch size, learning starts,
   target entropy, and reward scale.
2. Fix with the smallest change that works. A standard choice is a tanh-squashed Gaussian
   with state-dependent log std for SAC, a target entropy of `-action_dim`, and an update
   ratio closer to one gradient step per environment transition; use what the evidence
   supports. PPO models and PPO configs stay unchanged.
3. Within SAC, the four encoder configs still differ only in the encoder kind.
4. All numbers stay in the configs, marked *(tune)*.

## Tests
- PPO: same seed gives the same first-iteration losses as before the change (regression).
- SAC policy actions are within `[-1, 1]` and the log-probability is finite for actions near
  the bounds.
- SAC smoke training still runs under about 20 s.

## Acceptance (reviewer, in the pull request)
SAC+MLP and PPO+MLP, 2 000 000 transitions, seed 0, CPU, evaluation with RETRACT on `train`
(100 episodes): SAC episodes no longer end early, SAC success is clearly above 0 %, and the
table shows both next to pid_kalman. If SAC still cannot match PPO, report the gap and the
evidence instead of tuning further.

## Out of scope
PPO changes, encoder changes, reward changes.

## Amendments (decided during review)
- 2026-11-17 (human): round 1 showed that squashing fixed action saturation (97 % to 7 %) but
  SAC still ended episodes after about 2 s with 0 % success, because every reward term is a
  penalty and workspace termination cost nothing. In scope now: a new
  `RewardSpec.termination_penalty` *(tune)*, subtracted once on the step that terminates by
  workspace exit (in training and in the environment reward for every controller; not on
  truncation). Choose the value from logged per-step rewards so that exiting is never cheaper
  than the expected penalty of a full episode, and report the reasoning. This changes PPO's
  reward too: PPO configs and models stay unchanged, but the acceptance table retrains
  PPO+MLP with the new reward. Files added: `common/task_spec.py` (RewardSpec only),
  `common/reward.py` and/or `light_env/needle_env.py`, `tests/test_reward.py` or
  `tests/test_needle_env.py`. The PPO regression test may update its reference values only
  for the reward change.
- 2026-11-20 (human): after three rounds the acceptance criterion is not met (SAC 0 %,
  episodes about 2.4 s; critic prefers wall-directed actions on 87.5 % of sampled states, no
  code bug found). Merged as a partial fix (#34); the remaining work moves to T-22.
