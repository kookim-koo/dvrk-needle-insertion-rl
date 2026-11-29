# T-04: Observation history, reward, and tissue-damage measure

Branch: `codex/T-04-observation-reward`. Stage 1. Plan sections 6, 7, 8. Depends on T-02.

## Files
- `common/observation.py`, `common/reward.py`
- `tests/test_observation.py`, `tests/test_reward.py`

## Interface
```python
# common/observation.py
class HistoryBuffer:            # [N, L, D], oldest first, newest last
    def __init__(self, num_envs, length, dim, device): ...
    def reset(self, env_ids=None, fill: torch.Tensor | None = None) -> None  # fill: [n, D]
    def push(self, x: torch.Tensor) -> None                                  # [N, D]
    def get(self) -> torch.Tensor                                            # [N, L, D]
def build_step_obs(waypoint_obs_rcm, tip_rcm, path_dir_obs_rcm, tip_vel_rcm,
                   prev_action_norm, progress) -> torch.Tensor               # [N, 13]
OBS_LAYOUT: dict[str, slice]   # names -> slices, used by tests and the ROS port

# common/reward.py
def lateral_displacement(tip_prev_tissue, tip_tissue, path_dir_tissue) -> torch.Tensor  # [N], m
def compute_reward(spec: RewardSpec, waypoint_true_rcm, tip_rcm, lateral_inside,
                   action_norm, prev_action_norm, hold_inside: torch.Tensor) -> torch.Tensor
```
- `build_step_obs` order exactly: waypoint minus tip (3), path direction (3), tip velocity
  (3), previous normalized action (3), progress (1). Positions and velocities are scaled by
  constants from `ControlSpec` so typical values are order 1 (add those constants to
  `ControlSpec` in this task: `pos_scale_m=0.01`, `vel_scale_mps=0.05`).
- `lateral_displacement`: norm of the component of `(tip - tip_prev)` perpendicular to the
  unit path direction.
- `compute_reward`: formula of plan section 7; `lateral_inside` is already zero outside the
  tissue (the caller masks it).
- Keep the math elementary (subtraction, dot, norm, concatenation) because T-14 ports it to
  NumPy for ROS, with an equivalence test.

## Tests
- Shapes and dtypes; `OBS_LAYOUT` covers 13 columns without overlap.
- History: after pushing `1, 2, ..., L+2`, `get()` returns `3, ..., L+2` in order;
  `reset(env_ids, fill)` affects only those rows.
- Lateral displacement: 0 for motion along the path; equals the step length for
  perpendicular motion; correct for a 45 degree step.
- Reward: maximal (equal to bonus) with tip on waypoint, zero actions, `hold_inside=True`;
  each penalty term decreases reward monotonically.

## Out of scope
Environment stepping and phases (T-05).
