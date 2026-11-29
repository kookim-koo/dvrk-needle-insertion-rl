# T-06: Evaluation tool

Branch: `codex/T-06-evaluation`. Stage 1. Plan section 8. Depends on T-05.

## Files
- `evaluation/__init__.py`, `evaluation/controller.py`, `evaluation/evaluate.py`
- `tests/test_evaluate.py`

## Interface
```python
class Controller(Protocol):
    uses_gate: bool                      # True only for the gating baseline
    def reset(self, env_ids: torch.Tensor | None) -> None: ...
    def act(self, obs, info) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]: ...

def evaluate(controller, scenario, spec, episodes: int = 100, num_envs: int = 32,
             seed: int = 0, condition: str = "train", device="cpu") -> pandas.DataFrame
def summarize(df) -> pandas.DataFrame    # mean and std per metric, success rate, per lesion
```
- `condition` in `{"train", "fast_breath", "large", "irregular", "cough"}` selects
  `MotionSpec.heldout(...)`.
- Runs until exactly `episodes` episodes have finished; one row per episode with columns
  `controller, condition, seed, lesion_id, target_error_mm, success, entry_error_mm,
  damage_mm, time_s`.
- Controllers are loaded by name through a small registry (`"oracle"` now; baselines and
  ONNX policies register later).
- CLI: `python -m evaluation.evaluate --controller oracle --episodes 100 --condition train
  --seed 0 --out outputs/eval/oracle_train.csv`, prints `summarize` output.

## Tests
- Exactly `episodes` rows; required columns present; the CSV round-trips.
- Oracle under `train`: success rate at least 0.95.
- Each held-out condition changes the intended motion parameters.

## Out of scope
Plots (stage 5).

## Amendments (decided during review)
- 2026-11-11 (human): `entry_error_mm` is NaN when the tip never crossed the surface;
  `target_error_mm` is NaN when the episode never reached HOLD. `summarize` skips NaN and
  reports `crossed` and `reached_hold` counts.
- 2026-11-11 (review): `evaluate` fills a fixed per-slot quota of episodes (summing to
  `episodes`) instead of keeping the first episodes to finish, to avoid episode-length bias.
- 2026-11-11 (review): `NeedleInsertionEnv.state_info()` is the single source of per-step
  state for `step` and `evaluate`.
