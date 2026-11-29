# T-28: Session B evaluation, throughput and one-command run

Branch: `codex/T-28-session-b-eval`. Stage 2. Plan sections 8, 9, 10. Depends on T-27.
Code runs only on an RTX cloud host; CI tests use fakes.

## Goal
Answer research question 3 for the first candidate: does the PPO+GRU policy trained in the
light environment keep its advantage on the Isaac PSM, and how fast is Isaac for training.

## Files
- `cloud/session_b/evaluate_isaac.py`
- `cloud/session_b/throughput.py`
- `cloud/session_b/run_all.sh`
- `cloud/session_b/README.md` (extend)
- `tests/test_session_b_eval.py` (no Isaac import)

## Requirements
1. `evaluate_isaac.py --policy PATH ... --out DIR`: through `EvaluationAdapter`, evaluate
   `oracle`, `pid_kalman` and each given `policy:` checkpoint (default: the Mac
   `ppo_gru_realistic_seed0/policy.pt`, copied by the human) with RETRACT, motion `train`,
   imaging `optimistic` and `realistic`, same episode count and seed as session A. A fresh
   matching task per seed and condition (`checklist.md`). Write the same CSV columns as
   session A plus `simulator=isaac`.
2. A comparison table (Markdown and CSV): light vs Isaac per controller and imaging:
   full success, target error, damage, time, and the Isaac position-drive tracking error.
   Light numbers are read from a session A output directory given on the command line.
3. `throughput.py`: PPO+GRU training on the Isaac task for 180 s wall time with the skrl
   Isaac Lab wrapper and policy history reshaped to `[N, 25, 13]`; record environment count,
   steps, transitions/s, finite rewards. Environment count *(tune)*.
4. `run_all.sh`: runs T-27 and T-28 steps in order, resumes after interruption, and packs
   `outputs/session_b/` (without USD and meshes) into one archive for download.

## Tests
- Comparison table from small synthetic CSVs (values and columns).
- `run_all.sh` order and resume with every step faked.
- Isaac modules faked; `AppLauncher` before `isaac_task.needle_task` import.

## Acceptance (human, cloud session B)
Comparison table, throughput record and archive contents pasted in the pull request. If the
Isaac task fails, record why; the main experiment then stays on the light environment
(plan section 10).

## Out of scope
Training in Isaac beyond the 180 s smoke run, new controllers.
