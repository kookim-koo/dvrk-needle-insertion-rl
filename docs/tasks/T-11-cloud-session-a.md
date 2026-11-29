# T-11: Cloud session A scripts (light-environment pilot)

Branch: `codex/T-11-cloud-session-a`. Stage 2. Plan section 10 (session A). Depends on
T-09, T-10.

## Goal
One-command setup and run of the light-environment pilot on a rented GPU (RunPod, any
non-RTX GPU is fine): all 8 combinations {PPO, SAC} x {MLP, LSTM, GRU, Transformer},
then evaluation, ONNX export and a results bundle, within the credit cap.

## Files
- `cloud/session_a/setup.sh`, `cloud/session_a/run_all.sh`, `cloud/session_a/collect.sh`
- `cloud/session_a/checklist.md` (Korean is fine: what the human does, in order, with
  expected time and cost)
- `analysis/summarize_runs.py` (tables from evaluation CSVs), `tests/test_session_a.py`

## Requirements
- `setup.sh`: idempotent; Python 3.11 venv, CUDA PyTorch, `requirements/train.txt`;
  prints GPU name and a 10-second throughput test (environment steps per second).
- `run_all.sh [--seeds 1] [--steps-scale 1.0] [--dry-run]`: runs the 8 configs (sequentially
  or with a parallel option), each followed by evaluation on `train` and the four held-out
  conditions (100 episodes each, with and without `--retract`) and ONNX export with the
  equivalence check; logs to `outputs/session_a/`. `--dry-run` uses tiny step counts and
  CPU so it runs on a laptop in a few minutes.
- Stops cleanly and keeps finished runs if interrupted; rerunning skips completed runs.
- `collect.sh`: bundles evaluation CSVs, the summary tables, ONNX files with sidecars and
  TensorBoard scalars (no checkpoints) into `outputs/session_a_results.tar.gz`.
- `summarize_runs.py`: one table per condition: controller rows (8 policies plus the four
  T-07 baselines), success rate, target/entry error, damage, time; mean +- std over seeds.
- Budget: the checklist states the expected GPU hours for the default step counts and the
  cost at the chosen GPU price; default settings must fit within 10 USD of the 35 USD cap.

## Tests
- `shellcheck` and `bash -n` pass (CI).
- `run_all.sh --dry-run` logic is tested through a Python test that runs one tiny combo
  end to end on CPU (marked `slow` if over 20 s) and checks the expected files.
- `summarize_runs.py` on small synthetic CSVs gives the expected table.

## Acceptance (human, not CI)
Run the session on RunPod by following `checklist.md`; paste the summary tables and the
actual cost in the pull request (or a follow-up comment).

## Out of scope
Isaac sessions B to D.

## Amendments (decided during review)
- 2026-11-14 (human): summary tables use evaluation with RETRACT as the primary result
  and show both `success` (insertion) and `full_success` (insertion and complete
  withdrawal); tables without RETRACT are kept as a reference.
