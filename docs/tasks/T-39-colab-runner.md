# T-39: Parallel batch runner and Colab notebook for batch 13

Branch: `codex/T-39-colab-runner`. Stage 3. Plan section 9 (item 7), 10. Depends on T-36,
T-37, T-38.

## Goal
Run the 30 batch 13 trainings (encoders `mlp`, `gru`, `transformer`, `tcn`, `cfc`, each
plain and `_kf`, on `em`, `us_fast`, `us_standard`) in parallel, split between the Mac and
a paid Google Colab runtime (decided with the human, 2026-11-27), and bring the Colab
results back to the Mac as one archive.

## Design
- `analysis/batch_runner.py` (command line): takes a job list (combo config name and
  training imaging profile), runs up to `--workers` jobs in parallel as separate processes
  of `analysis.session_a` (`--only <combo> --imaging <profile> --eval-imaging
  em,us_fast,us_standard,us_3d --seeds 1 --device cpu`), each with its own output directory
  `<root>/<combo>_<profile>/`, so manifests never collide. Finished jobs are skipped
  (session_a's own markers), failed jobs are reported at the end with their log path and
  the exit code is non-zero. One log file per job.
- Named job sets in the runner: `mac` and `colab`. `colab` = all `tcn` and `tcn_kf` jobs
  (slowest, about 3 h each on CPU) plus all `transformer` and `transformer_kf` jobs;
  `mac` = the rest. `all` = both. Job set definitions live in one place.
- `--archive PATH`: pack every job's evaluation CSVs, summaries, `config.yaml`,
  `training.json`, `equivalence.json`, `policy.pt`, `policy.onnx` and `policy.onnx.json`
  into one zip (no TensorBoard logs or intermediate checkpoints).
- `cloud/colab/train_batch13.ipynb`: cells in order, each with a short Korean comment:
  1. show runtime (Python version, CPU count, GPU if any);
  2. mount Google Drive; root `MyDrive/dVRK_runs/batch13`;
  3. read the GitHub token from Colab secrets (`google.colab.userdata.get("GITHUB_TOKEN")`),
     clone the private repository into `/content`, never print the token, never write it
     to a file;
  4. install `requirements/train.txt` (fail clearly on an incompatible Python version and
     print what to change);
  5. quick check: `pytest -m "not slow" -q tests/test_networks.py tests/test_kalman_features.py`;
  6. run `analysis.batch_runner --jobs colab --workers <CPU count> --root <Drive root>`
     (rerunning the cell resumes);
  7. build `colab_batch13.zip` on Drive with `--archive`.
- `cloud/colab/README.md` (Korean is fine): token creation (fine-grained, read-only
  Contents, this repository only, 30 days), secrets, runtime choice (CPU, high RAM),
  resume, where the zip appears, where to put it on the Mac
  (`outputs/colab/`).

## Files
- `analysis/batch_runner.py`, `tests/test_batch_runner.py`
- `cloud/colab/train_batch13.ipynb`, `cloud/colab/README.md`

## Tests
- Job sets: `mac` and `colab` are disjoint and together equal `all` (30 jobs).
- Parallel run with `analysis.session_a` faked: each job gets its own directory and log;
  a finished job is skipped on rerun; a failing job makes the exit code non-zero and is
  listed.
- Archive contains only the listed file types.
- The notebook is valid JSON with the cells above in order and no token literal
  (search for `github_pat_` and `ghp_`).

## Acceptance (reviewer)
Tests and ruff pass; diff under about 400 lines (notebook excluded). Human: opens the
notebook in Colab and runs it.

## Out of scope
Changing training settings, Isaac, more seeds.
