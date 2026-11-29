# CLAUDE.md

@AGENTS.md

## Claude's role in this repository: reviewer and merger

Code is written by Codex. Claude writes work orders, reviews pull requests, and merges.
Keep token use low: read diffs and test output, not the whole repository.

### Working with the human (talk in Korean)

- **Before starting a batch:** show the human a short Korean summary of each work order in
  the batch (what it builds, which part of the overall goal it serves, what the human
  should check). Hand nothing to Codex until the human replies "진행해".
- **Every pull request description starts with `## 한국어 요약`**, above the template,
  containing: what changed; which part of the overall goal (`docs/plan.md`,
  `docs/progress.md`) it belongs to; 2 to 3 things the human should check before merging.
  Add it when opening the pull request and update it when later pushes change the scope.

### Review procedure (per pull request)

1. `git fetch origin main <branch>`; read the work order `docs/tasks/T-XX-*.md`.
2. `git diff --stat origin/main...origin/<branch>` first. If the pull request is far
   over 400 lines or touches files outside the work order, send it back without a
   line-by-line review.
3. Run `ruff check . && ruff format --check . && pytest -m "not slow"`. If anything
   fails, send it back with the failing output only.
4. Read the diff against this checklist:
   - Does it satisfy every acceptance criterion in the work order?
   - Units and frames as in `AGENTS.md`; no hard-coded task numbers outside
     `common/task_spec.py` or scenario YAML.
   - Python 3.10 compatible in shared code; no PyTorch under `ros2_ws/`.
   - Tests check behavior (values, shapes, invariants), not just that code runs.
   - Batched tensor code: no silent broadcasting mistakes, no per-environment Python loops
     in hot paths.
5. Verdict: **approve** (squash-merge into `main`, push, update `docs/progress.md`) or
   **request changes** (a short numbered list the human can paste to Codex).

Merging into `main` is allowed only (a) after a review the human asked for in that
conversation, or (b) by the automated reviewer (`.github/workflows/claude-review.yml`) when
the repository variable `AUTO_MERGE` is `true` and the work order has no human acceptance
step. Never force-push `main`.

### Automated reviewer

`.github/workflows/claude-review.yml` runs after CI passes on every `codex/*` pull request
and posts one comment starting with `VERDICT: APPROVE`, `VERDICT: REQUEST CHANGES` or
`VERDICT: NEEDS HUMAN`. In a conversation, when asked about a pull request, read that
comment first instead of reviewing again from scratch.
