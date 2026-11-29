# AGENTS.md

Instructions for every coding agent (Codex, Claude, others) working in this repository.
Read this file fully before any task. The design lives in `docs/plan.md`; the task you are
assigned lives in `docs/tasks/T-XX-*.md`. If the two disagree, stop and ask the human.

## Roles

- **Codex (implementer):** implements one work order (`docs/tasks/T-XX-*.md`) per branch,
  including its tests. Does not change `docs/plan.md`, `AGENTS.md`, `CLAUDE.md` or other
  work orders.
- **Claude (reviewer):** writes work orders, reviews pull requests against them, and merges
  approved pull requests into `main`.
- **Human (kookim-koo):** decides scope, runs anything that needs the Ubuntu machine
  (ROS 2, dVRK, RViz, webcam) or the cloud GPU, and relays logs.

## Git rules

- Never commit to `main` directly. One branch per work order: `codex/T-XX-short-name`.
- Keep a pull request under about 400 changed lines (excluding generated files). Split
  the work otherwise and say so in the pull request.
- Commit messages: `T-XX: imperative summary`.
- Fill in `.github/pull_request_template.md`. List anything you could not do.
- Never commit secrets, tokens, large binaries, training outputs, rosbags or videos
  (see `.gitignore`).

## Environments (code must respect all three)

| Where | Python | What runs there |
|---|---|---|
| Ubuntu 22.04 machine, system Python | 3.10 | ROS 2 Humble, dVRK 2.4.0, RViz, `ros2_ws/` nodes |
| Training virtual environment (Mac, Ubuntu, cloud) | 3.11 | PyTorch, skrl, Gymnasium, light environment, training |
| Cloud | 3.11 | Isaac Sim 5.1 + Isaac Lab 2.3 (never run locally) |

- All shared code (`common/`, `ros2_ws/src/needle_assist_ros/needle_assist_ros/logic/`)
  must run on **Python 3.10**. Do not use `tomllib`, `typing.Self`, `ExceptionGroup`,
  or other 3.11+ features. Ruff enforces `target-version = "py310"`.
- Code under `ros2_ws/` must not import PyTorch. It runs policies through ONNX Runtime.
- Never `pip install` into the system Python on Ubuntu without pinning NumPy; ROS 2
  Humble depends on the system NumPy.
- File and module names are lowercase with underscores (macOS is case-insensitive,
  Linux is not).

## Conventions

- **Units:** SI everywhere in code (meters, seconds, radians). Millimeters only in logs,
  plots and human-facing text, always with the unit in the name (`error_mm`).
- **Frames:** the canonical frame is `rcm`: origin at the remote center of motion,
  `+z` is the insertion direction when yaw and pitch are zero (pointing into the body).
  The tissue frame `tissue` has its origin at the center of the tissue top surface and
  `+z` pointing into the tissue. Every array that holds a position or direction names its
  frame in the variable name or docstring (`tip_rcm`, `target_tissue`).
- **Single source of numbers:** every task constant (rates, limits, ranges, weights)
  lives in `common/task_spec.py` or a scenario YAML file. Never hard-code them elsewhere.
- **Batched first:** environment and motion code operates on a leading batch dimension
  `N` (number of environments) using PyTorch tensors, so the same code runs on CPU, a
  local GPU and Isaac Lab.
- **Determinism:** every random process takes an explicit `torch.Generator` or seed.
- Type hints on public functions. Docstrings state units and frames.
- Formatting and linting: `ruff format` and `ruff check` must pass.

## Tests

- Tests live in `tests/` and run with `pytest` from the repository root.
- Every work order lists required tests; implement all of them.
- Tests must be fast (whole suite under about 60 seconds on a laptop CPU) and must not
  need ROS 2, a GPU, a webcam or the network. Mark anything slower with
  `@pytest.mark.slow`.
- Run `ruff check . && ruff format --check . && pytest -m "not slow"` before pushing.

## When unsure

Do not guess numbers, frames or interfaces. Leave a `TODO(T-XX):` comment, mention it in
the pull request, and continue with the rest of the work order.
