# T-10: ONNX export and equivalence check

Branch: `codex/T-10-onnx-export`. Stage 2. Plan sections 10, 11. Depends on T-09.

## Goal
Export a trained policy to a single ONNX file that the ROS side (T-14, no PyTorch) and the
evaluation tool can run, and prove it computes the same actions.

## Files
- `export/__init__.py`, `export/export_onnx.py`, `export/check_equivalence.py`
- `evaluation/onnx_controller.py` (registers `onnx:<path>`)
- `tests/test_export.py`

## Requirements
- `python -m export.export_onnx --checkpoint <path> --out <file.onnx>`: input
  `history` `[N, 25, 13]` float32 (dynamic N), output `action` `[N, 3]` float32, the
  deterministic action clipped to `[-1, 1]`. Opset 17.
- A sidecar `<file>.json` with: encoder kind, algorithm, observation layout
  (`OBS_LAYOUT`), `pos_scale_m`, `vel_scale_mps`, `step_limit_m`, `history_len`, `dt`, and a
  hash of `TaskSpec` values, so the runtime can refuse a mismatched spec.
- `check_equivalence.py`: PyTorch vs `onnxruntime` on (a) 1 000 random histories and
  (b) histories recorded from 5 light-environment episodes; report max absolute
  difference; fail above 1e-5.
- `onnx:<path>` controller runs through `onnxruntime` only (no PyTorch in its act path
  except converting tensors), so it mirrors the ROS runner.

## Tests
- For each encoder kind (untrained, from a fresh model): export, equivalence below 1e-5,
  sidecar fields present and the spec hash matches `TaskSpec()`.
- `evaluate` with `onnx:<path>` returns the same rows as with `policy:<checkpoint>` for the
  same seed (identical actions within 1e-5, identical metrics).
- Loading with a mismatched spec hash raises a clear error.

## Out of scope
The ROS runner itself (T-14).
