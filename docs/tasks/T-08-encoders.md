# T-08: History encoders (MLP, LSTM, GRU, Transformer)

Branch: `codex/T-08-encoders`. Stage 2. Plan sections 6, 9 (item 5). Depends on T-04.

## Goal
Four interchangeable encoders that map the observation history `[N, 25, 13]` to a feature
vector `[N, 128]`, with about the same number of parameters, so that the learned policies
differ only in how they use time.

## Files
- `common/networks.py`, `tests/test_networks.py`
- `common/task_spec.py`: new `EncoderSpec` (feature size, hidden sizes, layers, heads,
  parameter budget); every size comes from there.

## Interface
```python
def make_encoder(kind: str, spec: TaskSpec) -> nn.Module   # kind in ENCODER_KINDS
ENCODER_KINDS = ("mlp", "lstm", "gru", "transformer")
# every encoder: forward(history: [N, L, D] float32) -> [N, feature_dim]
```
- `mlp`: flatten `L * D` -> hidden layers -> `feature_dim`.
- `lstm`, `gru`: batch-first recurrent layers over the 25 steps; feature from the last
  step's output through a linear layer. The full window is fed every control step; no
  hidden state is carried between steps (keeps training, ONNX and ROS stateless).
- `transformer`: linear embedding, learned positional embedding for `L` positions,
  encoder layers (pre-norm), feature from the newest position through a linear layer.
- Parameter count of every encoder within +-20 % of `EncoderSpec.param_budget`
  (100 000 per plan) — choose the default sizes in `EncoderSpec` to satisfy this.
- Exportable to ONNX (opset 17) with a dynamic batch dimension; no data-dependent Python
  control flow in `forward`.

## Tests
- Output shape `[N, feature_dim]` for N in {1, 7}; float32; finite.
- Parameter count of each kind within the budget band.
- Same seed gives identical initial weights and outputs.
- Gradients reach every parameter (sum of outputs backpropagates without `None` grads).
- Each encoder uses the time axis: changing only the oldest step changes the output for
  `lstm`, `gru`, `transformer` and `mlp`.
- ONNX export and `onnxruntime` inference match PyTorch within 1e-5 for N = 1 and N = 5.

## Out of scope
Policy and value heads, skrl (T-09).

## Amendments (decided during review)
- 2026-11-14 (review, non-blocking): the Transformer positional embedding starts at zero;
  a small random initialization may be tried later.
