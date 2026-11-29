"""Stateless history encoders for dimensionless observations in the rcm frame."""

import torch
from torch import nn
from torch.nn import functional as F

from common.task_spec import TaskSpec

ENCODER_KINDS = ("mlp", "lstm", "gru", "transformer", "tcn", "cfc")


class _RecurrentEncoder(nn.Module):
    def __init__(self, kind: str, spec: TaskSpec) -> None:
        super().__init__()
        config = spec.encoder
        hidden = config.lstm_hidden_size if kind == "lstm" else config.gru_hidden_size
        recurrent = nn.LSTM if kind == "lstm" else nn.GRU
        self.recurrent = recurrent(
            spec.control.obs_dim, hidden, num_layers=config.recurrent_layers, batch_first=True
        )
        self.projection = nn.Linear(hidden, config.feature_dim)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        output, _ = self.recurrent(history)
        return self.projection(output[:, -1])


class _AttentionBlock(nn.Module):
    """Pre-norm self attention using primitive operations supported by ONNX 17."""

    def __init__(self, spec: TaskSpec) -> None:
        super().__init__()
        config = spec.encoder
        width = config.transformer_dim
        self.heads = config.transformer_heads
        self.head_dim = width // self.heads
        self.norm_attention = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.attention_output = nn.Linear(width, width)
        self.norm_feedforward = nn.LayerNorm(width)
        self.feedforward = nn.Sequential(
            nn.Linear(width, config.transformer_feedforward_dim),
            nn.ReLU(),
            nn.Linear(config.transformer_feedforward_dim, width),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, width = x.shape
        qkv = self.qkv(self.norm_attention(x))
        qkv = qkv.reshape(batch, length, 3, self.heads, self.head_dim)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        weights = (query @ key.transpose(-2, -1) / self.head_dim**0.5).softmax(dim=-1)
        attended = (weights @ value).transpose(1, 2).reshape(batch, length, width)
        x = x + self.attention_output(attended)
        return x + self.feedforward(self.norm_feedforward(x))


class _TransformerEncoder(nn.Module):
    def __init__(self, spec: TaskSpec) -> None:
        super().__init__()
        config = spec.encoder
        self.embedding = nn.Linear(spec.control.obs_dim, config.transformer_dim)
        self.position = nn.Parameter(
            torch.zeros(1, spec.control.history_len, config.transformer_dim)
        )
        self.layers = nn.Sequential(
            *(_AttentionBlock(spec) for _ in range(config.transformer_layers))
        )
        self.projection = nn.Linear(config.transformer_dim, config.feature_dim)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        x = self.layers(self.embedding(history) + self.position)
        return self.projection(x[:, -1])


class _CausalBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int) -> None:
        super().__init__()
        self.left_padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map dimensionless [N, channels, L] features to the same shape."""
        return x + self.conv(F.pad(x, (self.left_padding, 0))).relu()


class _TCNEncoder(nn.Module):
    def __init__(self, spec: TaskSpec) -> None:
        super().__init__()
        config = spec.encoder
        channels = config.tcn_channels
        self.embedding = nn.Linear(spec.control.obs_dim, channels)
        self.blocks = nn.Sequential(
            *(
                _CausalBlock(channels, config.tcn_kernel_size, dilation)
                for dilation in config.tcn_dilations
            )
        )
        self.projection = nn.Linear(channels, config.feature_dim)

    def sequence_features(self, history: torch.Tensor) -> torch.Tensor:
        """Return dimensionless [N, L, channels] causal features of rcm history."""
        return self.blocks(self.embedding(history).transpose(1, 2)).transpose(1, 2)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        """Project the newest features of dimensionless [N, L, D] rcm history."""
        return self.projection(self.sequence_features(history)[:, -1])


class _CfCCell(nn.Module):
    """Gated closed-form update from Hasani et al. (2022), Eq. 4."""

    def __init__(self, input_dim: int, hidden: int) -> None:
        super().__init__()
        self.backbone = nn.Linear(input_dim + hidden, hidden)
        # One affine transform for the three heads f, g and h.
        self.heads = nn.Linear(hidden, 3 * hidden)

    def forward(self, sample: torch.Tensor, state: torch.Tensor, dt: float) -> torch.Tensor:
        """Update [N, hidden] state from dimensionless [N, D] rcm input and dt in seconds."""
        shared = self.backbone(torch.cat((sample, state), dim=-1)).tanh()
        rate, left, right = self.heads(shared).chunk(3, dim=-1)
        gate = torch.sigmoid(-rate * dt)
        return gate * left.tanh() + (1 - gate) * right.tanh()


class _CfCEncoder(nn.Module):
    def __init__(self, spec: TaskSpec) -> None:
        super().__init__()
        self.hidden = spec.encoder.cfc_hidden_size
        self.dt = spec.control.dt
        self.cell = _CfCCell(spec.control.obs_dim, self.hidden)
        self.projection = nn.Linear(self.hidden, spec.encoder.feature_dim)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        """Encode dimensionless [N, L, D] rcm history as [N, feature_dim]."""
        state = history.new_zeros((history.shape[0], self.hidden))
        states = []
        for sample in history.unbind(dim=1):
            state = self.cell(sample, state, self.dt)
            states.append(state)
        # Pool across the window so early samples retain a direct path to the readout.
        return self.projection(torch.stack(states, dim=1).mean(dim=1))


def make_encoder(kind: str, spec: TaskSpec) -> nn.Module:
    """Map oldest-first [N, L, D] dimensionless rcm history to [N, feature_dim].

    Initialization uses PyTorch's RNG; seed it with torch.manual_seed before calling.
    Every call consumes the full window without carrying state between windows.
    """
    if kind == "mlp":
        sizes = (
            spec.control.history_len * spec.control.obs_dim,
            *spec.encoder.mlp_hidden_sizes,
            spec.encoder.feature_dim,
        )
        layers: list[nn.Module] = [nn.Flatten(start_dim=1)]
        for index, (input_dim, output_dim) in enumerate(zip(sizes[:-1], sizes[1:], strict=True)):
            layers.append(nn.Linear(input_dim, output_dim))
            if index < len(sizes) - 2:
                layers.append(nn.ReLU())
        return nn.Sequential(*layers)
    if kind in ("lstm", "gru"):
        return _RecurrentEncoder(kind, spec)
    if kind == "transformer":
        return _TransformerEncoder(spec)
    if kind == "tcn":
        return _TCNEncoder(spec)
    if kind == "cfc":
        return _CfCEncoder(spec)
    raise ValueError(f"Unknown encoder kind: {kind!r}; expected one of {ENCODER_KINDS}")
