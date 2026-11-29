"""Shared policy action layout and insertion gate mapping."""

import torch

from common.task_spec import ControlSpec, PhaseSpec


def action_dim(control: ControlSpec, gated: bool) -> int:
    """Return the RCM displacement width plus one scalar when gated."""
    return control.action_dim + int(gated)


def gate_scale(phase: PhaseSpec, gate_max_speed_mps: float | None) -> float:
    """Return the unitless ratio of the configured and environment speeds in m/s."""
    return 1.0 if gate_max_speed_mps is None else gate_max_speed_mps / phase.gated_insert_speed_mps


def split_gate(actions: torch.Tensor, scale: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Split normalized RCM displacement and decode the unitless environment gate."""
    actions = actions.clamp(-1, 1)
    return actions[..., :-1], ((actions[..., -1] + 1) / 2) * scale
