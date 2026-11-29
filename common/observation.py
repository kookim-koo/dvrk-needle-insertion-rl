"""Batched, dimensionless observations from SI measurements in the rcm frame."""

import torch

from common.task_spec import ControlSpec

OBS_LAYOUT: dict[str, slice] = {
    "waypoint_delta_rcm": slice(0, 3),
    "path_dir_obs_rcm": slice(3, 6),
    "tip_vel_rcm": slice(6, 9),
    "prev_action_norm": slice(9, 12),
    "progress": slice(12, 13),
}


class HistoryBuffer:
    """Store [N, L, D] observations, oldest first, on the requested device."""

    def __init__(self, num_envs: int, length: int, dim: int, device: torch.device | str) -> None:
        self._history = torch.zeros((num_envs, length, dim), device=device)

    def reset(self, env_ids: torch.Tensor | None = None, fill: torch.Tensor | None = None) -> None:
        """Reset selected rows to zero or repeat each dimensionless [n, D] fill."""
        rows = slice(None) if env_ids is None else env_ids
        self._history[rows] = 0 if fill is None else fill.unsqueeze(1)

    def push(self, x: torch.Tensor) -> None:
        """Append dimensionless [N, D] observations and discard the oldest step."""
        self._history[:, :-1] = self._history[:, 1:].clone()
        self._history[:, -1] = x

    def get(self) -> torch.Tensor:
        """Return dimensionless history [N, L, D], oldest first."""
        return self._history


def build_step_obs(
    waypoint_obs_rcm: torch.Tensor,
    tip_rcm: torch.Tensor,
    path_dir_obs_rcm: torch.Tensor,
    tip_vel_rcm: torch.Tensor,
    prev_action_norm: torch.Tensor,
    progress: torch.Tensor,
) -> torch.Tensor:
    """Build [N, 13] from rcm positions (m), velocity (m/s), and unit direction.

    Actions are normalized; progress is dimensionless [N] or [N, 1].
    """
    control = ControlSpec()
    return torch.cat(
        (
            (waypoint_obs_rcm - tip_rcm) / control.pos_scale_m,
            path_dir_obs_rcm,
            tip_vel_rcm / control.vel_scale_mps,
            prev_action_norm,
            progress.reshape(-1, 1),
        ),
        dim=-1,
    )
