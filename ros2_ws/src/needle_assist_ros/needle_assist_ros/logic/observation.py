"""Dimensionless single-environment observations from rcm measurements."""

import numpy as np
from numpy.typing import NDArray

from common.task_spec import ControlSpec

OBS_LAYOUT: dict[str, slice] = {
    "waypoint_delta_rcm": slice(0, 3),
    "path_dir_obs_rcm": slice(3, 6),
    "tip_vel_rcm": slice(6, 9),
    "prev_action_norm": slice(9, 12),
    "progress": slice(12, 13),
}


class HistoryBuffer:
    """Store dimensionless observations oldest first."""

    def __init__(self, length: int, dim: int) -> None:
        self._history = np.zeros((length, dim), dtype=np.float32)

    def reset(self, fill: NDArray | None = None) -> None:
        """Fill all steps with the same dimensionless observation or zero."""
        self._history[:] = 0 if fill is None else fill

    def push(self, x: NDArray) -> None:
        """Append a dimensionless observation and discard the oldest step."""
        self._history[:-1] = self._history[1:]
        self._history[-1] = x

    def get(self) -> NDArray:
        """Return dimensionless observations of shape (length, dim), oldest first."""
        return self._history


def build_step_obs(
    waypoint_obs_rcm: NDArray,
    tip_rcm: NDArray,
    path_dir_obs_rcm: NDArray,
    tip_vel_rcm: NDArray,
    prev_action_norm: NDArray,
    progress: float | NDArray,
) -> NDArray:
    """Build a dimensionless vector from rcm positions (m), velocity (m/s) and unit direction."""
    control = ControlSpec()
    values = (
        (waypoint_obs_rcm - tip_rcm) / control.pos_scale_m,
        path_dir_obs_rcm,
        tip_vel_rcm / control.vel_scale_mps,
        prev_action_norm,
        progress,
    )
    obs = np.empty(control.obs_dim, dtype=np.float32)
    for slot, value in zip(OBS_LAYOUT.values(), values, strict=True):
        obs[slot] = value
    return obs
