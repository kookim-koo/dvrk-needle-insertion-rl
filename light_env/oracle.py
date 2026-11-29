"""Perfect-information waypoint follower for environment validation only."""

import torch

from common.task_spec import TaskSpec


class OracleController:
    uses_gate = False

    def reset(self, env_ids: torch.Tensor | None) -> None:
        """Stateless controller; no episode state to clear."""

    def __init__(self, spec: TaskSpec | None = None) -> None:
        self.spec = spec or TaskSpec()

    def act(self, obs: torch.Tensor, info: dict) -> torch.Tensor:
        """Return normalized rcm displacement toward the true waypoint (meters)."""
        action = (info["waypoint_true_rcm"] - info["tip_rcm"]) / self.spec.control.step_limit_m
        return action / action.norm(dim=1, keepdim=True).clamp_min(1)
