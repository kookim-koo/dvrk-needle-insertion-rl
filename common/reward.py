"""Elementary batched reward and tissue damage calculations in SI units."""

import torch

from common.task_spec import RewardSpec


def lateral_displacement(
    tip_prev_tissue: torch.Tensor,
    tip_tissue: torch.Tensor,
    path_dir_tissue: torch.Tensor,
) -> torch.Tensor:
    """Return [N] lateral travel (m) from [N, 3] tissue positions and unit paths."""
    step_tissue = tip_tissue - tip_prev_tissue
    along_path = (step_tissue * path_dir_tissue).sum(dim=-1, keepdim=True)
    return torch.linalg.vector_norm(step_tissue - along_path * path_dir_tissue, dim=-1)


def compute_reward(
    spec: RewardSpec,
    waypoint_true_rcm: torch.Tensor,
    tip_rcm: torch.Tensor,
    lateral_inside: torch.Tensor,
    action_norm: torch.Tensor,
    prev_action_norm: torch.Tensor,
    hold_inside: torch.Tensor,
) -> torch.Tensor:
    """Return [N] reward using true rcm positions (m) and normalized [N, 3] actions.

    Lateral travel is [N] in meters, already masked to zero outside tissue.
    The [N] boolean hold_inside indicates HOLD inside the lesion.
    """
    distance = torch.linalg.vector_norm(waypoint_true_rcm - tip_rcm, dim=-1)
    return (
        -spec.waypoint_weight * distance / spec.waypoint_scale_m
        - spec.lateral_weight * lateral_inside / spec.lateral_scale_m
        - spec.action_weight * action_norm.square().sum(dim=-1)
        - spec.action_change_weight * (action_norm - prev_action_norm).square().sum(dim=-1)
        + spec.hold_inside_bonus * hold_inside
    )
