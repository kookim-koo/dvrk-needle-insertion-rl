"""Batched geometry for the tissue wireframe markers."""

import torch


def tissue_edge_layout(
    size_tissue_m: torch.Tensor, num_envs: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (N*12, 3) offsets in meters from the tissue block center and (N*12,) indices.

    Offsets use the tissue axes. Prototype order is x, y, z, with four edges per axis
    in each environment.
    """
    signs_tissue = size_tissue_m.new_tensor(
        (
            ((0, -1, -1), (0, -1, 1), (0, 1, -1), (0, 1, 1)),
            ((-1, 0, -1), (-1, 0, 1), (1, 0, -1), (1, 0, 1)),
            ((-1, -1, 0), (-1, 1, 0), (1, -1, 0), (1, 1, 0)),
        )
    )
    offsets_tissue_m = (signs_tissue * (size_tissue_m / 2)).reshape(-1, 3)
    indices = torch.arange(signs_tissue.shape[0], device=size_tissue_m.device)
    return offsets_tissue_m.repeat(num_envs, 1), indices.repeat_interleave(4).repeat(num_envs)
