"""Tensor-backed liver reset rows."""

from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch

from common.task_spec import RandomizationSpec


@dataclass(frozen=True)
class LiverTable:
    """Offsets along RCM axes, lesion centers in tissue, and radii, all in meters."""

    entry_offset_m: torch.Tensor
    center_tissue: torch.Tensor
    radius_m: torch.Tensor
    spec: RandomizationSpec
    rotation_liver_to_tissue: np.ndarray | None = None
    anchor_liver_m: np.ndarray | None = None

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cpu") -> "LiverTable":
        """Load reset rows and the exact randomization settings used to build them."""
        with np.load(path, allow_pickle=False) as data:
            settings = {
                field.name: data[field.name].tolist() for field in fields(RandomizationSpec)
            }
            spec = RandomizationSpec(
                **{
                    name: tuple(value) if isinstance(value, list) else value
                    for name, value in settings.items()
                }
            )
            offsets, centers, radii = (
                torch.as_tensor(data[name], dtype=torch.float32, device=device)
                for name in ("entry_offset_m", "center_tissue", "radius_m")
            )
            rotation = data.get("rotation_liver_to_tissue")
            anchor_liver_m = data.get("anchor_liver_m")
        if (
            radii.ndim != 1
            or not radii.numel()
            or offsets.shape != (radii.numel(), 3)
            or centers.shape != offsets.shape
            or not all(x.isfinite().all() for x in (offsets, centers, radii))
            or not (radii > 0).all()
        ):
            raise ValueError("Invalid liver reset table geometry")
        return cls(offsets, centers, radii, spec, rotation, anchor_liver_m)
