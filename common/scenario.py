"""Scenario loading and fixed end-of-exhale paths; positions are in meters."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import numpy as np
import yaml


@dataclass(frozen=True)
class Lesion:
    id: int
    center_tissue: tuple[float, float, float]
    diameter_m: float


@dataclass(frozen=True)
class Scenario:
    """Tissue block centered in x/y, extending from z=0 to its thickness in tissue."""

    name: str
    tissue_size_m: tuple[float, float, float]
    surface_center_rcm: tuple[float, float, float]
    lesions: tuple[Lesion, ...]


@dataclass(frozen=True)
class PlannedPath:
    """Entry in tissue (m), unit direction in tissue, entry-to-center depth (m)."""

    lesion_id: int
    entry_tissue: tuple[float, float, float]
    direction_tissue: tuple[float, float, float]
    depth_m: float


def load_scenario(path: str | Path) -> Scenario:
    """Load SI geometry from YAML; tissue axes are parallel to rcm."""
    with Path(path).open(encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    return Scenario(
        name=data["name"],
        tissue_size_m=tuple(data["tissue_size_m"]),
        surface_center_rcm=tuple(data["surface_center_rcm"]),
        lesions=tuple(
            Lesion(item["id"], tuple(item["center_tissue"]), item["diameter_m"])
            for item in data["lesions"]
        ),
    )


Array = TypeVar("Array")


def path_geometry(
    surface_rcm: Array, center_tissue: Array, norm: Callable[[Array], Array]
) -> tuple[Array, Array, Array]:
    """Plan along the RCM-to-lesion ray for arrays shaped (..., 3), in meters.

    The surface must lie between the RCM and lesion along z. The supplied
    NumPy or Torch norm reduces the last axis without keeping that dimension.
    """
    center_rcm = surface_rcm + center_tissue
    entry_tissue = center_rcm * (surface_rcm[..., 2:3] / center_rcm[..., 2:3]) - surface_rcm
    entry_tissue[..., 2] = 0.0
    direction_tissue = center_rcm / norm(center_rcm)[..., None]
    return entry_tissue, direction_tissue, norm(center_tissue - entry_tissue)


def plan_paths(scenario: Scenario) -> list[PlannedPath]:
    """Intersect RCM-to-lesion rays with tissue z=0 at end of exhale (meters)."""
    surface_rcm = np.asarray(scenario.surface_center_rcm, dtype=float)
    paths = []
    for lesion in scenario.lesions:
        center_tissue = np.asarray(lesion.center_tissue, dtype=float)
        if not (surface_rcm[2] > 0 and surface_rcm[2] + center_tissue[2] > surface_rcm[2]):
            raise ValueError("Path requires the tissue surface and lesion ahead of the RCM")
        entry_tissue, direction_tissue, depth_m = path_geometry(
            surface_rcm, center_tissue, np.linalg.norm
        )
        paths.append(
            PlannedPath(lesion.id, tuple(entry_tissue), tuple(direction_tissue), float(depth_m))
        )
    return paths
