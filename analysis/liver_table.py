"""Build an offline liver reset table from an explicitly supplied STL."""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from common.liver_mesh import closest_on_edges, load_stl, signed_distance, top_surface_z
from common.scenario import load_scenario
from common.task_spec import LiverSpec, RandomizationSpec

SCENARIO = Path("scenarios/liver_biopsy.yaml")


def _rotation(up_axis_liver: tuple[float, float, float]) -> np.ndarray:
    up = np.asarray(up_axis_liver)
    up = up / np.linalg.norm(up)
    x, y, _ = np.cross(up, [0, 0, -1])
    skew = np.array([[0, 0, y], [0, 0, -x], [-y, x, 0]])
    if x == y == 0:
        return np.diag([1.0, -up[2], -up[2]])
    factor = (1 + up[2]) / (x * x + y * y) if up[2] > 0 else 1 / (1 - up[2])
    return np.eye(3) + skew + factor * (skew @ skew)


def build_table(
    triangles_liver: np.ndarray,
    size_tissue: tuple[float, float, float],
    liver: LiverSpec | None = None,
    spec: RandomizationSpec | None = None,
) -> dict[str, np.ndarray]:
    """Return reset rows in tissue axes (meters) and the liver-to-tissue transform."""
    liver, spec = liver or LiverSpec(), spec or RandomizationSpec()
    rotation = _rotation(liver.up_axis_liver)
    triangles = triangles_liver @ rotation.T
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    area2 = np.linalg.norm(normal, axis=1)
    upper = triangles[normal[:, 2] < 0]
    eligible = (area2 > 0) & (-normal[:, 2] >= area2 * np.cos(liver.max_surface_tilt_rad))
    if not eligible.any():
        raise ValueError("Mesh has no eligible upward-facing triangles")
    centroid_tissue = np.average(triangles.mean(axis=1), axis=0, weights=area2)
    anchor = centroid_tissue.copy()
    anchor[2] = top_surface_z(anchor[None, :2], upper)[0]
    if not np.isfinite(anchor[2]):
        edges = np.roll(upper, -1, axis=1) - upper
        closest = closest_on_edges(anchor[:2], upper[..., :2])
        gap = ((closest - anchor[:2]) ** 2).sum(axis=-1)
        xy2 = (edges[..., :2] ** 2).sum(axis=-1)
        t = ((closest - upper[..., :2]) * edges[..., :2]).sum(axis=-1) / np.where(xy2 > 0, xy2, 1)
        edge_points = (upper + t[..., None] * edges).reshape(-1, 3)
        anchor = edge_points[np.lexsort((edge_points[:, 2], gap.ravel()))[0]]

    rng = np.random.default_rng(liver.table_seed)
    candidates = triangles[eligible]
    xy = candidates[..., :2] - anchor[:2]
    gap = np.maximum(np.maximum(xy.min(axis=1), -xy.max(axis=1)), 0)
    near = np.linalg.norm(gap, axis=1) <= liver.patch_radius_m
    weights = area2[eligible][near]
    if not len(weights):
        raise ValueError("No eligible surface triangles near the anchor")
    chosen = rng.choice(candidates[near], liver.entry_candidates, p=weights / weights.sum())
    uv = rng.random((len(chosen), 2))
    uv = np.where(uv.sum(axis=1, keepdims=True) > 1, 1 - uv, uv)
    entries = chosen[:, 0] + (uv[..., None] * (chosen[:, 1:] - chosen[:, :1])).sum(axis=1)
    entries = entries[np.linalg.norm(entries[:, :2] - anchor[:2], axis=1) <= liver.patch_radius_m]
    top_z = top_surface_z(entries[:, :2], triangles)
    entries = entries[np.isclose(entries[:, 2], top_z, rtol=0, atol=1e-12)]

    rows = np.repeat(entries, liver.lesions_per_entry, axis=0)
    centers, radii = np.empty_like(rows), np.empty(len(rows))
    pending = np.arange(len(rows))
    for _ in range(liver.lesion_attempts):
        if not len(pending):
            break
        r = rng.uniform(*spec.lesion_diameter_m, size=len(pending)) / 2
        clearance = r + spec.lesion_margin_m
        half = np.asarray(size_tissue[:2]) / 2 - clearance[:, None]
        low = np.maximum(spec.lesion_depth_m[0], clearance)
        high = np.minimum(spec.lesion_depth_m[1], size_tissue[2] - clearance)
        center = np.column_stack((rng.uniform(-1, 1, half.shape) * half, rng.uniform(0, 1, len(r))))
        center[:, 2] = low + center[:, 2] * (high - low)
        fits = (half >= 0).all(axis=1) & (low <= high)
        fits[fits] = (
            signed_distance(rows[pending[fits]] + center[fits], triangles) >= clearance[fits]
        )
        ids = pending[fits]
        centers[ids], radii[ids] = center[fits], r[fits]
        pending = pending[~fits]
    complete = np.ones(len(entries), dtype=bool)
    complete[pending // liver.lesions_per_entry] = False
    keep = np.repeat(complete, liver.lesions_per_entry)
    if not keep.any():
        raise ValueError(
            "No entry has a full set of liver lesions; check the mesh and sampling ranges"
        )
    return dict(
        entry_offset_m=rows[keep] - anchor,
        center_tissue=centers[keep],
        radius_m=radii[keep],
        rotation_liver_to_tissue=rotation,
        anchor_liver_m=anchor @ rotation,
        **{name: np.asarray(value) for name, value in asdict(spec).items()},
    )


def main() -> None:
    """Write a reset table and report its row count and surface-height spread."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--scenario", default=SCENARIO, type=Path)
    args = parser.parse_args()
    table = build_table(load_stl(args.mesh), load_scenario(args.scenario).tissue_size_m)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **table)
    offsets = table["entry_offset_m"]
    print(f"M={len(offsets)}, surface z spread={1000 * np.ptp(offsets[:, 2]):.2f} mm")


if __name__ == "__main__":
    main()
