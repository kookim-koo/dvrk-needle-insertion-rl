"""STL geometry and signed distances for closed meshes, in meters in the mesh frame."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np

from common.task_spec import LiverSpec


def load_stl(path: str | Path) -> np.ndarray:
    """Read ASCII or binary STL as (F, 3, 3) float64 liver-frame vertices in meters."""
    data = Path(path).read_bytes()
    if len(data) >= 84 and len(data) == 84 + 50 * int.from_bytes(data[80:84], "little"):
        facet = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attr", "<u2")])
        triangles = np.frombuffer(data, dtype=facet, offset=84)["vertices"].astype(np.float64)
    else:
        lines = (line.split() for line in data.decode("ascii").splitlines())
        vertices = [tokens[1:] for tokens in lines if tokens and tokens[0] == "vertex"]
        triangles = np.asarray(vertices, dtype=np.float64).reshape(-1, 3, 3)
    if not len(triangles) or not np.isfinite(triangles).all():
        raise ValueError("STL must contain finite triangles")
    return triangles * LiverSpec().stl_unit_m


def _projected_hits(
    points_xy: np.ndarray, triangles: np.ndarray
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield point indices and hit z for vertical lines in mesh coordinates."""
    for start in range(0, len(triangles), 512):
        tri = triangles[start : start + 512]
        xy = tri[:, :, :2]
        lo, hi = xy.min(axis=1), xy.max(axis=1)
        x, y = points_xy.T
        i, j = np.nonzero(
            (x[:, None] >= lo[:, 0])
            & (x[:, None] <= hi[:, 0])
            & (y[:, None] >= lo[:, 1])
            & (y[:, None] <= hi[:, 1])
        )
        if not len(i):
            continue
        vertices = tri[j]
        a, b, c = vertices[:, :, :2].transpose(1, 0, 2)
        ab, ac = b - a, c - a
        flip = _cross2(ab, ac) < 0
        vertices[flip] = vertices[flip][:, [0, 2, 1]]
        xy = vertices[:, :, :2]
        edges = np.roll(xy, -1, axis=1) - xy
        weights = _cross2(edges, points_xy[i, None] - xy)
        # Half-open edges count a shared projected edge only once at a crossing.
        top_left = (edges[..., 1] > 0) | ((edges[..., 1] == 0) & (edges[..., 0] < 0))
        area = weights.sum(axis=1)
        hit = ((weights > 0) | ((weights == 0) & top_left)).all(axis=1) & (area > 0)
        z = (weights[hit] * vertices[hit][:, [2, 0, 1], 2]).sum(axis=1) / area[hit]
        yield i[hit], z


def _cross2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def top_surface_z(points_xy: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Return minimum z in meters along each vertical line (+z into tissue)."""
    z = np.full(len(points_xy), np.inf)
    for ids, hits in _projected_hits(points_xy, triangles):
        np.minimum.at(z, ids, hits)
    return z


def _dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.einsum("...i,...i->...", a, b)


def closest_on_edges(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Project paired points onto all three closed segments in their common frame."""
    edges = np.roll(triangles, -1, axis=-2) - triangles
    length2 = _dot(edges, edges)
    t = _dot(points[..., None, :] - triangles, edges) / np.where(length2 > 0, length2, 1)
    return triangles + np.clip(t, 0, 1)[..., None] * edges


def _triangle_distance2(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    ab, ac = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    normal = np.cross(ab, ac)
    normal2 = _dot(normal, normal)
    ap = points - triangles[:, 0]
    u = _dot(np.cross(ap, ac), normal)
    v = _dot(np.cross(ab, ap), normal)
    interior = (u >= 0) & (v >= 0) & (u + v <= normal2) & (normal2 > 0)
    delta = points[:, None] - closest_on_edges(points, triangles)
    plane2 = _dot(ap, normal) ** 2 / np.where(normal2 > 0, normal2, 1)
    return np.where(interior, plane2, _dot(delta, delta).min(axis=1))


def signed_distance(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Return nearest-triangle distance in meters, positive inside a closed mesh."""
    points, triangles = np.asarray(points, dtype=float), np.asarray(triangles, dtype=float)
    # Spatial groups and triangle bounds discard pairs that cannot beat a known distance.
    centers = triangles.mean(axis=1)
    bins = np.floor(
        16
        * (centers - centers.min(axis=0))
        / np.maximum(np.ptp(centers, axis=0), np.finfo(float).tiny)
    )
    triangles = triangles[np.lexsort(bins.T)]
    lo, hi = triangles.min(axis=1), triangles.max(axis=1)
    shear = np.array([np.sqrt(2), np.sqrt(3)])
    projected = triangles.copy()
    projected[..., :2] -= projected[..., 2:] * shear
    result = np.empty(len(points))
    for start in range(0, len(points), 256):
        p = points[start : start + 256]
        vertices = triangles[:: max(1, len(triangles) // 256), 0]
        delta = p[:, None] - vertices
        best = _dot(delta, delta).min(axis=1)
        for j in range(0, len(triangles), 256):
            lower, upper = lo[j : j + 256], hi[j : j + 256]
            gap = np.maximum(np.maximum(lower.min(axis=0) - p, p - upper.max(axis=0)), 0)
            ids = np.flatnonzero(_dot(gap, gap) <= best)
            q = p[ids, None]
            gap = np.maximum(np.maximum(lower - q, q - upper), 0)
            i, k = np.nonzero(_dot(gap, gap) <= best[ids, None])
            if len(i):
                np.minimum.at(best, ids[i], _triangle_distance2(p[ids[i]], triangles[j + k]))
        parity = np.zeros(len(p), dtype=bool)
        for i, z in _projected_hits(p[:, :2] - p[:, 2:] * shear, projected):
            np.logical_xor.at(parity, i[z > p[i, 2]], True)
        result[start : start + len(p)] = np.sqrt(best) * np.where(parity, 1, -1)
    return result
