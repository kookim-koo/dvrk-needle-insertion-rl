"""Read STL geometry and align its entry surface with the tissue origin."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from common.task_spec import SceneSpec

_DEFAULT_SPEC = SceneSpec()
STL_M_TO_MM = 1000
_FACET = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])


def read_stl(path: str | Path) -> NDArray:
    """Return STL triangles [N, 3, 3] in mesh-frame meters."""
    data = Path(path).read_bytes()
    count = int.from_bytes(data[80:84], "little")
    if len(data) == 84 + count * _FACET.itemsize:
        triangles_mesh_mm = np.frombuffer(data, _FACET, offset=84)["vertices"]
    else:
        vertices_mesh_mm = [
            line[1:]
            for row in data.decode("ascii").splitlines()
            if (line := row.split()) and line[0].lower() == "vertex"
        ]
        triangles_mesh_mm = np.asarray(vertices_mesh_mm, dtype=float).reshape(-1, 3, 3)
    if not len(triangles_mesh_mm) or not np.isfinite(triangles_mesh_mm).all():
        raise ValueError("STL requires finite triangles")
    return triangles_mesh_mm.astype(float) / STL_M_TO_MM


def place_liver(triangles_mesh: NDArray, spec: SceneSpec = _DEFAULT_SPEC) -> NDArray:
    """Return a rigid 4×4 mesh-to-tissue transform for input vertices in meters."""
    cx, cy, cz = np.cos(spec.mesh_rotation_xyz_rad)
    sx, sy, sz = np.sin(spec.mesh_rotation_xyz_rad)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    rotation = rz @ ry @ rx
    triangles_tissue = triangles_mesh @ rotation.T
    if not len(triangles_tissue):
        raise ValueError("Tissue axis misses liver mesh")
    xy_tissue = triangles_tissue[..., :2]
    center_xy = (xy_tissue.min(axis=(0, 1)) + xy_tissue.max(axis=(0, 1))) / 2
    shift_xy = -(center_xy + spec.mesh_entry_offset_m)
    xy_tissue += shift_xy
    a, b, c = triangles_tissue.transpose(1, 0, 2)
    u, v = b - a, c - a
    # Solve for barycentric coordinates where the ray has x=y=0.
    det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    valid = np.abs(det) > spec.ray_parallel_tol_m2
    i = np.divide(a[:, 1] * v[:, 0] - a[:, 0] * v[:, 1], det, where=valid, out=np.zeros_like(det))
    j = np.divide(u[:, 1] * a[:, 0] - u[:, 0] * a[:, 1], det, where=valid, out=np.zeros_like(det))
    z_start = triangles_tissue[..., 2].min() - spec.ray_margin_m
    distance = a[:, 2] + i * u[:, 2] + j * v[:, 2] - z_start
    hits = distance[valid & (i >= 0) & (j >= 0) & (i + j <= 1) & (distance >= 0)]
    if not len(hits):
        raise ValueError("Tissue axis misses liver mesh")
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:2, 3] = shift_xy
    transform[2, 3] = -(z_start + hits.min())
    return transform


def rotation_quaternion(rotation: NDArray) -> tuple[float, float, float, float]:
    """Convert a proper mesh-to-tissue rotation matrix to a unit (x, y, z, w) quaternion."""
    trace = np.trace(rotation)
    # The upper block and last column form 4 q qᵀ. Use its largest column
    # so the conversion remains stable for rotations near 180 degrees.
    products = np.empty((4, 4))
    products[:3, :3] = rotation + rotation.T + (1 - trace) * np.eye(3)
    antisymmetric = rotation - rotation.T
    products[:3, 3] = antisymmetric[2, 1], antisymmetric[0, 2], antisymmetric[1, 0]
    products[3, :3] = products[:3, 3]
    products[3, 3] = 1 + trace
    quaternion = products[:, np.argmax(products.diagonal())]
    x, y, z, w = map(float, quaternion / np.linalg.norm(quaternion))
    return x, y, z, w
