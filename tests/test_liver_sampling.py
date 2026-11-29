import struct
from pathlib import Path

import numpy as np
import pytest
import torch

from analysis.liver_table import build_table
from common.liver_mesh import load_stl, signed_distance, top_surface_z
from common.scenario import load_scenario
from common.task_spec import LiverSpec, RandomizationSpec, TaskSpec
from isaac_task.liver_layout import liver_instance_translations
from light_env.liver_table import LiverTable
from light_env.needle_env import NeedleInsertionEnv

AXES_M = np.array([0.090, 0.070, 0.055])
SCENARIO = load_scenario(Path("scenarios/liver_biopsy.yaml"))


@pytest.fixture(scope="module")
def ellipsoid():
    a, b, c = np.eye(3)
    signs = np.array(np.meshgrid(*[[-1, 1]] * 3)).reshape(3, -1).T
    faces = signs[..., None] * np.stack((a, b, c))
    faces[np.prod(signs, axis=1) < 0] = faces[np.prod(signs, axis=1) < 0][:, [0, 2, 1]]
    for _ in range(4):
        a, b, c = faces.transpose(1, 0, 2)
        ab, bc, ca = a + b, b + c, c + a
        midpoints = [v / np.linalg.norm(v, axis=1, keepdims=True) for v in (ab, bc, ca)]
        ab, bc, ca = midpoints
        faces = np.concatenate(
            [np.stack(t, axis=1) for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))]
        )
    return faces * AXES_M


def test_stl_encodings(tmp_path, ellipsoid):
    vertices_mm = (ellipsoid / LiverSpec().stl_unit_m).astype("<f4")
    binary = tmp_path / "binary.stl"
    ascii_path = tmp_path / "ascii.stl"
    binary.write_bytes(
        b"solid binary".ljust(80)
        + struct.pack("<I", len(vertices_mm))
        + b"".join(bytes(12) + face.tobytes() + bytes(2) for face in vertices_mm)
    )
    facets = [
        "facet normal 0 0 0\nouter loop\n"
        + "\n".join("vertex " + " ".join(str(float(coord)) for coord in vertex) for vertex in face)
        + "\nendloop\nendfacet"
        for face in vertices_mm
    ]
    ascii_path.write_text("solid ellipsoid\n" + "\n".join(facets) + "\nendsolid ellipsoid\n")
    loaded = load_stl(binary)
    assert loaded.dtype == np.float64
    np.testing.assert_array_equal(loaded, load_stl(ascii_path))
    np.testing.assert_allclose(loaded, ellipsoid, atol=1e-8)


def test_ellipsoid_signed_distance(ellipsoid):
    points = AXES_M * [[0, 0, 0], [1.2, 0, 0], [0, 0.99, 0], [0, 0, 1.001], [0, 0, -0.999]]
    distances = signed_distance(points, ellipsoid)
    np.testing.assert_array_equal(distances > 0, ((points / AXES_M) ** 2).sum(axis=1) < 1)
    np.testing.assert_allclose(distances[[1, 3]], [-0.018, -0.000055], atol=1e-12)


@pytest.fixture(scope="module")
def table(ellipsoid):
    return build_table(ellipsoid, SCENARIO.tissue_size_m)


def test_table_geometry_and_seed(table, ellipsoid):
    for name, values in build_table(ellipsoid, SCENARIO.tissue_size_m).items():
        np.testing.assert_array_equal(values, table[name])
    liver, spec = LiverSpec(), RandomizationSpec()
    rotation = table["rotation_liver_to_tissue"]
    np.testing.assert_allclose(rotation @ liver.up_axis_liver, [0, 0, -1])
    offsets, centers, radius = (table[k] for k in ("entry_offset_m", "center_tissue", "radius_m"))
    assert np.ptp(offsets[:, 2]) > 0
    assert np.all(np.linalg.norm(offsets[:, :2], axis=1) <= liver.patch_radius_m)
    entries = offsets + table["anchor_liver_m"] @ rotation.T
    triangles = ellipsoid @ rotation.T
    np.testing.assert_allclose(entries[:, 2], top_surface_z(entries[:, :2], triangles))
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    eligible = -normal[:, 2] >= np.linalg.norm(normal, axis=1) * np.cos(liver.max_surface_tilt_rad)
    np.testing.assert_allclose(entries[:, 2], top_surface_z(entries[:, :2], triangles[eligible]))
    assert (np.unique(offsets, axis=0, return_counts=True)[1] == liver.lesions_per_entry).all()
    clearance = radius + spec.lesion_margin_m
    assert (signed_distance(entries + centers, triangles) >= clearance).all()
    lo, hi = spec.lesion_depth_m
    assert ((lo <= centers[:, 2]) & (centers[:, 2] <= hi)).all()
    lo, hi = spec.lesion_diameter_m
    assert ((lo <= 2 * radius) & (2 * radius <= hi)).all()
    assert (
        np.abs(centers[:, :2]) + clearance[:, None] <= np.array(SCENARIO.tissue_size_m[:2]) / 2
    ).all()
    assert (centers[:, 2] >= clearance).all()
    assert (centers[:, 2] + clearance <= SCENARIO.tissue_size_m[2]).all()


def test_liver_reset(table, tmp_path):
    path = tmp_path / "liver.npz"
    np.savez_compressed(path, **table)
    liver = LiverTable.load(path)
    assert liver.spec == RandomizationSpec()
    options = dict(num_envs=32, seed=49, randomization=liver)
    env = NeedleInsertionEnv(SCENARIO, TaskSpec(), **options)
    repeat = NeedleInsertionEnv(SCENARIO, TaskSpec(), **options)
    for ids in (None, [1, 6]):
        assert torch.equal(env.reset(ids), repeat.reset(ids))
        for name in ("surface_rcm", "center_tissue", "radius_m", "tip_rcm"):
            assert torch.equal(getattr(env, name), getattr(repeat, name))
        assert env.surface_rcm[:, 2].unique().numel() > 1
        center_rcm = env.surface_rcm + env.center_tissue
        cross = torch.linalg.cross(env.direction_tissue, center_rcm)
        torch.testing.assert_close(cross, torch.zeros_like(cross), atol=1e-8, rtol=0)
        delta = env.tip_rcm - env.state_info()["tissue_origin_rcm"] - env.entry_tissue
        assert (delta[:, 2] < 0).all()
        assert (delta.norm(dim=1) <= liver.spec.start_radius_m + 1e-8).all()
        surfaces = torch.tensor(SCENARIO.surface_center_rcm) + liver.entry_offset_m
        matches = (env.surface_rcm[:, None] == surfaces).all(dim=-1)
        matches &= (env.center_tissue[:, None] == liver.center_tissue).all(dim=-1)
        assert (matches & (env.radius_m[:, None] == liver.radius_m)).any(dim=1).all()


def test_liver_instance_layout(table, ellipsoid, tmp_path):
    path = tmp_path / "liver.npz"
    np.savez_compressed(path, **table)
    liver = LiverTable.load(path)
    env = NeedleInsertionEnv(SCENARIO, TaskSpec(), num_envs=16, seed=50, randomization=liver)
    env.reset()
    previous_offsets = env.entry_offset_rcm_m.clone()
    env.reset([1, 6])
    untouched = [i for i in range(env.num_envs) if i not in (1, 6)]
    torch.testing.assert_close(env.entry_offset_rcm_m[untouched], previous_offsets[untouched])

    surface_rcm_m, _ = env._geometry()
    translations_rcm_m = liver_instance_translations(
        surface_rcm_m.numpy(),
        env.entry_offset_rcm_m.numpy(),
        liver.rotation_liver_to_tissue,
        liver.anchor_liver_m,
    )
    triangles_tissue_m = ellipsoid @ liver.rotation_liver_to_tissue.T
    entry_tissue_m = surface_rcm_m.numpy() - translations_rcm_m
    assert np.ptp(entry_tissue_m[:, 2]) > 1e-6
    np.testing.assert_allclose(
        entry_tissue_m[:, 2],
        top_surface_z(entry_tissue_m[:, :2], triangles_tissue_m),
        atol=1e-6,
        rtol=0,
    )


def test_fixed_liver_instance_layout(table, ellipsoid):
    surface_rcm_m = np.tile(SCENARIO.surface_center_rcm, (16, 1))
    rotation = table["rotation_liver_to_tissue"]
    anchor_tissue_m = table["anchor_liver_m"] @ rotation.T
    translations_rcm_m = liver_instance_translations(
        surface_rcm_m, np.zeros_like(surface_rcm_m), rotation, table["anchor_liver_m"]
    )
    np.testing.assert_allclose(translations_rcm_m + anchor_tissue_m, surface_rcm_m)
    triangles_tissue_m = ellipsoid @ rotation.T
    np.testing.assert_allclose(
        anchor_tissue_m[2],
        top_surface_z(anchor_tissue_m[None, :2], triangles_tissue_m),
        atol=1e-6,
        rtol=0,
    )
