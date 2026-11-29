import struct
from dataclasses import replace

import numpy as np
import pytest
from needle_assist_ros.logic.liver import place_liver, read_stl

from common.task_spec import SceneSpec


def test_stl_encodings(tmp_path):
    triangle_mm = (10, 20, 30, 40, 50, 60, 70, 80, 90)
    binary, ascii_stl = tmp_path / "binary.stl", tmp_path / "ascii.stl"
    binary.write_bytes(b"solid".ljust(80) + struct.pack("<I12fH", 1, 0, 0, 1, *triangle_mm, 0))
    ascii_stl.write_text(
        "solid dome\nfacet normal 0 0 1\nouter loop\n"
        "vertex 10 20 30\nvertex 40 50 60\nvertex 70 80 90\n"
        "endloop\nendfacet\nendsolid dome\n"
    )
    np.testing.assert_array_equal(read_stl(binary), read_stl(ascii_stl))
    np.testing.assert_allclose(read_stl(binary), np.reshape(triangle_mm, (1, 3, 3)) / 1000)


def dome(apex_tissue):
    rim_tissue = np.array(
        [[-0.1, -0.1, 0.05], [0.1, -0.1, 0.05], [0.1, 0.1, 0.05], [-0.1, 0.1, 0.05]]
    )
    return np.array(
        [
            *[[apex_tissue, rim_tissue[i], rim_tissue[i - 1]] for i in range(4)],
            rim_tissue[:3],
            rim_tissue[[0, 2, 3]],
        ]
    )


def test_liver_placement():
    apex_tissue = np.array([0, 0, -0.02])
    dome_tissue = dome(apex_tissue)
    # A 90° fixed-X turn followed by a 90° fixed-Z turn maps (x,y,z) to (z,x,y).
    rotation = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    spec = replace(SceneSpec(), mesh_rotation_xyz_rad=(np.pi / 2, 0, np.pi / 2))
    transform = place_liver(dome_tissue @ rotation, spec)
    np.testing.assert_allclose(
        transform @ np.r_[apex_tissue @ rotation, 1], [0, 0, 0, 1], atol=1e-6
    )
    np.testing.assert_allclose(transform[:3, :3], rotation, atol=1e-12)
    with pytest.raises(ValueError, match="misses"):
        place_liver(dome_tissue, replace(SceneSpec(), mesh_entry_offset_m=(1, 0)))


@pytest.mark.parametrize("entry_offset_m", [(0.0, 0.0), (0.012, -0.008)])
def test_liver_placement_centers_translated_dome(entry_offset_m):
    apex_tissue = np.array([*entry_offset_m, -0.02])
    shift_mesh = np.array([0.08, 0.07, 0.03])
    spec = replace(SceneSpec(), mesh_entry_offset_m=entry_offset_m)
    transform = place_liver(dome(apex_tissue) + shift_mesh, spec)
    np.testing.assert_allclose(
        transform @ np.r_[apex_tissue + shift_mesh, 1], [0, 0, 0, 1], atol=1e-6
    )
