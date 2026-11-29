"""End-of-exhale liver geometry and RCM-constrained paths."""

from pathlib import Path

import numpy as np
import pytest

from common.scenario import Lesion, Scenario, load_scenario, plan_paths

SCENARIO_PATH = Path(__file__).resolve().parents[1] / "scenarios" / "liver_biopsy.yaml"


def test_scenario_geometry():
    scenario = load_scenario(SCENARIO_PATH)
    assert scenario.name == "liver_biopsy"
    assert scenario.tissue_size_m == (0.060, 0.060, 0.040)
    assert scenario.surface_center_rcm == (0.0, 0.0, 0.110)
    assert scenario.lesions == (
        Lesion(1, (-0.010, 0.008, 0.015), 0.008),
        Lesion(2, (0.008, -0.006, 0.025), 0.006),
        Lesion(3, (0.022, 0.015, 0.030), 0.006),
        Lesion(4, (-0.004, -0.018, 0.035), 0.005),
    )
    size = np.asarray(scenario.tissue_size_m)
    lower = np.array([-size[0] / 2, -size[1] / 2, 0.0])
    upper = np.array([size[0] / 2, size[1] / 2, size[2]])
    for lesion in scenario.lesions:
        center = np.asarray(lesion.center_tissue)
        radius = lesion.diameter_m / 2
        assert np.all(center - radius >= lower)
        assert np.all(center + radius <= upper)


@pytest.mark.parametrize("surface_rcm", [(0.0, 0.0, 0.110), (0.01, -0.02, 0.110)])
def test_planned_paths(surface_rcm):
    loaded = load_scenario(SCENARIO_PATH)
    scenario = Scenario(loaded.name, loaded.tissue_size_m, surface_rcm, loaded.lesions)
    paths = plan_paths(scenario)
    assert len(paths) == len(scenario.lesions)
    for path, lesion in zip(paths, scenario.lesions, strict=True):
        assert path.lesion_id == lesion.id
        entry = np.asarray(path.entry_tissue)
        direction = np.asarray(path.direction_tissue)
        center = np.asarray(lesion.center_tissue)
        assert entry[2] == 0.0
        assert np.linalg.norm(np.cross(entry + surface_rcm, center + surface_rcm)) < 1e-9
        assert np.linalg.norm(direction) == pytest.approx(1.0)
        assert direction[2] > 0
        assert path.depth_m == pytest.approx(np.linalg.norm(center - entry))
        np.testing.assert_allclose(entry + direction * path.depth_m, center, atol=1e-12)
