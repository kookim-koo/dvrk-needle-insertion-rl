from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from analysis.port_placement import lateral_motion, rejection_reason, summarize_ports, translate
from common.scenario import load_scenario, plan_paths
from common.task_spec import TaskSpec


@pytest.fixture
def scenario():
    return load_scenario(Path("scenarios/liver_biopsy.yaml"))


def test_lateral_motion():
    direction_tissue = torch.tensor([1.0, 0.0, 0.0])
    motion_tissue = torch.tensor([[0.003, 0.0, 0.0], [0.0, 0.003, 0.004]])
    torch.testing.assert_close(
        lateral_motion(motion_tissue, direction_tissue), torch.tensor([0.0, 0.005])
    )


def test_translated_path_direction(scenario):
    shifted = translate(scenario, 0.010, -0.005)
    center_rcm = np.array(shifted.surface_center_rcm) + scenario.lesions[0].center_tissue
    direction_tissue = plan_paths(shifted)[0].direction_tissue
    np.testing.assert_allclose(direction_tissue, center_rcm / np.linalg.norm(center_rcm))
    assert direction_tissue != plan_paths(scenario)[0].direction_tissue


def test_reachability_rejects_workspace_exit(scenario):
    spec = TaskSpec()
    assert rejection_reason(scenario, spec) == ""
    # The nominal paths at this offset are inside the workspace, but the
    # positive breathing excursion of lesion 3 exceeds the x limit.
    shifted = translate(scenario, 0.020, 0.0)
    assert rejection_reason(shifted, spec) == "lesion 3: workspace box"


def test_summary_selects_lowest_damage_within_success_margin():
    prediction = pd.DataFrame(
        dict(
            lesion_id=[1, 1, 1],
            dx_mm=[0, 10, 20],
            dy_mm=[0, 0, 0],
            lateral_mean_mm=[3, 2, 1],
            lateral_rms_mm=[4, 3, 2],
        )
    )
    measured = prediction[["lesion_id", "dx_mm", "dy_mm"]].assign(
        controller="pid_kalman",
        success=[True, True, False],
        damage_mm=[9, 6, 3],
    )
    summary = summarize_ports(prediction, measured, margin=0.05).iloc[0]
    assert (summary.dx_mm, summary.dy_mm) == (10, 0)
    assert summary.spearman_mean == pytest.approx(1)
    assert summary.spearman_rms == pytest.approx(1)
