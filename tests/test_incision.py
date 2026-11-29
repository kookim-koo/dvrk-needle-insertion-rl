from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
from needle_assist_ros.logic.incision import (
    guide_circles,
    image_to_tissue,
    select_incision,
    tissue_to_image,
    tissue_to_rcm,
)

from common.scenario import Scenario, load_scenario, plan_paths
from common.task_spec import IncisionSpec

SPEC = IncisionSpec()


@pytest.fixture
def scenario() -> Scenario:
    return load_scenario(Path(__file__).resolve().parents[1] / "scenarios/liver_biopsy.yaml")


def test_canvas_corners_and_round_trip(scenario: Scenario) -> None:
    left, top, right, bottom = SPEC.canvas_rect
    corners_image = np.array([[left, top], [right, top], [left, bottom], [right, bottom]])
    half_x, half_y = np.asarray(scenario.tissue_size_m[:2]) / 2
    corners_tissue = np.array(
        [[-half_x, -half_y, 0], [half_x, -half_y, 0], [-half_x, half_y, 0], [half_x, half_y, 0]]
    )
    np.testing.assert_allclose(image_to_tissue(corners_image, scenario), corners_tissue)
    points_image = np.vstack([corners_image, [0.36, 0.67]])
    np.testing.assert_allclose(
        tissue_to_image(image_to_tissue(points_image, scenario), scenario), points_image
    )


@pytest.mark.parametrize(("offset_m", "reason"), [(0.0, "ok"), (0.002, "ok"), (0.004, "too_far")])
def test_distance_to_planned_entry(scenario: Scenario, offset_m: float, reason: str) -> None:
    path = plan_paths(scenario)[0]
    stroke_tissue = np.asarray(path.entry_tissue) + np.column_stack(
        (np.linspace(-0.006, 0.006, 12), np.full(12, offset_m), np.zeros(12))
    )
    result = select_incision(tissue_to_image(stroke_tissue, scenario), scenario)
    assert result.reason == reason
    assert result.accepted == (reason == "ok")
    assert result.lesion_id == path.lesion_id
    np.testing.assert_allclose(result.entry_tissue, path.entry_tissue)
    assert result.distance_to_entry_m == pytest.approx(offset_m)


def test_multiple_circles(scenario: Scenario) -> None:
    first, second, *_ = plan_paths(scenario)
    stroke_tissue = np.linspace(first.entry_tissue, second.entry_tissue, 30)
    result = select_incision(tissue_to_image(stroke_tissue, scenario), scenario)
    assert not result.accepted
    assert result.reason == "several_circles"


@pytest.mark.parametrize(("end_x_m", "reason"), [(-0.010, "no_circle"), (-0.024, "too_short")])
def test_missed_and_short_strokes(scenario: Scenario, end_x_m: float, reason: str) -> None:
    stroke_tissue = np.linspace([-0.025, 0.025, 0], [end_x_m, 0.025, 0], 20)
    result = select_incision(tissue_to_image(stroke_tissue, scenario), scenario)
    assert not result.accepted
    assert result.reason == reason


def test_jump_keeps_longest_segment(scenario: Scenario) -> None:
    first, second, *_ = plan_paths(scenario)
    short_tissue = np.asarray(second.entry_tissue) + np.linspace([-0.003, 0, 0], [0.003, 0, 0], 30)
    long_tissue = np.asarray(first.entry_tissue) + np.linspace([-0.007, 0, 0], [0.007, 0, 0], 10)
    stroke_image = tissue_to_image(np.vstack([short_tissue, long_tissue]), scenario)
    result = select_incision(stroke_image, scenario)
    assert result.accepted
    assert result.lesion_id == first.lesion_id
    expected = select_incision(tissue_to_image(long_tissue, scenario), scenario)
    np.testing.assert_allclose(result.line_tissue, expected.line_tissue)
    steps_m = np.linalg.norm(np.diff(result.line_tissue, axis=0), axis=1)
    np.testing.assert_allclose(steps_m[:-1], SPEC.resample_spacing_m)


def test_default_guide_circles_are_disjoint(scenario: Scenario) -> None:
    circles = guide_circles(scenario)
    paths = plan_paths(scenario)
    assert len(paths) == len(circles)
    for path, circle in zip(paths, circles, strict=True):
        assert path.lesion_id == circle.lesion_id
        np.testing.assert_allclose(circle.center_tissue, path.entry_tissue)
        np.testing.assert_allclose(
            image_to_tissue(circle.center_image, scenario), circle.center_tissue
        )
        assert circle.radius_m == SPEC.guide_radius_m
    for first, second in combinations(circles, 2):
        separation_m = np.linalg.norm(first.center_tissue - second.center_tissue)
        assert separation_m > first.radius_m + second.radius_m
        assert separation_m > 0.0125


def test_estimated_guide_preserves_planned_entry(scenario: Scenario) -> None:
    path = plan_paths(scenario)[0]
    center_tissue = np.asarray(path.entry_tissue) + [0, 0.006, 0]
    estimates = {path.lesion_id: center_tissue}
    stroke_tissue = center_tissue + np.linspace([-0.004, 0, 0], [0.004, 0, 0], 12)
    stroke_image = tissue_to_image(stroke_tissue, scenario)
    # Outside points should not change the fitted line or selection.
    stroke_image = np.vstack([[0.0, 0.0], stroke_image, [1.0, 1.0]])
    assert select_incision(stroke_image, scenario).reason == "no_circle"
    result = select_incision(stroke_image, scenario, estimated_entries_tissue=estimates)
    assert result.reason == "too_far"
    assert result.distance_to_entry_m == pytest.approx(0.006)
    np.testing.assert_allclose(result.entry_tissue, path.entry_tissue)


def test_tissue_to_rcm_adds_offset() -> None:
    line_tissue = np.array([[0.001, 0.002, 0], [-0.003, 0.004, 0]])
    offset_rcm = (0.002, -0.003, 0.110)
    np.testing.assert_allclose(
        tissue_to_rcm(line_tissue, offset_rcm), [[0.003, -0.001, 0.110], [-0.001, 0.001, 0.110]]
    )
