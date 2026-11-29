"""Map webcam strokes to tissue and select an incision entry."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from common.scenario import Scenario, plan_paths
from common.task_spec import IncisionSpec

_DEFAULT_SPEC = IncisionSpec()


@dataclass(frozen=True)
class GuideCircle:
    """Guide geometry in tissue (meters) and normalized image coordinates.

    A tissue circle can appear as an ellipse in normalized image coordinates.
    """

    lesion_id: int
    center_tissue: NDArray[np.float64]
    radius_m: float
    center_image: NDArray[np.float64]
    radii_image: NDArray[np.float64]


@dataclass(frozen=True)
class IncisionResult:
    """Selection and processed line [K, 3] in tissue (meters)."""

    accepted: bool
    lesion_id: int | None
    entry_tissue: NDArray[np.float64] | None
    distance_to_entry_m: float | None
    line_tissue: NDArray[np.float64]
    reason: Literal["ok", "too_short", "no_circle", "several_circles", "too_far"]


def image_to_tissue(
    points_image: ArrayLike, scenario: Scenario, spec: IncisionSpec = _DEFAULT_SPEC
) -> NDArray[np.float64]:
    """Map normalized image [..., 2] to tissue [..., 3] in meters at z=0.

    Image x grows rightward and image y grows downward. They map to increasing
    tissue x and y respectively, from the canvas top left to its bottom right.
    """
    lower_image, upper_image = np.reshape(spec.canvas_rect, (2, 2))
    fraction = (np.asarray(points_image) - lower_image) / (upper_image - lower_image)
    xy_tissue = (fraction - 0.5) * np.asarray(scenario.tissue_size_m[:2])
    return np.pad(xy_tissue, [(0, 0)] * (xy_tissue.ndim - 1) + [(0, 1)])


def tissue_to_image(
    points_tissue: ArrayLike, scenario: Scenario, spec: IncisionSpec = _DEFAULT_SPEC
) -> NDArray[np.float64]:
    """Project tissue points [..., 3] in meters to normalized image x/right and y/down."""
    lower_image, upper_image = np.reshape(spec.canvas_rect, (2, 2))
    fraction = np.asarray(points_tissue)[..., :2] / np.asarray(scenario.tissue_size_m[:2]) + 0.5
    return lower_image + fraction * (upper_image - lower_image)


def guide_circles(
    scenario: Scenario,
    spec: IncisionSpec = _DEFAULT_SPEC,
    *,
    estimated_entries_tissue: Mapping[int, ArrayLike] | None = None,
) -> list[GuideCircle]:
    """Build guides with optional per-lesion surface entry estimates in tissue meters."""
    estimates = estimated_entries_tissue if estimated_entries_tissue is not None else {}
    lower_image, upper_image = np.reshape(spec.canvas_rect, (2, 2))
    radii_image = spec.guide_radius_m * (upper_image - lower_image) / scenario.tissue_size_m[:2]
    circles = []
    for path in plan_paths(scenario):
        center_tissue = np.array(estimates.get(path.lesion_id, path.entry_tissue), dtype=float)
        circles.append(
            GuideCircle(
                path.lesion_id,
                center_tissue,
                spec.guide_radius_m,
                tissue_to_image(center_tissue, scenario, spec),
                radii_image.copy(),
            )
        )
    return circles


def _arc_length(points_tissue: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points_tissue, axis=0), axis=1))]


def _process_stroke(
    stroke_image: ArrayLike, scenario: Scenario, spec: IncisionSpec
) -> tuple[NDArray[np.float64], float]:
    points_image = np.asarray(stroke_image, dtype=float).reshape(-1, 2)
    lower_image, upper_image = np.reshape(spec.canvas_rect, (2, 2))
    inside = np.all((lower_image <= points_image) & (points_image <= upper_image), axis=1)
    points_tissue = image_to_tissue(points_image[inside], scenario, spec)
    if len(points_tissue) < 2:
        return points_tissue, 0.0

    jumps = np.linalg.norm(np.diff(points_tissue, axis=0), axis=1)
    segments = np.split(points_tissue, np.flatnonzero(jumps > spec.max_point_jump_m) + 1)
    longest_tissue = max(segments, key=lambda segment_tissue: _arc_length(segment_tissue)[-1])
    window = min(spec.smoothing_window, len(longest_tissue))
    before = (window - 1) // 2
    padded_tissue = np.pad(longest_tissue, ((before, window - 1 - before), (0, 0)), mode="edge")
    windows_tissue = np.lib.stride_tricks.sliding_window_view(padded_tissue, window, axis=0)
    smoothed_tissue = windows_tissue.mean(axis=-1)

    arc_m = _arc_length(smoothed_tissue)
    length_m = float(arc_m[-1])
    distinct_m, indices = np.unique(arc_m, return_index=True)
    samples_m = np.r_[np.arange(0.0, length_m, spec.resample_spacing_m), length_m]
    line_tissue = np.stack(
        [np.interp(samples_m, distinct_m, axis) for axis in smoothed_tissue[indices].T], axis=-1
    )
    return line_tissue, length_m


def _line_distances(
    line_tissue: NDArray[np.float64], centers_tissue: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return each center's minimum distance to any polyline segment, in meters."""
    segment_tissue = np.diff(line_tissue, axis=0)
    relative_tissue = centers_tissue[:, None, :] - line_tissue[None, :-1, :]
    squared_lengths = np.sum(segment_tissue**2, axis=-1)
    projection = np.sum(relative_tissue * segment_tissue, axis=-1)
    fraction = np.divide(
        projection, squared_lengths, out=np.zeros_like(projection), where=squared_lengths > 0
    )
    residual_tissue = relative_tissue - np.clip(fraction, 0.0, 1.0)[..., None] * segment_tissue
    return np.linalg.norm(residual_tissue, axis=-1).min(axis=1)


def select_incision(
    stroke_image: ArrayLike,
    scenario: Scenario,
    spec: IncisionSpec = _DEFAULT_SPEC,
    *,
    estimated_entries_tissue: Mapping[int, ArrayLike] | None = None,
) -> IncisionResult:
    """Process a normalized image stroke [N, 2] and select a fixed entry in tissue meters."""
    line_tissue, length_m = _process_stroke(stroke_image, scenario, spec)
    if len(line_tissue) < 2 or length_m < spec.min_length_m:
        return IncisionResult(False, None, None, None, line_tissue, "too_short")

    circles = guide_circles(scenario, spec, estimated_entries_tissue=estimated_entries_tissue)
    centers_tissue = np.array([circle.center_tissue for circle in circles]).reshape(-1, 3)
    distances_m = _line_distances(line_tissue, centers_tissue)
    crossed = np.flatnonzero(distances_m <= spec.guide_radius_m)
    if len(crossed) == 0:
        return IncisionResult(False, None, None, None, line_tissue, "no_circle")
    if len(crossed) > 1:
        return IncisionResult(False, None, None, None, line_tissue, "several_circles")

    path = plan_paths(scenario)[crossed[0]]
    entry_tissue = np.asarray(path.entry_tissue)
    distance_m = float(_line_distances(line_tissue, entry_tissue[None, :])[0])
    accepted = distance_m <= spec.max_entry_distance_m
    return IncisionResult(
        accepted,
        path.lesion_id,
        entry_tissue,
        distance_m,
        line_tissue,
        "ok" if accepted else "too_far",
    )


def tissue_to_rcm(points_tissue: ArrayLike, tissue_offset_rcm: ArrayLike) -> NDArray[np.float64]:
    """Translate line points or guide centers in meters by the tissue origin in rcm."""
    return np.asarray(points_tissue, dtype=float) + np.asarray(tissue_offset_rcm, dtype=float)
