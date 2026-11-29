# T-23: Incision line: guide regions, stroke mapping and lesion selection

Branch: `codex/T-23-incision-line`. Stage 3. Plan sections 3, 4, 5a. No dependency on open
work orders (runs in parallel with T-13).

## Goal
Pure logic that turns a stroke drawn on the webcam image into an accepted incision line in
the `tissue` frame and a selected lesion, using guide circles around the planned entry
points (plan section 5a). Because of the RCM, the planned entry point does not move; the
line selects the lesion and confirms it.

## Files
- `ros2_ws/src/needle_assist_ros/needle_assist_ros/__init__.py`,
  `ros2_ws/src/needle_assist_ros/needle_assist_ros/logic/__init__.py`,
  `ros2_ws/src/needle_assist_ros/needle_assist_ros/logic/incision.py` (Python 3.10, NumPy
  only, no torch, no ROS imports)
- `pyproject.toml`: add `ros2_ws/src/needle_assist_ros` to pytest `pythonpath`
- `common/task_spec.py`: new standalone `IncisionSpec` dataclass (like `PSMSpec`; not a
  `TaskSpec` field, so `spec_hash` is unchanged)
- `tests/test_incision.py`

## Requirements
1. Canvas mapping: a fixed rectangle in normalized image coordinates
   (`IncisionSpec.canvas_rect`) maps to the tissue top surface (x and y ranges from the
   scenario's tissue size, z = 0 in `tissue`). Forward and inverse functions; image `y`
   grows downward, document the axis convention in the docstring. No camera calibration.
2. Guide circles: for each lesion, center = planned entry point from `plan_paths`, or from an
   imaging estimate when given (positions in `tissue`, meters), radius
   `IncisionSpec.guide_radius_m` (0.005). Return them in `tissue` and in image coordinates
   for drawing.
3. Stroke processing: drop points outside the canvas, split at jumps larger than
   `max_point_jump_m`, keep the longest segment, smooth (moving average, window in the
   spec), resample by arc length every `resample_spacing_m` (0.001). Strokes shorter than
   `min_length_m` are rejected.
4. Selection: the line crosses a guide circle if its distance to the circle center is at
   most the radius. Accepted only if exactly one circle is crossed and the planned entry is
   within `max_entry_distance_m` (0.003) of the line. The result is a dataclass:
   `accepted`, `lesion_id`, `entry_tissue`, `distance_to_entry_m`, `line_tissue [K, 3]`,
   `reason` (`ok`, `too_short`, `no_circle`, `several_circles`, `too_far`).
5. Breathing: the line and circles are stored in `tissue`; a helper converts them to `rcm`
   for a given tissue offset, so overlays move with the tissue.
6. Batched NumPy, no Python loops over stroke points in the distance computations. All
   numbers in `IncisionSpec`, marked *(tune)*. Units SI; frames in names.

## Tests
- Canvas mapping round-trips; the canvas corners map to the tissue corners.
- A straight stroke through one entry point is accepted with that lesion and distance
  near 0; a stroke 2 mm to the side is accepted, 4 mm is `too_far`.
- A stroke crossing two circles gives `several_circles`; one far from all circles gives
  `no_circle`; a tiny stroke gives `too_short`.
- A jump in the stroke keeps the longest segment.
- With the default scenario the guide circles do not overlap (entry points are at least
  about 13 mm apart).
- Line conversion to `rcm` adds the tissue offset.

## Out of scope
Gesture classification (T-13), state machine (T-24), drawing on screen (T-13 `live.py`
draws strokes; overlay of circles is wired in T-24 or T-15).
