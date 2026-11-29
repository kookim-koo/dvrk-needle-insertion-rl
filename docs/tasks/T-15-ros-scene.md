# T-15: ROS 2 hand bridge and tissue scene with the liver mesh in RViz

Branch: `codex/T-15-ros-scene`. Stage 4. Plan sections 3, 5a, 11. Depends on T-14
(merged). Can run in parallel with T-44.

## Goal
Show the webcam procedure in RViz: guide circles and the drawn incision line before
CONFIRM; after CONFIRM, the true liver and lesions (semi-transparent) and the
imaging-estimated liver and lesions (another color), so the gap between them shows the
imaging delay. The liver mesh is visual only; the physics stays the tissue block.

## Files
- `ros2_ws/src/needle_assist_ros/needle_assist_ros/logic/liver.py`: binary and ASCII STL
  reader (NumPy only) and liver placement.
- `ros2_ws/src/needle_assist_ros/needle_assist_ros/logic/scene.py`: pure functions that
  build marker descriptions (plain dataclasses, no ROS imports) from the procedure state.
- `ros2_ws/src/needle_assist_ros/needle_assist_ros/nodes/hand_udp_bridge.py`: receives
  `hand_tracker` UDP messages (schema in `hand_tracker/messages.py`) and republishes them.
- `ros2_ws/src/needle_assist_ros/needle_assist_ros/nodes/tissue_scene.py`: runs
  `logic/procedure.py`, the T-14 motion and observer, and publishes TF and markers.
- `ros2_ws/src/needle_assist_ros/package.xml`, `setup.py`, `setup.cfg`,
  `resource/needle_assist_ros`, `launch/scene.launch.py`, `rviz/scene.rviz`.
- `common/task_spec.py`: new standalone `SceneSpec` (colors, alpha, mesh frame rotation,
  surface search settings), every value marked *(tune)*.
- `tests/test_ros_scene.py`, `tests/test_ros_liver.py`.
- `ros2_ws/README.md` (Korean is fine): build and run on Ubuntu.

## Requirements
1. Liver mesh path is a launch argument `liver_mesh:=/abs/path/liver_a.stl`; the file is
   never committed (`outputs/` is ignored). STL units are millimeters; convert to meters.
   If the path is empty, the scene runs without the liver.
2. Liver placement (`place_liver`): real size, no scaling. Rotate by `SceneSpec`'s mesh
   rotation, then translate so the liver surface point straight above the tissue-block top
   center sits at the `tissue` origin. Find it with a ray through the block top center
   along the `tissue` axis: start outside the mesh on the `-z` side (`tissue` `+z` points
   into the tissue) and travel along `+z`; the first intersection is the entry surface.
   The tissue block (60 x 60 x 40 mm) then lies inside the liver below that surface. Return
   the mesh-to-`tissue` transform. Raise `ValueError` if the ray misses the mesh.
3. Frames: publish TF `rcm` to `tissue_true` (true breathing offset) and `rcm` to
   `tissue_estimated` (the imaging observer's delayed, noisy estimate for the active
   imaging profile, a launch argument with default `us_fast`).
4. Markers (`visualization_msgs/MarkerArray`), each with its frame in the header:
   - Always: tissue block outline, guide circles, drawn stroke (from `logic/procedure.py`).
   - Only after the procedure accepts the incision (state after CONFIRM) and until a new
     procedure starts: true liver mesh and true lesions in `tissue_true` (alpha from
     `SceneSpec`, about 0.35); estimated liver and lesions in `tissue_estimated` with a
     different color.
   - Mesh markers use `MESH_RESOURCE` with a `file://` URI and `mesh_use_embedded_materials`
     false.
5. `hand_udp_bridge` listens on a UDP port (launch argument) and publishes each validated
   message as a `std_msgs/String` JSON on `/hand/frame`; invalid messages are counted and
   dropped, never crash the node.
6. Nodes are thin: all geometry and state live in `logic/` and are unit tested. Nodes run
   on ROS 2 Humble with system Python 3.10; no torch.

## Tests
- STL reader: a small binary and ASCII STL written in the test give the same triangles;
  millimeters become meters.
- Placement: on a synthetic dome mesh, the surface point above the block center lands at
  the `tissue` origin within 1e-6 m and the transform has no scaling; a mesh beside the ray
  raises `ValueError`.
- Scene: before acceptance no liver or lesion markers exist; after acceptance both true and
  estimated sets exist with the configured alphas and colors and the right frame names; a
  fist "clear" removes them again.
- Estimated frame lags the true frame by the profile delay (compare offsets at two times).
- Bridge parsing: valid messages round-trip, invalid ones are counted.

## Human check (Ubuntu)
`colcon build`, launch `scene.launch.py` with the liver path, run `hand_tracker/live.py`
on the Mac (or a recording with `--replay`). Before CONFIRM only circles and the line show;
after CONFIRM the true and estimated livers appear and visibly drift apart with breathing.
Send a screenshot.

## Out of scope
Robot motion and the controller (T-16).

## Amendments (decided during review)
- 2026-11-28 (reviewer): the placement ray travels along `tissue` `+z` from outside the
  mesh on the `-z` side and uses the first intersection (the original text said `-z`,
  which contradicts the frame convention in `AGENTS.md`).
