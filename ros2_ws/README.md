# Webcam scene on Ubuntu 22.04

From the repository root, use ROS 2 Humble and system Python 3.10.

```sh
source /opt/ros/humble/setup.bash
(cd ros2_ws && rosdep install --from-paths src --ignore-src -r -y && colcon build)
source ros2_ws/install/setup.bash
export PYTHONPATH="$PWD:$PYTHONPATH"
ros2 launch needle_assist_ros scene.launch.py liver_mesh:=/abs/path/liver_a.stl
```

Keep the STL outside version control, for example under `outputs/`. Omit `liver_mesh`
to run without the mesh. Optional arguments are `imaging_profile:=us_fast` and
`udp_port:=5005`.
The STL must be in millimeters. In `common/task_spec.py`, tune `mesh_rotation_xyz_rad` (fixed X, then Y, then Z in radians) if the liver appears upside down, or `mesh_entry_offset_m` (x/y in meters from the rotated mesh center) if it appears off-center, then relaunch RViz.

On the Mac, run `python -m hand_tracker.live --host <ubuntu-ip> --port 5005` in the
training environment. Add `--replay <recording>` to replay hand frames.
Pinch to draw, release, then hold an open palm to confirm. RViz should show the block,
guides and stroke before confirmation, then both liver and lesion sets drifting apart
with breathing. Hold a fist to clear and start again. Capture an RViz screenshot
after confirmation.

## Live shared-control demo

Source the dVRK workspace as well, and make ONNX Runtime available to ROS's
Python 3.10 interpreter for the default controller. Copy the Isaac session C/D
policy and its adjacent `.onnx.json` sidecar to `outputs/ppo_tcn_us_fast_seed0.onnx`
and `outputs/ppo_tcn_us_fast_seed0.onnx.json`, or supply `policy:=/abs/path/policy.onnx`.
Launch from the repository root after rebuilding the ROS workspace.

```sh
ros2 launch needle_assist_ros demo.launch.py \
  console_json:=/abs/path/PSM1_KIN_SIMULATED.json \
  liver_mesh:=/abs/path/liver_a.stl \
  joint_names:="$PSM1_JOINT_NAMES" joint_signs:="$PSM1_JOINT_SIGNS" \
  rcm_parent:="$PSM1_MODEL_RCM_FRAME"
```

Supply comma-separated CRTK names and signs in logical order (yaw, pitch,
insertion, wrist 1–3). Command positions use the measured message's wire order.
Set the parent frame to the model frame coincident with the canonical RCM, and
set `tool_tip_offset_m` to the calibrated offset. Verify those values on Ubuntu
before commanding the arm. Override `dvrk_package` and `dvrk_executable` if the
local console uses a different entry point. Power on and home the simulated PSM1,
then place it inside the configured workspace before issuing gestures.

Start the webcam as above. Draw and confirm, pinch to approach, release to hold,
then hold thumbs-up when `/shared_control/phase` shows ARMED. You can move the hand
out of view during AUTO. Hold a fist for 0.5 s to abort and withdraw. Use
`controller:=pid_kalman` for the classical baseline or `controller:=follow` for
manual clutch control. Run one procedure per launch. The CSV is saved under
`outputs/shared_control/` (override with `csv_dir`) at completion, fault, or clean
shutdown. Telemetry includes the commanded and measured RCM tips, lesion error
in mm, and safety faults under `/shared_control/`.
