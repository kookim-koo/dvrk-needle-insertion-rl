# T-44: ROS logic, part 2: automatic phases, classical controllers, joints and safety

Branch: `codex/T-44-ros-auto-core`. Stage 4. Plan sections 2, 5, 6, 9, 11. Depends on
T-14 (merged).

## Goal
Port the automatic part of one episode (ALIGN, INSERT, HOLD, RETRACT) and the classical
controllers to NumPy for one environment, so the ROS controller (T-16) produces the same
observations, phase changes and tip commands as the light environment.

## Files
- `ros2_ws/src/needle_assist_ros/needle_assist_ros/logic/auto_core.py`: one-environment
  phase script (waypoint, progress, insert gate, hold, retract clearance) and the bounded
  tip step (`_move_tip` box and insertion-radius limits).
- `ros2_ws/src/needle_assist_ros/needle_assist_ros/logic/controllers.py`: NumPy PID,
  constant-velocity Kalman, and PID-Kalman, matching `baselines/`.
- `ros2_ws/src/needle_assist_ros/needle_assist_ros/logic/psm_joints.py`: NumPy
  `tip_to_joints`, `joints_to_tip`, `joint_limits` matching `isaac_task/psm_mapping.py`.
- `ros2_ws/src/needle_assist_ros/needle_assist_ros/logic/safety.py`: safety filter.
- `tests/test_ros_auto_core.py`, `tests/test_ros_controllers.py`.

## Requirements
1. Python 3.10, NumPy only, no torch under `ros2_ws/`; numbers from `TaskSpec`,
   `PSMSpec`, the scenario YAML, or `BaselineTuningSpec`-tuned gains already in the repo.
2. `AutoCore(scenario, spec, lesion_id, motion, observer)` uses the T-14 motion and
   observer. `step(tip_measured_rcm, action_norm, now_s)` returns: the commanded tip in
   `rcm` meters, the 13-vector observation, the phase name, the measured waypoint, and a
   done flag. Phase transitions, progress, gate handling and retract clearance follow
   `light_env/needle_env.py` exactly (ALIGN hold or timeout, INSERT at the planned speed,
   HOLD time, RETRACT to the clearance waypoint).
3. `controllers.py`: `PID`, `PIDKalman` with `reset()` and `act(observation, info)`
   returning the normalized action; gains from the same place the PyTorch baselines read.
4. `psm_joints.py`: pure functions on NumPy arrays; joint order yaw, pitch, insertion,
   three wrists; SI units.
5. `safety.py`: given a commanded tip in `rcm`, returns the tip clamped to the workspace
   box and insertion range, the joint targets clamped to `joint_limits`, and flags for
   "clamped" and "step too large" (more than `ControlSpec.step_limit_m` per control step).
   It never moves the tip further than the commanded step.

## Tests
- Episode equivalence: run the light environment with `num_envs = 1`, a fixed seed and
  `retract=True`, and the NumPy `AutoCore` with parameters copied from it. Feed both the
  same action sequence (oracle actions from `light_env/oracle.py`). Observations, phase
  names, progress and commanded tips match at every step within 1e-5 for at least two
  imaging profiles, through RETRACT.
- PID and PID-Kalman: actions match the PyTorch baselines on the same observation sequence
  within 1e-5.
- Joints: `joints_to_tip(tip_to_joints(x)) == x` within 1e-9 m on random reachable tips;
  values match `isaac_task/psm_mapping.py` within 1e-9.
- Safety: a far target is clamped to one step; outside-box and outside-range tips are
  flagged and clamped; joint targets stay inside limits.

## Human check
None (tests only).

## Out of scope
ROS nodes (T-15, T-16); the webcam procedure (already in `logic/procedure.py`).
