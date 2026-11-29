# T-16: Shared controller with gesture handover driving the dVRK PSM in RViz

Branch: `codex/T-16-shared-controller`. Stage 4. Plan sections 5, 5a, 6, 9, 11. Depends on
T-44 and T-15 (merged).

## Goal
Close the loop on the Ubuntu machine: the hand moves the needle tip during APPROACH, a
thumbs-up hands over to an automatic controller (ONNX policy by default) that runs ALIGN,
INSERT, HOLD and RETRACT live, and a fist aborts. The dVRK PSM moves in RViz.

## Files
- `ros2_ws/src/needle_assist_ros/needle_assist_ros/logic/shared_control.py`: pure mode
  logic (follow, automatic, abort) on top of `logic/procedure.py`, `logic/auto_core.py`,
  `logic/controllers.py`, `logic/policy_runner.py`, `logic/safety.py`.
- `ros2_ws/src/needle_assist_ros/needle_assist_ros/nodes/shared_controller.py`.
- `ros2_ws/src/needle_assist_ros/launch/demo.launch.py`: dVRK PSM1 simulation, the T-15
  scene, and this controller.
- `common/task_spec.py`: add any follow-mode scaling to the existing `ProcedureSpec` or a
  new standalone spec, marked *(tune)*.
- `tests/test_ros_shared_control.py`; `ros2_ws/README.md` section for the demo.

## Requirements
1. Controller choice is a launch argument: `controller:=onnx|pid_kalman|follow`, and
   `policy:=/abs/path/policy.onnx` for `onnx`. Default policy: the Isaac-trained
   `ppo_tcn_us_fast_seed0` from session C/D, copied by the human; never committed.
2. Control loop at `ControlSpec.dt` (25 Hz). Measured joints from the dVRK CRTK topic
   `/PSM1/measured_js` give the measured tip through `joints_to_tip`; commands go to
   `/PSM1/servo_jp` after `safety.py`. Wrist joints hold their reset values.
3. APPROACH: pinch is the clutch; index-tip motion while pinched moves the tip relative to
   where the clutch closed, scaled by the spec; releasing holds the tip. Safety filter
   always applies.
4. AUTO (thumbs-up after ARMED): `AutoCore` runs the phases with the chosen controller; the
   observation history is pre-filled the same way the light environment resets it. The hand
   may leave the view. A fist held `HandSpec.abort_hold_s` aborts: the tip retracts along
   the needle axis at the retract speed (as `logic/procedure.py` already defines).
5. Publishes the phase, the commanded and measured tip, and target error (mm in the message
   name) for logging; writes a CSV per procedure with the plan section 8 metrics.
6. Nodes are thin; all decisions are in `logic/shared_control.py` and unit tested. No torch.

## Tests
- Follow mode: clutch-relative mapping and scaling; releasing the pinch holds the tip; a
  `jump` event is ignored.
- Handover: thumbs-up only from ARMED starts AUTO; the first AUTO observation history equals
  the light environment's reset history for the same state.
- With a fake robot that tracks commands perfectly, `onnx` (tiny exported model) and
  `pid_kalman` runs reach DONE; with an oracle-quality controller the target error is under
  the success radius.
- Abort during INSERT retracts along the axis and never increases depth.

## Human check (Ubuntu)
Launch `demo.launch.py` with the liver mesh and the TCN policy. Draw and confirm the
incision with the Mac webcam, approach with pinch, thumbs-up, and watch the PSM insert into
the lesion and retract while true and estimated livers are shown. Try a fist abort once.
Record the screen (this is the demo video) and send the per-procedure CSV.

## Out of scope
Training changes; Isaac recording (T-42).
