# T-24: Procedure state machine and end-to-end simulation

Branch: `codex/T-24-procedure`. Stage 3. Plan sections 5, 5a, 8. Depends on T-13 and T-23
(merged first).

## Goal
The procedure of plan section 5a as pure logic, and a scripted end-to-end run in the light
environment: guide, draw, confirm, approach by hand, start gesture, then automatic ALIGN,
INSERT, HOLD and RETRACT, with abort handling and the procedure metrics.

## Files
- `ros2_ws/src/needle_assist_ros/needle_assist_ros/logic/procedure.py` (Python 3.10, no
  torch, no ROS)
- `light_env/needle_env.py`: optional per-reset lesion and initial tip (default behavior
  unchanged)
- `analysis/procedure_demo.py`: runs a scripted or recorded hand session through the
  procedure and the light environment, writes a JSON log and the metrics
- `common/task_spec.py`: new standalone `ProcedureSpec` (not a `TaskSpec` field; arm distance 0.020 m, approach scale, and any
  other procedure numbers)
- `tests/test_procedure.py`, `tests/test_needle_env.py` (extend)

## Requirements
1. States `GUIDE, DRAW, CONFIRM, APPROACH, ARMED, AUTO, DONE, ABORTED`. Inputs per frame:
   the T-13 message (gesture, events, index tip), the tip position in `rcm` and the
   environment phase. Outputs: state, the tip command for APPROACH (relative hand motion
   while pinching, scaled by `ProcedureSpec.approach_scale`, in `rcm`), whether the
   automatic controller is active, and overlay data (circles, stroke, line).
2. Transitions as in plan section 5a. `confirm` uses T-23 selection; a rejection returns to
   DRAW with the reason. `clear` empties the stroke. ARMED when the tip is within
   `arm_distance_m` of the entry point (in `rcm`, moving with the tissue); leaving that
   distance returns to APPROACH. `start` in ARMED switches to AUTO.
3. In APPROACH, `pinch_end`, `hand_lost` or `jump` stop the tip (zero command). In AUTO,
   `abort` stops the automatic controller and, if the tip is below the surface, requests
   RETRACT along the path; `hand_lost` does not abort. Events irrelevant to the current
   state are ignored and logged.
4. The light environment accepts an optional lesion id and initial tip per reset (in
   `rcm`), so AUTO starts from where the hand left the tip. `retract=True` for the demo.
5. The demo uses any registry controller for AUTO (`pid_kalman` default, `onnx:<file>`
   allowed) and the imaging profile option from T-20. It logs every transition with time,
   and the plan section 8 procedure metrics.
6. No new numbers outside `common/task_spec.py`; frames in names; Python 3.10.

## Tests
- Happy path from scripted messages: GUIDE to DONE, lesion selected, AUTO reaches RETRACT
  end, metrics present.
- Rejected line returns to DRAW with the reason; `clear` works.
- No `start` accepted outside ARMED; leaving the arm distance returns to APPROACH.
- APPROACH stops on `pinch_end`, `hand_lost`, `jump`.
- Abort during INSERT leads to RETRACT along the path with no lateral motion above float
  tolerance; abort before the surface just stops.
- Environment: default resets unchanged (existing tests); the optional lesion and tip are
  used when given.

## Output for the reviewer
One scripted demo log (pid_kalman, `realistic` imaging) summarized in the pull request.

## Out of scope
ROS nodes and RViz (T-15), the shared controller on the robot (T-16), live webcam runs
(the human may try `analysis/procedure_demo.py` with a T-13 recording).
