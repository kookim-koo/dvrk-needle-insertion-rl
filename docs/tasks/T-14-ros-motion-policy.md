# T-14: ROS logic, part 1: motion, imaging observer, observation and ONNX policy runner

Branch: `codex/T-14-ros-motion-policy`. Stage 4. Plan sections 4, 6, 9a, 11. Depends on
nothing open.

## Goal
The ROS nodes (T-15, T-16) run one environment in real time on the Ubuntu machine with
system Python 3.10, without PyTorch. Port the pieces of the light environment they need to
NumPy for a single environment (`N = 1`), and prove they match the PyTorch originals.

## Files
- `ros2_ws/src/needle_assist_ros/needle_assist_ros/logic/motion.py`: NumPy ports of
  `common.target_motion.RespiratoryMotion` and `DelayedNoisyObserver` for one environment.
- `ros2_ws/src/needle_assist_ros/needle_assist_ros/logic/observation.py`: NumPy
  `HistoryBuffer` and `build_step_obs` (same layout as `common/observation.py`).
- `ros2_ws/src/needle_assist_ros/needle_assist_ros/logic/policy_runner.py`: ONNX Runtime
  policy runner.
- `tests/test_ros_motion.py`, `tests/test_ros_policy_runner.py`.
- `requirements/ci.txt`: add `onnxruntime` only if it is not already there.

## Requirements
1. Python 3.10, NumPy only, no `torch` import anywhere under `ros2_ws/` (tests may import
   torch to build references). All numbers come from `common/task_spec.py`, the scenario
   YAML or the ONNX sidecar; nothing new is hard-coded.
2. `motion.py`:
   - `RespiratoryMotion` takes an explicit `numpy.random.Generator` and the same
     `MotionSpec` and scenario as the PyTorch class. It also accepts already-sampled
     parameters (a dataclass with the same fields the PyTorch class draws in `reset`), so
     tests can copy parameters from a PyTorch instance. `offset(t_s)` returns the tissue
     origin offset in `rcm` meters.
   - `DelayedNoisyObserver` reproduces delay, update rate (sample-and-hold), and
     measurement noise for each imaging profile (`MotionSpec.imaging(name)`: em, us_fast,
     us_standard, us_3d). It accepts injected noise samples for tests.
   - Docstrings state units and frames.
3. `observation.py`: `HistoryBuffer(length, dim)` with `reset(fill)`, `push(x)`,
   `get() -> (length, dim)`, oldest first, same order as the PyTorch buffer.
   `build_step_obs(...)` returns the 13-vector with the same scaling and order.
4. `policy_runner.py`: `PolicyRunner(onnx_path)` reads the JSON sidecar next to the ONNX
   file (`policy.onnx.json`: `OBS_LAYOUT`, `history_len`, `pos_scale_m`, `vel_scale_mps`,
   `step_limit_m`, `dt`, `spec_hash`). It raises `ValueError` if `spec_hash` differs from
   the current `TaskSpec` hash or if the layout differs from `build_step_obs`. `act(history)`
   takes the `(history_len, 13)` history and returns the normalized 3D action, clipped and
   norm-limited exactly as the environment does. CPU execution provider only.
5. The ONNX file and its sidecar come from a path given at run time; never commit them.

## Tests
- Motion equivalence: copy sampled parameters from a PyTorch `RespiratoryMotion` (fixed
  seed); the NumPy `offset` matches at 200 times within 1e-6 m for at least two scenarios'
  lesions.
- Observer equivalence per imaging profile: with noise injected identically (or noise
  standard deviation zero), the NumPy observer output matches the PyTorch observer over
  200 steps within 1e-6 m; the delay in steps equals the profile's delay divided by `dt`.
- History buffer order and `build_step_obs` equal the PyTorch versions on random inputs.
- Policy runner: export a tiny model with the repository's own ONNX export (as
  `tests/test_networks.py` does), write a sidecar, and check that `act` matches the PyTorch
  policy within 1e-5 on random histories; a wrong `spec_hash` and a wrong layout each raise
  `ValueError`.

## Human check
None (tests only).

## Out of scope
Phases, controllers, joints and safety (T-44); ROS nodes (T-15, T-16).
