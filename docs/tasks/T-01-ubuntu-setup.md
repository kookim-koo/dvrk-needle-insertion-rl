# T-01: Ubuntu setup scripts

Branch: `codex/T-01-ubuntu-setup`. Stage 0. Plan sections: 10, 11.

## Goal
One-command, re-runnable setup of the Ubuntu 22.04 machine, plus an environment check and a
run helper. ROS 2 Humble and RViz are already installed on the target machine; the script
must detect and skip what exists.

## Files
- `scripts/setup_ubuntu.sh`
- `scripts/check_env.sh`
- `scripts/run.sh`
- `docs/setup_ubuntu.md` (short human instructions, Korean is fine)

## Requirements
`setup_ubuntu.sh` (bash, `set -euo pipefail`, idempotent, prints each step):
1. Abort with a clear message unless Ubuntu 22.04 and `/opt/ros/humble` exists.
2. Install missing apt packages for dVRK on Humble: `python3-vcstool
   python3-colcon-common-extensions python3-pykdl ros-humble-joint-state-publisher*
   ros-humble-xacro ros-humble-foxglove-bridge libraw1394-dev libncurses5-dev swig sox
   espeak cmake-curses-gui git libcppunit-dev libqt5xmlpatterns5-dev libbluetooth-dev
   libhidapi-dev python3-pyudev`. Use `sudo`, ask once.
3. Workspace `~/dvrk_ws` (override with `DVRK_WS`). Never touch an existing `~/ros2_ws`.
   If `~/dvrk_ws/src` has no dVRK sources, run
   `vcs import --input https://raw.githubusercontent.com/jhu-saw/vcs/main/ros2-dvrk-2.4.0.vcs --recursive --workers 1 --retry 5`.
4. Symlink `<repo>/ros2_ws/src/needle_assist_ros` into `~/dvrk_ws/src/` if the package
   directory exists (it may not exist yet; skip with a message).
5. `colcon build --cmake-args -DCMAKE_BUILD_TYPE=Release` in a subshell that sources only
   `/opt/ros/humble/setup.bash`.
6. Training virtual environment at `<repo>/.venv` with Python 3.11 via `uv`
   (install `uv` with its official installer if missing), then
   `uv pip install -r requirements/train.txt` with the CUDA PyTorch index if `nvidia-smi`
   works, CPU index otherwise.
7. ROS-side Python packages (`onnxruntime`, `pyyaml`) with `pip install --user`, after
   recording `python3 -c "import numpy; print(numpy.__version__)"`; fail loudly if the
   NumPy version changed.
8. Print the lines to add to `~/.bashrc` but do not edit it.

`check_env.sh`: prints `PASS`/`FAIL` per item and exits non-zero on any FAIL: Ubuntu
version, `nvidia-smi`, ROS 2 Humble present, dVRK packages found
(`ros2 pkg list | grep dvrk_robot`), `rviz2` present, `foxglove_bridge` present,
`.venv` Python is 3.11, `torch` imports and reports CUDA availability (informational),
`onnxruntime` importable by system Python, free disk space over 10 GB.

`run.sh <target>` with targets: `check` (runs check_env.sh), `test` (activates `.venv`,
runs `pytest -m "not slow"`), `dvrk` (sources workspace, launches
`ros2 launch dvrk_model patient_cart.launch.py generation:=Classic`), `build`
(colcon build of `~/dvrk_ws`). Unknown target prints usage.

## Tests / acceptance
- `bash -n` and `shellcheck` pass on all three scripts (add a CI step for shellcheck).
- Human runs `setup_ubuntu.sh` twice on the Ubuntu machine; the second run changes
  nothing and finishes quickly. `check_env.sh` all PASS. RViz shows the PSM.

## Out of scope
Webcam, Isaac, cloud setup.

## Amendments (decided during review)
- 2026-11-22 (human check): setup ran twice on Ubuntu 22.04 (second run 4.6 s);
  check_env.sh passed everything except `nvidia-smi` (RTX 3070 present, NVIDIA driver not
  installed; the driver is optional for ROS, dVRK and RViz). RViz shows PSM1.
- 2026-11-22 (reviewer): the dVRK 2.4.0 launch files (`patient_cart.launch.py`,
  `arm.launch.py`) build file paths with `PathJoinSubstitution([..., ''])`, which drops the
  separator on Humble. `run.sh dvrk` now launches `scripts/dvrk_psm.launch.py` (PSM1,
  Classic, simulated) with the paths fixed, instead of the patient cart.
