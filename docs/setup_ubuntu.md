# Ubuntu 22.04 setup (T-01)

ROS 2 Humble and RViz must already be installed at /opt/ros/humble.
From the repository root, run:

```bash
./scripts/setup_ubuntu.sh
./scripts/check_env.sh
./scripts/run.sh dvrk
```

The setup asks for sudo credentials once when apt packages are missing. It imports
dVRK 2.4.0 into ~/dvrk_ws, builds Release, creates .venv with Python 3.11 via uv,
and preserves the existing system NumPy version when installing ROS-side packages.
The PyTorch wheel index is cu124 when nvidia-smi succeeds, CPU otherwise.
Training dependencies are installed separately from the system ROS Python.
An incompatible ROS-side dependency fails rather than upgrading NumPy.

Set DVRK_WS to an absolute path to override ~/dvrk_ws consistently for all commands.
Do not point it at ~/ros2_ws; setup refuses that path. Existing package paths are
never replaced. The future needle_assist_ros package is linked only when present.
Setup prints the source lines for ~/.bashrc; copy them yourself if desired.
Re-running setup skips installed apt packages, source import, and venv creation;
colcon performs an incremental build and uv checks installed dependencies.

Helpers: ./scripts/run.sh check, test, build, or dvrk. The test helper uses .venv.
The environment check reports CUDA availability without requiring torch CUDA;
nvidia-smi itself must pass for the target machine's all-PASS acceptance.

Checked on Ubuntu 22.04 on 2026-11-22: the second setup run took 4.6 s, check_env.sh
passed everything except nvidia-smi (RTX 3070 without the NVIDIA driver), and RViz
shows PSM1. `run.sh dvrk` uses `scripts/dvrk_psm.launch.py` because the dVRK 2.4.0
launch files build their JSON and RViz paths with a trailing empty segment that Humble
drops (`.../systemsystem-PSM1_...json`). In the dVRK console press Power On, then Home.
Shellcheck is checked in CI when unavailable locally.

To export the flattened Classic PSM1 URDF, run these commands from the repository
root in the Ubuntu ROS environment. Use `TOOL_LINK=PSM1_tool_tip_link` for calibration.

```bash
source /opt/ros/humble/setup.bash
source "${DVRK_WS:-$HOME/dvrk_ws}/install/setup.bash"
mkdir -p outputs/psm_urdf
xacro "$(ros2 pkg prefix --share dvrk_model)/urdf/Classic/PSM1.urdf.xacro" > outputs/psm_urdf/psm1.urdf
```
