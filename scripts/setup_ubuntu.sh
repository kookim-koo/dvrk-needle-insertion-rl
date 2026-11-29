#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
workspace=${DVRK_WS:-$HOME/dvrk_ws}
step() { printf '\n==> %s\n' "$*"; }
step 'Checking Ubuntu 22.04 and ROS 2 Humble'
# shellcheck disable=SC1091
source /etc/os-release
if [[ $ID != ubuntu || $VERSION_ID != 22.04 || ! -d /opt/ros/humble ]]; then
    echo 'Requires Ubuntu 22.04 with ROS 2 Humble at /opt/ros/humble.' >&2
    exit 1
fi
protected=$(realpath -m "$HOME/ros2_ws")
resolved=$(realpath -m "$workspace")
if [[ $resolved == "$protected" || $resolved == "$protected/"* ]]; then
    echo 'DVRK_WS must not point to ~/ros2_ws.' >&2
    exit 1
fi
step 'Checking dVRK apt dependencies'
packages=(python3-vcstool python3-colcon-common-extensions python3-pykdl
    ros-humble-xacro ros-humble-foxglove-bridge libraw1394-dev libncurses5-dev
    swig sox espeak cmake-curses-gui git libcppunit-dev libqt5xmlpatterns5-dev
    libbluetooth-dev libhidapi-dev python3-pyudev python3-pip curl)
joint_packages=()
while IFS= read -r package; do
    joint_packages+=("$package")
done < <(apt-cache pkgnames ros-humble-joint-state-publisher)
if (("${#joint_packages[@]}" == 0)); then
    echo 'No joint-state-publisher packages in apt metadata; run sudo apt update.' >&2
    exit 1
fi
packages+=("${joint_packages[@]}")
missing=()
for package in "${packages[@]}"; do
    # shellcheck disable=SC2016
    if [[ $(dpkg-query -W -f='${Status}' "$package" 2>/dev/null || true) != 'install ok installed' ]]; then
        missing+=("$package")
    fi
done
if (("${#missing[@]}")); then
    sudo -v
    sudo apt-get update
    sudo apt-get install -y "${missing[@]}"
else
    echo 'All apt packages already installed.'
fi
step "Preparing dVRK workspace: $workspace"
mkdir -p "$workspace/src"
if [[ -z $(find "$workspace/src" -type d -name sawIntuitiveResearchKit -print -quit) ]]; then
    (
        cd "$workspace/src"
        vcs import --input https://raw.githubusercontent.com/jhu-saw/vcs/main/ros2-dvrk-2.4.0.vcs \
            --recursive --workers 1 --retry 5
    )
else
    echo 'dVRK sources already present; skipping import.'
fi
step 'Linking needle_assist_ros if available'
package_dir=$repo/ros2_ws/src/needle_assist_ros
link=$workspace/src/needle_assist_ros
if [[ ! -d $package_dir ]]; then
    echo 'needle_assist_ros does not exist yet; skipping.'
elif [[ -L $link && $(readlink -f "$link") == "$package_dir" ]]; then
    echo 'Package link already correct.'
elif [[ -e $link || -L $link ]]; then
    echo "Refusing to replace existing path: $link" >&2
    exit 1
else
    ln -s "$package_dir" "$link"
fi
step 'Building dVRK (incremental Release build)'
# Discard inherited overlays; source only Humble for the build.
# The inner script expands its own positional arguments.
# shellcheck disable=SC2016
env -i HOME="$HOME" PATH=/usr/local/bin:/usr/bin:/bin LANG="${LANG:-C.UTF-8}" \
    bash --noprofile --norc -c '
    set -eo pipefail
    source /opt/ros/humble/setup.bash
    cd "$1"
    colcon build --cmake-args -DCMAKE_BUILD_TYPE=Release
' bash "$workspace"
step 'Preparing Python 3.11 training environment with uv'
if ! command -v uv >/dev/null 2>&1; then
    if [[ ! -x $HOME/.local/bin/uv ]]; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
    fi
    export PATH="$HOME/.local/bin:$PATH"
fi
if [[ ! -x $repo/.venv/bin/python ]]; then
    uv venv --python 3.11 "$repo/.venv"
fi
"$repo/.venv/bin/python" -c 'import sys; assert sys.version_info[:2] == (3, 11), ".venv must use Python 3.11"'
index=https://download.pytorch.org/whl/cpu
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    index=https://download.pytorch.org/whl/cu124
fi
uv pip install --python "$repo/.venv/bin/python" --index-url "$index" 'torch>=2.4'
uv pip install --python "$repo/.venv/bin/python" -r "$repo/requirements/train.txt"
step 'Installing ROS-side packages while preserving system NumPy'
numpy_before=$(/usr/bin/python3 -c 'import numpy; print(numpy.__version__)')
constraint=$(mktemp)
trap 'rm -f "$constraint"' EXIT
printf 'numpy==%s\n' "$numpy_before" > "$constraint"
pip_status=0
/usr/bin/python3 -m pip install --user -c "$constraint" onnxruntime pyyaml || pip_status=$?
numpy_after=$(/usr/bin/python3 -c 'import numpy; print(numpy.__version__)')
if [[ $numpy_before != "$numpy_after" ]]; then
    echo "ERROR: system NumPy changed: $numpy_before -> $numpy_after" >&2
    exit 1
fi
if ((pip_status)); then
    echo 'ROS-side pip install failed with the existing NumPy constraint.' >&2
    exit "$pip_status"
fi
step 'Setup complete. Add these lines to ~/.bashrc yourself'
printf 'source /opt/ros/humble/setup.bash\nsource %q/install/setup.bash\n' "$workspace"
