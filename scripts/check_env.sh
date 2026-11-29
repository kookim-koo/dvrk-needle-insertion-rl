#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
workspace=${DVRK_WS:-$HOME/dvrk_ws}
failed=0
check() {
    local label=$1
    shift
    if "$@"; then
        printf 'PASS %s\n' "$label"
    else
        printf 'FAIL %s\n' "$label"
        failed=1
    fi
}
ubuntu_ok() (
    # shellcheck disable=SC1091
    source /etc/os-release
    [[ $ID == ubuntu && $VERSION_ID == 22.04 ]]
)
check 'Ubuntu 22.04' ubuntu_ok
check 'nvidia-smi' nvidia-smi
check 'ROS 2 Humble present' test -d /opt/ros/humble
# ROS setup scripts are not safe under nounset.
set +u
if [[ -f /opt/ros/humble/setup.bash ]]; then
    # shellcheck disable=SC1091
    source /opt/ros/humble/setup.bash
fi
if [[ -f $workspace/install/setup.bash ]]; then
    # shellcheck disable=SC1091
    source "$workspace/install/setup.bash"
fi
set -u
dvrk_found() {
    local packages
    packages=$(ros2 pkg list) || return 1
    grep -q 'dvrk_robot' <<< "$packages"
}
check 'dVRK packages' dvrk_found
check 'rviz2 present' command -v rviz2
check 'foxglove_bridge present' ros2 pkg prefix foxglove_bridge
check '.venv Python 3.11' "$repo/.venv/bin/python" -c \
    'import sys; sys.exit(sys.version_info[:2] != (3, 11))'
check 'torch import (CUDA availability is informational)' "$repo/.venv/bin/python" -c \
    'import torch; print("CUDA available:", torch.cuda.is_available())'
check 'system Python onnxruntime' /usr/bin/python3 -c 'import onnxruntime'
disk_ok() {
    local available
    available=$(df -Pk "$repo" | awk 'END {print $4}')
    [[ $available =~ ^[0-9]+$ ]] && ((available > 10 * 1024 * 1024))
}
check 'free disk space over 10 GB (10 GiB threshold)' disk_ok
exit "$failed"
