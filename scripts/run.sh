#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
workspace=${DVRK_WS:-$HOME/dvrk_ws}
case ${1:-} in
    check) exec bash "$repo/scripts/check_env.sh" ;;
    test)
        # shellcheck disable=SC1091
        source "$repo/.venv/bin/activate"
        cd "$repo"
        exec python -m pytest -m 'not slow'
        ;;
    dvrk|build)
        target=$1
        # The inner script expands its own positional arguments.
        # shellcheck disable=SC2016
        exec env -i HOME="$HOME" PATH=/usr/local/bin:/usr/bin:/bin LANG="${LANG:-C.UTF-8}" \
            DISPLAY="${DISPLAY:-}" XAUTHORITY="${XAUTHORITY:-}" \
            ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-}" ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-}" \
            bash --noprofile --norc -c '
            set -eo pipefail
            source /opt/ros/humble/setup.bash
            cd "$1"
            if [[ $2 == build ]]; then
                colcon build --cmake-args -DCMAKE_BUILD_TYPE=Release
            else
                source install/setup.bash
                # dVRK 2.4.0 launch files build broken paths on Humble; see this file.
                ros2 launch "$3/scripts/dvrk_psm.launch.py" arm:=PSM1 generation:=Classic
            fi
        ' bash "$workspace" "$target" "$repo"
        ;;
    *) echo "Usage: $0 {check|test|dvrk|build}" >&2; exit 2 ;;
esac
