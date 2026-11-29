#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${PSM_URDF:?Set PSM_URDF to the flattened PSM URDF}"
: "${TOOL_LINK:?Set TOOL_LINK to the needle-tip link}"
: "${DVRK_MODEL_SHARE:?Set DVRK_MODEL_SHARE to the copied model share}"
light=${LIGHT_OUT:-outputs/batch13}
out=outputs/session_b
mkdir -p "$out/.done"

run() {
    local step=$1
    shift
    [[ ! -f "$out/.done/$step" ]] || return 0
    echo "Session B: $step"
    "$@"
    touch "$out/.done/$step"
}

run setup bash cloud/session_b/setup.sh
py="$out/venv/bin/python"
calibration="$out/calibration/calibration.json"
run calibration "$py" -m analysis.psm_calibration --urdf "$PSM_URDF" --tool-link "$TOOL_LINK" --out "$out/calibration"
run conversion "$py" -m cloud.session_b.convert_psm --urdf "$PSM_URDF" --meshes "$DVRK_MODEL_SHARE"
run check "$py" -m cloud.session_b.check_psm --calibration "$calibration"
run visual "$py" -m cloud.session_b.visual_check --calibration "$calibration"
policies=()
if (( $# )); then policies=(--policy "$@"); fi
run evaluation "$py" -m cloud.session_b.evaluate_isaac --calibration "$calibration" --light "$light" ${policies[@]+"${policies[@]}"}
run throughput "$py" -m cloud.session_b.throughput --calibration "$calibration"

archive() {
    tar -czf "$out.tar.gz.tmp" --exclude='*.usd*' --exclude=meshes --exclude=.done \
        --exclude=venv --exclude=IsaacLab --exclude=resolved.urdf \
        --exclude='*.stl' --exclude='*.obj' --exclude='*.dae' --exclude='*.ply' -C outputs session_b
    mv "$out.tar.gz.tmp" "$out.tar.gz"
}
run archive archive
