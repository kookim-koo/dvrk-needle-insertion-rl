#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
case "${1:-}" in ""|--estimate|--smoke|--record|--rand|--liver) ;; *) echo "Usage: $0 [--estimate|--smoke|--record|--rand|--liver]" >&2; exit 2;; esac
if (( $# > 1 )); then exit 2; fi
record=${1:-}
if [[ "$record" == --record ]]; then shift; fi
b=outputs/session_b
out=outputs/session_cd
if [[ "${1:-}" == --rand ]]; then out=outputs/session_rand; fi
liver_args=()
if [[ "${1:-}" == --liver ]]; then
    : "${LIVER_TABLE:?Set LIVER_TABLE to the liver reset table}"
    : "${LIVER_MESH:?Set LIVER_MESH to the liver STL}"
    out=outputs/session_liver
    liver_args+=(--liver-table "$LIVER_TABLE" --liver-mesh "$LIVER_MESH")
fi
py="$b/venv/bin/python"
calibration="$b/calibration/calibration.json"

if ! command -v nvidia-smi >/dev/null || ! nvidia-smi -L >/dev/null; then
    echo "Session C/D requires a CUDA GPU on the Isaac host" >&2
    exit 1
fi
bash cloud/session_b/setup.sh
"$py" -c 'import torch; torch.cuda.is_available() or exit("Session C/D requires CUDA")'
if [[ ! -s "$calibration" ]]; then
    : "${PSM_URDF:?Set PSM_URDF to the flattened PSM URDF}"
    : "${TOOL_LINK:?Set TOOL_LINK to the needle-tip link}"
    "$py" -m analysis.psm_calibration --urdf "$PSM_URDF" --tool-link "$TOOL_LINK" --out "$b/calibration"
fi
if [[ ! -s "$b/psm/psm_asset.json" || ! -s "$b/psm/psm.usd" ]]; then
    : "${PSM_URDF:?Set PSM_URDF to the flattened PSM URDF}"
    : "${DVRK_MODEL_SHARE:?Set DVRK_MODEL_SHARE to the copied model share}"
    "$py" -m cloud.session_b.convert_psm --urdf "$PSM_URDF" --meshes "$DVRK_MODEL_SHARE"
fi

mkdir -p "$out"
mode=${1:-}
mode=${mode#--}
"$py" -m cloud.session_cd.train_isaac --calibration "$calibration" "$@" ${liver_args[@]+"${liver_args[@]}"} 2>&1 |
    tee -a "$out/${mode:-full}.log"
if [[ "$record" == --record && ! -f "$out/.recorded" ]]; then
    "$py" -m cloud.session_b.record_isaac --calibration "$calibration" \
        --isaac-out "$out" --out "$out/recordings"
    touch "$out/.recorded"
fi
if [[ -z "$mode" && ( ! -f "$out/session_cd.tgz" || "$record" == --record ) ]]; then
    tar -czf "$out/session_cd.tgz.tmp" --exclude='session_cd.tgz*' --exclude=smoke --exclude=.recorded \
        --exclude='*.usd*' --exclude=meshes --exclude='*.stl' --exclude='*.obj' \
        --exclude='*.dae' --exclude='*.ply' -C outputs session_cd
    mv "$out/session_cd.tgz.tmp" "$out/session_cd.tgz"
fi
