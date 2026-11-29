#!/usr/bin/env bash
set -euo pipefail
trap 'echo "Session B setup failed at line $LINENO" >&2' ERR
cd "$(dirname "$0")/../.."
out=outputs/session_b
gpu=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)
if [[ $gpu =~ A100|H100 ]] || [[ ! $gpu =~ RTX|L4|L40|A10 ]]; then
    echo "Session B requires an RTX-class GPU with RT cores. Found: $gpu" >&2
    exit 1
fi
if [[ -s "$out/versions.json" && -x "$out/venv/bin/python" ]] &&
    "$out/venv/bin/python" -c 'import json, sys; sys.exit(not {"skrl", "numpy"} <= json.load(open(sys.argv[1])).keys())' "$out/versions.json"; then
    exit 0
fi
# Isaac Sim's RTX renderer loads the MDL SDK, which needs libGLU even when headless.
if ! ldconfig -p | grep -q 'libGLU\.so\.1'; then
    echo "Missing libGLU. Run: sudo apt install -y libglu1-mesa libxt6 libxrender1 libxi6 libsm6" >&2
    exit 1
fi
# Cameras need the Vulkan loader; cloud images with compute-only setups may lack it.
if ! ldconfig -p | grep -q 'libvulkan\.so\.1'; then
    echo "Missing the Vulkan loader. Run: sudo apt install -y libvulkan1 vulkan-tools" >&2
    exit 1
fi
mkdir -p "$out"
# TODO(T-27): verify on cloud: NVIDIA pip workflow and training dependency compatibility.
python3.11 -m venv "$out/venv"
source "$out/venv/bin/activate"
python -m pip install --upgrade pip
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install 'isaacsim[all,extscache]==5.1.0' --extra-index-url https://pypi.nvidia.com
[[ -d "$out/IsaacLab/.git" ]] || git clone --branch v2.3.0 --depth 1 https://github.com/isaac-sim/IsaacLab.git "$out/IsaacLab"
lab_release=$(git -C "$out/IsaacLab" describe --tags --exact-match)
if [[ $lab_release != v2.3.0 ]]; then
    echo "Expected Isaac Lab v2.3.0, found $lab_release" >&2
    exit 1
fi
export SESSION_B_LAB_RELEASE="$lab_release"
# flatdict ships only an sdist that imports pkg_resources, which isolated builds with a new
# setuptools no longer provide. Build it with the venv's setuptools before Isaac Lab needs it.
python -m pip install 'setuptools<81'
python -m pip install --no-build-isolation 'flatdict==4.0.1'  # Isaac Lab 2.3 pins 4.0.1
(cd "$out/IsaacLab" && ./isaaclab.sh --install skrl)
# Preserve the versions resolved by NVIDIA while adding repository dependencies.
python -c 'from importlib.metadata import version; print(*(f"{p}=={version(p)}" for p in ("numpy", "gymnasium", "torch", "torchvision", "packaging")), sep="\n")' > "$out/constraints.txt"
pip_options=(-c "$out/constraints.txt" -r requirements/isaac.txt)
if python -m pip install --dry-run "${pip_options[@]}" 'skrl==2.1.1'; then
    python -m pip install "${pip_options[@]}" 'skrl==2.1.1'
else
    echo "Could not resolve skrl 2.1.1 with the Isaac stack. Keeping the Lab-installed skrl." >&2
    python -m pip install "${pip_options[@]}"
fi
# Restore exact pins that Isaac Sim packages declare (for example psutil and matplotlib).
{ python -m pip check || true; } |
    sed -n 's/^isaacsim[^ ]* [^ ]* has requirement \([^,]*\), but you have .*/\1/p' |
    sort -u > "$out/isaac_pins.txt"
# IPython 9 requires psutil>=7, which conflicts with the Isaac Sim psutil pin.
if python -m pip show ipython >/dev/null 2>&1; then
    echo 'ipython<9' >> "$out/isaac_pins.txt"
fi
if [[ -s "$out/isaac_pins.txt" ]]; then
    python -m pip install -r "$out/isaac_pins.txt"
fi
{ python -m pip check || true; } | python cloud/session_b/check_dependencies.py
python -c "import evaluation.evaluate, training.models, light_env.needle_env"
python - <<'PY'
import json
import os
import platform
import subprocess
from importlib.metadata import distributions, version
from pathlib import Path

import torch

def lab_distributions():
    """Isaac Lab installs editable packages whose metadata names vary by release."""
    names = {d.metadata["Name"] for d in distributions()}
    return {n: version(n) for n in sorted(names) if n and n.lower().replace("-", "_").startswith("isaaclab")}

def smi(*args):
    return subprocess.check_output(["nvidia-smi", *args], text=True).strip()

labs = lab_distributions()
import importlib.util
if importlib.util.find_spec("isaaclab") is None:
    raise SystemExit("Isaac Lab core package 'isaaclab' is not importable; rerun isaaclab.sh --install")
path = Path("outputs/session_b/versions.json")
record = dict(nvidia_smi=smi(), driver=smi("--query-gpu=driver_version", "--format=csv,noheader"),
              cuda=torch.version.cuda, python=platform.python_version(), torch=torch.__version__,
              isaac_sim=version("isaacsim"), isaac_lab=os.environ["SESSION_B_LAB_RELEASE"],
              isaac_lab_distributions=labs, skrl=version("skrl"), numpy=version("numpy"))
path.with_suffix(".tmp").write_text(json.dumps(record, indent=2) + "\n")
path.with_suffix(".tmp").replace(path)
PY
