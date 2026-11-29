#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$repo"
python=${PYTHON:-python3.11}
venv=${SESSION_A_VENV:-$repo/.venv}
if [[ $(uname -s) == Linux ]] && ! command -v "$python" >/dev/null 2>&1; then
    sudo apt-get update
    sudo apt-get install -y python3.11 python3.11-venv
fi
"$python" -c 'import sys; assert sys.version_info[:2] == (3, 11), "Requires Python 3.11"'
if [[ ! -x $venv/bin/python ]]; then
    "$python" -m venv "$venv"
fi
python=$venv/bin/python
"$python" -c 'import sys; assert sys.version_info[:2] == (3, 11)'
"$python" -m pip install --upgrade pip
index=https://download.pytorch.org/whl/cpu
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name --format=csv,noheader
    index=https://download.pytorch.org/whl/cu124
fi
if [[ $(uname -s) == Darwin ]]; then
    "$python" -m pip install 'torch>=2.4'
else
    "$python" -m pip install --index-url "$index" 'torch>=2.4'
fi
"$python" -m pip install -r requirements/train.txt
"$python" -m analysis.session_a --benchmark
