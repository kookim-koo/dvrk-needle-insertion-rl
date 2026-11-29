#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$repo"
"${PYTHON:-$repo/.venv/bin/python}" -m analysis.summarize_runs outputs/session_a
# Explicit allowlist: never include checkpoints or training replay buffers.
find outputs/session_a -type f \( -name '*.csv' -o -name 'summary.md' \
    -o -name '*.onnx' -o -name '*.onnx.json' -o -name 'equivalence.json' \
    -o -name 'events.out.tfevents.*' -o -name 'training.json' -o -name 'manifest.json' \) \
    -print > outputs/session_a_bundle.list
tar -czf outputs/session_a_results.tar.gz -T outputs/session_a_bundle.list
