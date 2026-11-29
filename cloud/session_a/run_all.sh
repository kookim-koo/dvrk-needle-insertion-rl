#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$repo"
exec "${PYTHON:-$repo/.venv/bin/python}" -m analysis.session_a "$@"
