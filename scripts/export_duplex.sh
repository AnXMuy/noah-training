#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$project_root/scripts/project_env.sh"
cd "$project_root"
exec "$project_root/src/train/.venv/bin/python" -m src.train.export_parallel \
    --base "$project_root/checkpoints/qwen4_35b_a3b_modified" "$@"
