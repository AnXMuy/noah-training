#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$project_root/scripts/project_env.sh"
cd "$project_root"
training_python="${TRAINING_PYTHON:-$project_root/src/train/.venv/bin/python}"
exec "$training_python" -m src.data_processing.aligned \
    --source /data/jiangzx/data/dataset_aligned_1207 \
    --output "$project_root/data/dataset_aligned_1207/v5" \
    "$@"
