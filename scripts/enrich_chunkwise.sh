#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$project_root/scripts/project_env.sh"
cd "$project_root"
annotation_python="${ANNOTATION_PYTHON:-$project_root/.venv-annotation/bin/python}"

exec "$annotation_python" -m src.data_processing.chunkwise enrich \
    --endpoint "${ANNOTATION_ENDPOINT:-http://127.0.0.1:8001/v1}" \
    --model "${ANNOTATION_MODEL_NAME:-gemma4-31B-it}" \
    "$@"
