#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$project_root/scripts/project_env.sh"
cd "$project_root"
"$project_root/src/train/.venv/bin/python" -m src.data_processing.waits \
    --data-root "${DATA_ROOT:-$project_root/data/distilledQA_1217}" \
    --seed "${WAIT_SEED:-1205}" \
    --workers "${WAIT_WORKERS:-4}"
