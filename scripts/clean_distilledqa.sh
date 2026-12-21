#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$project_root/scripts/project_env.sh"
cd "$project_root"
source_directory="${SOURCE_DIRECTORY:-/data/jiangzx/data_mining/chunkwise_data/standard}"
output_root="${OUTPUT_ROOT:-$project_root/data/distilledQA_1217}"
batch_id="${BATCH_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
workers="${CLEANUP_WORKERS:-4}"
training_python="$project_root/src/train/.venv/bin/python"
snapshot="$output_root/source_snapshot_$batch_id"

if [[ -e "$output_root/standard" ]]; then
    printf 'Output already exists: %s/standard. Select a new OUTPUT_ROOT for a new batch.\n' "$output_root" >&2
    exit 2
fi

"$training_python" -m src.train.snapshot create \
    --source "$source_directory" --output "$snapshot"
"$training_python" -m src.data_processing.silence \
    --source "$snapshot/standard" \
    --output "$output_root" \
    --audio-root "$(dirname -- "$source_directory")" \
    --workers "$workers"
