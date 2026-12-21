#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$project_root/scripts/project_env.sh"
cd "$project_root"
training_python="${TRAINING_PYTHON:-$project_root/src/train/.venv/bin/python}"
training_data="${TRAINING_DATA:-$project_root/data/dataset_aligned_1207/v5}"
base_model="${TRAINING_MODEL:-$project_root/checkpoints/qwen4_35b_a3b_modified}"
max_tokens="${MAX_TOKENS:-2048}"
overlap_tokens="${OVERLAP_TOKENS:-512}"
dataset_parent="$(basename "$(dirname "$training_data")")"
dataset_version="$(basename "$training_data")"
dataset_name="${DATASET_NAME:-${dataset_parent}_${dataset_version}}"
encoded_data="${ENCODED_DATA:-$project_root/runs/${dataset_name}_window_${max_tokens}_overlap_${overlap_tokens}_prompt_v3}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

exec "$training_python" -m src.train.evaluate \
    --base-model "$base_model" \
    --source "$training_data/standard" \
    --split-manifest "$encoded_data/split_manifest.json" \
    --max-tokens "$max_tokens" \
    "$@"
