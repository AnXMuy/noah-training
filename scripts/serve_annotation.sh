#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$project_root/scripts/project_env.sh"
cd "$project_root"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"
export VLLM_RPC_BASE_PATH="@interactive_llm_annotation"
annotation_python="${ANNOTATION_PYTHON:-$project_root/.venv-annotation/bin/python}"
annotation_model="${ANNOTATION_MODEL:-/data/jiangzx/checkpoints/google/gemma-4-31B-it}"

exec "$annotation_python" -m vllm.entrypoints.openai.api_server \
    --model "$annotation_model" \
    --served-model-name gemma4-31B-it \
    --host 127.0.0.1 \
    --port "${ANNOTATION_PORT:-8001}" \
    --tensor-parallel-size 4 \
    --max-model-len 25000 \
    --gpu-memory-utilization 0.85 \
    --language-model-only \
    --enforce-eager \
    --enable-prefix-caching \
    "$@"
