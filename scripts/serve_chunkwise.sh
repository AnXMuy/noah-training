#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$project_root/scripts/project_env.sh"
cd "$project_root"
annotation_python="${ANNOTATION_PYTHON:-$project_root/.venv-annotation/bin/python}"
chunkwise_model="${CHUNKWISE_MODEL:-/data/jiangzx/checkpoints/google/gemma-4-12B-it-duplex-sft-320-full}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export HF_HUB_OFFLINE=1
export VLLM_RPC_BASE_PATH="@interactive_llm_chunkwise"

exec "$annotation_python" -m vllm.entrypoints.openai.api_server \
    --model "$chunkwise_model" \
    --served-model-name gemma4-12B-it-duplex-sft-320-full \
    --host 127.0.0.1 \
    --port "${CHUNKWISE_PORT:-8002}" \
    --tensor-parallel-size "${CHUNKWISE_TENSOR_PARALLEL_SIZE:-2}" \
    --max-model-len "${CHUNKWISE_MAX_MODEL_LEN:-25600}" \
    --max-num-seqs "${CHUNKWISE_MAX_NUM_SEQS:-16}" \
    --gpu-memory-utilization "${CHUNKWISE_GPU_MEMORY_UTILIZATION:-0.95}" \
    --dtype bfloat16 \
    --trust-remote-code \
    --language-model-only \
    --generation-config vllm \
    --enable-prefix-caching \
    --disable-log-requests \
    "$@"
