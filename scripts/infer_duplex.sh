#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$project_root/scripts/project_env.sh"
cd "$project_root"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2,3}"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
identity_args=()
if [[ -v LISTEN_PROMPT ]]; then identity_args+=(--listen-prompt "$LISTEN_PROMPT"); fi
if [[ -v TALK_PROMPT ]]; then identity_args+=(--talk-prompt "$TALK_PROMPT"); fi
exec "$project_root/src/train/.venv/bin/python" -m src.infer.server "${identity_args[@]}" "$@"
