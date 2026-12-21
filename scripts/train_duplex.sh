#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$project_root/scripts/project_env.sh"
cd "$project_root"
training_python="${TRAINING_PYTHON:-$project_root/src/train/.venv/bin/python}"
training_data="${TRAINING_DATA:-$project_root/data/datav2_1219}"
training_model="${TRAINING_MODEL:-$project_root/checkpoints/qwen4_35b_a3b_modified}"
max_tokens="${MAX_TOKENS:-2048}"
overlap_tokens="${OVERLAP_TOKENS:-512}"
dataset_name="${DATASET_NAME:-$(basename -- "$training_data")}"
balance_sources="${BALANCE_SOURCES:-1}"
concatenate_conversations="${CONCATENATE_CONVERSATIONS:-1}"
silence_min="${SILENCE_MIN:-50}"
silence_max="${SILENCE_MAX:-100}"
if [[ "$concatenate_conversations" == 1 ]]; then
    cache_suffix="_concat_v1_s${silence_min}_${silence_max}"
    default_model_name="datav2_run2"
elif [[ "$concatenate_conversations" == 0 ]]; then
    cache_suffix=""
    default_model_name="datav2_run2_independent"
else
    printf 'CONCATENATE_CONVERSATIONS must be 0 or 1.\n' >&2
    exit 2
fi
if [[ "$balance_sources" == 1 ]]; then
    encoding_version="_prompt_v4_balanced_v1"
    if [[ "$concatenate_conversations" == 1 ]]; then
        cache_suffix="_concat_v2_s${silence_min}_${silence_max}"
    fi
elif [[ "$balance_sources" == 0 ]]; then
    encoding_version="_prompt_v4_rep3"
else
    printf 'BALANCE_SOURCES must be 0 or 1.\n' >&2
    exit 2
fi
model_name="${MODEL_NAME:-$default_model_name}"
run_id="${RUN_ID:-}"
run_dir="${RUN_DIR:-$project_root/runs/${model_name}${run_id:+_$run_id}}"
encoded_data="${ENCODED_DATA:-$project_root/runs/${dataset_name}_window_${max_tokens}_overlap_${overlap_tokens}${encoding_version}${cache_suffix}}"
encode_workers="${ENCODE_WORKERS:-16}"
# Each process owns two GPUs by default. Supported values are 1 and 2.
gpus_per_process="${GPUS_PER_PROCESS:-2}"
# FP32 optimizer state budget per GPU in GiB. 0 offloads all states, -1 disables offload.
optimizer_gpu_budget_gib="${OPTIMIZER_GPU_BUDGET_GIB:--1}"
micro_batch_size="${MICRO_BATCH_SIZE:-2}"
accumulation_steps="${ACCUMULATION_STEPS:-4}"
eval_steps="${EVAL_STEPS:-200}"
save_steps="${SAVE_STEPS:-200}"
validation_limit="${VALIDATION_LIMIT:-0}"
node_count="${NODE_COUNT:-1}"
node_rank="${NODE_RANK:-0}"
master_addr="${MASTER_ADDR:-}"
if [[ "$node_count" -gt 1 && -z "$master_addr" ]]; then
    printf 'Set MASTER_ADDR to the node-0 address reachable by every training node.\n' >&2
    exit 2
fi
master_addr="${master_addr:-127.0.0.1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
IFS=',' read -r -a visible_devices <<< "$CUDA_VISIBLE_DEVICES"
if [[ "$gpus_per_process" != 1 && "$gpus_per_process" != 2 ]] || \
    (( ${#visible_devices[@]} % gpus_per_process != 0 )); then
    printf 'GPUS_PER_PROCESS must be 1 or 2 and divide the visible GPU count.\n' >&2
    exit 2
fi
training_processes=$((${#visible_devices[@]} / gpus_per_process))
if [[ "$node_count" -lt 1 || "$node_rank" -lt 0 || "$node_rank" -ge "$node_count" ]]; then
    printf 'NODE_COUNT must be positive and NODE_RANK must be in [0, NODE_COUNT).\n' >&2
    exit 2
fi
mkdir -p "$run_dir"
node_log_dir="$run_dir/node-$node_rank"
mkdir -p "$node_log_dir"
trap 'printf "Training failed. Inspect %s/prepare.log and %s/train.log\n" "$run_dir" "$node_log_dir" >&2' ERR
printf 'Run directory: %s\nPreparing encoded data...\n' "$run_dir"
printf 'Model name: %s\n' "$model_name"
printf 'GPU layout: %s devices, %s processes per node, %s GPUs per process, %s nodes\n' \
    "${#visible_devices[@]}" "$training_processes" "$gpus_per_process" "$node_count"
printf 'Training source: %s/standard\n' "$training_data"
printf 'Validation is selected by dialogue group (split_group_id, otherwise id). Separate validation and test exports are not used.\n'
prepare_arguments=()
training_arguments=()
if [[ "$balance_sources" == 1 ]]; then
    prepare_arguments+=(--balance-sources)
    training_arguments+=(--balance-sources)
fi
if [[ "$concatenate_conversations" == 1 ]]; then
    prepare_arguments+=(--concatenate-conversations --silence-min "$silence_min" --silence-max "$silence_max")
fi
if [[ "$node_rank" == 0 ]]; then
"$training_python" -m src.train.train prepare \
    --source "$training_data/standard" \
    --output "$encoded_data" \
    --model "$training_model" \
    --max-tokens "$max_tokens" \
    --overlap-tokens "$overlap_tokens" \
    --workers "$encode_workers" "${prepare_arguments[@]}" > "$run_dir/prepare.log" 2>&1
else
    printf 'Waiting for node 0 to prepare the shared encoded cache...\n'
    wait_started=$SECONDS
    while [[ ! -f "$encoded_data/train/_COMPLETE.json" ||
             ! -f "$encoded_data/validation/_COMPLETE.json" ||
             ( "$concatenate_conversations" == 1 && ! -f "$encoded_data/concatenation_report.json" ) ]]; do
        if (( SECONDS - wait_started >= ${PREPARE_WAIT_SECONDS:-7200} )); then
            printf 'Timed out waiting for the shared encoded cache on node %s.\n' "$node_rank" >&2
            exit 2
        fi
        sleep 5
    done
fi
if [[ "${PREPARE_ONLY:-0}" == 1 ]]; then
    printf 'Encoded data prepared. Training was not started.\n'
    exit 0
fi
printf 'Encoded data ready. Starting training. Full log: %s/train.log\n' "$node_log_dir"

resume_arguments=()
if [[ -n "${RESUME_FROM_CHECKPOINT:-}" ]]; then
    resume_arguments=(--resume-from-checkpoint "$RESUME_FROM_CHECKPOINT")
fi

"$training_python" -m torch.distributed.run \
    --nnodes "$node_count" \
    --node_rank "$node_rank" \
    --master_addr "$master_addr" \
    --nproc_per_node "$training_processes" \
    --master_port "${MASTER_PORT:-29521}" \
    --module src.train.train_parallel \
    --model "$training_model" \
    --encoded-data "$encoded_data" \
    --output-dir "$run_dir" \
    --micro-batch-size "$micro_batch_size" \
    --accumulation-steps "$accumulation_steps" \
    --gpus-per-process "$gpus_per_process" \
    --optimizer-gpu-budget-gib "$optimizer_gpu_budget_gib" \
    --max-steps "${MAX_STEPS:-20000}" \
    --learning-rate "${LEARNING_RATE:-1e-5}" \
    --warmup-ratio "${WARMUP_RATIO:-0.03}" \
    --eval-steps "$eval_steps" \
    --save-steps "$save_steps" \
    --validation-limit "$validation_limit" \
    --generation-samples "${GENERATION_SAMPLES:-4}" \
    --generation-max-new-tokens "${GENERATION_MAX_NEW_TOKENS:-64}" \
    --early-stopping-patience "${EARLY_STOPPING_PATIENCE:-5}" \
    --early-stopping-min-delta "${EARLY_STOPPING_MIN_DELTA:-0}" \
    "${training_arguments[@]}" \
    "${resume_arguments[@]}" \
    "$@" 2>&1 | tee -a "$node_log_dir/train.log" | \
    "$training_python" -u -m src.train.console --interval "${CONSOLE_LOG_STEPS:-10}"
printf 'Training process finished. Results: %s\n' "$run_dir"
