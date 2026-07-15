#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "${SCRIPT_DIR}/hf_work_env.sh"

MODEL_PRESET=${MODEL_PRESET:-llama-3-1b}
require_local_large_model "${MODEL_PRESET}"

NUM_GPUS=${NUM_GPUS:-1}
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-1}
GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-1}
MODEL_MAX_LENGTH=${MODEL_MAX_LENGTH:-2048}
MAX_STEPS=${MAX_STEPS:-240000}
TRAIN_TOKENS=${TRAIN_TOKENS:-20000000000}
SAVE_STEPS=${SAVE_STEPS:-2000}
SAVE_TOTAL_LIMIT=${SAVE_TOTAL_LIMIT:-100}
CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-/scratch/zhang_zhens_neu/QAT/checkpoint}
OUTPUT_ROOT=${OUTPUT_ROOT:-${CHECKPOINT_ROOT}}
W_BITS=${W_BITS:-2}
A_BITS=${A_BITS:-16}
CACHE_DIR=${CACHE_DIR:-${HF_HOME:-./dataset/.hf_cache}}
DATASET_NAME=${DATASET_NAME:-${FINEWEB_EDU_LOCAL_DIR}}
DATASET_CONFIG_NAME=${DATASET_CONFIG_NAME:-${FINEWEB_EDU_CONFIG}}
CPJS_GAMMA=${CPJS_GAMMA:-1.0}
CPJS_EPS=${CPJS_EPS:-1e-8}
CPJS_GRANULARITY=${CPJS_GRANULARITY:-layer}
CPJS_GROUP_SIZE=${CPJS_GROUP_SIZE:-128}
CPJS_BETA=${CPJS_BETA:-0.9}

case "${CPJS_GRANULARITY}" in
  layer)
    CPJS_METHOD_TAG=layer-l2
    CPJS_SETTINGS="granularity=layer, gradient_scale=l2"
    ;;
  group)
    CPJS_METHOD_TAG="group${CPJS_GROUP_SIZE}-beta${CPJS_BETA}"
    CPJS_SETTINGS="granularity=group, group_size=${CPJS_GROUP_SIZE}, beta=${CPJS_BETA}"
    ;;
  *)
    echo "CPJS_GRANULARITY must be layer or group, got ${CPJS_GRANULARITY}." >&2
    exit 2
    ;;
esac

if [[ "${A_BITS}" != "16" ]]; then
  echo "CPJS currently supports weight-only QAT; set A_BITS=16, got ${A_BITS}." >&2
  exit 2
fi

if [[ "${DATASET_NAME}" == "${FINEWEB_EDU_LOCAL_DIR}" ]]; then
  require_local_fineweb_edu "${DATASET_NAME}" "${DATASET_CONFIG_NAME}"
fi

EFFECTIVE_BATCH_SIZE=$((PER_DEVICE_BATCH_SIZE * NUM_GPUS * GRADIENT_ACCUMULATION_STEPS))

OUT_DIR=${OUT_DIR:-"${OUTPUT_ROOT%/}/large-${MODEL_PRESET}-cpjs-${CPJS_METHOD_TAG}-w${W_BITS}a${A_BITS}-gamma${CPJS_GAMMA}"}
FINAL_DIR=${FINAL_DIR:-"${OUT_DIR}/final"}
RUN_NAME=${RUN_NAME:-"large-${MODEL_PRESET}-finewebedu-cpjs-${CPJS_METHOD_TAG}-w${W_BITS}a${A_BITS}-gamma${CPJS_GAMMA}-bs${EFFECTIVE_BATCH_SIZE}"}

echo "Training ${MODEL_PRESET}: per_device_batch=${PER_DEVICE_BATCH_SIZE}, num_gpus=${NUM_GPUS}, gradient_accumulation=${GRADIENT_ACCUMULATION_STEPS}, effective_batch=${EFFECTIVE_BATCH_SIZE}"
echo "Dataset: ${DATASET_NAME} (${DATASET_CONFIG_NAME})"
echo "CPJS: W${W_BITS}A${A_BITS}, ${CPJS_SETTINGS}, gamma=${CPJS_GAMMA}, eps=${CPJS_EPS}, output=${OUT_DIR}"

torchrun --nnodes=1 --nproc_per_node="${NUM_GPUS}" src/large_main.py \
  --model_preset "${MODEL_PRESET}" \
  --dataset_name "${DATASET_NAME}" \
  --dataset_config_name "${DATASET_CONFIG_NAME}" \
  --dataset_split train \
  --dataset_text_field text \
  --streaming True \
  --train_tokens "${TRAIN_TOKENS}" \
  --max_steps "${MAX_STEPS}" \
  --output_dir "${OUT_DIR}" \
  --output_model_dir "${FINAL_DIR}" \
  --cache_dir "${CACHE_DIR}" \
  --do_train True \
  --do_eval False \
  --bf16 True \
  --fp16 False \
  --model_max_length "${MODEL_MAX_LENGTH}" \
  --per_device_train_batch_size "${PER_DEVICE_BATCH_SIZE}" \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}" \
  --learning_rate 2e-5 \
  --weight_decay 0.0 \
  --warmup_ratio 0.0 \
  --lr_scheduler_type cosine \
  --logging_steps 1 \
  --report_to wandb \
  --wandb_project NN-quantization-large \
  --run_name "${RUN_NAME}" \
  --save_strategy steps \
  --save_steps "${SAVE_STEPS}" \
  --save_total_limit "${SAVE_TOTAL_LIMIT}" \
  --auto_resume True \
  --tf32 False \
  --gradient_checkpointing False \
  --share_embedding True \
  --w_bits "${W_BITS}" \
  --a_bits "${A_BITS}" \
  --qat_baseline cpjs \
  --cpjs_gamma "${CPJS_GAMMA}" \
  --cpjs_eps "${CPJS_EPS}" \
  --cpjs_granularity "${CPJS_GRANULARITY}" \
  --cpjs_group_size "${CPJS_GROUP_SIZE}" \
  --cpjs_beta "${CPJS_BETA}"
