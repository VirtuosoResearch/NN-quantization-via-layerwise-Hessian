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
SAVE_TOTAL_LIMIT=${SAVE_TOTAL_LIMIT:-3}
WINQ_REINIT_CHECKPOINT_COUNT=${WINQ_REINIT_CHECKPOINT_COUNT:-10}
WINQ_REINIT_STEPS=${WINQ_REINIT_STEPS:-1000000000}
WINQ_NOISE_SIGMA=${WINQ_NOISE_SIGMA:-0.0}
WINQ_CLIP_NOISE_SIGMA=${WINQ_CLIP_NOISE_SIGMA:-0.0}
WINQ_NOISE_LOCATION=${WINQ_NOISE_LOCATION:-none}
CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-/scratch/zhang_zhens_neu/QAT/checkpoint}
OUTPUT_ROOT=${OUTPUT_ROOT:-${CHECKPOINT_ROOT}}
W_BITS=${W_BITS:-2}
A_BITS=${A_BITS:-16}
WEIGHT_QUANTIZER=${WEIGHT_QUANTIZER:-}
if [[ -z "${WEIGHT_QUANTIZER}" ]]; then
  case "${W_BITS}" in
    0|2) WEIGHT_QUANTIZER=stretched_elastic ;;
    *) WEIGHT_QUANTIZER=lsq ;;
  esac
fi
CACHE_DIR=${CACHE_DIR:-${HF_HOME:-./dataset/.hf_cache}}
DATASET_NAME=${DATASET_NAME:-${FINEWEB_EDU_LOCAL_DIR}}
DATASET_CONFIG_NAME=${DATASET_CONFIG_NAME:-${FINEWEB_EDU_CONFIG}}
STE_CHECKPOINT_STEP=${STE_CHECKPOINT_STEP:-18000}
STE_CHECKPOINT_PATH=${STE_CHECKPOINT_PATH:-"${OUTPUT_ROOT%/}/large-${MODEL_PRESET}-ste-w${W_BITS}a${A_BITS}/checkpoint-${STE_CHECKPOINT_STEP}"}

if [[ "${DATASET_NAME}" == "${FINEWEB_EDU_LOCAL_DIR}" ]]; then
  require_local_fineweb_edu "${DATASET_NAME}" "${DATASET_CONFIG_NAME}"
fi

EFFECTIVE_BATCH_SIZE=$((PER_DEVICE_BATCH_SIZE * NUM_GPUS * GRADIENT_ACCUMULATION_STEPS))

OUT_DIR=${OUT_DIR:-"${OUTPUT_ROOT%/}/large-${MODEL_PRESET}-winq-w${W_BITS}a${A_BITS}"}
FINAL_DIR="${OUT_DIR}/final"
RUN_NAME=${RUN_NAME:-"large-${MODEL_PRESET}-finewebedu-winq-w${W_BITS}a${A_BITS}-bs${EFFECTIVE_BATCH_SIZE}"}

if [[ ! -d "${STE_CHECKPOINT_PATH}" ]]; then
  echo "STE checkpoint not found: ${STE_CHECKPOINT_PATH}" >&2
  exit 1
fi

echo "Training WinQ ${MODEL_PRESET} ${WEIGHT_QUANTIZER} W${W_BITS}A${A_BITS}: per_device_batch=${PER_DEVICE_BATCH_SIZE}, num_gpus=${NUM_GPUS}, gradient_accumulation=${GRADIENT_ACCUMULATION_STEPS}, effective_batch=${EFFECTIVE_BATCH_SIZE}"
echo "Output directory: ${OUT_DIR}"
echo "Starting WinQ from ${STE_CHECKPOINT_PATH}; an existing checkpoint in ${OUT_DIR} takes precedence"
echo "Retaining the first ${WINQ_REINIT_CHECKPOINT_COUNT} post-interpolation checkpoints, then saving every ${SAVE_STEPS} steps"
echo "Periodic WinQ reinitialization interval: ${WINQ_REINIT_STEPS} steps"
echo "WinQ noise: weight_sigma=${WINQ_NOISE_SIGMA}, clip_sigma=${WINQ_CLIP_NOISE_SIGMA}, location=${WINQ_NOISE_LOCATION}"
echo "Dataset: ${DATASET_NAME} (${DATASET_CONFIG_NAME})"

torchrun --standalone --nnodes=1 --nproc_per_node="${NUM_GPUS}" src/large_main.py \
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
  --weight_quantizer "${WEIGHT_QUANTIZER}" \
  --a_bits "${A_BITS}" \
  --qat_baseline winq \
  --winq_ste_checkpoint_path "${STE_CHECKPOINT_PATH}" \
  --winq_reinit_steps "${WINQ_REINIT_STEPS}" \
  --winq_reinit_alpha 0.4 \
  --winq_reinit_checkpoint_count "${WINQ_REINIT_CHECKPOINT_COUNT}" \
  --winq_noise_sigma "${WINQ_NOISE_SIGMA}" \
  --winq_clip_noise_sigma "${WINQ_CLIP_NOISE_SIGMA}" \
  --winq_noise_location "${WINQ_NOISE_LOCATION}"
