#!/usr/bin/env bash

# Exploratory training driver.  This script intentionally calls
# large_counterfactual_main.py, never the production large_main.py entry.

set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "${SCRIPT_DIR}/hf_work_env.sh"

: "${COUNTERFACTUAL_GRID_PHASE:?Set COUNTERFACTUAL_GRID_PHASE to -0.5 or +0.5}"
: "${COUNTERFACTUAL_EXPERIMENT_ACK:?Missing explicit counterfactual acknowledgement}"
if [[ "${COUNTERFACTUAL_EXPERIMENT_ACK}" != "I_UNDERSTAND_THIS_IS_NOT_THE_PRODUCTION_QUANTIZER" ]]; then
  echo "Invalid COUNTERFACTUAL_EXPERIMENT_ACK." >&2
  exit 2
fi
case "${COUNTERFACTUAL_GRID_PHASE}" in
  -0.5|-.5|+0.5|.5|0.5) ;;
  *)
    echo "COUNTERFACTUAL_GRID_PHASE must be -0.5 or +0.5." >&2
    exit 2
    ;;
esac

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

if [[ "${DATASET_NAME}" == "${FINEWEB_EDU_LOCAL_DIR}" ]]; then
  require_local_fineweb_edu "${DATASET_NAME}" "${DATASET_CONFIG_NAME}"
fi

EFFECTIVE_BATCH_SIZE=$((PER_DEVICE_BATCH_SIZE * NUM_GPUS * GRADIENT_ACCUMULATION_STEPS))
PHASE_TAG=${PHASE_TAG:-}
if [[ -z "${PHASE_TAG}" ]]; then
  case "${COUNTERFACTUAL_GRID_PHASE}" in
    -0.5|-.5) PHASE_TAG=minus-half-step ;;
    *) PHASE_TAG=plus-half-step ;;
  esac
fi
OUT_DIR=${OUT_DIR:-"${OUTPUT_ROOT%/}/exploratory-counterfactual-grid-phase/large-${MODEL_PRESET}-ste-w${W_BITS}a${A_BITS}-${PHASE_TAG}"}
FINAL_DIR="${OUT_DIR}/final"
RUN_NAME=${RUN_NAME:-"exploratory-counterfactual-grid-phase-${MODEL_PRESET}-ste-w${W_BITS}a${A_BITS}-${PHASE_TAG}-bs${EFFECTIVE_BATCH_SIZE}"}

if [[ "${OUT_DIR,,}" != *counterfactual-grid-phase* ]]; then
  echo "Refusing output path without counterfactual-grid-phase marker: ${OUT_DIR}" >&2
  exit 2
fi
if [[ "${RUN_NAME,,}" != *counterfactual-grid-phase* ]]; then
  echo "Refusing run name without counterfactual-grid-phase marker: ${RUN_NAME}" >&2
  exit 2
fi

echo "============================================================"
echo "EXPLORATORY COUNTERFACTUAL TRAINING -- NOT PRODUCTION QUANTIZER"
echo "Grid phase: ${COUNTERFACTUAL_GRID_PHASE} native qstep"
echo "W${W_BITS}A${A_BITS}, source family=${WEIGHT_QUANTIZER}"
echo "Output: ${OUT_DIR}"
echo "============================================================"

torchrun --nnodes=1 --nproc_per_node="${NUM_GPUS}" src/large_counterfactual_main.py \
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
  --wandb_project NN-quantization-large-counterfactual \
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
  --track_qweight_jumps False \
  --qat_baseline ste
