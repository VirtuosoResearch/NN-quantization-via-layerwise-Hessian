#!/usr/bin/env bash
set -euo pipefail

MODEL_PRESET=${MODEL_PRESET:-llama-3-1b}

NUM_GPUS=${NUM_GPUS:-1}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-64}
GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-1}
MODEL_MAX_LENGTH=${MODEL_MAX_LENGTH:-2048}
MAX_STEPS=${MAX_STEPS:-240000}
TRAIN_TOKENS=${TRAIN_TOKENS:-20000000000}
SAVE_STEPS=${SAVE_STEPS:-2000}
SAVE_TOTAL_LIMIT=${SAVE_TOTAL_LIMIT:-3}
OUTPUT_ROOT=${OUTPUT_ROOT:-./exps}
W_BITS=${W_BITS:-2}
CACHE_DIR=${CACHE_DIR:-${HF_HOME:-./dataset/.hf_cache}}

DENOM=$((NUM_GPUS * GRADIENT_ACCUMULATION_STEPS))
if (( GLOBAL_BATCH_SIZE % DENOM != 0 )); then
  echo "GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE} must be divisible by NUM_GPUS*GRADIENT_ACCUMULATION_STEPS=${DENOM}." >&2
  exit 1
fi
PER_DEVICE_BATCH_SIZE=$((GLOBAL_BATCH_SIZE / DENOM))

OUT_DIR="${OUTPUT_ROOT%/}/large-${MODEL_PRESET}-winq-w${W_BITS}"
FINAL_DIR="${OUT_DIR}/final"
RUN_NAME="large-${MODEL_PRESET}-finewebedu-winq-w${W_BITS}-bs${GLOBAL_BATCH_SIZE}"

torchrun --nnodes=1 --nproc_per_node="${NUM_GPUS}" src/large_main.py \
  --model_preset "${MODEL_PRESET}" \
  --dataset_name HuggingFaceFW/fineweb-edu \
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
  --qat_baseline winq \
  --winq_reinit_steps 200 \
  --winq_reinit_alpha 0.2 \
  --winq_noise_sigma 1e-3 \
  --winq_clip_noise_sigma 1e-3 \
  --winq_noise_location pre
