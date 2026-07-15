#!/usr/bin/env bash
# Resume an existing large-model STE run for a short extra window with much
# more frequent checkpointing for the auxiliary checkpoint-displacement
# diagnostic in verify_ste_regret_layerwise.sh. Even a short checkpoint gap
# is not the revised draft's vanilla one-step action: training uses Adam and
# learned clip values. Use verify_ste_regret_one_step.sh for the primary test,
# which constructs Q(W - eta*g) directly with fixed quantization parameters.
#
# Writes to a NEW output_dir (does not touch the source run's checkpoints).
# Uses --save_only_model True: this diagnostic run only needs model.safetensors
# (verify_ste_regret.py never reads optimizer.pt/scheduler.pt/rng_state), and
# skipping them keeps each of the many closely-spaced checkpoints small
# (~2.4GB instead of ~7.4GB for llama-3-1b).
set -euo pipefail

MODEL_PRESET=${MODEL_PRESET:-llama-3-1b}
W_BITS=${W_BITS:-2}
BASE_STEP=${BASE_STEP:-18000}
EXTRA_STEPS=${EXTRA_STEPS:-100}
SAVE_STEPS=${SAVE_STEPS:-10}
SAVE_TOTAL_LIMIT=${SAVE_TOTAL_LIMIT:-50}

NUM_GPUS=${NUM_GPUS:-4}
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-12}
GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-2}
MODEL_MAX_LENGTH=${MODEL_MAX_LENGTH:-2048}
OUTPUT_ROOT=${OUTPUT_ROOT:-./exps}
CACHE_DIR=${CACHE_DIR:-${HF_HOME:-./dataset/.hf_cache}}
REPORT_TO=${REPORT_TO:-none}

SOURCE_DIR="${OUTPUT_ROOT%/}/large-${MODEL_PRESET}-ste-w${W_BITS}"
SOURCE_CHECKPOINT="${SOURCE_DIR}/checkpoint-${BASE_STEP}"
OUT_DIR="${OUTPUT_ROOT%/}/large-${MODEL_PRESET}-ste-w${W_BITS}-finegrained-from${BASE_STEP}"
MAX_STEPS=$((BASE_STEP + EXTRA_STEPS))

if [[ ! -d "${SOURCE_CHECKPOINT}" ]]; then
  echo "Source checkpoint not found: ${SOURCE_CHECKPOINT}" >&2
  exit 1
fi

echo "Resuming from ${SOURCE_CHECKPOINT} (step ${BASE_STEP}) for ${EXTRA_STEPS} more steps" \
     "(up to step ${MAX_STEPS}), saving model-only checkpoints every ${SAVE_STEPS} steps into ${OUT_DIR}"

torchrun --nnodes=1 --nproc_per_node="${NUM_GPUS}" src/large_main.py \
  --model_preset "${MODEL_PRESET}" \
  --dataset_name HuggingFaceFW/fineweb-edu \
  --dataset_split train \
  --dataset_text_field text \
  --streaming True \
  --train_tokens 20000000000 \
  --max_steps "${MAX_STEPS}" \
  --output_dir "${OUT_DIR}" \
  --output_model_dir "${OUT_DIR}/final" \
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
  --report_to "${REPORT_TO}" \
  --save_strategy steps \
  --save_steps "${SAVE_STEPS}" \
  --save_total_limit "${SAVE_TOTAL_LIMIT}" \
  --save_only_model True \
  --auto_resume False \
  --resume_from_checkpoint_path "${SOURCE_CHECKPOINT}" \
  --tf32 False \
  --gradient_checkpointing False \
  --share_embedding True \
  --w_bits "${W_BITS}" \
  --qat_baseline ste
