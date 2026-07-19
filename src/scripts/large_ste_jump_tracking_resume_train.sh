#!/usr/bin/env bash
# Resume a specified STE Trainer checkpoint and measure W -> Q(W) jumps after
# every optimizer step. Results go to JSONL; no diagnostic model is saved.
set -euo pipefail

MODEL_PRESET=${MODEL_PRESET:-llama-3-1b}
W_BITS=${W_BITS:-2}
A_BITS=${A_BITS:-2}
WEIGHT_QUANTIZER=${WEIGHT_QUANTIZER:-}
BASE_STEP=${BASE_STEP:-20000}
EXTRA_STEPS=${EXTRA_STEPS:-20}
TRAINING_MAX_STEPS=${TRAINING_MAX_STEPS:-240000}
NUM_GPUS=${NUM_GPUS:-4}
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-12}
GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-2}
MODEL_MAX_LENGTH=${MODEL_MAX_LENGTH:-2048}
SAMPLES_PER_LAYER=${SAMPLES_PER_LAYER:-65536}
INCLUDE_REGEX=${INCLUDE_REGEX:-}
LOG_BY_LAYER=${LOG_BY_LAYER:-True}
OSCILLATION_EMA_DECAY=${OSCILLATION_EMA_DECAY:-0.99}
OSCILLATION_THRESHOLD=${OSCILLATION_THRESHOLD:-0.005}
OUTPUT_ROOT=${OUTPUT_ROOT:-./exps}
CACHE_DIR=${CACHE_DIR:-${HF_HOME:-./dataset/.hf_cache}}
REPORT_TO=${REPORT_TO:-none}
SOURCE_SAVE_STEPS=${SOURCE_SAVE_STEPS:-2000}
RESUME_STREAMING_STATE=${RESUME_STREAMING_STATE:-True}

if [[ -n "${SLURM_GPUS_ON_NODE:-}" && "${SLURM_GPUS_ON_NODE}" =~ ^[0-9]+$ ]]; then
  if ((SLURM_GPUS_ON_NODE < NUM_GPUS)); then
    echo "Requested ${NUM_GPUS} torchrun processes but Slurm allocated only ${SLURM_GPUS_ON_NODE} GPUs." >&2
    exit 1
  fi
fi
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -r -a VISIBLE_GPU_IDS <<< "${CUDA_VISIBLE_DEVICES}"
  if ((${#VISIBLE_GPU_IDS[@]} < NUM_GPUS)); then
    echo "Requested ${NUM_GPUS} torchrun processes but CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}." >&2
    echo "Run the submission script with sbatch, not bash." >&2
    exit 1
  fi
fi

SOURCE_DIR="${OUTPUT_ROOT%/}/large-${MODEL_PRESET}-ste-w${W_BITS}a${A_BITS}"
SOURCE_CHECKPOINT=${SOURCE_CHECKPOINT:-${SOURCE_DIR}/checkpoint-${BASE_STEP}}

if [[ ! -d "${SOURCE_CHECKPOINT}" ]]; then
  echo "Source checkpoint not found: ${SOURCE_CHECKPOINT}" >&2
  exit 1
fi

CHECKPOINT_NAME=${SOURCE_CHECKPOINT%/}
CHECKPOINT_NAME=${CHECKPOINT_NAME##*/}
CHECKPOINT_STEP=${CHECKPOINT_NAME#checkpoint-}
if [[ ! "${CHECKPOINT_STEP}" =~ ^[0-9]+$ ]]; then
  echo "Cannot infer global step from checkpoint directory: ${SOURCE_CHECKPOINT}" >&2
  exit 1
fi
if [[ "${BASE_STEP}" != "${CHECKPOINT_STEP}" ]]; then
  echo "Using checkpoint step ${CHECKPOINT_STEP} instead of BASE_STEP=${BASE_STEP}"
  BASE_STEP=${CHECKPOINT_STEP}
fi

OUT_DIR=${OUT_DIR:-${OUTPUT_ROOT%/}/large-${MODEL_PRESET}-ste-w${W_BITS}a${A_BITS}-jumps-from${BASE_STEP}}
for required_file in optimizer.pt scheduler.pt trainer_state.json; do
  if [[ ! -f "${SOURCE_CHECKPOINT%/}/${required_file}" ]]; then
    echo "Full Trainer resume requires ${SOURCE_CHECKPOINT%/}/${required_file}" >&2
    exit 1
  fi
done
if [[ "${RESUME_STREAMING_STATE,,}" == "true" ]]; then
  STREAMING_MARKER="${SOURCE_CHECKPOINT%/}/streaming_state_complete.json"
  if [[ ! -f "${STREAMING_MARKER}" ]]; then
    echo "Exact streaming state marker not found: ${STREAMING_MARKER}" >&2
    echo "Choose a checkpoint produced by StreamingCheckpointTrainer." >&2
    exit 1
  fi
  for ((rank = 0; rank < NUM_GPUS; rank++)); do
    rank_state="${SOURCE_CHECKPOINT%/}/streaming_state_rank${rank}.pt"
    if [[ ! -f "${rank_state}" ]]; then
      echo "Missing streaming state for rank ${rank}: ${rank_state}" >&2
      exit 1
    fi
  done
fi

METRICS_FILE="${OUT_DIR}/qweight_jump_metrics.jsonl"
EXPECTED_RECORDS=$((EXTRA_STEPS + 1))
if [[ -e "${METRICS_FILE}" ]]; then
  EXISTING_RECORDS=$(wc -l < "${METRICS_FILE}")
  if ((EXISTING_RECORDS >= EXPECTED_RECORDS)); then
    echo "Found a complete existing diagnostic (${EXISTING_RECORDS} records); " \
         "regenerating CSV/PNG without retraining."
    python src/plot_qweight_jump_metrics.py \
      "${METRICS_FILE}" \
      --output_dir "${OUT_DIR}"
    exit 0
  fi
  echo "Incomplete diagnostic output already exists: " \
       "${METRICS_FILE} (${EXISTING_RECORDS}/${EXPECTED_RECORDS} records)." >&2
  echo "Set OUT_DIR to a new directory to avoid mixing independent runs." >&2
  exit 1
fi

echo "Resuming ${SOURCE_CHECKPOINT} for ${EXTRA_STEPS} optimizer steps"
if [[ "${RESUME_STREAMING_STATE,,}" == "true" ]]; then
  echo "Restoring the exact per-rank streaming cursor from the checkpoint"
else
  echo "Streaming cursor restore disabled because the GPU topology changed"
fi
echo "Writing adjacent-step jump metrics to ${OUT_DIR}/qweight_jump_metrics.jsonl"

EXTRA_ARGS=()
if [[ -n "${INCLUDE_REGEX}" ]]; then
  EXTRA_ARGS+=(--qweight_jump_include_regex "${INCLUDE_REGEX}")
fi
if [[ -n "${WEIGHT_QUANTIZER}" ]]; then
  EXTRA_ARGS+=(--weight_quantizer "${WEIGHT_QUANTIZER}")
fi

set +e
torchrun --nnodes=1 --nproc_per_node="${NUM_GPUS}" src/large_main.py \
  --model_preset "${MODEL_PRESET}" \
  --dataset_name HuggingFaceFW/fineweb-edu \
  --dataset_split train \
  --dataset_text_field text \
  --streaming True \
  --train_tokens 20000000000 \
  --max_steps "${TRAINING_MAX_STEPS}" \
  --output_dir "${OUT_DIR}" \
  --cache_dir "${CACHE_DIR}" \
  --do_train True \
  --do_eval False \
  --bf16 True \
  --fp16 False \
  --model_max_length "${MODEL_MAX_LENGTH}" \
  --per_device_train_batch_size "${PER_DEVICE_BATCH_SIZE}" \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}" \
  --dataloader_num_workers 0 \
  --learning_rate 2e-5 \
  --weight_decay 0.0 \
  --warmup_ratio 0.0 \
  --lr_scheduler_type cosine \
  --logging_steps 1 \
  --report_to "${REPORT_TO}" \
  --save_strategy no \
  --save_steps "${SOURCE_SAVE_STEPS}" \
  --save_final_model False \
  --auto_resume False \
  --resume_streaming_state "${RESUME_STREAMING_STATE}" \
  --resume_from_checkpoint_path "${SOURCE_CHECKPOINT}" \
  --tf32 False \
  --gradient_checkpointing False \
  --share_embedding True \
  --w_bits "${W_BITS}" \
  --a_bits "${A_BITS}" \
  --qat_baseline ste \
  --track_qweight_jumps True \
  --qweight_jump_start_step "${BASE_STEP}" \
  --qweight_jump_stop_after_steps "${EXTRA_STEPS}" \
  --qweight_jump_interval 1 \
  --qweight_jump_samples_per_layer "${SAMPLES_PER_LAYER}" \
  --qweight_jump_log_by_layer "${LOG_BY_LAYER}" \
  --qweight_jump_oscillation_ema_decay "${OSCILLATION_EMA_DECAY}" \
  --qweight_jump_oscillation_threshold "${OSCILLATION_THRESHOLD}" \
  "${EXTRA_ARGS[@]}"
TRAIN_STATUS=$?
set -e

ACTUAL_RECORDS=0
if [[ -f "${METRICS_FILE}" ]]; then
  ACTUAL_RECORDS=$(wc -l < "${METRICS_FILE}")
fi
if ((TRAIN_STATUS != 0 && ACTUAL_RECORDS < EXPECTED_RECORDS)); then
  echo "Training failed before collecting all jump records: " \
       "${ACTUAL_RECORDS}/${EXPECTED_RECORDS}." >&2
  exit "${TRAIN_STATUS}"
fi
if ((TRAIN_STATUS != 0)); then
  echo "torchrun exited with status ${TRAIN_STATUS} after all ${EXTRA_STEPS} " \
       "diagnostic steps were recorded; continuing with result generation." >&2
fi

python src/plot_qweight_jump_metrics.py \
  "${METRICS_FILE}" \
  --output_dir "${OUT_DIR}"
