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
A_BITS=${A_BITS:-${W_BITS}}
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
QAT_BASELINE=${QAT_BASELINE:-ste}
RESUME_FROM_CHECKPOINT_PATH=${RESUME_FROM_CHECKPOINT_PATH:-}
REPORT_TO=${REPORT_TO:-wandb}
AUTO_RESUME=${AUTO_RESUME:-True}
SAVE_FINAL_MODEL=${SAVE_FINAL_MODEL:-True}
SKIP_MEMORY_METRICS=${SKIP_MEMORY_METRICS:-True}
# Multiple single-node jobs can share a compute node.  Derive a stable port
# from the Slurm job id instead of letting every torchrun bind to 29500.
MASTER_PORT=${MASTER_PORT:-$((20000 + ${SLURM_JOB_ID:-0} % 20000))}

AQG_SIGMA_STEP_RATIO=${AQG_SIGMA_STEP_RATIO:-0.25}
AQG_GAUSSIAN_TRUNCATION=${AQG_GAUSSIAN_TRUNCATION:-6.0}
AQG_ANALYTIC_SCALE_RESPONSE=${AQG_ANALYTIC_SCALE_RESPONSE:-True}
AQG_WEIGHT_BACKWARD=${AQG_WEIGHT_BACKWARD:-}
AQG_SCALE_BACKWARD=${AQG_SCALE_BACKWARD:-}

JACQUANT_GROUP_SIZE=${JACQUANT_GROUP_SIZE:-128}
JACQUANT_UPDATE_INTERVAL=${JACQUANT_UPDATE_INTERVAL:-100}
JACQUANT_PROBE_SIGMA=${JACQUANT_PROBE_SIGMA:-1e-3}
JACQUANT_BETA=${JACQUANT_BETA:-0.9}
JACQUANT_EPS=${JACQUANT_EPS:-1e-8}

QTRUST_SAMPLES_PER_LAYER=${QTRUST_SAMPLES_PER_LAYER:-8192}
QTRUST_CALIBRATION_STEPS=${QTRUST_CALIBRATION_STEPS:-100}
QTRUST_TOLERANCE=${QTRUST_TOLERANCE:-2.0}
QTRUST_EMA_DECAY=${QTRUST_EMA_DECAY:-0.95}
QTRUST_BACKTRACK_FACTOR=${QTRUST_BACKTRACK_FACTOR:-0.5}
QTRUST_MAX_BACKTRACKS=${QTRUST_MAX_BACKTRACKS:-7}
QTRUST_STOP_AFTER_STEPS=${QTRUST_STOP_AFTER_STEPS:-0}

if [[ "${DATASET_NAME}" == "${FINEWEB_EDU_LOCAL_DIR}" ]]; then
  require_local_fineweb_edu "${DATASET_NAME}" "${DATASET_CONFIG_NAME}"
fi

EFFECTIVE_BATCH_SIZE=$((PER_DEVICE_BATCH_SIZE * NUM_GPUS * GRADIENT_ACCUMULATION_STEPS))

OUT_DIR=${OUT_DIR:-"${OUTPUT_ROOT%/}/large-${MODEL_PRESET}-ste-w${W_BITS}a${A_BITS}"}
FINAL_DIR="${OUT_DIR}/final"
RUN_NAME=${RUN_NAME:-"large-${MODEL_PRESET}-finewebedu-ste-w${W_BITS}a${A_BITS}-bs${EFFECTIVE_BATCH_SIZE}"}

echo "Training ${QAT_BASELINE} ${MODEL_PRESET} ${WEIGHT_QUANTIZER} W${W_BITS}A${A_BITS}: per_device_batch=${PER_DEVICE_BATCH_SIZE}, num_gpus=${NUM_GPUS}, gradient_accumulation=${GRADIENT_ACCUMULATION_STEPS}, effective_batch=${EFFECTIVE_BATCH_SIZE}"
echo "Output directory: ${OUT_DIR}"
echo "Dataset: ${DATASET_NAME} (${DATASET_CONFIG_NAME})"
echo "QAT baseline: ${QAT_BASELINE}"
if [[ "${QAT_BASELINE}" == "aqg" ]]; then
  echo "AQG backward: weight=${AQG_WEIGHT_BACKWARD:-aqg}, scale=${AQG_SCALE_BACKWARD:-legacy}, sigma_step_ratio=${AQG_SIGMA_STEP_RATIO}"
fi

extra_args=()
if [[ -n "${RESUME_FROM_CHECKPOINT_PATH}" ]]; then
  extra_args+=(--resume_from_checkpoint_path "${RESUME_FROM_CHECKPOINT_PATH}")
fi
if [[ -n "${AQG_WEIGHT_BACKWARD}" ]]; then
  extra_args+=(--aqg_weight_backward "${AQG_WEIGHT_BACKWARD}")
fi
if [[ -n "${AQG_SCALE_BACKWARD}" ]]; then
  extra_args+=(--aqg_scale_backward "${AQG_SCALE_BACKWARD}")
fi

torchrun --nnodes=1 --nproc_per_node="${NUM_GPUS}" \
  --master_port="${MASTER_PORT}" src/large_main.py \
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
  --report_to "${REPORT_TO}" \
  --wandb_project NN-quantization-large \
  --run_name "${RUN_NAME}" \
  --save_strategy steps \
  --save_steps "${SAVE_STEPS}" \
  --save_total_limit "${SAVE_TOTAL_LIMIT}" \
  --auto_resume "${AUTO_RESUME}" \
  --save_final_model "${SAVE_FINAL_MODEL}" \
  --skip_memory_metrics "${SKIP_MEMORY_METRICS}" \
  --tf32 False \
  --gradient_checkpointing False \
  --share_embedding True \
  --w_bits "${W_BITS}" \
  --weight_quantizer "${WEIGHT_QUANTIZER}" \
  --a_bits "${A_BITS}" \
  --qat_baseline "${QAT_BASELINE}" \
  --aqg_sigma_step_ratio "${AQG_SIGMA_STEP_RATIO}" \
  --aqg_gaussian_truncation "${AQG_GAUSSIAN_TRUNCATION}" \
  --aqg_analytic_scale_response "${AQG_ANALYTIC_SCALE_RESPONSE}" \
  --jacquant_group_size "${JACQUANT_GROUP_SIZE}" \
  --jacquant_update_interval "${JACQUANT_UPDATE_INTERVAL}" \
  --jacquant_probe_sigma "${JACQUANT_PROBE_SIGMA}" \
  --jacquant_beta "${JACQUANT_BETA}" \
  --jacquant_eps "${JACQUANT_EPS}" \
  --qtrust_samples_per_layer "${QTRUST_SAMPLES_PER_LAYER}" \
  --qtrust_calibration_steps "${QTRUST_CALIBRATION_STEPS}" \
  --qtrust_tolerance "${QTRUST_TOLERANCE}" \
  --qtrust_ema_decay "${QTRUST_EMA_DECAY}" \
  --qtrust_backtrack_factor "${QTRUST_BACKTRACK_FACTOR}" \
  --qtrust_max_backtracks "${QTRUST_MAX_BACKTRACKS}" \
  --qtrust_stop_after_steps "${QTRUST_STOP_AFTER_STEPS}" \
  "${extra_args[@]}"
