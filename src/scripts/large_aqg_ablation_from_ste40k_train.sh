#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

MODEL_PRESET=${MODEL_PRESET:-llama-3-1b}
CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-/scratch/zhang_zhens_neu/QAT/checkpoint}
STE_CHECKPOINT_STEP=${STE_CHECKPOINT_STEP:-40000}
MAX_STEPS=${MAX_STEPS:-240000}
W=${W:?Set W to 1 or 2.}
AQG_WEIGHT_BACKWARD=${AQG_WEIGHT_BACKWARD:?Set AQG_WEIGHT_BACKWARD to ste or aqg.}
AQG_SCALE_BACKWARD=${AQG_SCALE_BACKWARD:?Set AQG_SCALE_BACKWARD to ste or aqg.}
AQG_SIGMA_STEP_RATIO=${AQG_SIGMA_STEP_RATIO:-0.25}
EXPERIMENT_FAMILY=${EXPERIMENT_FAMILY:-backward-ablation}

case "${W}" in
  1|1.0)
    W=1
    W_BITS=1
    WEIGHT_QUANTIZER=lsq
    STE_RUN_NAME=large-llama-3-1b-ste-w1a16
    ;;
  2|2.0)
    W=2
    W_BITS=2
    WEIGHT_QUANTIZER=stretched_elastic
    STE_RUN_NAME=large-llama-3-1b-ste-w2a16
    ;;
  *)
    echo "Unsupported W=${W}; expected 1 or 2." >&2
    exit 2
    ;;
esac
case "${AQG_WEIGHT_BACKWARD}" in ste|aqg) ;; *)
  echo "AQG_WEIGHT_BACKWARD must be ste or aqg." >&2
  exit 2
esac
case "${AQG_SCALE_BACKWARD}" in ste|aqg) ;; *)
  echo "AQG_SCALE_BACKWARD must be ste or aqg." >&2
  exit 2
esac

STE_CHECKPOINT_PATH=${STE_CHECKPOINT_PATH:-"${CHECKPOINT_ROOT%/}/${STE_RUN_NAME}/checkpoint-${STE_CHECKPOINT_STEP}"}
if [[ ! -d "${STE_CHECKPOINT_PATH}" ]]; then
  echo "STE checkpoint not found: ${STE_CHECKPOINT_PATH}" >&2
  exit 1
fi

if [[ "${EXPERIMENT_FAMILY}" == "sigma-sweep" ]]; then
  RUN_TAG="aqg-sigma-sweep-w${W}a16-sigma${AQG_SIGMA_STEP_RATIO}-from-ste${STE_CHECKPOINT_STEP}"
else
  RUN_TAG="aqg-backward-ablation-w${W}a16-weight-${AQG_WEIGHT_BACKWARD}-scale-${AQG_SCALE_BACKWARD}-sigma${AQG_SIGMA_STEP_RATIO}-from-ste${STE_CHECKPOINT_STEP}"
fi
OUT_DIR=${OUT_DIR:-"${CHECKPOINT_ROOT%/}/large-llama-3-1b-${RUN_TAG}"}
RUN_NAME=${RUN_NAME:-"large-llama-3-1b-finewebedu-${RUN_TAG}"}

# An existing run must resume from its own latest checkpoint. The external STE
# checkpoint is used only for the first allocation of a new experiment.
RESUME_FROM_CHECKPOINT_PATH=${STE_CHECKPOINT_PATH}
for candidate in "${OUT_DIR%/}"/checkpoint-*; do
  if [[ -d "${candidate}" && -f "${candidate}/trainer_state.json" ]]; then
    RESUME_FROM_CHECKPOINT_PATH=
    break
  fi
done

QAT_BASELINE=aqg
if [[ "${AQG_WEIGHT_BACKWARD}" == ste && "${AQG_SCALE_BACKWARD}" == ste ]]; then
  QAT_BASELINE=ste
fi

MODEL_PRESET=${MODEL_PRESET} \
NUM_GPUS=${NUM_GPUS:-4} \
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-8} \
GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-2} \
MODEL_MAX_LENGTH=${MODEL_MAX_LENGTH:-2048} \
MAX_STEPS=${MAX_STEPS} \
TRAIN_TOKENS=${TRAIN_TOKENS:-20000000000} \
SAVE_STEPS=${SAVE_STEPS:-2000} \
SAVE_TOTAL_LIMIT=${SAVE_TOTAL_LIMIT:-1000} \
CHECKPOINT_ROOT=${CHECKPOINT_ROOT} \
OUTPUT_ROOT=${CHECKPOINT_ROOT} \
CACHE_DIR=${CACHE_DIR:-/work/neu/p2026_0084_neu/dataset/.hf_cache} \
OUT_DIR=${OUT_DIR} \
RUN_NAME=${RUN_NAME} \
W_BITS=${W_BITS} \
A_BITS=16 \
WEIGHT_QUANTIZER=${WEIGHT_QUANTIZER} \
QAT_BASELINE=${QAT_BASELINE} \
AQG_SIGMA_STEP_RATIO=${AQG_SIGMA_STEP_RATIO} \
AQG_GAUSSIAN_TRUNCATION=${AQG_GAUSSIAN_TRUNCATION:-6.0} \
AQG_WEIGHT_BACKWARD=${AQG_WEIGHT_BACKWARD} \
AQG_SCALE_BACKWARD=${AQG_SCALE_BACKWARD} \
RESUME_FROM_CHECKPOINT_PATH=${RESUME_FROM_CHECKPOINT_PATH} \
AUTO_RESUME=True \
SAVE_FINAL_MODEL=True \
SKIP_MEMORY_METRICS=True \
REPORT_TO=${REPORT_TO:-wandb} \
bash "${SCRIPT_DIR}/large_standard_finewebedu_train.sh"
