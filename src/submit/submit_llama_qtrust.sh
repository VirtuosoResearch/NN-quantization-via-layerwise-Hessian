#!/bin/bash
#SBATCH --job-name=qtrust-llama3-1b
#SBATCH --partition=rtx-batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=4
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=%j-%x.out

set -euo pipefail

# First controlled training experiment for the quantized-weight trust region.
# By default it branches from the matching STE checkpoint-32000, preserves the
# original 240000-step cosine-scheduler horizon, and stops cleanly after 8000
# additional optimizer steps.  Examples:
#
#   W=1 sbatch src/submit/submit_llama_qtrust.sh
#   W=1.58 QTRUST_TOLERANCE=2 sbatch src/submit/submit_llama_qtrust.sh
#   W=2 START_STEP=40000 QTRUST_STOP_AFTER_STEPS=4000 sbatch src/submit/submit_llama_qtrust.sh
#   W=4 START_STEP=20000 SOURCE_CHECKPOINT=/path/to/checkpoint-20000 sbatch ...
#
# Set SOURCE_CHECKPOINT=none to train from the pretrained model instead of
# branching from STE.  Re-submitting an existing qtrust output automatically
# resumes its latest checkpoint rather than restarting from the STE source.

module load miniforge3
module load cuda

source /home/zhang_zhens_neu/miniforge3/etc/profile.d/conda.sh
conda activate qat

cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian

CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-/scratch/zhang_zhens_neu/QAT/checkpoint}
W=${W:-${W_BITS:-1}}
START_STEP=${START_STEP:-32000}
# Keep this equal to the original STE training horizon. Use
# QTRUST_STOP_AFTER_STEPS to shorten the branch experiment without changing
# the learning-rate schedule constructed by Trainer.
MAX_STEPS=${MAX_STEPS:-240000}
QTRUST_STOP_AFTER_STEPS=${QTRUST_STOP_AFTER_STEPS:-8000}
QTRUST_SAMPLES_PER_LAYER=${QTRUST_SAMPLES_PER_LAYER:-8192}
QTRUST_CALIBRATION_STEPS=${QTRUST_CALIBRATION_STEPS:-100}
QTRUST_TOLERANCE=${QTRUST_TOLERANCE:-2.0}
QTRUST_EMA_DECAY=${QTRUST_EMA_DECAY:-0.95}
QTRUST_BACKTRACK_FACTOR=${QTRUST_BACKTRACK_FACTOR:-0.5}
QTRUST_MAX_BACKTRACKS=${QTRUST_MAX_BACKTRACKS:-7}

case "${W}" in
  0|1.58|1.585)
    W=1.58
    W_BITS=0
    WEIGHT_QUANTIZER=stretched_elastic
    RUN_TAG=stretched-elastic-v3-w1.58a16
    STE_EXPERIMENT=large-llama-3-1b-ste-stretched-elastic-v3-w1.58a16
    ;;
  2|2.0)
    W=2
    W_BITS=2
    WEIGHT_QUANTIZER=stretched_elastic
    RUN_TAG=w2a16
    STE_EXPERIMENT=large-llama-3-1b-ste-w2a16
    ;;
  1|3|4|16)
    W_BITS=${W}
    WEIGHT_QUANTIZER=lsq
    RUN_TAG=w${W}a16
    STE_EXPERIMENT=large-llama-3-1b-ste-w${W}a16
    ;;
  *)
    echo "Unsupported W=${W}; expected 1, 1.58, 2, 3, 4, or 16." >&2
    exit 2
    ;;
esac

tau_label=${QTRUST_TOLERANCE//./p}
OUT_DIR=${OUT_DIR:-"${CHECKPOINT_ROOT%/}/large-llama-3-1b-qtrust-${RUN_TAG}-from-ste${START_STEP}-tau${tau_label}"}
RUN_NAME=${RUN_NAME:-"large-llama-3-1b-finewebedu-qtrust-${RUN_TAG}-from-ste${START_STEP}-tau${tau_label}"}

requested_source=${SOURCE_CHECKPOINT:-"${CHECKPOINT_ROOT%/}/${STE_EXPERIMENT}/checkpoint-${START_STEP}"}
resume_source=""
if compgen -G "${OUT_DIR%/}/checkpoint-*" >/dev/null; then
  echo "Existing qtrust checkpoints found under ${OUT_DIR}; auto-resume will use the latest one."
elif [[ "${requested_source}" != "none" ]]; then
  if [[ ! -d "${requested_source}" ]]; then
    echo "Missing SOURCE_CHECKPOINT=${requested_source}" >&2
    exit 1
  fi
  resume_source=${requested_source}
  echo "Branching qtrust training from ${resume_source}"
else
  echo "SOURCE_CHECKPOINT=none; starting qtrust from the pretrained model."
fi

export HF_HOME=/work/neu/p2026_0084_neu/dataset/.hf_cache
export HF_HUB_CACHE="${HF_HOME}/hub"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
export TOKENIZERS_PARALLELISM=false
mkdir -p "${HF_HUB_CACHE}" "${HF_DATASETS_CACHE}" "${TRANSFORMERS_CACHE}"

echo "Quantized-weight trust-region training"
echo "  W=${W}, quantizer=${WEIGHT_QUANTIZER}"
echo "  output_dir=${OUT_DIR}"
echo "  max_steps=${MAX_STEPS}"
echo "  stop_after_qtrust_steps=${QTRUST_STOP_AFTER_STEPS}"
echo "  calibration_steps=${QTRUST_CALIBRATION_STEPS}"
echo "  tolerance=${QTRUST_TOLERANCE}"
echo "  samples_per_layer=${QTRUST_SAMPLES_PER_LAYER}"
echo "  backtracking=${QTRUST_BACKTRACK_FACTOR}/${QTRUST_MAX_BACKTRACKS}"

MODEL_PRESET=llama-3-1b \
NUM_GPUS=4 \
PER_DEVICE_BATCH_SIZE=8 \
GRADIENT_ACCUMULATION_STEPS=2 \
MODEL_MAX_LENGTH=2048 \
MAX_STEPS="${MAX_STEPS}" \
TRAIN_TOKENS=20000000000 \
SAVE_STEPS=2000 \
SAVE_TOTAL_LIMIT=1000 \
CHECKPOINT_ROOT="${CHECKPOINT_ROOT}" \
OUTPUT_ROOT="${CHECKPOINT_ROOT}" \
CACHE_DIR="${HF_HOME}" \
OUT_DIR="${OUT_DIR}" \
RUN_NAME="${RUN_NAME}" \
W_BITS="${W_BITS}" \
A_BITS=16 \
WEIGHT_QUANTIZER="${WEIGHT_QUANTIZER}" \
QAT_BASELINE=qtrust \
RESUME_FROM_CHECKPOINT_PATH="${resume_source}" \
QTRUST_SAMPLES_PER_LAYER="${QTRUST_SAMPLES_PER_LAYER}" \
QTRUST_CALIBRATION_STEPS="${QTRUST_CALIBRATION_STEPS}" \
QTRUST_TOLERANCE="${QTRUST_TOLERANCE}" \
QTRUST_EMA_DECAY="${QTRUST_EMA_DECAY}" \
QTRUST_BACKTRACK_FACTOR="${QTRUST_BACKTRACK_FACTOR}" \
QTRUST_MAX_BACKTRACKS="${QTRUST_MAX_BACKTRACKS}" \
QTRUST_STOP_AFTER_STEPS="${QTRUST_STOP_AFTER_STEPS}" \
bash src/scripts/large_standard_finewebedu_train.sh
