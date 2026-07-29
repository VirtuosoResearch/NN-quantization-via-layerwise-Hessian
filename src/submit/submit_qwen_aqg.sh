#!/bin/bash
#SBATCH --job-name=aqg-qwen-3-1.7b
#SBATCH --partition=rtx-batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=4
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=%j-%x.out

set -euo pipefail

# Full Analytic Quantized Gradient (AQG) training.  Set MAX_STEPS explicitly
# for a separate short cost-and-stability trial.
# Examples:
#   W=1.58 sbatch src/submit/submit_qwen_aqg.sh
#   W=2 sbatch src/submit/submit_qwen_aqg.sh
#   W=1 MAX_STEPS=20 sbatch src/submit/submit_qwen_aqg.sh
# Optional positional form: submit_qwen_aqg.sh CHECKPOINT_ROOT W.

module load miniforge3
module load cuda

source /home/zhang_zhens_neu/miniforge3/etc/profile.d/conda.sh
conda activate qat

cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian

# AGENTS.md forbids executing project code on the login node.  Keep the unit
# tests here so they execute inside the allocated Slurm compute job.
python -m unittest src/test_aqg.py

CHECKPOINT_ROOT=${1:-${CHECKPOINT_ROOT:-/scratch/zhang_zhens_neu/QAT/checkpoint}}
W=${2:-${W:-${W_BITS:-1.58}}}

case "${W}" in
  0|1.58|1.585)
    W=1.58
    W_BITS=0
    WEIGHT_QUANTIZER=stretched_elastic
    ;;
  2|2.0)
    W=2
    W_BITS=2
    WEIGHT_QUANTIZER=stretched_elastic
    ;;
  1|1.0)
    W=1
    W_BITS=1
    WEIGHT_QUANTIZER=lsq
    ;;
  3|3.0|4|4.0)
    W_BITS=${W%%.*}
    W=${W_BITS}
    WEIGHT_QUANTIZER=lsq
    ;;
  *)
    echo "Unsupported W=${W}; expected 1.58, 1, 2, 3, or 4." >&2
    exit 2
    ;;
esac

MAX_STEPS=${MAX_STEPS:-240000}
QAT_BASELINE=${QAT_BASELINE:-aqg}
if [[ "${QAT_BASELINE}" != "aqg" && "${QAT_BASELINE}" != "ste" ]]; then
  echo "QAT_BASELINE must be aqg or ste for this training script." >&2
  exit 2
fi
AQG_SIGMA_STEP_RATIO=${AQG_SIGMA_STEP_RATIO:-0.25}
AQG_GAUSSIAN_TRUNCATION=${AQG_GAUSSIAN_TRUNCATION:-6.0}
AQG_ANALYTIC_SCALE_RESPONSE=${AQG_ANALYTIC_SCALE_RESPONSE:-True}
RUN_TAG="w${W}a16-sigma${AQG_SIGMA_STEP_RATIO}-scale${AQG_ANALYTIC_SCALE_RESPONSE}"

if [[ "${MAX_STEPS}" == "240000" ]]; then
  # Stable output path and exact optimizer/scheduler/data-cursor resume across
  # repeated 24-hour Slurm allocations for the full 20B-token run.
  SAVE_STEPS=${SAVE_STEPS:-2000}
  SAVE_TOTAL_LIMIT=${SAVE_TOTAL_LIMIT:-1000}
  AUTO_RESUME=${AUTO_RESUME:-True}
  SAVE_FINAL_MODEL=${SAVE_FINAL_MODEL:-True}
  SKIP_MEMORY_METRICS=${SKIP_MEMORY_METRICS:-True}
  REPORT_TO=${REPORT_TO:-wandb}
else
  # A short run must not create or resume from the full run's optimizer and
  # cosine-scheduler state because it has a different max_steps horizon.
  TRIAL_TAG=${TRIAL_TAG:-${SLURM_JOB_ID:-manual}}
  RUN_TAG="${RUN_TAG}-steps${MAX_STEPS}-${TRIAL_TAG}"
  SAVE_STEPS=${SAVE_STEPS:-1000000}
  SAVE_TOTAL_LIMIT=${SAVE_TOTAL_LIMIT:-1}
  AUTO_RESUME=${AUTO_RESUME:-False}
  SAVE_FINAL_MODEL=${SAVE_FINAL_MODEL:-False}
  SKIP_MEMORY_METRICS=${SKIP_MEMORY_METRICS:-False}
  REPORT_TO=${REPORT_TO:-none}
fi

OUT_DIR=${OUT_DIR:-"${CHECKPOINT_ROOT%/}/large-qwen-3-1.7b-${QAT_BASELINE}-${RUN_TAG}"}
RUN_NAME=${RUN_NAME:-"large-qwen-3-1.7b-finewebedu-${QAT_BASELINE}-${RUN_TAG}"}
mkdir -p "${CHECKPOINT_ROOT}"

export HF_HOME=/work/neu/p2026_0084_neu/dataset/.hf_cache
export HF_HUB_CACHE="${HF_HOME}/hub"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
export TOKENIZERS_PARALLELISM=false
mkdir -p "${HF_HUB_CACHE}" "${HF_DATASETS_CACHE}" "${TRANSFORMERS_CACHE}"

MODEL_PRESET=qwen-3-1.7b \
NUM_GPUS=4 \
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-7} \
GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-2} \
MODEL_MAX_LENGTH=${MODEL_MAX_LENGTH:-2048} \
MAX_STEPS="${MAX_STEPS}" \
TRAIN_TOKENS=20000000000 \
SAVE_STEPS="${SAVE_STEPS}" \
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT}" \
CHECKPOINT_ROOT="${CHECKPOINT_ROOT}" \
OUTPUT_ROOT="${CHECKPOINT_ROOT}" \
CACHE_DIR="${HF_HOME}" \
OUT_DIR="${OUT_DIR}" \
RUN_NAME="${RUN_NAME}" \
W_BITS="${W_BITS}" \
A_BITS=16 \
WEIGHT_QUANTIZER="${WEIGHT_QUANTIZER}" \
QAT_BASELINE="${QAT_BASELINE}" \
AQG_SIGMA_STEP_RATIO="${AQG_SIGMA_STEP_RATIO}" \
AQG_GAUSSIAN_TRUNCATION="${AQG_GAUSSIAN_TRUNCATION}" \
AQG_ANALYTIC_SCALE_RESPONSE="${AQG_ANALYTIC_SCALE_RESPONSE}" \
AUTO_RESUME="${AUTO_RESUME}" \
SAVE_FINAL_MODEL="${SAVE_FINAL_MODEL}" \
SKIP_MEMORY_METRICS="${SKIP_MEMORY_METRICS}" \
REPORT_TO="${REPORT_TO}" \
bash src/scripts/large_standard_finewebedu_train.sh
