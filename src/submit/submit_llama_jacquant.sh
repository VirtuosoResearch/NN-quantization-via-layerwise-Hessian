#!/bin/bash
#SBATCH --job-name=jacquant-llama3-1b
#SBATCH --partition=rtx-batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=4
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=%j-%x.out

set -euo pipefail

# JacQuant-Base/Probe training. Examples:
#   W=1.58 sbatch src/submit/submit_llama_jacquant.sh
#   W=2 sbatch src/submit/submit_llama_jacquant.sh
#   W=1 MAX_STEPS=20 sbatch src/submit/submit_llama_jacquant.sh
# Optional positional form: submit_llama_jacquant.sh CHECKPOINT_ROOT W.

module load miniforge3
module load cuda

source /home/zhang_zhens_neu/miniforge3/etc/profile.d/conda.sh
conda activate qat

cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian

# Run the focused tests inside the allocated compute job, never on the login
# node. A failed check prevents a long training run from starting.
python src/test_jacquant.py

CHECKPOINT_ROOT=${1:-${CHECKPOINT_ROOT:-/scratch/zhang_zhens_neu/QAT/checkpoint}}
W=${2:-${W:-${W_BITS:-1.58}}}

case "${W}" in
  0|1.58|1.585)
    W=1.58
    W_BITS=0
    WEIGHT_QUANTIZER=stretched_elastic
    BASE_RUN_TAG=stretched-elastic-v3-w1.58a16
    ;;
  2|2.0)
    W=2
    W_BITS=2
    WEIGHT_QUANTIZER=stretched_elastic
    BASE_RUN_TAG=w2a16
    ;;
  1|1.0)
    W=1
    W_BITS=1
    WEIGHT_QUANTIZER=lsq
    BASE_RUN_TAG=w1a16
    ;;
  3|3.0|4|4.0)
    W_BITS=${W%%.*}
    W=${W_BITS}
    WEIGHT_QUANTIZER=lsq
    BASE_RUN_TAG=w${W}a16
    ;;
  *)
    echo "Unsupported W=${W}; expected 1, 1.58, 2, 3, or 4." >&2
    exit 2
    ;;
esac

MAX_STEPS=${MAX_STEPS:-240000}
JACQUANT_GROUP_SIZE=${JACQUANT_GROUP_SIZE:-128}
JACQUANT_UPDATE_INTERVAL=${JACQUANT_UPDATE_INTERVAL:-100}
JACQUANT_PROBE_SIGMA=${JACQUANT_PROBE_SIGMA:-1e-3}
JACQUANT_BETA=${JACQUANT_BETA:-0.9}
JACQUANT_EPS=${JACQUANT_EPS:-1e-8}
RUN_TAG="${BASE_RUN_TAG}-g${JACQUANT_GROUP_SIZE}-uf${JACQUANT_UPDATE_INTERVAL}-sigma${JACQUANT_PROBE_SIGMA}-beta${JACQUANT_BETA}"

if [[ "${MAX_STEPS}" == "240000" ]]; then
  SAVE_STEPS=${SAVE_STEPS:-2000}
  SAVE_TOTAL_LIMIT=${SAVE_TOTAL_LIMIT:-1000}
  AUTO_RESUME=${AUTO_RESUME:-True}
  SAVE_FINAL_MODEL=${SAVE_FINAL_MODEL:-True}
  SKIP_MEMORY_METRICS=${SKIP_MEMORY_METRICS:-True}
  REPORT_TO=${REPORT_TO:-wandb}
else
  # Keep short trials isolated from the full-run optimizer and scheduler state.
  TRIAL_TAG=${TRIAL_TAG:-${SLURM_JOB_ID:-manual}}
  RUN_TAG="${RUN_TAG}-steps${MAX_STEPS}-${TRIAL_TAG}"
  SAVE_STEPS=${SAVE_STEPS:-1000000}
  SAVE_TOTAL_LIMIT=${SAVE_TOTAL_LIMIT:-1}
  AUTO_RESUME=${AUTO_RESUME:-False}
  SAVE_FINAL_MODEL=${SAVE_FINAL_MODEL:-False}
  SKIP_MEMORY_METRICS=${SKIP_MEMORY_METRICS:-False}
  REPORT_TO=${REPORT_TO:-none}
fi

OUT_DIR=${OUT_DIR:-"${CHECKPOINT_ROOT%/}/large-llama-3-1b-jacquant-base-probe-${RUN_TAG}"}
RUN_NAME=${RUN_NAME:-"large-llama-3-1b-finewebedu-jacquant-base-probe-${RUN_TAG}"}
mkdir -p "${CHECKPOINT_ROOT}"

export HF_HOME=/work/neu/p2026_0084_neu/dataset/.hf_cache
export HF_HUB_CACHE="${HF_HOME}/hub"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
export TOKENIZERS_PARALLELISM=false
mkdir -p "${HF_HUB_CACHE}" "${HF_DATASETS_CACHE}" "${TRANSFORMERS_CACHE}"

MODEL_PRESET=llama-3-1b \
NUM_GPUS=4 \
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-8} \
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
QAT_BASELINE=jacquant \
JACQUANT_GROUP_SIZE="${JACQUANT_GROUP_SIZE}" \
JACQUANT_UPDATE_INTERVAL="${JACQUANT_UPDATE_INTERVAL}" \
JACQUANT_PROBE_SIGMA="${JACQUANT_PROBE_SIGMA}" \
JACQUANT_BETA="${JACQUANT_BETA}" \
JACQUANT_EPS="${JACQUANT_EPS}" \
AUTO_RESUME="${AUTO_RESUME}" \
SAVE_FINAL_MODEL="${SAVE_FINAL_MODEL}" \
SKIP_MEMORY_METRICS="${SKIP_MEMORY_METRICS}" \
REPORT_TO="${REPORT_TO}" \
bash src/scripts/large_standard_finewebedu_train.sh
