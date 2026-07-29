#!/bin/bash
#SBATCH --job-name=winq-llama3-1b
#SBATCH --partition=rtx-batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=4
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=%j-%x.out

set -euo pipefail

# Examples:
#   W=1 STE_CHECKPOINT_STEP=20000 sbatch src/submit/submit_llama_winq.sh
#   W=2 STE_CHECKPOINT_STEP=20000 sbatch src/submit/submit_llama_winq.sh
#   W=4 STE_CHECKPOINT_STEP=20000 sbatch src/submit/submit_llama_winq.sh
#   STE_CHECKPOINT_PATH=/path/to/checkpoint-20000 sbatch src/submit/submit_llama_winq.sh
# Optional positional form:
#   submit_llama_winq.sh CHECKPOINT_ROOT W STE_CHECKPOINT_STEP

module load miniforge3
module load cuda

source /home/zhang_zhens_neu/miniforge3/etc/profile.d/conda.sh
conda activate qat

cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian

CHECKPOINT_ROOT=${1:-${CHECKPOINT_ROOT:-/scratch/zhang_zhens_neu/QAT/checkpoint}}
W=${2:-${W:-${W_BITS:-1}}}
STE_CHECKPOINT_STEP=${3:-${STE_CHECKPOINT_STEP:-2000}}
MAX_STEPS=${MAX_STEPS:-240000}

case "${W}" in
  1)
    W_BITS=1
    WEIGHT_QUANTIZER=lsq
    STE_RUN_NAME=large-llama-3-1b-ste-w1a16
    WINQ_RUN_TAG=w1a16
    ;;
  2|2.0)
    if [[ "${W}" == 2.0 ]]; then
      W=2
    fi
    W_BITS=${W}
    WEIGHT_QUANTIZER=stretched_elastic
    STE_RUN_NAME=large-llama-3-1b-ste-w2a16
    WINQ_RUN_TAG=w2a16
    ;;
  4|4.0)
    W=4
    W_BITS=4
    WEIGHT_QUANTIZER=lsq
    STE_RUN_NAME=large-llama-3-1b-ste-w4a16
    WINQ_RUN_TAG=w4a16
    ;;
  *)
    echo "Unsupported W=${W}; this experiment only supports W1, W2, and W4." >&2
    exit 2
    ;;
esac

STE_DIR=${STE_DIR:-"${CHECKPOINT_ROOT%/}/${STE_RUN_NAME}"}
STE_CHECKPOINT_PATH=${STE_CHECKPOINT_PATH:-"${STE_DIR%/}/checkpoint-${STE_CHECKPOINT_STEP}"}
OUT_DIR=${OUT_DIR:-"${CHECKPOINT_ROOT%/}/large-llama-3-1b-winq-no-noise-${WINQ_RUN_TAG}-from-ste${STE_CHECKPOINT_STEP}"}
RUN_NAME=${RUN_NAME:-"large-llama-3-1b-finewebedu-winq-no-noise-${WINQ_RUN_TAG}-from-ste${STE_CHECKPOINT_STEP}"}

if [[ ! -d "${STE_CHECKPOINT_PATH}" ]]; then
  echo "STE checkpoint not found: ${STE_CHECKPOINT_PATH}" >&2
  echo "Set STE_CHECKPOINT_PATH explicitly if the STE run uses a different directory name." >&2
  exit 1
fi
mkdir -p "${CHECKPOINT_ROOT}"

export HF_HOME=/work/neu/p2026_0084_neu/dataset/.hf_cache
export HF_HUB_CACHE="${HF_HOME}/hub"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
export TOKENIZERS_PARALLELISM=false
mkdir -p "${HF_HUB_CACHE}" "${HF_DATASETS_CACHE}" "${TRANSFORMERS_CACHE}"

MODEL_PRESET=llama-3-1b \
NUM_GPUS=4 \
PER_DEVICE_BATCH_SIZE=8 \
GRADIENT_ACCUMULATION_STEPS=2 \
MODEL_MAX_LENGTH=2048 \
MAX_STEPS="${MAX_STEPS}" \
TRAIN_TOKENS=20000000000 \
SAVE_STEPS=2000 \
SAVE_TOTAL_LIMIT=1000 \
WINQ_REINIT_CHECKPOINT_COUNT=10 \
WINQ_REINIT_STEPS=1000000000 \
WINQ_NOISE_SIGMA=0.0 \
WINQ_CLIP_NOISE_SIGMA=0.0 \
WINQ_NOISE_LOCATION=none \
CHECKPOINT_ROOT="${CHECKPOINT_ROOT}" \
OUTPUT_ROOT="${CHECKPOINT_ROOT}" \
CACHE_DIR="${HF_HOME}" \
OUT_DIR="${OUT_DIR}" \
RUN_NAME="${RUN_NAME}" \
W_BITS="${W_BITS}" \
A_BITS=16 \
WEIGHT_QUANTIZER="${WEIGHT_QUANTIZER}" \
STE_CHECKPOINT_STEP="${STE_CHECKPOINT_STEP}" \
STE_CHECKPOINT_PATH="${STE_CHECKPOINT_PATH}" \
bash src/scripts/large_winq_finewebedu_train.sh
