#!/bin/bash
#SBATCH --job-name=winq-qwen-ste30k
#SBATCH --partition=rtx-batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=4
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=%j-%x.out

set -euo pipefail

# Start one WinQ run from the selected Qwen3-1.7B STE checkpoint at step 30K.
# A deliberately distant training horizon is used; stop the job manually when
# the desired checkpoint has been written.
#
#   W=1 sbatch src/submit/submit_qwen_winq_from_ste30k.sh
#   W=2 sbatch src/submit/submit_qwen_winq_from_ste30k.sh

module load miniforge3
module load cuda

source /home/zhang_zhens_neu/miniforge3/etc/profile.d/conda.sh
conda activate qat

cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian

CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-/scratch/zhang_zhens_neu/QAT/checkpoint}
W=${W:?Set W=1 or W=2 when submitting this job.}

case "${W}" in
  1)
    W_BITS=1
    WEIGHT_QUANTIZER=lsq
    RUN_TAG=w1a16
    ;;
  2)
    W_BITS=2
    WEIGHT_QUANTIZER=stretched_elastic
    RUN_TAG=w2a16
    ;;
  *)
    echo "Unsupported W=${W}; expected W=1 or W=2." >&2
    exit 2
    ;;
esac

STE_CHECKPOINT_STEP=30000
STE_DIR="${CHECKPOINT_ROOT%/}/large-qwen-3-1.7b-ste-${RUN_TAG}"
STE_CHECKPOINT_PATH="${STE_DIR}/checkpoint-${STE_CHECKPOINT_STEP}"
OUT_DIR="${CHECKPOINT_ROOT%/}/large-qwen-3-1.7b-winq-no-noise-${RUN_TAG}-from-ste${STE_CHECKPOINT_STEP}"
RUN_NAME="large-qwen-3-1.7b-finewebedu-winq-no-noise-${RUN_TAG}-from-ste${STE_CHECKPOINT_STEP}"

if [[ ! -d "${STE_CHECKPOINT_PATH}" ]]; then
  echo "STE checkpoint not found: ${STE_CHECKPOINT_PATH}" >&2
  exit 1
fi
mkdir -p "${CHECKPOINT_ROOT}"

export HF_HOME=/work/neu/p2026_0084_neu/dataset/.hf_cache
export HF_HUB_CACHE="${HF_HOME}/hub"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
export TOKENIZERS_PARALLELISM=false
mkdir -p "${HF_HUB_CACHE}" "${HF_DATASETS_CACHE}" "${TRANSFORMERS_CACHE}"

MODEL_PRESET=qwen-3-1.7b \
NUM_GPUS=4 \
PER_DEVICE_BATCH_SIZE=7 \
GRADIENT_ACCUMULATION_STEPS=2 \
MODEL_MAX_LENGTH=2048 \
MAX_STEPS=1000000 \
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
bash /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian/src/scripts/large_winq_finewebedu_train.sh
