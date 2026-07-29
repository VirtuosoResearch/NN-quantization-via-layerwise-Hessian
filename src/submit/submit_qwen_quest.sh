#!/bin/bash
#SBATCH --job-name=quest-qwen-3-1.7b
#SBATCH --partition=b200-batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=4
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=%j-%x.out

set -euo pipefail

# Examples:
#   W=1.58 sbatch src/submit/submit_qwen_quest.sh
#   W=1 sbatch src/submit/submit_qwen_quest.sh
#   W=2 sbatch src/submit/submit_qwen_quest.sh
#   W=4 sbatch src/submit/submit_qwen_quest.sh
# Optional positional form:
#   submit_qwen_quest.sh CHECKPOINT_ROOT W

module load miniforge3
module load cuda

source /home/zhang_zhens_neu/miniforge3/etc/profile.d/conda.sh
conda activate qat

cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian

CHECKPOINT_ROOT=${1:-${CHECKPOINT_ROOT:-/scratch/zhang_zhens_neu/QAT/checkpoint}}
W=${2:-${W:-${W_BITS:-1}}}

# The large-QAT CLI uses the repository-wide w_bits=0 encoding for ternary
# weights. Keep the effective W1.58 value in the submit interface and run tag.
case "${W}" in
  0|1.58|1.585)
    W=1.58
    W_BITS=0
    RUN_TAG=w1.58a16
    ;;
  1|1.0)
    W=1
    W_BITS=1
    RUN_TAG=w1a16
    ;;
  2|2.0)
    W=2
    W_BITS=2
    RUN_TAG=w2a16
    ;;
  4|4.0)
    W=4
    W_BITS=4
    RUN_TAG=w4a16
    ;;
  *)
    echo "Unsupported W=${W}; this experiment only supports W1.58, W1, W2, and W4." >&2
    exit 2
    ;;
esac


OUT_DIR=${OUT_DIR:-"${CHECKPOINT_ROOT%/}/large-qwen-3-1.7b-quest-${RUN_TAG}"}
RUN_NAME=${RUN_NAME:-"large-qwen-3-1.7b-finewebedu-quest-${RUN_TAG}"}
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
MAX_STEPS=240000 \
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
QUEST_HADAMARD_BLOCK_SIZE=128 \
bash src/scripts/large_quest_finewebedu_train.sh
