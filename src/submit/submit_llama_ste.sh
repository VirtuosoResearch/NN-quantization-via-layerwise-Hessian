#!/bin/bash
#SBATCH --job-name=ste-llama3-1b
#SBATCH --partition=rtx-batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=4
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=%j-%x.out

set -euo pipefail

# Weight interface examples:
#   W=1.58 sbatch src/submit/submit_llama_ste.sh
#   W=2    sbatch src/submit/submit_llama_ste.sh
# The optional positional form is: submit_llama_ste.sh CHECKPOINT_ROOT W.

module load miniforge3
module load cuda

source /home/zhang_zhens_neu/miniforge3/etc/profile.d/conda.sh
conda activate qat

cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian

CHECKPOINT_ROOT=${1:-${CHECKPOINT_ROOT:-/scratch/zhang_zhens_neu/QAT/checkpoint}}
W=${2:-${W:-${W_BITS:-1.58}}}

# The large-QAT CLI keeps bit width integer-valued.  Its historical W0 mode is
# the ternary StretchedElasticQuant specialization: three levels require
# log2(3) ~= 1.585 bits.  Keep that internal encoding out of the user-facing
# interface, and select StretchedElasticQuant explicitly for both W1.58/W2.
case "${W}" in
  0|1.58|1.585)
    W=1.58
    W_BITS=0
    WEIGHT_QUANTIZER=stretched_elastic
    # v3 fixes the W1.58 saturated scale gradient and keeps learned scales in
    # FP32.  Use a new directory so auto-resume cannot load a v2 optimizer.
    RUN_TAG=stretched-elastic-v3-w1.58a16
    ;;
  2|2.0)
    W=2
    W_BITS=2
    WEIGHT_QUANTIZER=stretched_elastic
    RUN_TAG=w2a16
    ;;
  1|3|4|16)
    W_BITS=${W}
    WEIGHT_QUANTIZER=lsq
    RUN_TAG=w${W}a16
    ;;
  *)
    echo "Unsupported W=${W}; expected 1.58, 2, 1, 3, 4, or 16." >&2
    exit 2
    ;;
esac

# Keep the established W1/W2/W4 directory convention. W1.58 retains an
# explicit tag because its user-facing bit width is encoded internally as W0.
OUT_DIR="${CHECKPOINT_ROOT%/}/large-llama-3-1b-ste-${RUN_TAG}"
RUN_NAME="large-llama-3-1b-finewebedu-ste-${RUN_TAG}"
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
WEIGHT_QUANTIZER="${WEIGHT_QUANTIZER}" \
bash src/scripts/large_standard_finewebedu_train.sh
