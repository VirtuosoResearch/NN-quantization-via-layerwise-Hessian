#!/bin/bash
#SBATCH --job-name=counterfactual-grid-phase
#SBATCH --partition=rtx-batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=4
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=%j-%x.out

# Isolated exploratory half-step grid-phase training.
#
# Explicit examples (run both mirror phases unless noted otherwise):
#   W=2 PHASE=minus sbatch src/submit/submit_llama_counterfactual_grid_phase.sh
#   W=2 PHASE=plus  sbatch src/submit/submit_llama_counterfactual_grid_phase.sh
#   W=4 PHASE=plus  sbatch src/submit/submit_llama_counterfactual_grid_phase.sh
#
# Positional form:
#   sbatch SCRIPT CHECKPOINT_ROOT W PHASE
#
# For current W4 {-8,...,7}, PHASE=plus produces the symmetric half-integer
# {-7.5,...,7.5} zero-boundary codebook.  For the other finite grids, plus and
# minus are mirror-asymmetric controls and should normally both be trained.

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Submit with sbatch or run inside an interactive Slurm allocation." >&2
  echo "Do not run training on the login node." >&2
  exit 1
fi
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  echo "Use one explicitly named counterfactual run per job; arrays are disabled." >&2
  exit 1
fi

module load miniforge3
module load cuda
source /home/zhang_zhens_neu/miniforge3/etc/profile.d/conda.sh
conda activate qat

cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian

CHECKPOINT_ROOT=${1:-${CHECKPOINT_ROOT:-/scratch/zhang_zhens_neu/QAT/checkpoint}}
W=${2:-${W:-}}
PHASE=${3:-${PHASE:-}}
if [[ -z "${W}" || -z "${PHASE}" ]]; then
  echo "W and PHASE are required; PHASE must be plus or minus." >&2
  exit 2
fi

case "${W}" in
  0|1.58|1.585)
    W=1.58
    W_BITS=0
    WEIGHT_QUANTIZER=stretched_elastic
    RUN_TAG=stretched-elastic-v2-w1.58a16
    ;;
  2|2.0)
    W=2
    W_BITS=2
    WEIGHT_QUANTIZER=stretched_elastic
    RUN_TAG=w2a16
    ;;
  1|3|4)
    W_BITS=${W}
    WEIGHT_QUANTIZER=lsq
    RUN_TAG=w${W}a16
    ;;
  *)
    echo "Unsupported W=${W}; expected 1, 1.58, 2, 3, or 4." >&2
    exit 2
    ;;
esac

case "${PHASE}" in
  minus|-0.5|-.5)
    COUNTERFACTUAL_GRID_PHASE=-0.5
    PHASE_TAG=minus-half-step
    ;;
  plus|+0.5|0.5|.5)
    COUNTERFACTUAL_GRID_PHASE=+0.5
    PHASE_TAG=plus-half-step
    ;;
  *)
    echo "Unsupported PHASE=${PHASE}; expected plus or minus." >&2
    exit 2
    ;;
esac

EXPERIMENT_ROOT="${CHECKPOINT_ROOT%/}/exploratory-counterfactual-grid-phase"
OUT_DIR="${EXPERIMENT_ROOT}/large-llama-3-1b-ste-${RUN_TAG}-${PHASE_TAG}"
RUN_NAME="exploratory-counterfactual-grid-phase-llama-3-1b-finewebedu-ste-${RUN_TAG}-${PHASE_TAG}"

export HF_HOME=/work/neu/p2026_0084_neu/dataset/.hf_cache
export HF_HUB_CACHE="${HF_HOME}/hub"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
export TOKENIZERS_PARALLELISM=false
mkdir -p "${HF_HUB_CACHE}" "${HF_DATASETS_CACHE}" "${TRANSFORMERS_CACHE}"

export COUNTERFACTUAL_GRID_PHASE
export COUNTERFACTUAL_EXPERIMENT_ACK=I_UNDERSTAND_THIS_IS_NOT_THE_PRODUCTION_QUANTIZER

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
PHASE_TAG="${PHASE_TAG}" \
bash src/scripts/large_counterfactual_grid_phase_finewebedu_train.sh
