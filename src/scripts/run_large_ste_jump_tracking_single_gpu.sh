#!/usr/bin/env bash
# Run inside an interactive single-GPU Slurm allocation. This is a local
# mechanism diagnostic, not an exact continuation of the 4-GPU data/batch state.
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Run this script inside an interactive Slurm compute allocation, e.g.:" >&2
  echo "  salloc --partition=b200-batch --nodes=1 --gpus=1 --mem=64G --time=02:00:00" >&2
  echo "  srun --pty bash" >&2
  exit 1
fi

module load miniforge3
module load cuda
source /home/zhang_zhens_neu/miniforge3/etc/profile.d/conda.sh
conda activate qat

cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian

export HF_HOME=${HF_HOME:-/work/neu/p2026_0084_neu/dataset/.hf_cache}
export HF_HUB_CACHE=${HF_HUB_CACHE:-${HF_HOME}/hub}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-${HF_HOME}/datasets}
export TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}
export TOKENIZERS_PARALLELISM=false

MODEL_PRESET=${MODEL_PRESET:-llama-3-1b}
W_BITS=${W_BITS:-2}
A_BITS=${A_BITS:-2}
BASE_STEP=${BASE_STEP:-34000}
EXTRA_STEPS=${EXTRA_STEPS:-20}
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-1}
GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-1}
SAMPLES_PER_LAYER=${SAMPLES_PER_LAYER:-65536}
SOURCE_CHECKPOINT=${SOURCE_CHECKPOINT:-./exps/large-${MODEL_PRESET}-ste-w${W_BITS}a${A_BITS}/checkpoint-${BASE_STEP}}
OUT_DIR=${OUT_DIR:-./exps/large-${MODEL_PRESET}-ste-w${W_BITS}a${A_BITS}-jumps-from${BASE_STEP}-single-gpu-bs${PER_DEVICE_BATCH_SIZE}-ga${GRADIENT_ACCUMULATION_STEPS}}

echo "Single-GPU non-strict jump diagnostic"
echo "  checkpoint=${SOURCE_CHECKPOINT}"
echo "  batch=${PER_DEVICE_BATCH_SIZE}, accumulation=${GRADIENT_ACCUMULATION_STEPS}"
echo "  streaming cursor restore=False"

MODEL_PRESET="${MODEL_PRESET}" \
W_BITS="${W_BITS}" \
A_BITS="${A_BITS}" \
BASE_STEP="${BASE_STEP}" \
EXTRA_STEPS="${EXTRA_STEPS}" \
TRAINING_MAX_STEPS=${TRAINING_MAX_STEPS:-240000} \
NUM_GPUS=1 \
PER_DEVICE_BATCH_SIZE="${PER_DEVICE_BATCH_SIZE}" \
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS}" \
SAMPLES_PER_LAYER="${SAMPLES_PER_LAYER}" \
LOG_BY_LAYER=${LOG_BY_LAYER:-True} \
SOURCE_SAVE_STEPS=${SOURCE_SAVE_STEPS:-2000} \
RESUME_STREAMING_STATE=False \
SOURCE_CHECKPOINT="${SOURCE_CHECKPOINT}" \
OUT_DIR="${OUT_DIR}" \
CACHE_DIR="${HF_HOME}" \
REPORT_TO=${REPORT_TO:-none} \
bash src/scripts/large_ste_jump_tracking_resume_train.sh
