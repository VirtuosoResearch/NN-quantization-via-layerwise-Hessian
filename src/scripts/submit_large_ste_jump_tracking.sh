#!/bin/bash
#SBATCH --job-name=qat-ste-jump-tracking
#SBATCH --partition=b200-batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=4
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "This is a Slurm submission script. Run it with:" >&2
  echo "  sbatch src/scripts/submit_large_ste_jump_tracking.sh" >&2
  echo "Do not run it with bash; #SBATCH resource requests would be ignored." >&2
  exit 1
fi

module load miniforge3
module load cuda
source /home/zhang_zhens_neu/miniforge3/etc/profile.d/conda.sh
conda activate qat

cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian

export HF_HOME=/work/neu/p2026_0084_neu/dataset/.hf_cache
export HF_HUB_CACHE="${HF_HOME}/hub"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
export TOKENIZERS_PARALLELISM=false

# Strict continuation: keep topology and batch configuration identical to the
# source run so model/optimizer/scheduler/RNG and streaming cursor all resume.
MODEL_PRESET=${MODEL_PRESET:-llama-3-1b}
W_BITS=${W_BITS:-2}
A_BITS=${A_BITS:-2}
BASE_STEP=${BASE_STEP:-34000}
OUT_DIR=${OUT_DIR:-./exps/large-${MODEL_PRESET}-ste-w${W_BITS}a${A_BITS}-jumps-from${BASE_STEP}-strict}

MODEL_PRESET="${MODEL_PRESET}" \
W_BITS="${W_BITS}" \
A_BITS="${A_BITS}" \
BASE_STEP="${BASE_STEP}" \
EXTRA_STEPS=${EXTRA_STEPS:-20} \
TRAINING_MAX_STEPS=${TRAINING_MAX_STEPS:-240000} \
NUM_GPUS=4 \
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-12} \
GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-2} \
SAMPLES_PER_LAYER=${SAMPLES_PER_LAYER:-65536} \
LOG_BY_LAYER=${LOG_BY_LAYER:-True} \
SOURCE_SAVE_STEPS=${SOURCE_SAVE_STEPS:-2000} \
RESUME_STREAMING_STATE=True \
OUT_DIR="${OUT_DIR}" \
CACHE_DIR="${HF_HOME}" \
bash src/scripts/large_ste_jump_tracking_resume_train.sh
