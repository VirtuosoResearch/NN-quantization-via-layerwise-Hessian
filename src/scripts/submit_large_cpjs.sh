#!/bin/bash
#SBATCH --job-name=qat-cpjs-llama3-1b
#SBATCH --partition=b200-batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=4
#SBATCH --mem=128G
#SBATCH --time=4:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail

module load miniforge3
module load cuda

source /home/zhang_zhens_neu/miniforge3/etc/profile.d/conda.sh
conda activate qat

cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian

CHECKPOINT_ROOT=${1:-${CHECKPOINT_ROOT:-/scratch/zhang_zhens_neu/QAT/checkpoint}}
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
W_BITS=2 \
A_BITS=16 \
CPJS_GRANULARITY=layer \
CPJS_GAMMA=1.0 \
CPJS_EPS=1e-8 \
bash src/scripts/large_cpjs_finewebedu_train.sh
