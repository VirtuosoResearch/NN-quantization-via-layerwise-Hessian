#!/bin/bash
#SBATCH --job-name=qat-ste-llama3-1b
#SBATCH --partition=b200-batch
#SBATCH --cpus-per-task=16
#SBATCH --gpus=4
#SBATCH --mem=128G
#SBATCH --time=4:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail

module load miniforge3
module load cuda

conda activate qat

cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian

export HF_HOME=/work/neu/p2026_0084_neu/dataset/.hf_cache
export HF_HUB_CACHE="${HF_HOME}/hub"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
export TOKENIZERS_PARALLELISM=false
mkdir -p "${HF_HUB_CACHE}" "${HF_DATASETS_CACHE}" "${TRANSFORMERS_CACHE}"

MODEL_PRESET=llama-3-1b \
NUM_GPUS=4 \
GLOBAL_BATCH_SIZE=64 \
GRADIENT_ACCUMULATION_STEPS=16 \
MODEL_MAX_LENGTH=2048 \
MAX_STEPS=240000 \
TRAIN_TOKENS=20000000000 \
SAVE_STEPS=2000 \
SAVE_TOTAL_LIMIT=3 \
OUTPUT_ROOT=./exps \
CACHE_DIR="${HF_HOME}" \
W_BITS=2 \
bash src/scripts/large_standard_finewebedu_train.sh
