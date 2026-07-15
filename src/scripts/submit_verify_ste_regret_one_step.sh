#!/bin/bash
#SBATCH --job-name=verify-ste-regret-one-step-llama3-1b
#SBATCH --partition=b200-batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=1:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail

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
mkdir -p "${HF_HUB_CACHE}" "${HF_DATASETS_CACHE}" "${TRANSFORMERS_CACHE}"

# LEARNING_RATE is eta in the draft's synthetic vanilla update. Quantization
# parameters are held at their checkpoint values during this action.
EXPERIMENT_DIR=./exps/large-llama-3-1b-ste-w2 \
CHECKPOINT_STEPS=2000,10000,16000 \
MODEL_PRESET=llama-3-1b \
W_BITS=2 \
LEARNING_RATE=2e-5 \
BLOCK_SIZE=256 \
NUM_CALIB_BLOCKS=2 \
PATH_HESSIAN_CHECK_ENABLED=True \
PATH_HESSIAN_POINTS=5 \
DEVICE=cuda \
CACHE_DIR="${HF_HOME}" \
bash src/scripts/verify_ste_regret_one_step.sh
