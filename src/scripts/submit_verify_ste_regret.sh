#!/bin/bash
#SBATCH --job-name=verify-ste-regret-llama3-1b
#SBATCH --partition=b200-batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=2:00:00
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

# Only one GPU is used (see src/scripts/verify_ste_regret.sh); the analysis
# runs fp64, single-process, over a handful of modules/coordinates, not a
# full training loop.
EXPERIMENT_DIR=./exps/large-llama-3-1b-ste-w2 \
CHECKPOINT_STEPS=2000,10000,18000 \
MODEL_PRESET=llama-3-1b \
W_BITS=2 \
NUM_PER_DECILE=20 \
NUM_DECILES=10 \
BLOCK_SIZE=256 \
NUM_CALIB_BLOCKS=2 \
CROSS_CHECK_PROBES=10 \
DEVICE=cuda \
SEED=0 \
CACHE_DIR="${HF_HOME}" \
bash src/scripts/verify_ste_regret.sh
