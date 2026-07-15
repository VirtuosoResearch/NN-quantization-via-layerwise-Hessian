#!/bin/bash
#SBATCH --job-name=verify-ste-regret-layerwise-llama3-1b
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

# Only one GPU is used (see src/scripts/verify_ste_regret_layerwise.sh); this
# is the auxiliary aggregate checkpoint-displacement diagnostic (Delta q =
# q(checkpoint B) - q(checkpoint A) per checkpoint pair), cheaper per-module
# than the single-coordinate test since there is no per-coordinate sampling
# loop. It is not the revised draft's literal vanilla one-step test; see
# submit_verify_ste_regret_one_step.sh for that.
EXPERIMENT_DIR=./exps/large-llama-3-1b-ste-w2 \
CHECKPOINT_STEPS=2000,10000,18000 \
MODEL_PRESET=llama-3-1b \
W_BITS=2 \
BLOCK_SIZE=256 \
NUM_CALIB_BLOCKS=2 \
HVP_CROSS_CHECK_ENABLED=True \
PATH_HESSIAN_POINTS=5 \
DEVICE=cuda \
CACHE_DIR="${HF_HOME}" \
bash src/scripts/verify_ste_regret_layerwise.sh
