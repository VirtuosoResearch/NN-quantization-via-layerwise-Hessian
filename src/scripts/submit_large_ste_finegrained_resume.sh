#!/bin/bash
#SBATCH --job-name=qat-ste-finegrained-resume-llama3-1b
#SBATCH --partition=b200-batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=4
#SBATCH --mem=128G
#SBATCH --time=1:00:00
#SBATCH --output=%j-%x.out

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

# Resumes exps/large-llama-3-1b-ste-w2/checkpoint-${BASE_STEP} for
# ${EXTRA_STEPS} more steps, saving a model-only checkpoint every
# ${SAVE_STEPS} steps into a new exps/large-llama-3-1b-ste-w2-finegrained-from${BASE_STEP}/
# directory for the auxiliary checkpoint-displacement diagnostic. This is
# not required by the revised draft's primary vanilla one-step test.
MODEL_PRESET=llama-3-1b \
W_BITS=2 \
BASE_STEP=16000 \
EXTRA_STEPS=100 \
SAVE_STEPS=10 \
SAVE_TOTAL_LIMIT=50 \
NUM_GPUS=4 \
PER_DEVICE_BATCH_SIZE=12 \
GRADIENT_ACCUMULATION_STEPS=2 \
CACHE_DIR="${HF_HOME}" \
bash src/scripts/large_ste_finegrained_resume_train.sh

echo "Fine-grained checkpoints written under ./exps/large-llama-3-1b-ste-w2-finegrained-from16000/"
echo "Optional: run the checkpoint-displacement diagnostic over the new checkpoints:"
echo "  EXPERIMENT_DIR=./exps/large-llama-3-1b-ste-w2-finegrained-from16000 \\"
echo "  CHECKPOINT_STEPS=16000,16010,16020,16030,16040,16050,16060,16070,16080,16090,16100 \\"
echo "  sbatch src/scripts/submit_verify_ste_regret_layerwise.sh"
echo "For the revised draft's primary test, use: sbatch src/scripts/submit_verify_ste_regret_one_step.sh"
