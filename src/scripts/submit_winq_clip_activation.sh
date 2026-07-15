#!/bin/bash
#SBATCH --job-name=winq-clip-activation
#SBATCH --partition=b200-batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out

# Post-hoc CPU checkpoint analysis only. No model forward/backward or training.
set -euo pipefail

module load miniforge3
source /home/zhang_zhens_neu/miniforge3/etc/profile.d/conda.sh
conda activate qat

cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian

EXPERIMENT_DIR=${EXPERIMENT_DIR:-./exps/large-llama-3-1b-ste-w2a2}
REINIT_ALPHA=${REINIT_ALPHA:-0.2}
OUTPUT_DIR=${OUTPUT_DIR:-${EXPERIMENT_DIR%/}/winq_clip_activation_alpha_${REINIT_ALPHA}}

python src/analyze_winq_clip_activation.py \
  --experiment_dir "${EXPERIMENT_DIR}" \
  --reinit_alpha "${REINIT_ALPHA}" \
  --device cpu \
  --output_dir "${OUTPUT_DIR}" \
  --plot
