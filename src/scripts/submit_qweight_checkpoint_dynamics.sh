#!/bin/bash
#SBATCH --job-name=qweight-ckpt-dynamics
#SBATCH --partition=b200-batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out

# Post-hoc CPU analysis only: no model forward/backward and no training.
set -euo pipefail

module load miniforge3
source /home/zhang_zhens_neu/miniforge3/etc/profile.d/conda.sh
conda activate qat

cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian

EXPERIMENT_DIR=${EXPERIMENT_DIR:-./exps/large-llama-3-1b-ste-w2}
LAST_N_PAIRS=${LAST_N_PAIRS:-100}
OUTPUT_DIR=${OUTPUT_DIR:-${EXPERIMENT_DIR%/}/qweight_checkpoint_dynamics}

python src/analyze_qweight_checkpoint_dynamics.py \
  --experiment_dir "${EXPERIMENT_DIR}" \
  --last_n_pairs "${LAST_N_PAIRS}" \
  --device cpu \
  --output_dir "${OUTPUT_DIR}" \
  --plot
