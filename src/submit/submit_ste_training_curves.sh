#!/bin/bash
#SBATCH --job-name=plot-ste-curves
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=%x-%j.out

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Submit with sbatch; do not run this script on the login node." >&2
  exit 1
fi

module load miniforge3
source /home/zhang_zhens_neu/miniforge3/etc/profile.d/conda.sh
conda activate qat

cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian

CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-/scratch/zhang_zhens_neu/QAT/checkpoint}
OUTPUT_DIR=${OUTPUT_DIR:-./results/ste_training_curves}
SMOOTHING_WINDOW=${SMOOTHING_WINDOW:-200}
SUMMARY_INTERVAL=${SUMMARY_INTERVAL:-2000}

python src/plot_ste_training_curves.py \
  --checkpoint_root "${CHECKPOINT_ROOT}" \
  --output_dir "${OUTPUT_DIR}" \
  --smoothing_window "${SMOOTHING_WINDOW}" \
  --summary_interval "${SUMMARY_INTERVAL}"
