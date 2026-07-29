#!/bin/bash
#SBATCH --job-name=aqg-sigma-sweep
#SBATCH --partition=rtx-batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=4
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --array=0-4
#SBATCH --output=%A_%a-%x.out

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" || -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  echo "Submit this Slurm array with sbatch, not bash." >&2
  exit 1
fi

module load miniforge3
module load cuda
source /home/zhang_zhens_neu/miniforge3/etc/profile.d/conda.sh
conda activate qat
cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian

python -m unittest src/test_aqg.py

# Values are ratios of one reconstruction-level spacing. Override both
# SIGMA_VALUES and --array when using a different number of widths.
read -r -a sigma_values <<< "${SIGMA_VALUES:-0.10 0.15 0.25 0.35 0.50}"
width_count=${#sigma_values[@]}
index=${SLURM_ARRAY_TASK_ID}
if ((width_count == 0 || index < 0 || index >= width_count)); then
  echo "Array index ${index} is incompatible with ${width_count} sigma values." >&2
  exit 2
fi
sigma=${sigma_values[index]}

W=1 \
AQG_WEIGHT_BACKWARD=aqg \
AQG_SCALE_BACKWARD=aqg \
AQG_SIGMA_STEP_RATIO=${sigma} \
EXPERIMENT_FAMILY=sigma-sweep \
bash src/scripts/large_aqg_ablation_from_ste40k_train.sh
