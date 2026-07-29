#!/bin/bash
#SBATCH --job-name=aqg-sigma-eval
#SBATCH --partition=rtx-batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=96G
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

read -r -a sigma_values <<< "${SIGMA_VALUES:-0.10 0.15 0.25 0.35 0.50}"
width_count=${#sigma_values[@]}
index=${SLURM_ARRAY_TASK_ID}
if ((width_count == 0 || index < 0 || index >= width_count)); then
  echo "Array index ${index} is incompatible with ${width_count} sigma values." >&2
  exit 2
fi
sigma=${sigma_values[index]}
experiment="large-llama-3-1b-aqg-sigma-sweep-w1a16-sigma${sigma}-from-ste40000"

EXPERIMENT_NAME=${experiment} \
bash src/scripts/evaluate_aqg_ablation_experiment.sh
