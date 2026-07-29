#!/bin/bash
#SBATCH --job-name=aqg-bwd-eval
#SBATCH --partition=rtx-batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --array=0-3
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

weight_backward=(ste aqg ste aqg)
scale_backward=(ste ste aqg aqg)
index=${SLURM_ARRAY_TASK_ID}
if ((index < 0 || index >= ${#weight_backward[@]})); then
  echo "SLURM_ARRAY_TASK_ID=${index} is outside 0-3." >&2
  exit 2
fi
sigma=${AQG_SIGMA_STEP_RATIO:-0.25}
experiment="large-llama-3-1b-aqg-backward-ablation-w1a16-weight-${weight_backward[index]}-scale-${scale_backward[index]}-sigma${sigma}-from-ste40000"

EXPERIMENT_NAME=${experiment} \
bash src/scripts/evaluate_aqg_ablation_experiment.sh
