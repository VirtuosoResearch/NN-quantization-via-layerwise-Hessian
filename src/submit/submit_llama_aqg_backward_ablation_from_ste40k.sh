#!/bin/bash
#SBATCH --job-name=aqg-bwd-ablation
#SBATCH --partition=rtx-batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=4
#SBATCH --mem=128G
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

# Run static/unit validation on the allocated compute node.
python -m unittest src/test_aqg.py

weight_backward=(ste aqg ste aqg)
scale_backward=(ste ste aqg aqg)
index=${SLURM_ARRAY_TASK_ID}
if ((index < 0 || index >= ${#weight_backward[@]})); then
  echo "SLURM_ARRAY_TASK_ID=${index} is outside 0-3." >&2
  exit 2
fi

W=1 \
AQG_WEIGHT_BACKWARD=${weight_backward[index]} \
AQG_SCALE_BACKWARD=${scale_backward[index]} \
AQG_SIGMA_STEP_RATIO=${AQG_SIGMA_STEP_RATIO:-0.25} \
EXPERIMENT_FAMILY=backward-ablation \
bash src/scripts/large_aqg_ablation_from_ste40k_train.sh
