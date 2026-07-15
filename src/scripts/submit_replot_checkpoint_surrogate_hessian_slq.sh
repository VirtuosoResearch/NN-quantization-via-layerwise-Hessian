#!/bin/bash
#SBATCH --job-name=replot-hessian-slq
#SBATCH --partition=b200-batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=%x-%j.out

# Replot existing SLQ nodes only; no GPU or Hessian recomputation is needed.
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Submit with sbatch src/scripts/submit_replot_checkpoint_surrogate_hessian_slq.sh" >&2
  exit 1
fi

module load miniforge3
source /home/zhang_zhens_neu/miniforge3/etc/profile.d/conda.sh
conda activate qat

cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian

CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-/scratch/zhang_zhens_neu/QAT/checkpoint}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-large-llama-3-1b-ste-w1a16}
EXPERIMENT_DIR=${EXPERIMENT_DIR:-${CHECKPOINT_ROOT%/}/${EXPERIMENT_NAME}}
EXPERIMENT_LABEL=${EXPERIMENT_DIR%/}
EXPERIMENT_LABEL=${EXPERIMENT_LABEL##*/}
RESULTS_ROOT=${RESULTS_ROOT:-./results/surrogate_hessian_slq}
CHECKPOINT_STEPS=${CHECKPOINT_STEPS:-"2000 10000 18000"}
read -r -a STEP_ARRAY <<< "${CHECKPOINT_STEPS}"

RESULT_DIRS=()
for step in "${STEP_ARRAY[@]}"; do
  current_dir="${RESULTS_ROOT%/}/${EXPERIMENT_LABEL}/checkpoint-${step}"
  checkpoint_dir="${EXPERIMENT_DIR%/}/checkpoint-${step}/surrogate_hessian_slq"
  legacy_dir="${EXPERIMENT_DIR%/}/checkpoint-${step}/surrogate_hessian_slq_rank0"
  if [[ -f "${current_dir}/surrogate_hessian_slq_nodes.csv" ]]; then
    RESULT_DIRS+=("${current_dir}")
  elif [[ -f "${checkpoint_dir}/surrogate_hessian_slq_nodes.csv" ]]; then
    RESULT_DIRS+=("${checkpoint_dir}")
  elif [[ -f "${legacy_dir}/surrogate_hessian_slq_nodes.csv" ]]; then
    RESULT_DIRS+=("${legacy_dir}")
  else
    echo "No saved SLQ nodes for checkpoint-${step}" >&2
    exit 1
  fi
done

python src/replot_checkpoint_surrogate_hessian_spectrum.py "${RESULT_DIRS[@]}"
