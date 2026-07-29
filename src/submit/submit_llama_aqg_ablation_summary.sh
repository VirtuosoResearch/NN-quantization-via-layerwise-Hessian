#!/bin/bash
#SBATCH --job-name=aqg-ablation-summary
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=%j-%x.out

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Submit this script with sbatch, not bash." >&2
  exit 1
fi
module load miniforge3
source /home/zhang_zhens_neu/miniforge3/etc/profile.d/conda.sh
conda activate qat
cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian

CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-/scratch/zhang_zhens_neu/QAT/checkpoint}
RESULTS_ROOT=${RESULTS_ROOT:-./results/aqg_ablation}
FAMILY=${FAMILY:-all}
case "${FAMILY}" in
  backward)
    patterns=("large-llama-3-1b-aqg-backward-ablation-*")
    ;;
  sigma)
    patterns=("large-llama-3-1b-aqg-sigma-sweep-*")
    ;;
  all)
    patterns=(
      "large-llama-3-1b-aqg-backward-ablation-*"
      "large-llama-3-1b-aqg-sigma-sweep-*"
    )
    ;;
  *)
    echo "FAMILY must be backward, sigma, or all." >&2
    exit 2
    ;;
esac

args=()
for pattern in "${patterns[@]}"; do
  args+=(--experiment_glob "${pattern}")
done
python src/summarize_aqg_ablation.py \
  --checkpoint_root "${CHECKPOINT_ROOT}" \
  --results_root "${RESULTS_ROOT}" \
  "${args[@]}" \
  --output_csv "${RESULTS_ROOT%/}/${FAMILY}-summary.csv" \
  --output_json "${RESULTS_ROOT%/}/${FAMILY}-summary.json"
