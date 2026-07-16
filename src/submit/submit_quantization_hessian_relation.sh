#!/bin/bash
#SBATCH --job-name=qbin-hessian-relation
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=%x-%j.out

# Read-only post-processing of existing JSON artifacts.
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "This is a Slurm submission script. Run it with:" >&2
  echo "  sbatch $0" >&2
  exit 1
fi

module load miniforge3
source /home/zhang_zhens_neu/miniforge3/etc/profile.d/conda.sh
conda activate qat

cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian

QUANTIZATION_ROOT=${QUANTIZATION_ROOT:-./results/quantization_bin_distribution}
HESSIAN_ROOT=${HESSIAN_ROOT:-./results/surrogate_hessian_slq}
LAYERWISE_HESSIAN_ROOT=${LAYERWISE_HESSIAN_ROOT:-./results/surrogate_hessian_slq_layerwise}
OUTPUT_DIR=${OUTPUT_DIR:-./results/quantization_hessian_relation}
EXPERIMENT_REGEX=${EXPERIMENT_REGEX:-"large-llama-3-1b-ste-w[124]a16$"}
STRICT_PAIRS=${STRICT_PAIRS:-1}

extra_args=()
if [[ "${STRICT_PAIRS}" == "1" ]]; then
  extra_args+=(--strict_pairs)
fi

python src/analyze_quantization_hessian_relation.py \
  --quantization_root "${QUANTIZATION_ROOT}" \
  --hessian_root "${HESSIAN_ROOT}" \
  --layerwise_hessian_root "${LAYERWISE_HESSIAN_ROOT}" \
  --experiment_regex "${EXPERIMENT_REGEX}" \
  --output_dir "${OUTPUT_DIR}" \
  "${extra_args[@]}"
