#!/bin/bash
#SBATCH --job-name=q-bin-distribution
#SBATCH --partition=b200-batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out

# Read-only CPU checkpoint analysis. No model forward/backward is performed.
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "This is a Slurm submission script. Run it with:" >&2
  echo "  sbatch src/submit/submit_quantization_bin_distribution.sh" >&2
  exit 1
fi

module load miniforge3
source /home/zhang_zhens_neu/miniforge3/etc/profile.d/conda.sh
conda activate qat

cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian

CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-/scratch/zhang_zhens_neu/QAT/checkpoint}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-large-llama-3-1b-ste-w2a16}
EXPERIMENT_DIR=${EXPERIMENT_DIR:-${CHECKPOINT_ROOT%/}/${EXPERIMENT_NAME}}
EXPERIMENT_LABEL=${EXPERIMENT_DIR%/}
EXPERIMENT_LABEL=${EXPERIMENT_LABEL##*/}
RESULTS_ROOT=${RESULTS_ROOT:-./results/quantization_bin_distribution}
CHECKPOINT_STEPS=${CHECKPOINT_STEPS:-"2000 10000 18000"}
BINS=${BINS:-100}
INCLUDE_REGEX=${INCLUDE_REGEX:-}
EXCLUDE_REGEX=${EXCLUDE_REGEX:-}
W_BITS=${W_BITS:-}
LAYERWISE_BIT_CONFIG=${LAYERWISE_BIT_CONFIG:-}
PLOT_PER_LAYER=${PLOT_PER_LAYER:-0}

EXTRA_ARGS=()
if [[ -n "${INCLUDE_REGEX}" ]]; then
  EXTRA_ARGS+=(--include_regex "${INCLUDE_REGEX}")
fi
if [[ -n "${EXCLUDE_REGEX}" ]]; then
  EXTRA_ARGS+=(--exclude_regex "${EXCLUDE_REGEX}")
fi
if [[ -n "${W_BITS}" ]]; then
  EXTRA_ARGS+=(--w_bits "${W_BITS}")
fi
if [[ -n "${LAYERWISE_BIT_CONFIG}" ]]; then
  EXTRA_ARGS+=(--layerwise_bit_config "${LAYERWISE_BIT_CONFIG}")
fi
if [[ "${PLOT_PER_LAYER}" == "1" ]]; then
  EXTRA_ARGS+=(--plot_per_layer)
fi

read -r -a STEP_ARRAY <<< "${CHECKPOINT_STEPS}"
if [[ ${#STEP_ARRAY[@]} -eq 0 ]]; then
  echo "CHECKPOINT_STEPS must contain at least one checkpoint step." >&2
  exit 1
fi

echo "Quantization bin-center distribution"
echo "  experiment_dir=${EXPERIMENT_DIR}"
echo "  results_root=${RESULTS_ROOT%/}/${EXPERIMENT_LABEL}"
echo "  checkpoint_steps=${CHECKPOINT_STEPS}"
echo "  include_regex=${INCLUDE_REGEX:-<all quantized weights>}"
echo "  exclude_regex=${EXCLUDE_REGEX:-<none>}"
echo "  bins=${BINS}"

for step in "${STEP_ARRAY[@]}"; do
  if [[ ! "${step}" =~ ^[0-9]+$ ]]; then
    echo "Invalid checkpoint step: ${step}" >&2
    exit 1
  fi
  checkpoint="${EXPERIMENT_DIR%/}/checkpoint-${step}"
  if [[ ! -f "${checkpoint}/model.safetensors" ]]; then
    echo "Missing checkpoint model: ${checkpoint}/model.safetensors" >&2
    exit 1
  fi

  output_dir="${RESULTS_ROOT%/}/${EXPERIMENT_LABEL}/checkpoint-${step}"
  echo "Analyzing ${checkpoint}"
  echo "  output_dir=${output_dir}"
  python src/analyze_quantization_bin_distribution.py \
    --checkpoint "${checkpoint}" \
    --bins "${BINS}" \
    --device cpu \
    --output_dir "${output_dir}" \
    "${EXTRA_ARGS[@]}"
done
