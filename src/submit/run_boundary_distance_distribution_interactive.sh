#!/usr/bin/env bash
# Compare static d=min_j|W/alpha-m_j| distributions from STE/AQG checkpoints.
# No model forward, backward, optimizer step, or continued training is run.
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Run inside an Interactive Slurm allocation, for example:" >&2
  echo "  salloc --partition=rtx-batch --nodes=1 --gpus=1 --cpus-per-task=8 --mem=64G --time=02:00:00" >&2
  echo "  srun --pty bash" >&2
  echo "  bash src/submit/run_boundary_distance_distribution_interactive.sh" >&2
  echo "Do not execute this analysis on the login node." >&2
  exit 1
fi

DEVICE=${DEVICE:-cuda}
if [[ "${DEVICE}" == cuda* && -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "DEVICE=${DEVICE}, but no GPU is visible. Enter the node with srun --pty bash." >&2
  exit 1
fi
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  echo "This is a sequential Interactive runner, not a Slurm array runner." >&2
  exit 1
fi

module load miniforge3
if [[ "${DEVICE}" == cuda* ]]; then
  module load cuda
fi
source /home/zhang_zhens_neu/miniforge3/etc/profile.d/conda.sh
conda activate qat

cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian

# Executed on the allocated compute node.
python -m unittest src/test_boundary_distance_distribution.py

CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-/scratch/zhang_zhens_neu/QAT/checkpoint}
RESULTS_ROOT=${RESULTS_ROOT:-./results/static_boundary_distance_distribution}
CHECKPOINT_STEPS=${CHECKPOINT_STEPS:-"40000"}
DISTANCE_EDGES=${DISTANCE_EDGES:-"0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0,inf"}
INCLUDE_REGEX=${INCLUDE_REGEX:-}
EXCLUDE_REGEX=${EXCLUDE_REGEX:-}
SKIP_EXISTING=${SKIP_EXISTING:-1}

# Format: label|checkpoint-directory-name|w-bits|weight-quantizer.
RUNS=${RUNS:-"W1-STE|large-llama-3-1b-ste-w1a16|1|lsq W1-AQG|large-llama-3-1b-aqg-w1a16-sigma0.25-scaleTrue|1|lsq"}

read -r -a steps <<< "${CHECKPOINT_STEPS}"
if [[ ${#steps[@]} -eq 0 ]]; then
  echo "CHECKPOINT_STEPS must be nonempty." >&2
  exit 1
fi
extra_args=()
if [[ -n "${INCLUDE_REGEX}" ]]; then
  extra_args+=(--include_regex "${INCLUDE_REGEX}")
fi
if [[ -n "${EXCLUDE_REGEX}" ]]; then
  extra_args+=(--exclude_regex "${EXCLUDE_REGEX}")
fi

mkdir -p "${RESULTS_ROOT}"
summary_args=()
echo "Static quantization-boundary-distance distributions"
echo "  definition: u=W/alpha; d=min_j|u-m_j|"
echo "  checkpoint_steps=${CHECKPOINT_STEPS}"
echo "  distance_edges=${DISTANCE_EDGES}"
echo "  device=${DEVICE}"

for run_spec in ${RUNS}; do
  IFS='|' read -r label experiment w_bits quantizer <<< "${run_spec}"
  if [[ -z "${label}" || -z "${experiment}" || -z "${w_bits}" || -z "${quantizer}" ]]; then
    echo "Invalid RUNS entry: ${run_spec}" >&2
    exit 2
  fi
  for step in "${steps[@]}"; do
    if [[ ! "${step}" =~ ^[0-9]+$ ]]; then
      echo "Invalid checkpoint step: ${step}" >&2
      exit 2
    fi
    checkpoint="${CHECKPOINT_ROOT%/}/${experiment}/checkpoint-${step}"
    if [[ ! -f "${checkpoint}/model.safetensors" ]]; then
      echo "Missing ${checkpoint}/model.safetensors" >&2
      exit 1
    fi
    output_dir="${RESULTS_ROOT%/}/${experiment}/checkpoint-${step}"
    result="${output_dir}/boundary_distance_distribution.json"
    summary_args+=(--input "${label}-step${step}=${result}")
    if [[ "${SKIP_EXISTING}" == 1 && -s "${result}" ]] \
      && grep -q '"format_version": 1' "${result}"; then
      echo "Skip existing ${label}/checkpoint-${step}"
      continue
    fi
    echo "Analyze ${label}/checkpoint-${step}"
    python src/analyze_boundary_distance_distribution.py \
      --checkpoint "${checkpoint}" \
      --w_bits "${w_bits}" \
      --weight_quantizer "${quantizer}" \
      --distance_edges "${DISTANCE_EDGES}" \
      --device "${DEVICE}" \
      --output_dir "${output_dir}" \
      "${extra_args[@]}"
  done
done

python src/summarize_boundary_distance_distribution.py \
  "${summary_args[@]}" \
  --output_dir "${RESULTS_ROOT%/}/comparison"

echo "Finished static analysis."
echo "CSV: ${RESULTS_ROOT%/}/comparison/boundary_distance_distribution_comparison.csv"
echo "Plot: ${RESULTS_ROOT%/}/comparison/boundary_distance_distribution_comparison.png"
