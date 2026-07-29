#!/bin/bash

# Run inside an interactive single-GPU Slurm allocation. For every experiment,
# compare each pair of adjacent complete checkpoints without taking a new step.
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Run this script inside an interactive Slurm GPU allocation." >&2
  echo "Do not run it on the login node." >&2
  exit 1
fi
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "The interactive allocation did not expose a GPU." >&2
  exit 1
fi

module load miniforge3
module load cuda
source /home/zhang_zhens_neu/miniforge3/etc/profile.d/conda.sh
conda activate qat

cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian

CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-/scratch/zhang_zhens_neu/QAT/checkpoint}
RESULTS_ROOT=${RESULTS_ROOT:-./results/intercheckpoint_quantized_latent_displacement}
EXPERIMENT_NAMES=${EXPERIMENT_NAMES:-"large-llama-3-1b-ste-w1a16 large-llama-3-1b-ste-stretched-elastic-v3-w1.58a16 large-llama-3-1b-ste-w2a16 large-llama-3-1b-ste-w4a16 large-llama-3-1b-aqg-w1a16-sigma0.25-scaleTrue large-llama-3-1b-aqg-w1.58a16-sigma0.25-scaleTrue large-llama-3-1b-aqg-w2a16-sigma0.25-scaleTrue"}
INCLUDE_REGEX=${INCLUDE_REGEX:-}
CACHE_DIR=${CACHE_DIR:-/work/neu/p2026_0084_neu/dataset/.hf_cache}
SKIP_EXISTING=${SKIP_EXISTING:-1}

export HF_HOME=${HF_HOME:-${CACHE_DIR}}
export HF_HUB_CACHE=${HF_HUB_CACHE:-${HF_HOME}/hub}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-${HF_HOME}/datasets}
export TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}
export TOKENIZERS_PARALLELISM=false
mkdir -p "${RESULTS_ROOT}" "${HF_HUB_CACHE}" "${HF_DATASETS_CACHE}" "${TRANSFORMERS_CACHE}"

read -r -a EXPERIMENT_ARRAY <<< "${EXPERIMENT_NAMES}"
extra_args=()
if [[ -n "${INCLUDE_REGEX}" ]]; then
  extra_args+=(--include_regex "${INCLUDE_REGEX}")
fi

echo "Inter-checkpoint latent/quantized displacement analysis"
echo "  experiments=${EXPERIMENT_NAMES}"
echo "  checkpoint_root=${CHECKPOINT_ROOT}"
echo "  results_root=${RESULTS_ROOT}"

completed=0
skipped=0
unavailable=0
for experiment in "${EXPERIMENT_ARRAY[@]}"; do
  experiment_dir="${CHECKPOINT_ROOT%/}/${experiment}"
  if [[ ! -d "${experiment_dir}" ]]; then
    echo "Skip unavailable experiment: ${experiment}"
    unavailable=$((unavailable + 1))
    continue
  fi

  mapfile -t steps < <(
    find "${experiment_dir}" -mindepth 1 -maxdepth 1 -type d -name 'checkpoint-*' -printf '%f\n' \
      | sed -n 's/^checkpoint-\([0-9][0-9]*\)$/\1/p' \
      | sort -n
  )
  complete_steps=()
  for step in "${steps[@]}"; do
    checkpoint="${experiment_dir}/checkpoint-${step}"
    if [[ -f "${checkpoint}/model.safetensors" ]]; then
      complete_steps+=("${step}")
    else
      echo "Skip incomplete checkpoint: ${experiment}/checkpoint-${step}"
    fi
  done
  if (( ${#complete_steps[@]} < 2 )); then
    echo "Skip ${experiment}: fewer than two complete checkpoints"
    unavailable=$((unavailable + 1))
    continue
  fi

  for ((i=0; i<${#complete_steps[@]}-1; i++)); do
    step_a=${complete_steps[$i]}
    step_b=${complete_steps[$((i + 1))]}
    checkpoint_a="${experiment_dir}/checkpoint-${step_a}"
    checkpoint_b="${experiment_dir}/checkpoint-${step_b}"
    output_dir="${RESULTS_ROOT%/}/${experiment}/checkpoint-${step_a}-to-${step_b}"
    result_json="${output_dir}/intercheckpoint_quantized_latent_displacement.json"
    if [[ "${SKIP_EXISTING}" == "1" && -f "${result_json}" ]]; then
      echo "Skip existing ${experiment}: ${step_a}->${step_b}"
      skipped=$((skipped + 1))
      continue
    fi
    echo "Analyze ${experiment}: checkpoint-${step_a} -> checkpoint-${step_b}"
    python src/analyze_intercheckpoint_quantized_latent_displacement.py \
      --checkpoint_a "${checkpoint_a}" \
      --checkpoint_b "${checkpoint_b}" \
      --device cuda \
      --cache_dir "${CACHE_DIR}" \
      --output_dir "${output_dir}" \
      "${extra_args[@]}"
    completed=$((completed + 1))
  done
done

pair_args=()
pair_args+=(--pair "W1_AQG_over_STE,large-llama-3-1b-aqg-w1a16-sigma0.25-scaleTrue,large-llama-3-1b-ste-w1a16")
pair_args+=(--pair "W1.58_AQG_over_STE,large-llama-3-1b-aqg-w1.58a16-sigma0.25-scaleTrue,large-llama-3-1b-ste-stretched-elastic-v3-w1.58a16")
pair_args+=(--pair "W2_AQG_over_STE,large-llama-3-1b-aqg-w2a16-sigma0.25-scaleTrue,large-llama-3-1b-ste-w2a16")

python src/summarize_intercheckpoint_quantized_latent_displacement.py \
  --results_root "${RESULTS_ROOT}" \
  "${pair_args[@]}"

echo "Finished: completed=${completed}, skipped_existing=${skipped}, unavailable_experiments=${unavailable}"
