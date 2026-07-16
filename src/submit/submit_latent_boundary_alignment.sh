#!/bin/bash
#SBATCH --job-name=latent-boundary
#SBATCH --partition=rtx-batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out

# Static checkpoint analysis: the model is never constructed and no forward or
# backward pass is performed.  The GPU only accelerates tensor histograms and
# distances.  This file can also be run inside an existing interactive GPU node:
#
#   bash src/submit/submit_latent_boundary_alignment.sh
#
# Select checkpoints or override the run list without editing this file:
#
#   CHECKPOINT_STEPS="2000 10000 18000" \
#   DEVICE=cuda \
#   bash src/submit/submit_latent_boundary_alignment.sh

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Submit with sbatch or run inside an interactive Slurm allocation." >&2
  echo "Do not run this analysis on the login node." >&2
  exit 1
fi
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  echo "This sequential full-trajectory analysis does not use a Slurm array." >&2
  exit 1
fi

module load miniforge3
if [[ "${DEVICE:-cuda}" == cuda* ]]; then
  module load cuda
fi
source /home/zhang_zhens_neu/miniforge3/etc/profile.d/conda.sh
conda activate qat

cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian

CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-/scratch/zhang_zhens_neu/QAT/checkpoint}
RESULTS_ROOT=${RESULTS_ROOT:-./results/latent_boundary_alignment}
COMPARISON_DIR=${COMPARISON_DIR:-./results/latent_boundary_alignment_comparison}
DYNAMICS_ROOT=${DYNAMICS_ROOT:-./results/boundary_crossing_trajectory}
DYNAMICS_COMPARISON_DIR=${DYNAMICS_COMPARISON_DIR:-./results/boundary_crossing_trajectory_comparison}
CHECKPOINT_STEPS=${CHECKPOINT_STEPS:-all}
DEVICE=${DEVICE:-cuda}
BINS=${BINS:-200}
THRESHOLD=${THRESHOLD:-0.05}
INCLUDE_REGEX=${INCLUDE_REGEX:-}
EXCLUDE_REGEX=${EXCLUDE_REGEX:-}
PLOT_PER_LAYER=${PLOT_PER_LAYER:-0}
STRICT_MISSING=${STRICT_MISSING:-1}
SKIP_EXISTING=${SKIP_EXISTING:-1}

# Format: display-label|checkpoint-directory-name|internal-w-bits|quantizer.
# W1.58 is represented internally by the repository's W0 ternary mode.
RUNS=${RUNS:-"W1|large-llama-3-1b-ste-w1a16|1|lsq W1.58|large-llama-3-1b-ste-stretched-elastic-v2-w1.58a16|0|stretched_elastic W2|large-llama-3-1b-ste-w2a16|2|stretched_elastic W4|large-llama-3-1b-ste-w4a16|4|lsq"}

EXTRA_ARGS=()
DYNAMICS_EXTRA_ARGS=()
if [[ -n "${INCLUDE_REGEX}" ]]; then
  EXTRA_ARGS+=(--include_regex "${INCLUDE_REGEX}")
  DYNAMICS_EXTRA_ARGS+=(--include_regex "${INCLUDE_REGEX}")
fi
if [[ -n "${EXCLUDE_REGEX}" ]]; then
  EXTRA_ARGS+=(--exclude_regex "${EXCLUDE_REGEX}")
  DYNAMICS_EXTRA_ARGS+=(--exclude_regex "${EXCLUDE_REGEX}")
fi
if [[ "${PLOT_PER_LAYER}" == "1" ]]; then
  EXTRA_ARGS+=(--plot_per_layer)
fi

COMPARE_ARGS=()
DYNAMICS_COMPARE_ARGS=()
for run_spec in ${RUNS}; do
  IFS='|' read -r label experiment_name w_bits weight_quantizer <<< "${run_spec}"
  if [[ -z "${label}" || -z "${experiment_name}" || -z "${w_bits}" || -z "${weight_quantizer}" ]]; then
    echo "Invalid RUNS entry: ${run_spec}" >&2
    exit 2
  fi
  experiment_dir="${CHECKPOINT_ROOT%/}/${experiment_name}"
  experiment_results="${RESULTS_ROOT%/}/${experiment_name}"
  dynamics_results="${DYNAMICS_ROOT%/}/${experiment_name}"
  COMPARE_ARGS+=(--input "${label}=${experiment_results}")
  DYNAMICS_COMPARE_ARGS+=(--input "${label}=${dynamics_results}")

  echo "Run ${label}"
  echo "  checkpoint_root=${experiment_dir}"
  echo "  results=${experiment_results}"
  echo "  internal_w_bits=${w_bits}"
  echo "  quantizer=${weight_quantizer}"

  if [[ "${CHECKPOINT_STEPS}" == "all" ]]; then
    mapfile -t STEP_ARRAY < <(
      find "${experiment_dir}" -maxdepth 1 -type d -name 'checkpoint-*' -printf '%f\n' \
        | sed 's/^checkpoint-//' \
        | sort -n
    )
  else
    read -r -a STEP_ARRAY <<< "${CHECKPOINT_STEPS}"
  fi
  if [[ ${#STEP_ARRAY[@]} -eq 0 ]]; then
    echo "No checkpoints found under ${experiment_dir}" >&2
    exit 1
  fi
  echo "  checkpoints=${#STEP_ARRAY[@]} (${STEP_ARRAY[0]}..${STEP_ARRAY[-1]})"
  DYNAMICS_CHECKPOINT_ARGS=()
  if [[ "${CHECKPOINT_STEPS}" != "all" ]]; then
    checkpoint_csv=$(IFS=,; echo "${STEP_ARRAY[*]}")
    DYNAMICS_CHECKPOINT_ARGS+=(--checkpoint_steps "${checkpoint_csv}")
  fi

  for step in "${STEP_ARRAY[@]}"; do
    if [[ ! "${step}" =~ ^[0-9]+$ ]]; then
      echo "Invalid checkpoint step: ${step}" >&2
      exit 2
    fi
    checkpoint="${experiment_dir}/checkpoint-${step}"
    if [[ ! -f "${checkpoint}/model.safetensors" ]]; then
      if [[ "${STRICT_MISSING}" == "1" ]]; then
        echo "Missing checkpoint model: ${checkpoint}/model.safetensors" >&2
        exit 1
      fi
      echo "Skip missing checkpoint: ${checkpoint}"
      continue
    fi

    output_dir="${experiment_results}/checkpoint-${step}"
    if [[ "${SKIP_EXISTING}" == "1" && -f "${output_dir}/decision_boundary_density.csv" ]]; then
      echo "  Skip existing checkpoint-${step}: ${output_dir}"
      continue
    fi
    echo "  Analyze checkpoint-${step} -> ${output_dir}"
    python src/analyze_quantization_bin_distribution.py \
      --checkpoint "${checkpoint}" \
      --w_bits "${w_bits}" \
      --weight_quantizer "${weight_quantizer}" \
      --bins "${BINS}" \
      --device "${DEVICE}" \
      --output_dir "${output_dir}" \
      "${EXTRA_ARGS[@]}"
  done

  trajectory_complete=0
  pair_file="${dynamics_results}/checkpoint_pairs.csv"
  if [[ "${SKIP_EXISTING}" == "1" && -f "${dynamics_results}/checkpoint_boundaries.csv" && -f "${pair_file}" ]]; then
    expected_pairs=$((${#STEP_ARRAY[@]} - 1))
    analyzed_pairs=$(($(wc -l < "${pair_file}") - 1))
    last_analyzed_step=$(tail -n 1 "${pair_file}" | cut -d, -f2)
    if [[ "${analyzed_pairs}" == "${expected_pairs}" && "${last_analyzed_step}" == "${STEP_ARRAY[-1]}" ]]; then
      trajectory_complete=1
    fi
  fi
  if [[ "${trajectory_complete}" == "1" ]]; then
    echo "  Skip existing full trajectory: ${dynamics_results}"
  else
    echo "  Analyze all adjacent checkpoint pairs -> ${dynamics_results}"
    python src/analyze_qweight_checkpoint_dynamics.py \
      --experiment_dir "${experiment_dir}" \
      --w_bits "${w_bits}" \
      --weight_quantizer "${weight_quantizer}" \
      --device "${DEVICE}" \
      --output_dir "${dynamics_results}" \
      --plot \
      "${DYNAMICS_CHECKPOINT_ARGS[@]}" \
      "${DYNAMICS_EXTRA_ARGS[@]}"
  fi
done

python src/compare_latent_boundary_alignment.py \
  "${COMPARE_ARGS[@]}" \
  --threshold "${THRESHOLD}" \
  --output_dir "${COMPARISON_DIR}"

python src/compare_boundary_crossing_trajectories.py \
  "${DYNAMICS_COMPARE_ARGS[@]}" \
  --output_dir "${DYNAMICS_COMPARISON_DIR}"

echo "Comparison written to ${COMPARISON_DIR}"
echo "Trajectory comparison written to ${DYNAMICS_COMPARISON_DIR}"
