#!/bin/bash
#SBATCH --job-name=central-code-flips
#SBATCH --partition=rtx-batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out

# Read-only checkpoint analysis. It loads one quantized layer at a time and
# compares adjacent retained checkpoints; no model forward/backward is run.
# The same file can be submitted with sbatch or run inside an interactive
# Slurm allocation.
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Submit with sbatch or run inside an interactive Slurm allocation." >&2
  echo "Do not run this analysis on the login node." >&2
  exit 1
fi
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  echo "This is a sequential non-array analysis; do not use --array." >&2
  exit 1
fi

module load miniforge3
source /home/zhang_zhens_neu/miniforge3/etc/profile.d/conda.sh
conda activate qat

cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian

CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-/scratch/zhang_zhens_neu/QAT/checkpoint}
EXPERIMENT_NAMES=${EXPERIMENT_NAMES:-"large-llama-3-1b-ste-w1a16 large-llama-3-1b-ste-w2a16 large-llama-3-1b-ste-w4a16"}
RESULTS_ROOT=${RESULTS_ROOT:-./results/central_code_flip_dynamics}

# Empty CHECKPOINT_STEPS discovers every retained checkpoint in the selected
# range. With the current runs, the defaults compare adjacent 2k checkpoints
# from checkpoint-2000 through checkpoint-18000.
CHECKPOINT_STEPS=${CHECKPOINT_STEPS:-}
MIN_STEP=${MIN_STEP:-2000}
MAX_STEP=${MAX_STEP:-18000}
LAST_N_PAIRS=${LAST_N_PAIRS:-}
INCLUDE_REGEX=${INCLUDE_REGEX:-}
EXCLUDE_REGEX=${EXCLUDE_REGEX:-}
SKIP_EXISTING=${SKIP_EXISTING:-1}

read -r -a EXPERIMENT_ARRAY <<< "${EXPERIMENT_NAMES}"
if [[ ${#EXPERIMENT_ARRAY[@]} -eq 0 ]]; then
  echo "EXPERIMENT_NAMES must contain at least one experiment." >&2
  exit 1
fi

extra_args=(--min_step "${MIN_STEP}" --max_step "${MAX_STEP}")
if [[ -n "${CHECKPOINT_STEPS}" ]]; then
  checkpoint_csv=${CHECKPOINT_STEPS// /,}
  extra_args+=(--checkpoint_steps "${checkpoint_csv}")
fi
if [[ -n "${LAST_N_PAIRS}" ]]; then
  extra_args+=(--last_n_pairs "${LAST_N_PAIRS}")
fi
if [[ -n "${INCLUDE_REGEX}" ]]; then
  extra_args+=(--include_regex "${INCLUDE_REGEX}")
fi
if [[ -n "${EXCLUDE_REGEX}" ]]; then
  extra_args+=(--exclude_regex "${EXCLUDE_REGEX}")
fi

completed=0
skipped=0
echo "Central quantization-code flip dynamics"
echo "  experiments=${EXPERIMENT_NAMES}"
echo "  checkpoint_steps=${CHECKPOINT_STEPS:-<discover>}"
echo "  step_range=${MIN_STEP}..${MAX_STEP}"
echo "  results_root=${RESULTS_ROOT}"
echo "  skip_existing=${SKIP_EXISTING}"

for experiment in "${EXPERIMENT_ARRAY[@]}"; do
  experiment_dir="${CHECKPOINT_ROOT%/}/${experiment}"
  output_dir="${RESULTS_ROOT%/}/${experiment}"
  result_json="${output_dir}/checkpoint_dynamics.json"
  if [[ ! -f "${experiment_dir}/large_run_config.json" ]]; then
    echo "Missing experiment config: ${experiment_dir}/large_run_config.json" >&2
    exit 1
  fi
  if [[ "${SKIP_EXISTING}" == "1" && -f "${result_json}" ]]; then
    skipped=$((skipped + 1))
    echo "Skip existing ${experiment}: ${result_json}"
    continue
  fi

  echo "Analyze ${experiment}"
  echo "  experiment_dir=${experiment_dir}"
  echo "  output_dir=${output_dir}"
  python src/analyze_qweight_checkpoint_dynamics.py \
    --experiment_dir "${experiment_dir}" \
    --device cpu \
    --output_dir "${output_dir}" \
    --plot \
    "${extra_args[@]}"
  completed=$((completed + 1))
done

echo "Finished central code-flip dynamics: completed=${completed}, skipped=${skipped}"
