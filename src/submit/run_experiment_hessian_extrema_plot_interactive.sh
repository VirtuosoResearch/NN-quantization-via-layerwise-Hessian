#!/bin/sh
# Rebuild experiment-level Hessian extrema summaries and plots from existing
# checkpoint result JSON files. No model loading, HVP, or GPU is required.
set -eu

if [ -z "${SLURM_JOB_ID:-}" ]; then
  echo "Run this script inside an interactive Slurm allocation." >&2
  echo "Do not run it on the login node." >&2
  exit 1
fi

cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian

PYTHON_BIN=${PYTHON_BIN:-/home/zhang_zhens_neu/miniforge3/envs/qat/bin/python}
RESULTS_ROOT=${RESULTS_ROOT:-./results/experiment_hessian_extrema}
EXPERIMENT_NAMES=${EXPERIMENT_NAMES:-"large-llama-3-1b-ste-w1a16 large-llama-3-1b-ste-w4a16"}

# These must match submit_experiment_hessian_extrema.sh and are validated by
# summarize_experiment_hessian_extrema.py before it writes the plot.
NUM_PROBES=2
NUM_LANCZOS=30
EIGENVALUE_WEIGHT_THRESHOLD=1e-9

if [ ! -x "${PYTHON_BIN}" ]; then
  echo "Python executable not found: ${PYTHON_BIN}" >&2
  exit 1
fi

for experiment in ${EXPERIMENT_NAMES}; do
  experiment_results="${RESULTS_ROOT%/}/${experiment}"
  if [ ! -d "${experiment_results}" ]; then
    echo "Missing experiment result directory: ${experiment_results}" >&2
    exit 1
  fi

  checkpoint_steps=$(
    find "${experiment_results}" \
      -mindepth 2 \
      -maxdepth 2 \
      -type f \
      -path '*/checkpoint-*/surrogate_hessian_slq.json' \
      -print \
      | sort -V \
      | while IFS= read -r result_json; do
          checkpoint_dir=${result_json%/surrogate_hessian_slq.json}
          checkpoint_name=${checkpoint_dir##*/}
          step=${checkpoint_name#checkpoint-}
          case "${step}" in
            ''|*[!0-9]*|0) continue ;;
          esac
          printf '%s ' "${step}"
        done
  )

  if [ -z "${checkpoint_steps}" ]; then
    echo "No nonzero checkpoint Hessian results found under ${experiment_results}." >&2
    exit 1
  fi

  echo "Plotting ${experiment}"
  echo "  checkpoint_steps=${checkpoint_steps}"
  echo "  extrema_plot=${experiment_results}/hessian_extrema.png"
  echo "  quantile_plot=${experiment_results}/hessian_spectral_quantiles.png"
  "${PYTHON_BIN}" src/summarize_experiment_hessian_extrema.py \
    --experiment_name "${experiment}" \
    --results_dir "${experiment_results}" \
    --checkpoint_steps "${checkpoint_steps}" \
    --weight_threshold "${EIGENVALUE_WEIGHT_THRESHOLD}" \
    --num_probes "${NUM_PROBES}" \
    --num_lanczos "${NUM_LANCZOS}"
done

"${PYTHON_BIN}" src/plot_experiment_hessian_quantiles_comparison.py \
  --results_root "${RESULTS_ROOT}" \
  --experiment_names "${EXPERIMENT_NAMES}"
