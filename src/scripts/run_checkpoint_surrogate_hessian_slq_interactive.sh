#!/usr/bin/env bash
# Run checkpoint Hessian analyses sequentially inside an interactive Slurm GPU
# allocation. The delegated script performs read-only checkpoint analysis.
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Run this script inside an interactive Slurm GPU allocation, e.g.:" >&2
  echo "  salloc --partition=rtx-batch --nodes=1 --gpus=1 --cpus-per-task=8 --mem=64G --time=24:00:00" >&2
  echo "  srun --pty bash" >&2
  echo "  bash src/scripts/run_checkpoint_surrogate_hessian_slq_interactive.sh" >&2
  exit 1
fi
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "No GPU is visible; enter the allocated compute shell with srun --pty bash." >&2
  exit 1
fi

cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian

CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-/scratch/zhang_zhens_neu/QAT/checkpoint}
EXPERIMENT_NAMES=${EXPERIMENT_NAMES:-"large-llama-3-1b-aqg-w2a16-sigma0.25-scaleTrue"}
CHECKPOINT_STEPS=${CHECKPOINT_STEPS:-"40000"}

read -r -a EXPERIMENT_ARRAY <<< "${EXPERIMENT_NAMES}"
read -r -a STEP_ARRAY <<< "${CHECKPOINT_STEPS}"
if [[ ${#EXPERIMENT_ARRAY[@]} -eq 0 ]]; then
  echo "EXPERIMENT_NAMES must contain at least one experiment name." >&2
  exit 1
fi
if [[ ${#STEP_ARRAY[@]} -eq 0 ]]; then
  echo "CHECKPOINT_STEPS must contain at least one checkpoint step." >&2
  exit 1
fi

echo "Interactive QAT checkpoint surrogate Hessian analyses"
echo "  checkpoint_root=${CHECKPOINT_ROOT}"
echo "  experiments=${EXPERIMENT_NAMES}"
echo "  checkpoint_steps=${CHECKPOINT_STEPS}"
echo "  results_root=${RESULTS_ROOT:-./results/surrogate_hessian_slq}"

for EXPERIMENT_NAME in "${EXPERIMENT_ARRAY[@]}"; do
  for CHECKPOINT_STEP in "${STEP_ARRAY[@]}"; do
    if [[ ! "${CHECKPOINT_STEP}" =~ ^[0-9]+$ ]]; then
      echo "Invalid checkpoint step: ${CHECKPOINT_STEP}" >&2
      exit 1
    fi

    echo
    echo "Running ${EXPERIMENT_NAME}/checkpoint-${CHECKPOINT_STEP}"
    EXPERIMENT_NAME="${EXPERIMENT_NAME}" \
    CHECKPOINT_STEPS="${CHECKPOINT_STEP}" \
    CHECKPOINT_ROOT="${CHECKPOINT_ROOT}" \
    bash src/submit/submit_checkpoint_surrogate_hessian_slq.sh
  done
done
