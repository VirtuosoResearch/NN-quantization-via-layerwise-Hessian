#!/bin/bash
#SBATCH --job-name=qat-boundary-hazard
#SBATCH --partition=rtx-batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out

# Boundary-agnostic decomposition of conditional Q(W) crossing.  This uses one
# step scale (the checkpoint's actual next AdamW update) and fixed alpha, so the
# rerun is cheaper than the five-scale annealing experiment.
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Submit with sbatch or run inside an interactive Slurm GPU allocation." >&2
  echo "Do not run this script directly on the login node." >&2
  exit 1
fi
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  echo "This is a non-array single-GPU runner; do not use --array." >&2
  exit 1
fi

export EXPERIMENT_NAMES=${EXPERIMENT_NAMES:-"large-llama-3-1b-ste-w1a16 large-llama-3-1b-ste-w2a16 large-llama-3-1b-ste-w4a16"}
export CHECKPOINT_STEPS=${CHECKPOINT_STEPS:-"2000 4000 6000 8000 10000 12000 14000 16000 18000 20000 22000 24000 26000 28000 30000 32000"}
export RESULTS_ROOT=${RESULTS_ROOT:-./results/boundary_crossing_hazard_trajectory}

export NUM_MINIBATCHES=${NUM_MINIBATCHES:-4}
export SEQUENCES_PER_MINIBATCH=${SEQUENCES_PER_MINIBATCH:-8}
export MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1}
export BLOCK_SIZE=${BLOCK_SIZE:-128}
export SAMPLES_PER_LAYER=${SAMPLES_PER_LAYER:-65536}
export STEP_SCALES=1
export ALPHA_MODES=fixed
export PRIMARY_ALPHA_MODE=fixed
export SKIP_EXISTING=${SKIP_EXISTING:-1}
export SUMMARY_SCRIPT=src/summarize_boundary_crossing_hazard.py

exec bash src/submit/submit_minibatch_quantized_jump_coherence.sh
