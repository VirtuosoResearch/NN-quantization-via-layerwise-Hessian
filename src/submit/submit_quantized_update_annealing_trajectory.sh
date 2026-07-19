#!/bin/bash
#SBATCH --job-name=qat-raw-q-update
#SBATCH --partition=rtx-batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out

# Actual quantized-model update trajectory.  The primary measurement includes
# the learned alpha update.  Fixed-alpha is retained only as a paired control.
# The underlying runner processes checkpoints sequentially on one GPU.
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

# Historical W1.58 v2 is intentionally absent. Add the corrected v3 run after
# it has produced matched checkpoints.
export EXPERIMENT_NAMES=${EXPERIMENT_NAMES:-"large-llama-3-1b-ste-w1a16 large-llama-3-1b-ste-w2a16"}
export CHECKPOINT_STEPS=${CHECKPOINT_STEPS:-"2000 4000 6000 8000 10000 12000 14000 16000 18000 20000 22000 24000 26000 28000 30000 32000"}
export RESULTS_ROOT=${RESULTS_ROOT:-./results/raw_quantized_update_trajectory}

# Four independent minibatches estimate checkpoint means and variability.  No
# coherence statistic is used by the trajectory summary.
export NUM_MINIBATCHES=${NUM_MINIBATCHES:-4}
export SEQUENCES_PER_MINIBATCH=${SEQUENCES_PER_MINIBATCH:-8}
export MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1}
export BLOCK_SIZE=${BLOCK_SIZE:-128}
export SAMPLES_PER_LAYER=${SAMPLES_PER_LAYER:-65536}
export STEP_SCALES=${STEP_SCALES:-"1,0.5,0.25,0.125,0.0625"}
export ALPHA_MODES="updated,fixed"
export PRIMARY_ALPHA_MODE=updated
export SKIP_EXISTING=${SKIP_EXISTING:-1}
export SUMMARY_SCRIPT=src/summarize_raw_quantized_update_trajectory.py

exec bash src/submit/submit_minibatch_quantized_jump_coherence.sh
