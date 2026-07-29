#!/usr/bin/env bash
# Run selected checkpoint benchmark evaluations inside an existing interactive
# single-GPU Slurm allocation. Set CHECKPOINT_STEPS to explicit numeric steps;
# otherwise the last LAST_N_CHECKPOINTS checkpoints are evaluated.
set -euo pipefail

# User configuration. Edit these two lines, then run this script inside the
# interactive GPU allocation. Multiple experiments/checkpoints can be separated
# by spaces; CHECKPOINT_STEPS also accepts commas.
EXPERIMENT_NAMES=${EXPERIMENT_NAMES:-"large-qwen-3-1.7b-ste-w2a16"}
CHECKPOINT_STEPS=${CHECKPOINT_STEPS:-"10000"}

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Run this script inside an interactive Slurm GPU allocation, e.g.:" >&2
  echo "  salloc --partition=rtx-batch --nodes=1 --gpus=1 --cpus-per-task=8 --mem=64G --time=08:00:00" >&2
  echo "  srun --pty bash" >&2
  echo "  bash src/scripts/run_large_benchmark_eval_interactive.sh" >&2
  exit 1
fi
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "No GPU is visible; enter the allocated compute shell with srun --pty bash." >&2
  exit 1
fi
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  echo "This is a serial non-array interactive runner." >&2
  exit 1
fi

cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian

export CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-/scratch/zhang_zhens_neu/QAT/checkpoint}
export EXPERIMENT_LIST_FILE=${EXPERIMENT_LIST_FILE:-src/scripts/test_exps.txt}
export LAST_N_CHECKPOINTS=${LAST_N_CHECKPOINTS:-3}
export EXPERIMENT_NAMES
export CHECKPOINT_STEPS
export RESULTS_ROOT=${RESULTS_ROOT:-./results/benchmark_eval}
export SKIP_EXISTING=${SKIP_EXISTING:-1}

echo "Interactive large-model benchmark evaluation"
echo "  checkpoint_root=${CHECKPOINT_ROOT}"
echo "  experiment_list_file=${EXPERIMENT_LIST_FILE}"
echo "  experiment_names=${EXPERIMENT_NAMES:-<from experiment list file>}"
echo "  checkpoint_steps=${CHECKPOINT_STEPS:-<last ${LAST_N_CHECKPOINTS}>}"
echo "  results_root=${RESULTS_ROOT}"
echo "  skip_existing=${SKIP_EXISTING}"
echo "  batch_size=${EVAL_BATCH_SIZE:-4096}"
echo "  max_length=${MAX_LENGTH:-2048}"
echo "  wandb_enabled=${LOG_TO_WANDB:-True}"

bash src/submit/submit_large_benchmark_eval.sh
