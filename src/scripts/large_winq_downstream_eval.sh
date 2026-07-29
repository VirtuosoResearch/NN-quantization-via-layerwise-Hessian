#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
MODEL_PRESET=${MODEL_PRESET:-llama-3-1b}
OUTPUT_ROOT=${OUTPUT_ROOT:-./exps}
W_BITS=${W_BITS:-2}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-auto}
BF16=${BF16:-True}
TASKS=${TASKS:-wikitext,arc_easy,arc_challenge,boolq,piqa,social_iqa,hellaswag,openbookqa,winogrande}
LOG_TO_WANDB=${LOG_TO_WANDB:-False}

OUT_DIR="${OUTPUT_ROOT%/}/large-${MODEL_PRESET}-winq-w${W_BITS}"
FINAL_DIR="${OUT_DIR}/final"
CHECKPOINT_DIR=${1:-${CHECKPOINT_DIR:-"${FINAL_DIR}"}}
EVAL_OUTPUT_PATH=${EVAL_OUTPUT_PATH:-"${CHECKPOINT_DIR%/}/benchmark_eval_results.json"}

if [[ ! -d "${CHECKPOINT_DIR}" ]]; then
  echo "Checkpoint directory not found: ${CHECKPOINT_DIR}" >&2
  exit 1
fi

ARGS=(
  --checkpoint_dir "${CHECKPOINT_DIR}"
  --bf16 "${BF16}"
  --batch_size "${EVAL_BATCH_SIZE}"
  --tasks "${TASKS}"
  --output_path "${EVAL_OUTPUT_PATH}"
  --log_to_wandb "${LOG_TO_WANDB}"
)

if [[ -n "${WANDB_PROJECT:-}" ]]; then
  ARGS+=(--wandb_project "${WANDB_PROJECT}")
fi
if [[ -n "${WANDB_ENTITY:-}" ]]; then
  ARGS+=(--wandb_entity "${WANDB_ENTITY}")
fi
if [[ -n "${WANDB_RUN_NAME:-}" ]]; then
  ARGS+=(--wandb_run_name "${WANDB_RUN_NAME}")
fi

python "${REPO_ROOT}/src/large_eval.py" "${ARGS[@]}"
