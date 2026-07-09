#!/usr/bin/env bash
set -euo pipefail

MODEL_PRESET=${MODEL_PRESET:-llama-3-1b}
OUTPUT_ROOT=${OUTPUT_ROOT:-./exps}
W_BITS=${W_BITS:-2}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-auto}
TASKS=${TASKS:-wikitext,arc_easy,arc_challenge,boolq,piqa,social_iqa,hellaswag,openbookqa,winogrande}

OUT_DIR="${OUTPUT_ROOT%/}/large-${MODEL_PRESET}-winq-w${W_BITS}"
FINAL_DIR="${OUT_DIR}/final"

python src/large_eval.py \
  --checkpoint_dir "${FINAL_DIR}" \
  --model_preset "${MODEL_PRESET}" \
  --w_bits "${W_BITS}" \
  --bf16 True \
  --batch_size "${EVAL_BATCH_SIZE}" \
  --tasks "${TASKS}" \
  --output_path "${OUT_DIR}/downstream_eval_results.json"
