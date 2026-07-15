#!/usr/bin/env bash
# Verify the revised draft's literal vanilla-STE action
#   Delta q = Q(W - eta * grad_q L) - Q(W)
# at fixed saved checkpoints. This script evaluates only; it does not train.
set -euo pipefail

EXPERIMENT_DIR=${EXPERIMENT_DIR:-./exps/large-llama-3-1b-ste-w2}
CHECKPOINT_STEPS=${CHECKPOINT_STEPS:-2000,10000,16000}
MODEL_PRESET=${MODEL_PRESET:-llama-3-1b}
W_BITS=${W_BITS:-2}
LEARNING_RATE=${LEARNING_RATE:-2e-5}
MAX_MODULES=${MAX_MODULES:-}
BLOCK_SIZE=${BLOCK_SIZE:-256}
NUM_CALIB_BLOCKS=${NUM_CALIB_BLOCKS:-2}
PATH_HESSIAN_CHECK_ENABLED=${PATH_HESSIAN_CHECK_ENABLED:-True}
PATH_HESSIAN_POINTS=${PATH_HESSIAN_POINTS:-5}
DEVICE=${DEVICE:-cuda}
CACHE_DIR=${CACHE_DIR:-${HF_HOME:-./dataset/.hf_cache}}
OUT_JSON=${OUT_JSON:-${EXPERIMENT_DIR%/}/ste_regret_verification_one_step.json}
OUT_CSV=${OUT_CSV:-${EXPERIMENT_DIR%/}/ste_regret_verification_one_step.csv}

INCLUDE_REGEX="${INCLUDE_REGEX:-}"
if [[ -z "${INCLUDE_REGEX}" ]]; then
  INCLUDE_REGEX='layers\.(0|7|15)\.(self_attn\.q_proj|mlp\.down_proj)$'
fi

EXTRA_ARGS=()
if [[ -n "${MAX_MODULES}" ]]; then
  EXTRA_ARGS+=(--max_modules "${MAX_MODULES}")
fi

python src/verify_ste_regret.py one_step \
  --experiment_dir "${EXPERIMENT_DIR}" \
  --checkpoint_steps "${CHECKPOINT_STEPS}" \
  --model_preset "${MODEL_PRESET}" \
  --w_bits "${W_BITS}" \
  --learning_rate "${LEARNING_RATE}" \
  --include_regex "${INCLUDE_REGEX}" \
  --block_size "${BLOCK_SIZE}" \
  --num_calib_blocks "${NUM_CALIB_BLOCKS}" \
  --path_hessian_check_enabled "${PATH_HESSIAN_CHECK_ENABLED}" \
  --path_hessian_points "${PATH_HESSIAN_POINTS}" \
  --device "${DEVICE}" \
  --cache_dir "${CACHE_DIR}" \
  --out_json "${OUT_JSON}" \
  --out_csv "${OUT_CSV}" \
  "${EXTRA_ARGS[@]}"
