#!/usr/bin/env bash
# Env-var-driven wrapper around `src/verify_ste_regret.py coordinate`,
# mirroring the large_*_finewebedu_train.sh convention. Single-process (no
# torchrun): the script only needs one GPU since it evaluates a handful of
# modules/coordinates in float64, not a full training loop.
#
# This is the diagonal-only, single-coordinate STE regret test (Prop. 2.3's
# exact special case). See verify_ste_regret_layerwise.sh for the aggregate,
# non-diagonal test over each layer's actual multi-coordinate STE update.
set -euo pipefail

EXPERIMENT_DIR=${EXPERIMENT_DIR:-./exps/large-llama-3-1b-ste-w2}
CHECKPOINT_STEPS=${CHECKPOINT_STEPS:-2000,10000,18000}
MODEL_PRESET=${MODEL_PRESET:-llama-3-1b}
W_BITS=${W_BITS:-2}
MAX_MODULES=${MAX_MODULES:-}
NUM_PER_DECILE=${NUM_PER_DECILE:-20}
NUM_DECILES=${NUM_DECILES:-10}
BLOCK_SIZE=${BLOCK_SIZE:-256}
NUM_CALIB_BLOCKS=${NUM_CALIB_BLOCKS:-2}
CROSS_CHECK_PROBES=${CROSS_CHECK_PROBES:-10}
PATH_HESSIAN_POINTS=${PATH_HESSIAN_POINTS:-5}
DEVICE=${DEVICE:-cuda}
SEED=${SEED:-0}
CACHE_DIR=${CACHE_DIR:-${HF_HOME:-./dataset/.hf_cache}}
OUT_JSON=${OUT_JSON:-${EXPERIMENT_DIR%/}/ste_regret_verification.json}
OUT_CSV=${OUT_CSV:-${EXPERIMENT_DIR%/}/ste_regret_verification.csv}

INCLUDE_REGEX="${INCLUDE_REGEX:-}"
if [[ -z "${INCLUDE_REGEX}" ]]; then
  INCLUDE_REGEX='layers\.(0|7|15)\.(self_attn\.q_proj|mlp\.down_proj)$'
fi

echo "Verifying STE regret hypothesis on ${EXPERIMENT_DIR} (checkpoints ${CHECKPOINT_STEPS}), include_regex='${INCLUDE_REGEX}'"

EXTRA_ARGS=()
if [[ -n "${MAX_MODULES}" ]]; then
  EXTRA_ARGS+=(--max_modules "${MAX_MODULES}")
fi

python src/verify_ste_regret.py coordinate \
  --experiment_dir "${EXPERIMENT_DIR}" \
  --checkpoint_steps "${CHECKPOINT_STEPS}" \
  --model_preset "${MODEL_PRESET}" \
  --w_bits "${W_BITS}" \
  --include_regex "${INCLUDE_REGEX}" \
  --num_per_decile "${NUM_PER_DECILE}" \
  --num_deciles "${NUM_DECILES}" \
  --block_size "${BLOCK_SIZE}" \
  --num_calib_blocks "${NUM_CALIB_BLOCKS}" \
  --cross_check_probes "${CROSS_CHECK_PROBES}" \
  --path_hessian_points "${PATH_HESSIAN_POINTS}" \
  --device "${DEVICE}" \
  --cache_dir "${CACHE_DIR}" \
  --seed "${SEED}" \
  --out_json "${OUT_JSON}" \
  --out_csv "${OUT_CSV}" \
  "${EXTRA_ARGS[@]}"
