#!/usr/bin/env bash
# Env-var-driven wrapper around `src/verify_ste_regret.py layer`.
#
# Auxiliary aggregate checkpoint-displacement diagnostic: for each layer,
# uses Delta q = q(checkpoint B) - q(checkpoint A), so it captures cross-coordinate
# curvature terms the single-coordinate test (verify_ste_regret.sh) discards
# by construction. Cheaper too: ~2 forward passes + 1 backward + 1 HVP per
# layer per checkpoint pair, vs. hundreds of forward passes per layer.
#
# CHECKPOINT_STEPS is sorted and consecutive pairs are formed, e.g.
# "2000,10000,18000" -> pairs (2000,10000) and (10000,18000). Pass more
# steps (e.g. every saved checkpoint) for a finer-grained trend over
# training. Because the interval uses Adam, may span multiple steps, and may
# change learned clip values, this is not the revised draft's vanilla
# one-step action. Use verify_ste_regret_one_step.sh for the primary test.
set -euo pipefail

EXPERIMENT_DIR=${EXPERIMENT_DIR:-./exps/large-llama-3-1b-ste-w2}
CHECKPOINT_STEPS=${CHECKPOINT_STEPS:-2000,10000,18000}
MODEL_PRESET=${MODEL_PRESET:-llama-3-1b}
W_BITS=${W_BITS:-2}
MAX_MODULES=${MAX_MODULES:-}
BLOCK_SIZE=${BLOCK_SIZE:-256}
NUM_CALIB_BLOCKS=${NUM_CALIB_BLOCKS:-2}
HVP_CROSS_CHECK_ENABLED=${HVP_CROSS_CHECK_ENABLED:-True}
PATH_HESSIAN_POINTS=${PATH_HESSIAN_POINTS:-5}
DEVICE=${DEVICE:-cuda}
CACHE_DIR=${CACHE_DIR:-${HF_HOME:-./dataset/.hf_cache}}
OUT_JSON=${OUT_JSON:-${EXPERIMENT_DIR%/}/ste_regret_verification_layerwise.json}
OUT_CSV=${OUT_CSV:-${EXPERIMENT_DIR%/}/ste_regret_verification_layerwise.csv}

INCLUDE_REGEX="${INCLUDE_REGEX:-}"
if [[ -z "${INCLUDE_REGEX}" ]]; then
  INCLUDE_REGEX='layers\.(0|7|15)\.(self_attn\.q_proj|mlp\.down_proj)$'
fi

echo "Verifying layer-level STE regret on ${EXPERIMENT_DIR} (checkpoint pairs from ${CHECKPOINT_STEPS}), include_regex='${INCLUDE_REGEX}'"

EXTRA_ARGS=()
if [[ -n "${MAX_MODULES}" ]]; then
  EXTRA_ARGS+=(--max_modules "${MAX_MODULES}")
fi

python src/verify_ste_regret.py layer \
  --experiment_dir "${EXPERIMENT_DIR}" \
  --checkpoint_steps "${CHECKPOINT_STEPS}" \
  --model_preset "${MODEL_PRESET}" \
  --w_bits "${W_BITS}" \
  --include_regex "${INCLUDE_REGEX}" \
  --block_size "${BLOCK_SIZE}" \
  --num_calib_blocks "${NUM_CALIB_BLOCKS}" \
  --hvp_cross_check_enabled "${HVP_CROSS_CHECK_ENABLED}" \
  --path_hessian_points "${PATH_HESSIAN_POINTS}" \
  --device "${DEVICE}" \
  --cache_dir "${CACHE_DIR}" \
  --out_json "${OUT_JSON}" \
  --out_csv "${OUT_CSV}" \
  "${EXTRA_ARGS[@]}"
