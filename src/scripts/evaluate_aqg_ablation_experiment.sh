#!/usr/bin/env bash
set -euo pipefail

EXPERIMENT_NAME=${EXPERIMENT_NAME:?Set EXPERIMENT_NAME.}
CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-/scratch/zhang_zhens_neu/QAT/checkpoint}
RESULTS_ROOT=${RESULTS_ROOT:-./results/aqg_ablation}
FINAL_STEP=${FINAL_STEP:-240000}
ALIGNMENT_CHECKPOINT_STEPS=${ALIGNMENT_CHECKPOINT_STEPS:-"60000 100000 140000 180000 220000"}
CACHE_DIR=${CACHE_DIR:-/work/neu/p2026_0084_neu/dataset/.hf_cache}
SKIP_EXISTING=${SKIP_EXISTING:-1}

experiment_dir="${CHECKPOINT_ROOT%/}/${EXPERIMENT_NAME}"
final_checkpoint="${experiment_dir%/}/checkpoint-${FINAL_STEP}"
if [[ ! -d "${final_checkpoint}" ]]; then
  echo "Final checkpoint not found: ${final_checkpoint}" >&2
  exit 1
fi

export HF_HOME=${HF_HOME:-${CACHE_DIR}}
export HF_HUB_CACHE=${HF_HUB_CACHE:-${HF_HOME}/hub}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-${HF_HOME}/datasets}
export TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}
export TOKENIZERS_PARALLELISM=false
mkdir -p "${HF_HUB_CACHE}" "${HF_DATASETS_CACHE}" "${TRANSFORMERS_CACHE}"

benchmark_dir="${RESULTS_ROOT%/}/${EXPERIMENT_NAME}/checkpoint-${FINAL_STEP}"
benchmark_result="${benchmark_dir}/benchmark_eval_results.json"
benchmark_marker="${benchmark_dir}/.benchmark-eval-complete"
mkdir -p "${benchmark_dir}"
if [[ "${SKIP_EXISTING}" != 1 || ! -s "${benchmark_result}" || ! -f "${benchmark_marker}" ]]; then
  python src/large_eval.py \
    --checkpoint_dir "${final_checkpoint}" \
    --tasks "${TASKS:-wikitext,arc_easy,arc_challenge,boolq,piqa,social_iqa,hellaswag,openbookqa,winogrande}" \
    --num_fewshot 0 \
    --batch_size "${EVAL_BATCH_SIZE:-16}" \
    --max_length "${MAX_LENGTH:-2048}" \
    --bootstrap_iters 0 \
    --bf16 True \
    --device cuda \
    --cache_dir "${CACHE_DIR}" \
    --output_path "${benchmark_result}" \
    --log_to_wandb False
  touch "${benchmark_marker}"
fi

for step in ${ALIGNMENT_CHECKPOINT_STEPS}; do
  checkpoint="${experiment_dir%/}/checkpoint-${step}"
  output_dir="${RESULTS_ROOT%/}/${EXPERIMENT_NAME}/checkpoint-${step}/alignment"
  result="${output_dir}/one_step_actual_update_residual.json"
  result_marker="${output_dir}/.alignment-complete"
  if [[ ! -d "${checkpoint}" ]]; then
    echo "Alignment checkpoint not found: ${checkpoint}" >&2
    exit 1
  fi
  if [[ "${SKIP_EXISTING}" == 1 && -s "${result}" && -f "${result_marker}" ]]; then
    continue
  fi
  python src/analyze_one_step_actual_update_residual.py \
    --checkpoint "${checkpoint}" \
    --qat_baseline_override native \
    --num_sequences "${NUM_SEQUENCES:-8}" \
    --micro_batch_size "${MICRO_BATCH_SIZE:-1}" \
    --block_size "${BLOCK_SIZE:-128}" \
    --device cuda \
    --cache_dir "${CACHE_DIR}" \
    --seed "${SEED:-42}" \
    --skip_q_hessian_quadratic_form \
    --output_dir "${output_dir}"
  touch "${result_marker}"
done

python src/summarize_aqg_ablation.py \
  --checkpoint_root "${CHECKPOINT_ROOT}" \
  --results_root "${RESULTS_ROOT}" \
  --experiment "${EXPERIMENT_NAME}" \
  --output_csv "${RESULTS_ROOT%/}/${EXPERIMENT_NAME}/summary.csv" \
  --output_json "${RESULTS_ROOT%/}/${EXPERIMENT_NAME}/summary.json"
