#!/bin/bash
# Run serially inside an interactive single-GPU Slurm allocation.
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" || -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Run inside an interactive Slurm GPU allocation, not on the login node." >&2
  exit 1
fi
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  echo "This is a serial non-array runner." >&2
  exit 1
fi

module load miniforge3
module load cuda
source /home/zhang_zhens_neu/miniforge3/etc/profile.d/conda.sh
conda activate qat
cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian

python -m py_compile \
  src/analyze_one_step_actual_update_residual.py \
  src/analyze_one_step_residual_directional_exposure.py \
  src/summarize_surrogate_linearization_error.py

CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-/scratch/zhang_zhens_neu/QAT/checkpoint}
RESULTS_ROOT=${RESULTS_ROOT:-./results/surrogate_linearization_error}
STATE_EXPERIMENTS=${STATE_EXPERIMENTS:-"large-llama-3-1b-ste-w1a16 large-llama-3-1b-ste-w2a16 large-llama-3-1b-ste-w4a16"}
BACKWARD_RULES=${BACKWARD_RULES:-"ste aqg"}
CHECKPOINT_STEPS=${CHECKPOINT_STEPS:-"10000 20000 30000 40000 50000"}
NUM_SEQUENCES=${NUM_SEQUENCES:-8}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1}
BLOCK_SIZE=${BLOCK_SIZE:-2048}
INCLUDE_REGEX=${INCLUDE_REGEX:-}
SEED=${SEED:-42}
GRADIENT_STORAGE_DTYPE=${GRADIENT_STORAGE_DTYPE:-bfloat16}
SKIP_Q_HESSIAN_QUADRATIC_FORM=${SKIP_Q_HESSIAN_QUADRATIC_FORM:-0}
AQG_SIGMA_STEP_RATIO_W1=${AQG_SIGMA_STEP_RATIO_W1:-0.25}
AQG_SIGMA_STEP_RATIO_W2=${AQG_SIGMA_STEP_RATIO_W2:-0.15}
AQG_SIGMA_STEP_RATIO_W4=${AQG_SIGMA_STEP_RATIO_W4:-0.25}
SKIP_EXISTING=${SKIP_EXISTING:-1}
CACHE_DIR=${CACHE_DIR:-/work/neu/p2026_0084_neu/dataset/.hf_cache}

export HF_HOME=${HF_HOME:-${CACHE_DIR}}
export HF_HUB_CACHE=${HF_HUB_CACHE:-${HF_HOME}/hub}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-${HF_HOME}/datasets}
export TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}
export TOKENIZERS_PARALLELISM=false
mkdir -p \
  "${RESULTS_ROOT}" \
  "${HF_HUB_CACHE}" \
  "${HF_DATASETS_CACHE}" \
  "${TRANSFORMERS_CACHE}"

read -r -a experiments <<< "${STATE_EXPERIMENTS}"
read -r -a backward_rules <<< "${BACKWARD_RULES}"
read -r -a steps <<< "${CHECKPOINT_STEPS}"
extra_args=()
if [[ -n "${INCLUDE_REGEX}" ]]; then
  extra_args+=(--include_regex "${INCLUDE_REGEX}")
fi

echo "Same-state surrogate linearization error measurement"
echo "  states=${STATE_EXPERIMENTS}"
echo "  backward_rules=${BACKWARD_RULES}"
echo "  checkpoint_steps=${CHECKPOINT_STEPS}"
echo "  D_sur=<native surrogate gradient, actual AdamW parameter delta>"
echo "  D_Q=<grad_Q L, actual hard-quantized delta Q>"
echo "  eta_Q=-D_Q/||grad_Q L||^2"
echo "  eta_sur^Q=-D_sur/||grad_Q L||^2"
echo "  Delta Q=-eta_Q*grad_Q L+z, with <grad_Q L,z>=0"
echo "  K_Q=-Delta Q^T Hessian_Q L(Q_old) Delta Q"
echo "  skip_q_hessian_quadratic_form=${SKIP_Q_HESSIAN_QUADRATIC_FORM}"
echo "  gradients are saved under each source checkpoint"
echo "  gradient_storage_dtype=${GRADIENT_STORAGE_DTYPE}"

completed=0
skipped=0
unavailable=0
for experiment in "${experiments[@]}"; do
  case "${experiment}" in
    *w1a16*) aqg_sigma_step_ratio=${AQG_SIGMA_STEP_RATIO_W1} ;;
    *w2a16*) aqg_sigma_step_ratio=${AQG_SIGMA_STEP_RATIO_W2} ;;
    *w4a16*) aqg_sigma_step_ratio=${AQG_SIGMA_STEP_RATIO_W4} ;;
    *)
      echo "Cannot infer bit-width from experiment ${experiment}" >&2
      exit 2
      ;;
  esac
  for step in "${steps[@]}"; do
    checkpoint="${CHECKPOINT_ROOT%/}/${experiment}/checkpoint-${step}"
    if [[ ! -d "${checkpoint}" ]]; then
      unavailable=$((unavailable + 1))
      continue
    fi
    complete=1
    for required in model.safetensors optimizer.pt training_args.bin streaming_state_complete.json streaming_state_rank0.pt; do
      [[ -f "${checkpoint}/${required}" ]] || complete=0
    done
    if [[ "${complete}" != 1 ]]; then
      echo "Skip incomplete ${experiment}/checkpoint-${step}"
      unavailable=$((unavailable + 1))
      continue
    fi

    gradient_root="${checkpoint}/diagnostic_gradients/surrogate_linearization/seed-${SEED}-nseq-${NUM_SEQUENCES}-mb-${MICRO_BATCH_SIZE}-block-${BLOCK_SIZE}"
    for backward in "${backward_rules[@]}"; do
      output_dir="${RESULTS_ROOT%/}/${experiment}/checkpoint-${step}/backward-${backward}"
      result="${output_dir}/checkpoint_q_directional_derivative.json"
      gradient_manifest="${gradient_root}/backward-${backward}/manifest.json"
      q_gradient_manifest="${gradient_root}/q-gradient/manifest.json"
      configuration_matches=1
      if [[ "${backward}" == "aqg" && -s "${result}" ]] \
        && ! grep -q \
          "\"sigma_step_ratio\": ${aqg_sigma_step_ratio}" \
          "${result}"; then
        configuration_matches=0
      fi
      if [[ "${SKIP_EXISTING}" == 1 \
        && "${configuration_matches}" == 1 \
        && -s "${result}" \
        && -s "${gradient_manifest}" \
        && -s "${q_gradient_manifest}" ]] \
        && grep -q '"analysis_version": 7' "${result}"; then
        echo "Skip existing ${experiment}/checkpoint-${step}/backward-${backward}"
        skipped=$((skipped + 1))
        continue
      fi

      echo "Measure ${experiment}/checkpoint-${step} with ${backward} backward"
      hessian_args=()
      if [[ "${SKIP_Q_HESSIAN_QUADRATIC_FORM}" == 1 ]]; then
        hessian_args+=(--skip_q_hessian_quadratic_form)
      fi
      python src/analyze_one_step_actual_update_residual.py \
        --checkpoint "${checkpoint}" \
        --qat_baseline_override "${backward}" \
        --num_sequences "${NUM_SEQUENCES}" \
        --micro_batch_size "${MICRO_BATCH_SIZE}" \
        --block_size "${BLOCK_SIZE}" \
        --device cuda \
        --cache_dir "${CACHE_DIR}" \
        --seed "${SEED}" \
        --aqg_sigma_step_ratio_override "${aqg_sigma_step_ratio}" \
        --gradient_output_dir "${gradient_root}" \
        --gradient_storage_dtype "${GRADIENT_STORAGE_DTYPE}" \
        --output_dir "${output_dir}" \
        "${hessian_args[@]}" \
        "${extra_args[@]}"
      completed=$((completed + 1))
    done
  done
done

python src/summarize_surrogate_linearization_error.py \
  --results_root "${RESULTS_ROOT}"
echo "Finished: completed=${completed}, skipped=${skipped}, unavailable=${unavailable}"
