#!/bin/bash
# Serial runner for an interactive single-GPU Slurm allocation.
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

CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-/scratch/zhang_zhens_neu/QAT/checkpoint}
RESULTS_ROOT=${RESULTS_ROOT:-./results/alignment_gap_kappa}
STATE_EXPERIMENTS=${STATE_EXPERIMENTS:-"large-llama-3-1b-ste-w1a16 large-llama-3-1b-ste-w2a16 large-llama-3-1b-ste-w4a16"}
BACKWARD_RULES=${BACKWARD_RULES:-"ste aqg"}
CHECKPOINT_STEPS=${CHECKPOINT_STEPS:-"10000 20000 30000 40000 50000"}
NUM_SEQUENCES=${NUM_SEQUENCES:-8}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1}
BLOCK_SIZE=${BLOCK_SIZE:-2048}
NUM_LANCZOS=${NUM_LANCZOS:-30}
INCLUDE_REGEX=${INCLUDE_REGEX:-}
SEED=${SEED:-42}
AQG_SIGMA_STEP_RATIO_W1=${AQG_SIGMA_STEP_RATIO_W1:-0.25}
AQG_SIGMA_STEP_RATIO_W2=${AQG_SIGMA_STEP_RATIO_W2:-0.15}
AQG_SIGMA_STEP_RATIO_W4=${AQG_SIGMA_STEP_RATIO_W4:-0.25}
RITZ_CACHE_DTYPE=${RITZ_CACHE_DTYPE:-float32}
USE_RITZ_CACHE=${USE_RITZ_CACHE:-0}
KEEP_RITZ_CACHE=${KEEP_RITZ_CACHE:-0}
SKIP_EXISTING=${SKIP_EXISTING:-1}
CACHE_DIR=${CACHE_DIR:-/work/neu/p2026_0084_neu/dataset/.hf_cache}
RITZ_CACHE_ROOT=${RITZ_CACHE_ROOT:-/scratch/zhang_zhens_neu/QAT/diagnostic_cache/alignment_gap_kappa_ritz}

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
if [[ "${USE_RITZ_CACHE}" == 1 ]]; then
  mkdir -p "${RITZ_CACHE_ROOT}"
fi

read -r -a experiments <<< "${STATE_EXPERIMENTS}"
read -r -a backward_rules <<< "${BACKWARD_RULES}"
read -r -a steps <<< "${CHECKPOINT_STEPS}"
extra_args=()
if [[ -n "${INCLUDE_REGEX}" ]]; then
  extra_args+=(--include_regex "${INCLUDE_REGEX}")
fi

echo "Normalized-alignment-gap directional relation"
echo "  A=(D_Q-D_sur)/(|D_Q|+|D_sur|)"
echo "  nu=v_min^T(DeltaQ_actual+eta*grad_Q L)"
echo "  kappa_A_hat=sqrt(sum_t nu_t^2/sum_t A_t^2)"
echo "  states=${STATE_EXPERIMENTS}"
echo "  backward_rules=${BACKWARD_RULES}"
echo "  checkpoint_steps=${CHECKPOINT_STEPS}"
echo "  diagnostic_batch=${NUM_SEQUENCES}x${BLOCK_SIZE}"
echo "  lanczos_steps=${NUM_LANCZOS}"
echo "  use_ritz_cache=${USE_RITZ_CACHE}"
if [[ "${USE_RITZ_CACHE}" == 1 ]]; then
  echo "  temporary_ritz_cache_root=${RITZ_CACHE_ROOT}"
fi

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

    ritz_cache="${RITZ_CACHE_ROOT%/}/${experiment}/checkpoint-${step}"
    for backward in "${backward_rules[@]}"; do
      output_dir="${RESULTS_ROOT%/}/${experiment}/checkpoint-${step}/backward-${backward}"
      result="${output_dir}/alignment_gap_kappa.json"
      if [[ "${SKIP_EXISTING}" == 1 && -s "${result}" ]] \
        && grep -q '"analysis_version": 1' "${result}"; then
        echo "Skip existing ${experiment}/checkpoint-${step}/backward-${backward}"
        skipped=$((skipped + 1))
        continue
      fi
      echo "Measure ${experiment}/checkpoint-${step}/backward-${backward}"
      ritz_cache_args=()
      if [[ "${USE_RITZ_CACHE}" == 1 ]]; then
        ritz_cache_args+=(
          --ritz_cache_dir "${ritz_cache}"
          --ritz_cache_dtype "${RITZ_CACHE_DTYPE}"
        )
      fi
      python src/analyze_alignment_gap_kappa.py \
        --checkpoint "${checkpoint}" \
        --qat_baseline_override "${backward}" \
        --aqg_sigma_step_ratio_override "${aqg_sigma_step_ratio}" \
        --num_sequences "${NUM_SEQUENCES}" \
        --micro_batch_size "${MICRO_BATCH_SIZE}" \
        --block_size "${BLOCK_SIZE}" \
        --num_lanczos "${NUM_LANCZOS}" \
        --device cuda \
        --cache_dir "${CACHE_DIR}" \
        --seed "${SEED}" \
        --output_dir "${output_dir}" \
        "${ritz_cache_args[@]}" \
        "${extra_args[@]}"
      completed=$((completed + 1))
    done
    if [[ "${USE_RITZ_CACHE}" == 1 && "${KEEP_RITZ_CACHE}" != 1 ]]; then
      rm -rf "${ritz_cache}"
    fi
  done
done

python src/summarize_alignment_gap_kappa.py \
  --results_root "${RESULTS_ROOT}"
echo "Finished: completed=${completed}, skipped=${skipped}, unavailable=${unavailable}"
echo "Summary: ${RESULTS_ROOT%/}/alignment_gap_kappa_summary.csv"
