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
  src/summarize_w4_aqg_sigma_sweep.py

CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-/scratch/zhang_zhens_neu/QAT/checkpoint}
EXPERIMENT=${EXPERIMENT:-large-llama-3-1b-ste-w4a16}
RESULTS_ROOT=${RESULTS_ROOT:-./results/w4_aqg_sigma_sweep}
CHECKPOINT_STEPS=${CHECKPOINT_STEPS:-30000}
SIGMA_VALUES=${SIGMA_VALUES:-"0.025 0.05 0.075 0.10 0.15 0.20 0.25 0.35 0.50"}
NUM_SEQUENCES=${NUM_SEQUENCES:-8}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1}
BLOCK_SIZE=${BLOCK_SIZE:-2048}
SEED=${SEED:-42}
SKIP_EXISTING=${SKIP_EXISTING:-1}
CACHE_DIR=${CACHE_DIR:-/work/neu/p2026_0084_neu/dataset/.hf_cache}

export HF_HOME=${HF_HOME:-${CACHE_DIR}}
export HF_HUB_CACHE=${HF_HUB_CACHE:-${HF_HOME}/hub}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-${HF_HOME}/datasets}
export TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}
export TOKENIZERS_PARALLELISM=false
mkdir -p "${RESULTS_ROOT}"

read -r -a steps <<< "${CHECKPOINT_STEPS}"
read -r -a sigmas <<< "${SIGMA_VALUES}"

echo "W4 AQG sigma sweep against same-state STE"
echo "  experiment=${EXPERIMENT}"
echo "  checkpoint_steps=${CHECKPOINT_STEPS}"
echo "  sigma_values=${SIGMA_VALUES}"
echo "  selection_metric=mean absolute difference between A_aqg and A_ste"
echo "  q-Hessian quadratic form is skipped"

for step in "${steps[@]}"; do
  checkpoint="${CHECKPOINT_ROOT%/}/${EXPERIMENT}/checkpoint-${step}"
  if [[ ! -d "${checkpoint}" ]]; then
    echo "Missing ${checkpoint}" >&2
    exit 2
  fi

  ste_output="${RESULTS_ROOT%/}/checkpoint-${step}/backward-ste"
  ste_result="${ste_output}/one_step_actual_update_residual.json"
  if [[ "${SKIP_EXISTING}" != 1 || ! -s "${ste_result}" ]]; then
    echo "Measure checkpoint-${step}: STE reference"
    python src/analyze_one_step_actual_update_residual.py \
      --checkpoint "${checkpoint}" \
      --qat_baseline_override ste \
      --num_sequences "${NUM_SEQUENCES}" \
      --micro_batch_size "${MICRO_BATCH_SIZE}" \
      --block_size "${BLOCK_SIZE}" \
      --device cuda \
      --cache_dir "${CACHE_DIR}" \
      --seed "${SEED}" \
      --skip_q_hessian_quadratic_form \
      --output_dir "${ste_output}"
  else
    echo "Skip existing checkpoint-${step}: STE reference"
  fi

  for sigma in "${sigmas[@]}"; do
    sigma_tag=${sigma//./p}
    aqg_output="${RESULTS_ROOT%/}/checkpoint-${step}/sigma-${sigma_tag}/backward-aqg"
    aqg_result="${aqg_output}/one_step_actual_update_residual.json"
    if [[ "${SKIP_EXISTING}" == 1 && -s "${aqg_result}" ]]; then
      echo "Skip existing checkpoint-${step}: AQG sigma=${sigma}"
      continue
    fi
    echo "Measure checkpoint-${step}: AQG sigma=${sigma}"
    python src/analyze_one_step_actual_update_residual.py \
      --checkpoint "${checkpoint}" \
      --qat_baseline_override aqg \
      --aqg_sigma_step_ratio_override "${sigma}" \
      --num_sequences "${NUM_SEQUENCES}" \
      --micro_batch_size "${MICRO_BATCH_SIZE}" \
      --block_size "${BLOCK_SIZE}" \
      --device cuda \
      --cache_dir "${CACHE_DIR}" \
      --seed "${SEED}" \
      --skip_q_hessian_quadratic_form \
      --output_dir "${aqg_output}"
  done
done

python src/summarize_w4_aqg_sigma_sweep.py --results_root "${RESULTS_ROOT}"
