#!/bin/bash
# Run serially inside an interactive single-GPU Slurm allocation.
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" || -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Run inside an interactive Slurm GPU allocation." >&2
  exit 1
fi

module load miniforge3
module load cuda
source /home/zhang_zhens_neu/miniforge3/etc/profile.d/conda.sh
conda activate qat
cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian

python -m py_compile \
  src/analyze_one_step_actual_update_residual.py \
  src/summarize_aqg_actual_update_residual.py

CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-/scratch/zhang_zhens_neu/QAT/checkpoint}
RESULTS_ROOT=${RESULTS_ROOT:-./results/aqg_actual_update_residual}
BITS=${BITS:-"1 2"}
NUM_SEQUENCES=${NUM_SEQUENCES:-1}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1}
BLOCK_SIZE=${BLOCK_SIZE:-2048}
SEED=${SEED:-42}
SKIP_COMPLETED=${SKIP_COMPLETED:-1}
CACHE_DIR=${CACHE_DIR:-/work/neu/p2026_0084_neu/dataset/.hf_cache}

AQG_EXPERIMENT_W1=${AQG_EXPERIMENT_W1:-large-llama-3-1b-aqg-w1a16-sigma0.25-scaleTrue}
STE_EXPERIMENT_W1=${STE_EXPERIMENT_W1:-large-llama-3-1b-ste-w1a16}
AQG_EXPERIMENT_W158=${AQG_EXPERIMENT_W158:-large-llama-3-1b-aqg-w1.58a16-sigma0.25-scaleTrue}
STE_EXPERIMENT_W158=${STE_EXPERIMENT_W158:-large-llama-3-1b-ste-stretched-elastic-v3-w1.58a16}
AQG_EXPERIMENT_W2=${AQG_EXPERIMENT_W2:-large-llama-3-1b-aqg-w2a16-sigma0.25-scaleTrue}
STE_EXPERIMENT_W2=${STE_EXPERIMENT_W2:-large-llama-3-1b-ste-w2a16}

export HF_HOME=${HF_HOME:-${CACHE_DIR}}
export HF_HUB_CACHE=${HF_HUB_CACHE:-${HF_HOME}/hub}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-${HF_HOME}/datasets}
export TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}
export TOKENIZERS_PARALLELISM=false
mkdir -p "${RESULTS_ROOT}" "${HF_HUB_CACHE}" "${HF_DATASETS_CACHE}" "${TRANSFORMERS_CACHE}"

run_one() {
  local experiment=$1 step=$2
  local checkpoint="${CHECKPOINT_ROOT%/}/${experiment}/checkpoint-${step}"
  local output_dir="${RESULTS_ROOT%/}/${experiment}/checkpoint-${step}"
  local output_json="${output_dir}/one_step_actual_update_residual.json"
  if [[ "${SKIP_COMPLETED}" == 1 && -s "${output_json}" ]] && grep -q '"analysis_version": 2' "${output_json}"; then
    echo "  Skip completed ${experiment}/checkpoint-${step}"
    return
  fi
  echo "  Measure ${experiment}/checkpoint-${step}"
  python src/analyze_one_step_actual_update_residual.py \
    --checkpoint "${checkpoint}" \
    --num_sequences "${NUM_SEQUENCES}" \
    --micro_batch_size "${MICRO_BATCH_SIZE}" \
    --block_size "${BLOCK_SIZE}" \
    --device cuda \
    --cache_dir "${CACHE_DIR}" \
    --seed "${SEED}" \
    --output_dir "${output_dir}"
}

summary_args=()
for bit in ${BITS}; do
  case "${bit}" in
    1|1.0) label=W1; aqg=${AQG_EXPERIMENT_W1}; ste=${STE_EXPERIMENT_W1} ;;
    1.58|1.585) label=W1.58; aqg=${AQG_EXPERIMENT_W158}; ste=${STE_EXPERIMENT_W158} ;;
    2|2.0) label=W2; aqg=${AQG_EXPERIMENT_W2}; ste=${STE_EXPERIMENT_W2} ;;
    *) echo "Unsupported bit ${bit}" >&2; exit 2 ;;
  esac
  summary_args+=(--pair "${label}=${aqg},${ste}")
  aqg_dir="${CHECKPOINT_ROOT%/}/${aqg}"
  ste_dir="${CHECKPOINT_ROOT%/}/${ste}"
  [[ -d "${aqg_dir}" && -d "${ste_dir}" ]] || { echo "Missing pair directories for ${label}" >&2; exit 1; }
  while IFS= read -r aqg_checkpoint; do
    step=${aqg_checkpoint##*/checkpoint-}
    ste_checkpoint="${ste_dir}/checkpoint-${step}"
    [[ -d "${ste_checkpoint}" ]] || { echo "Skip unmatched ${label}/checkpoint-${step}"; continue; }
    complete=1
    for checkpoint in "${aqg_checkpoint}" "${ste_checkpoint}"; do
      for required in model.safetensors optimizer.pt training_args.bin streaming_state_complete.json streaming_state_rank0.pt; do
        [[ -f "${checkpoint}/${required}" ]] || complete=0
      done
    done
    [[ "${complete}" == 1 ]] || { echo "Skip incomplete ${label}/checkpoint-${step}"; continue; }
    echo "Pair ${label}/checkpoint-${step}"
    run_one "${aqg}" "${step}"
    run_one "${ste}" "${step}"
  done < <(find "${aqg_dir}" -maxdepth 1 -type d -name 'checkpoint-*' | sort -V)
done

python src/summarize_aqg_actual_update_residual.py \
  --results_root "${RESULTS_ROOT}" \
  --output_dir "${RESULTS_ROOT%/}/summary" \
  "${summary_args[@]}"

echo "Summary: ${RESULTS_ROOT%/}/summary/aqg_ste_actual_residual_summary.csv"
