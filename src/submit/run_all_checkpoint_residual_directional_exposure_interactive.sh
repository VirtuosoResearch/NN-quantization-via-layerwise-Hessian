#!/bin/bash
# Run inside an interactive single-GPU Slurm allocation. No sbatch/array.
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" || -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Run this script inside an interactive Slurm GPU allocation." >&2
  exit 1
fi

module load miniforge3
module load cuda
source /home/zhang_zhens_neu/miniforge3/etc/profile.d/conda.sh
conda activate qat
cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian

CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-/scratch/zhang_zhens_neu/QAT/checkpoint}
RESULTS_ROOT=${RESULTS_ROOT:-./results/one_step_residual_directional_exposure}
EXPERIMENTS=${EXPERIMENTS:-"large-llama-3-1b-ste-w1a16 large-llama-3-1b-ste-w2a16 large-llama-3-1b-ste-w4a16"}
NUM_SEQUENCES=${NUM_SEQUENCES:-1}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1}
BLOCK_SIZE=${BLOCK_SIZE:-2048}
NUM_LANCZOS=${NUM_LANCZOS:-30}
SEED=${SEED:-42}
KAPPA_FLOOR=${KAPPA_FLOOR:-0.1}
CACHE_DIR=${CACHE_DIR:-/work/neu/p2026_0084_neu/dataset/.hf_cache}
SKIP_COMPLETED=${SKIP_COMPLETED:-1}

export HF_HOME=${HF_HOME:-${CACHE_DIR}}
export HF_HUB_CACHE=${HF_HUB_CACHE:-${HF_HOME}/hub}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-${HF_HOME}/datasets}
export TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}
export TOKENIZERS_PARALLELISM=false
mkdir -p "${RESULTS_ROOT}" "${HF_HUB_CACHE}" "${HF_DATASETS_CACHE}" "${TRANSFORMERS_CACHE}"

index=0
for experiment in ${EXPERIMENTS}; do
  experiment_dir="${CHECKPOINT_ROOT%/}/${experiment}"
  if [[ ! -d "${experiment_dir}" ]]; then
    echo "Missing experiment directory: ${experiment_dir}" >&2
    exit 1
  fi
  while IFS= read -r checkpoint; do
    step=${checkpoint##*/checkpoint-}
    missing=0
    for required in model.safetensors optimizer.pt training_args.bin streaming_state_complete.json streaming_state_rank0.pt; do
      if [[ ! -f "${checkpoint}/${required}" ]]; then
        echo "Skip incomplete checkpoint ${checkpoint}: missing ${required}" >&2
        missing=1
        break
      fi
    done
    if [[ "${missing}" == 1 ]]; then
      continue
    fi
    output_dir="${RESULTS_ROOT%/}/${experiment}/checkpoint-${step}"
    output_json="${output_dir}/one_step_residual_directional_exposure.json"
    index=$((index + 1))
    if [[ "${SKIP_COMPLETED}" == 1 && -s "${output_json}" ]] && \
       grep -q '"analysis_version": 2' "${output_json}"; then
      echo "[${index}] Skip completed ${experiment}/checkpoint-${step}"
      continue
    fi
    echo "[${index}] Analyze ${experiment}/checkpoint-${step}"
    python src/analyze_one_step_residual_directional_exposure.py \
      --checkpoint "${checkpoint}" \
      --num_sequences "${NUM_SEQUENCES}" \
      --micro_batch_size "${MICRO_BATCH_SIZE}" \
      --block_size "${BLOCK_SIZE}" \
      --num_lanczos "${NUM_LANCZOS}" \
      --device cuda \
      --cache_dir "${CACHE_DIR}" \
      --seed "${SEED}" \
      --output_dir "${output_dir}"
  done < <(find "${experiment_dir}" -maxdepth 1 -type d -name 'checkpoint-*' | sort -V)
done

python src/summarize_residual_directional_exposure.py \
  --results_root "${RESULTS_ROOT}" \
  --output_dir "${RESULTS_ROOT%/}/summary" \
  --kappa_floor "${KAPPA_FLOOR}"

echo "Summary: ${RESULTS_ROOT%/}/summary/directional_exposure_experiment_summary.csv"
