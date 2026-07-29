#!/bin/bash
#SBATCH --job-name=hessian-extrema
#SBATCH --partition=rtx-batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out

# Sequentially estimate weight-filtered Hessian spectral endpoints for every
# checkpoint in one experiment. This performs no training or checkpoint writes.
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Submit with sbatch or run inside an interactive Slurm GPU allocation." >&2
  echo "Do not run this script on the login node." >&2
  exit 1
fi
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "The Slurm allocation did not expose a GPU." >&2
  exit 1
fi

module load miniforge3
module load cuda
source /home/zhang_zhens_neu/miniforge3/etc/profile.d/conda.sh
conda activate qat

cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian

CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-/scratch/zhang_zhens_neu/QAT/checkpoint}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-large-llama-3-1b-ste-w2a16}
EXPERIMENT_DIR=${EXPERIMENT_DIR:-${CHECKPOINT_ROOT%/}/${EXPERIMENT_NAME}}
RESULTS_ROOT=${RESULTS_ROOT:-./results/experiment_hessian_extrema}
OUTPUT_DIR=${OUTPUT_DIR:-${RESULTS_ROOT%/}/${EXPERIMENT_NAME}}

# Fixed by this experiment-level endpoint analysis protocol.
NUM_PROBES=2
NUM_LANCZOS=30
EIGENVALUE_WEIGHT_THRESHOLD=1e-9

NUM_BATCHES=${NUM_BATCHES:-1}
BLOCK_SIZE=${BLOCK_SIZE:-2048}
SEED=${SEED:-42}
CACHE_DIR=${CACHE_DIR:-/work/neu/p2026_0084_neu/dataset/.hf_cache}
INCLUDE_CHECKPOINT_ZERO=${INCLUDE_CHECKPOINT_ZERO:-0}
SKIP_EXISTING=${SKIP_EXISTING:-1}
INCLUDE_REGEX=${INCLUDE_REGEX:-}
EXCLUDE_REGEX=${EXCLUDE_REGEX:-}

if [[ ! -f "${EXPERIMENT_DIR%/}/large_run_config.json" ]]; then
  echo "Missing experiment run config: ${EXPERIMENT_DIR%/}/large_run_config.json" >&2
  exit 1
fi
if [[ "${INCLUDE_CHECKPOINT_ZERO}" != "0" && "${INCLUDE_CHECKPOINT_ZERO}" != "1" ]]; then
  echo "INCLUDE_CHECKPOINT_ZERO must be 0 or 1." >&2
  exit 1
fi
if [[ "${SKIP_EXISTING}" != "0" && "${SKIP_EXISTING}" != "1" ]]; then
  echo "SKIP_EXISTING must be 0 or 1." >&2
  exit 1
fi

export HF_HOME=${HF_HOME:-${CACHE_DIR}}
export HF_HUB_CACHE=${HF_HUB_CACHE:-${HF_HOME}/hub}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-${HF_HOME}/datasets}
export TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}
export TOKENIZERS_PARALLELISM=false
mkdir -p "${HF_HUB_CACHE}" "${HF_DATASETS_CACHE}" "${TRANSFORMERS_CACHE}"

STEP_ARRAY=()
if [[ "${INCLUDE_CHECKPOINT_ZERO}" == "1" ]]; then
  STEP_ARRAY+=(0)
fi
while IFS= read -r checkpoint_dir; do
  checkpoint_name=${checkpoint_dir##*/}
  step=${checkpoint_name#checkpoint-}
  if [[ ! "${step}" =~ ^[0-9]+$ ]] || [[ "${step}" == "0" ]]; then
    continue
  fi
  if [[ ! -f "${checkpoint_dir}/model.safetensors" ]]; then
    echo "Missing checkpoint model: ${checkpoint_dir}/model.safetensors" >&2
    exit 1
  fi
  if [[ ! -f "${checkpoint_dir}/streaming_state_complete.json" || ! -f "${checkpoint_dir}/streaming_state_rank0.pt" ]]; then
    echo "Checkpoint lacks completed streaming state: ${checkpoint_dir}" >&2
    exit 1
  fi
  STEP_ARRAY+=("${step}")
done < <(find "${EXPERIMENT_DIR}" -mindepth 1 -maxdepth 1 -type d -name 'checkpoint-*' -print | sort -V)

if [[ ${#STEP_ARRAY[@]} -eq 0 ]]; then
  echo "No checkpoints found under ${EXPERIMENT_DIR}." >&2
  exit 1
fi

extra_args=()
if [[ -n "${INCLUDE_REGEX}" ]]; then
  extra_args+=(--include_regex "${INCLUDE_REGEX}")
fi
if [[ -n "${EXCLUDE_REGEX}" ]]; then
  extra_args+=(--exclude_regex "${EXCLUDE_REGEX}")
fi

echo "Experiment checkpoint Hessian extrema"
echo "  experiment=${EXPERIMENT_NAME}"
echo "  experiment_dir=${EXPERIMENT_DIR}"
echo "  checkpoint_steps=${STEP_ARRAY[*]}"
echo "  output_dir=${OUTPUT_DIR}"
echo "  SLQ=${NUM_PROBES} probes x ${NUM_LANCZOS} Lanczos steps"
echo "  quadrature_weight_filter=weight > ${EIGENVALUE_WEIGHT_THRESHOLD}"
echo "  calibration=${NUM_BATCHES} x ${BLOCK_SIZE} tokens"
echo "  skip_existing=${SKIP_EXISTING}"

completed=0
skipped=0
for index in "${!STEP_ARRAY[@]}"; do
  step=${STEP_ARRAY[index]}
  checkpoint="${EXPERIMENT_DIR%/}/checkpoint-${step}"
  checkpoint_output="${OUTPUT_DIR%/}/checkpoint-${step}"
  result_json="${checkpoint_output}/surrogate_hessian_slq.json"

  if [[ "${SKIP_EXISTING}" == "1" && -f "${result_json}" ]] && \
     jq -e \
       --argjson probes "${NUM_PROBES}" \
       --argjson lanczos "${NUM_LANCZOS}" \
       --argjson batches "${NUM_BATCHES}" \
       --argjson block_size "${BLOCK_SIZE}" \
       --argjson threshold "${EIGENVALUE_WEIGHT_THRESHOLD}" \
       '.num_probes == $probes and
        .num_lanczos == $lanczos and
        .num_batches == $batches and
        .block_size == $block_size and
        .spectrum.eigenvalue_weight_threshold == $threshold' \
       "${result_json}" >/dev/null; then
    skipped=$((skipped + 1))
    echo "[$((index + 1))/${#STEP_ARRAY[@]}] Skip compatible checkpoint-${step}"
    continue
  fi

  echo "[$((index + 1))/${#STEP_ARRAY[@]}] Analyze checkpoint-${step}"
  python src/analyze_checkpoint_surrogate_hessian_spectrum.py \
    --checkpoint "${checkpoint}" \
    --num_lanczos "${NUM_LANCZOS}" \
    --num_probes "${NUM_PROBES}" \
    --num_batches "${NUM_BATCHES}" \
    --block_size "${BLOCK_SIZE}" \
    --seed "${SEED}" \
    --device cuda \
    --cache_dir "${CACHE_DIR}" \
    --eigenvalue_weight_threshold "${EIGENVALUE_WEIGHT_THRESHOLD}" \
    --output_dir "${checkpoint_output}" \
    --no_plot \
    "${extra_args[@]}"
  completed=$((completed + 1))
done

python src/summarize_experiment_hessian_extrema.py \
  --experiment_name "${EXPERIMENT_NAME}" \
  --results_dir "${OUTPUT_DIR}" \
  --checkpoint_steps "${STEP_ARRAY[*]}" \
  --weight_threshold "${EIGENVALUE_WEIGHT_THRESHOLD}" \
  --num_probes "${NUM_PROBES}" \
  --num_lanczos "${NUM_LANCZOS}"

echo "Finished: completed=${completed}, skipped=${skipped}, total=${#STEP_ARRAY[@]}"
