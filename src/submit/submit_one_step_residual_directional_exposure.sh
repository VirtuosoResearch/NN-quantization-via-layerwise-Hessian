#!/bin/bash
#SBATCH --job-name=residual-exposure
#SBATCH --partition=rtx-batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out

# One checkpoint, one real in-memory checkpoint-optimizer step, and one minimum-Ritz-direction
# exposure measurement. The source checkpoint is never modified.
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Submit with sbatch or run inside an interactive Slurm GPU allocation." >&2
  echo "Do not run this script directly on the login node." >&2
  exit 1
fi
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  echo "This is a non-array single-GPU runner; do not use --array." >&2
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
EXPERIMENT_NAME=${EXPERIMENT_NAME:-large-llama-3-1b-ste-w4a16}
CHECKPOINT_STEP=${CHECKPOINT_STEP:-50000}
CHECKPOINT=${CHECKPOINT:-${CHECKPOINT_ROOT%/}/${EXPERIMENT_NAME}/checkpoint-${CHECKPOINT_STEP}}
RESULTS_ROOT=${RESULTS_ROOT:-./results/one_step_residual_directional_exposure}
OUTPUT_DIR=${OUTPUT_DIR:-${RESULTS_ROOT%/}/${EXPERIMENT_NAME}/checkpoint-${CHECKPOINT_STEP}}

NUM_SEQUENCES=${NUM_SEQUENCES:-1}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1}
BLOCK_SIZE=${BLOCK_SIZE:-2048}
NUM_LANCZOS=${NUM_LANCZOS:-30}
INCLUDE_REGEX=${INCLUDE_REGEX:-}
SEED=${SEED:-42}
CACHE_DIR=${CACHE_DIR:-/work/neu/p2026_0084_neu/dataset/.hf_cache}

for required in model.safetensors optimizer.pt training_args.bin streaming_state_complete.json streaming_state_rank0.pt; do
  if [[ ! -f "${CHECKPOINT}/${required}" ]]; then
    echo "Missing ${CHECKPOINT}/${required}" >&2
    exit 1
  fi
done

export HF_HOME=${HF_HOME:-${CACHE_DIR}}
export HF_HUB_CACHE=${HF_HUB_CACHE:-${HF_HOME}/hub}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-${HF_HOME}/datasets}
export TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}
export TOKENIZERS_PARALLELISM=false
mkdir -p "${HF_HUB_CACHE}" "${HF_DATASETS_CACHE}" "${TRANSFORMERS_CACHE}"

extra_args=()
if [[ -n "${INCLUDE_REGEX}" ]]; then
  extra_args+=(--include_regex "${INCLUDE_REGEX}")
fi

echo "One-step actual residual directional-exposure analysis"
echo "  checkpoint=${CHECKPOINT}"
echo "  diagnostic_batch=${NUM_SEQUENCES} sequences x ${BLOCK_SIZE} tokens"
echo "  micro_batch_size=${MICRO_BATCH_SIZE}"
echo "  lanczos_steps=${NUM_LANCZOS}"
echo "  alpha_endpoint=actual updated alpha"
echo "  output_dir=${OUTPUT_DIR}"

python src/analyze_one_step_residual_directional_exposure.py \
  --checkpoint "${CHECKPOINT}" \
  --num_sequences "${NUM_SEQUENCES}" \
  --micro_batch_size "${MICRO_BATCH_SIZE}" \
  --block_size "${BLOCK_SIZE}" \
  --num_lanczos "${NUM_LANCZOS}" \
  --device cuda \
  --cache_dir "${CACHE_DIR}" \
  --seed "${SEED}" \
  --output_dir "${OUTPUT_DIR}" \
  "${extra_args[@]}"
