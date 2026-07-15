#!/usr/bin/env bash
# Run inside an interactive single-GPU Slurm allocation. Performs paired
# forward/backward passes only; no optimizer step and no checkpoint mutation.
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Run inside an interactive Slurm GPU allocation, e.g.:" >&2
  echo "  salloc --partition=b200-batch --nodes=1 --gpus=1 --mem=64G --time=02:00:00" >&2
  echo "  srun --pty bash" >&2
  exit 1
fi
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "No GPU is visible; enter the allocation with srun --pty bash." >&2
  exit 1
fi

module load miniforge3
module load cuda
source /home/zhang_zhens_neu/miniforge3/etc/profile.d/conda.sh
conda activate qat

cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian

CHECKPOINT=${CHECKPOINT:-./exps/large-llama-3-1b-ste-w2-old/checkpoint-84000}
REINIT_ALPHA=${REINIT_ALPHA:-0.4}
NUM_BATCHES=${NUM_BATCHES:-4}
BLOCK_SIZE=${BLOCK_SIZE:-1024}
CACHE_DIR=${CACHE_DIR:-/work/neu/p2026_0084_neu/dataset/.hf_cache}
OUTPUT_DIR=${OUTPUT_DIR:-${CHECKPOINT%/}/winq_gradient_contribution_alpha_${REINIT_ALPHA}}

export HF_HOME=${HF_HOME:-${CACHE_DIR}}
export HF_HUB_CACHE=${HF_HUB_CACHE:-${HF_HOME}/hub}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-${HF_HOME}/datasets}
export TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}
export TOKENIZERS_PARALLELISM=false

echo "WinQ reactivated-weight gradient contribution"
echo "  checkpoint=${CHECKPOINT}"
echo "  reinit_alpha=${REINIT_ALPHA}"
echo "  calibration=${NUM_BATCHES} x ${BLOCK_SIZE} tokens"
echo "  output_dir=${OUTPUT_DIR}"

python src/analyze_winq_gradient_contribution.py \
  --checkpoint "${CHECKPOINT}" \
  --reinit_alpha "${REINIT_ALPHA}" \
  --num_batches "${NUM_BATCHES}" \
  --block_size "${BLOCK_SIZE}" \
  --device cuda \
  --cache_dir "${CACHE_DIR}" \
  --output_dir "${OUTPUT_DIR}"
