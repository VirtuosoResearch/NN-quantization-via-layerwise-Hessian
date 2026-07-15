#!/usr/bin/env bash
# Run inside an interactive single-GPU Slurm allocation. This only reads
# checkpoints and performs deterministic tensor operations; it does not train.
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Run this script inside an interactive Slurm compute allocation, e.g.:" >&2
  echo "  salloc --partition=b200-batch --nodes=1 --gpus=1 --mem=64G --time=02:00:00" >&2
  echo "  srun --pty bash" >&2
  echo "  bash src/scripts/run_winq_clip_activation_single_gpu.sh" >&2
  exit 1
fi

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "No GPU is visible; enter the allocated compute shell with srun --pty bash." >&2
  exit 1
fi

module load miniforge3
module load cuda
source /home/zhang_zhens_neu/miniforge3/etc/profile.d/conda.sh
conda activate qat

cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian

EXPERIMENT_DIR=${EXPERIMENT_DIR:-./exps/large-llama-3-1b-ste-w2-old}
REINIT_ALPHA=${REINIT_ALPHA:-0.4}
OUTPUT_DIR=${OUTPUT_DIR:-${EXPERIMENT_DIR%/}/winq_clip_activation_alpha_${REINIT_ALPHA}}

ARGS=(
  --experiment_dir "${EXPERIMENT_DIR}"
  --reinit_alpha "${REINIT_ALPHA}"
  --device cuda
  --output_dir "${OUTPUT_DIR}"
  --plot
)

# Optional filters. By default every checkpoint-* containing model.safetensors
# is analyzed, in numeric step order.
if [[ -n "${CHECKPOINT_STEPS:-}" ]]; then
  ARGS+=(--checkpoint_steps "${CHECKPOINT_STEPS}")
fi
if [[ -n "${MIN_STEP:-}" ]]; then
  ARGS+=(--min_step "${MIN_STEP}")
fi
if [[ -n "${MAX_STEP:-}" ]]; then
  ARGS+=(--max_step "${MAX_STEP}")
fi
if [[ -n "${LAST_N_CHECKPOINTS:-}" ]]; then
  ARGS+=(--last_n_checkpoints "${LAST_N_CHECKPOINTS}")
fi
if [[ -n "${W_BITS:-}" ]]; then
  ARGS+=(--w_bits "${W_BITS}")
fi

echo "Post-hoc WinQ clipped-STE activation trend"
echo "  experiment_dir=${EXPERIMENT_DIR}"
echo "  reinit_alpha=${REINIT_ALPHA}"
echo "  output_dir=${OUTPUT_DIR}"

python src/analyze_winq_clip_activation.py "${ARGS[@]}"
