#!/bin/bash
#SBATCH --job-name=winq-crossing-causal
#SBATCH --partition=rtx-batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out

# Paired WinQ intervention:
#   (1) fixed source-AdamW update across a re-centering dose curve;
#   (2) native WinQ one-step check;
#   (3) fixed-evaluation trajectory over saved WinQ checkpoints.
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Submit with sbatch or run inside an interactive Slurm GPU allocation." >&2
  echo "Do not run this script directly on the login node." >&2
  exit 1
fi
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  echo "This is a sequential single-GPU runner; do not submit it as an array." >&2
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

SOURCE_CHECKPOINT=${SOURCE_CHECKPOINT:-/scratch/zhang_zhens_neu/QAT/checkpoint/large-llama-3-1b-ste-w1a16/checkpoint-20000}
WINQ_ROOT=${WINQ_ROOT:-/scratch/zhang_zhens_neu/QAT/checkpoint/large-llama-3-1b-winq-no-noise-w1a16-from-ste20000}
RESULTS_ROOT=${RESULTS_ROOT:-./results/winq_recentering_causal}
CACHE_DIR=${CACHE_DIR:-/work/neu/p2026_0084_neu/dataset/.hf_cache}

RECENTER_ALPHAS=${RECENTER_ALPHAS:-"1,0.8,0.6,0.4,0.2"}
NATIVE_ALPHAS=${NATIVE_ALPHAS:-"0.4"}
WINQ_CHECKPOINT_STEPS=${WINQ_CHECKPOINT_STEPS:-"20001 20002 20003 20004 20005 20006 20007 20008 20009 20010"}
NUM_UPDATE_SEQUENCES=${NUM_UPDATE_SEQUENCES:-8}
NUM_EVAL_SEQUENCES=${NUM_EVAL_SEQUENCES:-8}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1}
BLOCK_SIZE=${BLOCK_SIZE:-128}
SAMPLES_PER_LAYER=${SAMPLES_PER_LAYER:-65536}
INCLUDE_REGEX=${INCLUDE_REGEX:-}
SEED=${SEED:-42}
RUN_CAUSAL=${RUN_CAUSAL:-1}
RUN_TRAJECTORY=${RUN_TRAJECTORY:-1}

for required in model.safetensors optimizer.pt training_args.bin streaming_state_complete.json streaming_state_rank0.pt; do
  if [[ ! -f "${SOURCE_CHECKPOINT%/}/${required}" ]]; then
    echo "Missing ${SOURCE_CHECKPOINT%/}/${required}" >&2
    exit 1
  fi
done
if [[ ! -f "${WINQ_ROOT%/}/winq_reinitialization.json" ]]; then
  echo "Missing ${WINQ_ROOT%/}/winq_reinitialization.json" >&2
  exit 1
fi

export HF_HOME=${HF_HOME:-${CACHE_DIR}}
export HF_HUB_CACHE=${HF_HUB_CACHE:-${HF_HOME}/hub}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-${HF_HOME}/datasets}
export TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}
export TOKENIZERS_PARALLELISM=false
mkdir -p "${HF_HUB_CACHE}" "${HF_DATASETS_CACHE}" "${TRANSFORMERS_CACHE}" "${RESULTS_ROOT}"

extra_args=()
if [[ -n "${INCLUDE_REGEX}" ]]; then
  extra_args+=(--include_regex "${INCLUDE_REGEX}")
fi

echo "WinQ re-centering causal analysis"
echo "  source_checkpoint=${SOURCE_CHECKPOINT}"
echo "  winq_root=${WINQ_ROOT}"
echo "  recenter_alphas=${RECENTER_ALPHAS}"
echo "  native_alphas=${NATIVE_ALPHAS}"
echo "  update_batch=${NUM_UPDATE_SEQUENCES} sequences x ${BLOCK_SIZE} tokens"
echo "  evaluation_batch=${NUM_EVAL_SEQUENCES} sequences x ${BLOCK_SIZE} tokens"
echo "  samples_per_layer=${SAMPLES_PER_LAYER}"

if [[ "${RUN_CAUSAL}" == "1" ]]; then
  python src/analyze_winq_recentering_causal.py \
    --checkpoint "${SOURCE_CHECKPOINT}" \
    --recenter_alphas "${RECENTER_ALPHAS}" \
    --native_alphas "${NATIVE_ALPHAS}" \
    --num_update_sequences "${NUM_UPDATE_SEQUENCES}" \
    --num_eval_sequences "${NUM_EVAL_SEQUENCES}" \
    --micro_batch_size "${MICRO_BATCH_SIZE}" \
    --block_size "${BLOCK_SIZE}" \
    --samples_per_layer "${SAMPLES_PER_LAYER}" \
    --device cuda \
    --cache_dir "${CACHE_DIR}" \
    --seed "${SEED}" \
    --output_dir "${RESULTS_ROOT%/}/paired_fixed_update" \
    "${extra_args[@]}"
fi

if [[ "${RUN_TRAJECTORY}" == "1" ]]; then
  python src/analyze_winq_recentering_trajectory.py \
    --source_checkpoint "${SOURCE_CHECKPOINT}" \
    --winq_root "${WINQ_ROOT}" \
    --checkpoint_steps "${WINQ_CHECKPOINT_STEPS}" \
    --skip_sequences "${NUM_UPDATE_SEQUENCES}" \
    --num_sequences "${NUM_EVAL_SEQUENCES}" \
    --micro_batch_size "${MICRO_BATCH_SIZE}" \
    --block_size "${BLOCK_SIZE}" \
    --samples_per_layer "${SAMPLES_PER_LAYER}" \
    --device cuda \
    --cache_dir "${CACHE_DIR}" \
    --seed "${SEED}" \
    --output_dir "${RESULTS_ROOT%/}/saved_checkpoint_trajectory" \
    "${extra_args[@]}"
fi

echo "Finished. Results: ${RESULTS_ROOT}"
