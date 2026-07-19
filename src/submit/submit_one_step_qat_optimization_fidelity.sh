#!/bin/bash
#SBATCH --job-name=qat-step-fidelity
#SBATCH --partition=rtx-batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out

# Restore each checkpoint's AdamW moments and run one controlled, in-memory
# same-batch QAT step. The source checkpoint is never modified.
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

# optimizer.pt is about 4.7GB and the diagnostic also keeps pre-step W and
# Q(W) snapshots. Catch the common 16GB interactive-allocation OOM early.
MIN_HOST_MEM_MB=${MIN_HOST_MEM_MB:-32768}
if [[ -n "${SLURM_MEM_PER_NODE:-}" && "${SLURM_MEM_PER_NODE}" =~ ^[0-9]+$ ]]; then
  if ((SLURM_MEM_PER_NODE < MIN_HOST_MEM_MB)); then
    echo "This job has ${SLURM_MEM_PER_NODE}MB host memory; at least ${MIN_HOST_MEM_MB}MB is required." >&2
    echo "Request a larger interactive allocation or submit this script with sbatch." >&2
    exit 1
  fi
fi

module load miniforge3
module load cuda
source /home/zhang_zhens_neu/miniforge3/etc/profile.d/conda.sh
conda activate qat

cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian

CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-/scratch/zhang_zhens_neu/QAT/checkpoint}
EXPERIMENT_NAMES=${EXPERIMENT_NAMES:-"large-llama-3-1b-ste-w1a16 large-llama-3-1b-ste-stretched-elastic-v2-w1.58a16 large-llama-3-1b-ste-w2a16 large-llama-3-1b-ste-w4a16"}
# These are the common retained checkpoints available for all four default
# experiments. Override this variable for a shorter smoke run.
CHECKPOINT_STEPS=${CHECKPOINT_STEPS:-"2000 4000 6000 8000 10000 12000 14000 16000 18000 20000 22000 24000 26000 28000 30000 32000"}
RESULTS_ROOT=${RESULTS_ROOT:-./results/one_step_qat_optimization_fidelity}

NUM_SEQUENCES=${NUM_SEQUENCES:-8}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1}
BLOCK_SIZE=${BLOCK_SIZE:-128}
SAMPLES_PER_LAYER=${SAMPLES_PER_LAYER:-65536}
INCLUDE_REGEX=${INCLUDE_REGEX:-}
SEED=${SEED:-42}
CACHE_DIR=${CACHE_DIR:-/work/neu/p2026_0084_neu/dataset/.hf_cache}
SKIP_EXISTING=${SKIP_EXISTING:-1}

read -r -a EXPERIMENT_ARRAY <<< "${EXPERIMENT_NAMES}"
read -r -a STEP_ARRAY <<< "${CHECKPOINT_STEPS}"
if [[ ${#EXPERIMENT_ARRAY[@]} -eq 0 || ${#STEP_ARRAY[@]} -eq 0 ]]; then
  echo "EXPERIMENT_NAMES and CHECKPOINT_STEPS must be nonempty." >&2
  exit 1
fi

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

total_runs=$((${#EXPERIMENT_ARRAY[@]} * ${#STEP_ARRAY[@]}))
run_index=0
completed=0
skipped=0

echo "Sequential one-step QAT optimization-fidelity analysis"
echo "  experiments=${EXPERIMENT_NAMES}"
echo "  checkpoint_steps=${CHECKPOINT_STEPS}"
echo "  diagnostic_batch=${NUM_SEQUENCES} sequences x ${BLOCK_SIZE} tokens"
echo "  micro_batch_size=${MICRO_BATCH_SIZE}"
echo "  samples_per_layer=${SAMPLES_PER_LAYER}"
echo "  total_runs=${total_runs}"

for experiment in "${EXPERIMENT_ARRAY[@]}"; do
  for step in "${STEP_ARRAY[@]}"; do
    run_index=$((run_index + 1))
    if [[ ! "${step}" =~ ^[0-9]+$ ]]; then
      echo "Invalid checkpoint step: ${step}" >&2
      exit 1
    fi
    checkpoint="${CHECKPOINT_ROOT%/}/${experiment}/checkpoint-${step}"
    for required in model.safetensors optimizer.pt training_args.bin streaming_state_complete.json streaming_state_rank0.pt; do
      if [[ ! -f "${checkpoint}/${required}" ]]; then
        echo "Missing ${checkpoint}/${required}" >&2
        exit 1
      fi
    done

    output_dir="${RESULTS_ROOT%/}/${experiment}/checkpoint-${step}"
    result_json="${output_dir}/one_step_qat_optimization_fidelity.json"
    if [[ "${SKIP_EXISTING}" == "1" && -f "${result_json}" ]]; then
      skipped=$((skipped + 1))
      echo "[${run_index}/${total_runs}] Skip existing ${experiment}/checkpoint-${step}"
      continue
    fi

    echo "[${run_index}/${total_runs}] Analyze ${experiment}/checkpoint-${step}"
    python src/analyze_one_step_qat_optimization_fidelity.py \
      --checkpoint "${checkpoint}" \
      --num_sequences "${NUM_SEQUENCES}" \
      --micro_batch_size "${MICRO_BATCH_SIZE}" \
      --block_size "${BLOCK_SIZE}" \
      --samples_per_layer "${SAMPLES_PER_LAYER}" \
      --device cuda \
      --cache_dir "${CACHE_DIR}" \
      --seed "${SEED}" \
      --output_dir "${output_dir}" \
      "${extra_args[@]}"
    completed=$((completed + 1))
  done
done

echo "Finished: completed=${completed}, skipped=${skipped}, total=${total_runs}"

python src/summarize_one_step_qat_optimization_fidelity.py \
  --results_root "${RESULTS_ROOT}" \
  --reference_experiment "large-llama-3-1b-ste-w4a16"
