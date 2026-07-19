#!/bin/bash
#SBATCH --job-name=qat-jump-coherence
#SBATCH --partition=rtx-batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out

# At each checkpoint, compute K independent minibatch gradients from exactly the
# same model/AdamW state.  The optimizer is never stepped and checkpoints are
# never modified.  Runs are sequential on one GPU (not a Slurm array).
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

# Loading the 1B model, gradients, and the full AdamW checkpoint state needs
# substantially more host RAM than an ordinary inference job.
MIN_HOST_MEM_MB=${MIN_HOST_MEM_MB:-32768}
if [[ -n "${SLURM_MEM_PER_NODE:-}" && "${SLURM_MEM_PER_NODE}" =~ ^[0-9]+$ ]]; then
  if ((SLURM_MEM_PER_NODE < MIN_HOST_MEM_MB)); then
    echo "This job has ${SLURM_MEM_PER_NODE}MB host memory; at least ${MIN_HOST_MEM_MB}MB is required." >&2
    exit 1
  fi
fi

module load miniforge3
module load cuda
source /home/zhang_zhens_neu/miniforge3/etc/profile.d/conda.sh
conda activate qat

cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian

CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-/scratch/zhang_zhens_neu/QAT/checkpoint}
# W1.58 v2 is deliberately excluded: its training quantizer/scale update was
# flawed. Add the corrected v3 experiment here only after that run is ready.
EXPERIMENT_NAMES=${EXPERIMENT_NAMES:-"large-llama-3-1b-ste-w1a16 large-llama-3-1b-ste-w2a16 large-llama-3-1b-ste-w4a16"}
# Stage 1 is one matched checkpoint.  After checking the signal, override with
# e.g. "2000 10000 18000 32000" to test its persistence along training.
CHECKPOINT_STEPS=${CHECKPOINT_STEPS:-"18000"}
RESULTS_ROOT=${RESULTS_ROOT:-./results/minibatch_quantized_jump_coherence}

NUM_MINIBATCHES=${NUM_MINIBATCHES:-8}
SEQUENCES_PER_MINIBATCH=${SEQUENCES_PER_MINIBATCH:-8}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1}
BLOCK_SIZE=${BLOCK_SIZE:-128}
SAMPLES_PER_LAYER=${SAMPLES_PER_LAYER:-65536}
STEP_SCALES=${STEP_SCALES:-"1,0.5,0.25,0.125,0.0625"}
ALPHA_MODES=${ALPHA_MODES:-"fixed,updated"}
PRIMARY_ALPHA_MODE=${PRIMARY_ALPHA_MODE:-updated}
INCLUDE_REGEX=${INCLUDE_REGEX:-}
SEED=${SEED:-42}
CACHE_DIR=${CACHE_DIR:-/work/neu/p2026_0084_neu/dataset/.hf_cache}
SKIP_EXISTING=${SKIP_EXISTING:-1}
SUMMARY_SCRIPT=${SUMMARY_SCRIPT:-src/summarize_minibatch_quantized_jump_coherence.py}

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

echo "Sequential minibatch quantized-jump coherence analysis"
echo "  experiments=${EXPERIMENT_NAMES}"
echo "  checkpoint_steps=${CHECKPOINT_STEPS}"
echo "  independent_minibatches=${NUM_MINIBATCHES}"
echo "  minibatch=${SEQUENCES_PER_MINIBATCH} sequences x ${BLOCK_SIZE} tokens"
echo "  micro_batch_size=${MICRO_BATCH_SIZE}"
echo "  samples_per_layer=${SAMPLES_PER_LAYER}"
echo "  step_scales=${STEP_SCALES}"
echo "  alpha_modes=${ALPHA_MODES}"
echo "  primary_alpha_mode=${PRIMARY_ALPHA_MODE}"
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
    result_json="${output_dir}/minibatch_quantized_jump_coherence.json"
    if [[ "${SKIP_EXISTING}" == "1" && -f "${result_json}" ]]; then
      skipped=$((skipped + 1))
      echo "[${run_index}/${total_runs}] Skip existing ${experiment}/checkpoint-${step}"
      continue
    fi

    echo "[${run_index}/${total_runs}] Analyze ${experiment}/checkpoint-${step}"
    python src/analyze_minibatch_quantized_jump_coherence.py \
      --checkpoint "${checkpoint}" \
      --num_minibatches "${NUM_MINIBATCHES}" \
      --sequences_per_minibatch "${SEQUENCES_PER_MINIBATCH}" \
      --micro_batch_size "${MICRO_BATCH_SIZE}" \
      --block_size "${BLOCK_SIZE}" \
      --samples_per_layer "${SAMPLES_PER_LAYER}" \
      --step_scales "${STEP_SCALES}" \
      --alpha_modes "${ALPHA_MODES}" \
      --primary_alpha_mode "${PRIMARY_ALPHA_MODE}" \
      --device cuda \
      --cache_dir "${CACHE_DIR}" \
      --seed "${SEED}" \
      --output_dir "${output_dir}" \
      "${extra_args[@]}"
    completed=$((completed + 1))
  done
done

echo "Finished: completed=${completed}, skipped=${skipped}, total=${total_runs}"

python "${SUMMARY_SCRIPT}" \
  --results_root "${RESULTS_ROOT}"
