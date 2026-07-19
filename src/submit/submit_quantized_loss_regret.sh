#!/bin/bash
#SBATCH --job-name=qjump-loss-regret
#SBATCH --partition=rtx-batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out

# Sequential fixed-grid quantized-loss-regret analysis.  This is intentionally
# not an array job so it can also be run unchanged on an interactive GPU node.
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Submit with sbatch or run inside an interactive Slurm GPU allocation." >&2
  echo "Do not run this script directly on the login node." >&2
  exit 1
fi
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  echo "This is a sequential single-GPU runner; do not use --array." >&2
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
EXPERIMENT_NAMES=${EXPERIMENT_NAMES:-"large-llama-3-1b-ste-w1a16 large-llama-3-1b-ste-w2a16 large-llama-3-1b-ste-w4a16"}
CHECKPOINT_STEPS=${CHECKPOINT_STEPS:-"2000 4000 6000 8000 10000 12000 14000 16000 18000 20000 22000 24000 26000 28000 30000 32000"}
RESULTS_ROOT=${RESULTS_ROOT:-./results/quantized_loss_regret}
CACHE_DIR=${CACHE_DIR:-/work/neu/p2026_0084_neu/dataset/.hf_cache}

NUM_TRIALS=${NUM_TRIALS:-2}
NUM_UPDATE_SEQUENCES=${NUM_UPDATE_SEQUENCES:-4}
NUM_EVAL_SEQUENCES=${NUM_EVAL_SEQUENCES:-4}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1}
BLOCK_SIZE=${BLOCK_SIZE:-128}
EVALUATION_DTYPE=${EVALUATION_DTYPE:-float32}
DERIVATIVE_CHECK_EPSILON=${DERIVATIVE_CHECK_EPSILON:-0.001}
SEED=${SEED:-42}
SKIP_EXISTING=${SKIP_EXISTING:-1}

read -r -a EXPERIMENT_ARRAY <<< "${EXPERIMENT_NAMES}"
read -r -a STEP_ARRAY <<< "${CHECKPOINT_STEPS}"
if [[ ${#EXPERIMENT_ARRAY[@]} -eq 0 || ${#STEP_ARRAY[@]} -eq 0 ]]; then
  echo "EXPERIMENT_NAMES and CHECKPOINT_STEPS must be nonempty." >&2
  exit 1
fi
if [[ "${EVALUATION_DTYPE}" != "float32" && "${EVALUATION_DTYPE}" != "bfloat16" ]]; then
  echo "EVALUATION_DTYPE must be float32 or bfloat16." >&2
  exit 1
fi

export HF_HOME=${HF_HOME:-${CACHE_DIR}}
export HF_HUB_CACHE=${HF_HUB_CACHE:-${HF_HOME}/hub}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-${HF_HOME}/datasets}
export TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}
export TOKENIZERS_PARALLELISM=false
mkdir -p "${HF_HUB_CACHE}" "${HF_DATASETS_CACHE}" "${TRANSFORMERS_CACHE}" "${RESULTS_ROOT}"

total_runs=$((${#EXPERIMENT_ARRAY[@]} * ${#STEP_ARRAY[@]}))
run_index=0
completed=0
skipped=0

echo "Sequential fixed-grid quantized-loss-regret analysis"
echo "  experiments=${EXPERIMENT_NAMES}"
echo "  checkpoint_steps=${CHECKPOINT_STEPS}"
echo "  trials=${NUM_TRIALS}"
echo "  update_sequences_per_trial=${NUM_UPDATE_SEQUENCES}"
echo "  evaluation_sequences_per_trial=${NUM_EVAL_SEQUENCES}"
echo "  block_size=${BLOCK_SIZE}"
echo "  evaluation_dtype=${EVALUATION_DTYPE}"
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
    result_json="${output_dir}/quantized_loss_regret.json"
    if [[ "${SKIP_EXISTING}" == "1" && -f "${result_json}" ]]; then
      skipped=$((skipped + 1))
      echo "[${run_index}/${total_runs}] Skip existing ${experiment}/checkpoint-${step}"
      continue
    fi

    echo "[${run_index}/${total_runs}] Analyze ${experiment}/checkpoint-${step}"
    python src/analyze_quantized_loss_regret.py \
      --checkpoint "${checkpoint}" \
      --num_trials "${NUM_TRIALS}" \
      --num_update_sequences "${NUM_UPDATE_SEQUENCES}" \
      --num_eval_sequences "${NUM_EVAL_SEQUENCES}" \
      --micro_batch_size "${MICRO_BATCH_SIZE}" \
      --block_size "${BLOCK_SIZE}" \
      --evaluation_dtype "${EVALUATION_DTYPE}" \
      --derivative_check_epsilon "${DERIVATIVE_CHECK_EPSILON}" \
      --device cuda \
      --cache_dir "${CACHE_DIR}" \
      --seed "${SEED}" \
      --output_dir "${output_dir}"
    completed=$((completed + 1))
  done
done

echo "Finished checkpoint runs: completed=${completed}, skipped=${skipped}, total=${total_runs}"
python src/summarize_quantized_loss_regret.py --results_root "${RESULTS_ROOT}"
echo "Summary: ${RESULTS_ROOT%/}/quantized_loss_regret_summary.json"
