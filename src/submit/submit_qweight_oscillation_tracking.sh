#!/bin/bash
#SBATCH --job-name=qweight-oscillation
#SBATCH --partition=rtx-batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out

# Continue each checkpoint for consecutive real optimizer steps and distinguish
# arbitrary integer-code crossings from Nagel-style direction reversals.  Runs
# are sequential on one GPU; this is deliberately not a Slurm array.
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Submit with sbatch or run inside an interactive Slurm GPU allocation." >&2
  echo "Do not run this script on the login node." >&2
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
# The flawed stretched-elastic-v2 W1.58 run is intentionally excluded. Add the
# corrected v3 experiment after its checkpoints are available.
EXPERIMENT_NAMES=${EXPERIMENT_NAMES:-"large-llama-3-1b-ste-w1a16 large-llama-3-1b-ste-w2a16 large-llama-3-1b-ste-w4a16"}
CHECKPOINT_STEPS=${CHECKPOINT_STEPS:-"32000"}
RESULTS_ROOT=${RESULTS_ROOT:-./results/qweight_oscillation_tracking}

# A direction reversal needs at least two code transitions for the same weight.
# Two hundred consecutive steps are a useful first pass; increase to 500 when
# the W4 denominator (direction-history comparisons) is too small.
EXTRA_STEPS=${EXTRA_STEPS:-200}
MODEL_MAX_LENGTH=${MODEL_MAX_LENGTH:-128}
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-1}
GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-1}
SAMPLES_PER_LAYER=${SAMPLES_PER_LAYER:-16384}
INCLUDE_REGEX=${INCLUDE_REGEX:-}
LOG_BY_LAYER=${LOG_BY_LAYER:-True}
OSCILLATION_EMA_DECAY=${OSCILLATION_EMA_DECAY:-0.99}
OSCILLATION_THRESHOLD=${OSCILLATION_THRESHOLD:-0.005}
TRAINING_MAX_STEPS=${TRAINING_MAX_STEPS:-240000}
CACHE_DIR=${CACHE_DIR:-/work/neu/p2026_0084_neu/dataset/.hf_cache}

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

total_runs=$((${#EXPERIMENT_ARRAY[@]} * ${#STEP_ARRAY[@]}))
run_index=0

echo "Sequential continuous-step quantized-weight oscillation analysis"
echo "  mode=single-GPU controlled continuation (original 4-rank streaming cursor is not restored)"
echo "  experiments=${EXPERIMENT_NAMES}"
echo "  checkpoint_steps=${CHECKPOINT_STEPS}"
echo "  consecutive_optimizer_steps=${EXTRA_STEPS}"
echo "  diagnostic_batch=${PER_DEVICE_BATCH_SIZE} x ${MODEL_MAX_LENGTH} tokens, accumulation=${GRADIENT_ACCUMULATION_STEPS}"
echo "  samples_per_layer=${SAMPLES_PER_LAYER}"
echo "  oscillation=opposite direction to previous nonzero code transition"
echo "  total_runs=${total_runs}"

for experiment in "${EXPERIMENT_ARRAY[@]}"; do
  case "${experiment}" in
    large-llama-3-1b-ste-w1a16)
      w_bits=1
      weight_quantizer=lsq
      ;;
    large-llama-3-1b-ste-w2a16)
      w_bits=2
      weight_quantizer=stretched_elastic
      ;;
    large-llama-3-1b-ste-w4a16)
      w_bits=4
      weight_quantizer=lsq
      ;;
    large-llama-3-1b-ste-stretched-elastic-v3-w1.58a16)
      w_bits=0
      weight_quantizer=stretched_elastic
      ;;
    *)
      echo "No quantizer mapping for experiment: ${experiment}" >&2
      exit 1
      ;;
  esac

  for step in "${STEP_ARRAY[@]}"; do
    run_index=$((run_index + 1))
    if [[ ! "${step}" =~ ^[0-9]+$ ]]; then
      echo "Invalid checkpoint step: ${step}" >&2
      exit 1
    fi
    source_checkpoint="${CHECKPOINT_ROOT%/}/${experiment}/checkpoint-${step}"
    for required in model.safetensors optimizer.pt scheduler.pt trainer_state.json; do
      if [[ ! -f "${source_checkpoint}/${required}" ]]; then
        echo "Missing ${source_checkpoint}/${required}" >&2
        exit 1
      fi
    done

    output_dir="${RESULTS_ROOT%/}/${experiment}/checkpoint-${step}"
    echo "[${run_index}/${total_runs}] ${experiment}/checkpoint-${step}"
    echo "  output_dir=${output_dir}"

    MODEL_PRESET=llama-3-1b \
    W_BITS="${w_bits}" \
    A_BITS=16 \
    WEIGHT_QUANTIZER="${weight_quantizer}" \
    BASE_STEP="${step}" \
    EXTRA_STEPS="${EXTRA_STEPS}" \
    TRAINING_MAX_STEPS="${TRAINING_MAX_STEPS}" \
    NUM_GPUS=1 \
    PER_DEVICE_BATCH_SIZE="${PER_DEVICE_BATCH_SIZE}" \
    GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS}" \
    MODEL_MAX_LENGTH="${MODEL_MAX_LENGTH}" \
    SAMPLES_PER_LAYER="${SAMPLES_PER_LAYER}" \
    INCLUDE_REGEX="${INCLUDE_REGEX}" \
    LOG_BY_LAYER="${LOG_BY_LAYER}" \
    OSCILLATION_EMA_DECAY="${OSCILLATION_EMA_DECAY}" \
    OSCILLATION_THRESHOLD="${OSCILLATION_THRESHOLD}" \
    RESUME_STREAMING_STATE=False \
    SOURCE_CHECKPOINT="${source_checkpoint}" \
    OUT_DIR="${output_dir}" \
    CACHE_DIR="${CACHE_DIR}" \
    REPORT_TO=none \
    bash src/scripts/large_ste_jump_tracking_resume_train.sh
  done
done

python src/summarize_qweight_oscillation_tracking.py \
  --results_root "${RESULTS_ROOT}"

echo "Finished ${total_runs} runs."
echo "Overview: ${RESULTS_ROOT%/}/oscillation_tracking_overview.csv"
