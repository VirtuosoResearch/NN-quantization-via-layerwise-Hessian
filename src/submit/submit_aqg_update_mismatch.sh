#!/bin/bash
#SBATCH --job-name=aqg-update-mismatch
#SBATCH --partition=rtx-batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out

# Measure whether AQG reduces the mismatch between effective latent-weight
# updates and actual quantized-weight updates.  This is a sequential, non-array
# job.  For every state checkpoint it reconstructs both AQG and STE backward
# proposals on exactly the same future token batches and AdamW state.
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Submit with sbatch or run inside an interactive Slurm GPU allocation." >&2
  echo "Do not run this script directly on the login node." >&2
  exit 1
fi
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  echo "This is a sequential non-array runner; do not use --array." >&2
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

# Syntax checks execute on the allocated compute node, never the login node.
python -m py_compile \
  src/analyze_actual_quantized_update_amplification.py \
  src/summarize_aqg_update_mismatch.py

CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-/scratch/zhang_zhens_neu/QAT/checkpoint}
RESULTS_ROOT=${RESULTS_ROOT:-./results/aqg_update_mismatch}
BITS=${BITS:-"1 1.58 2"}
# Representative checkpoints spanning early, middle, and late training. Missing
# checkpoints are skipped, and the summary uses only complete AQG/STE pairs.
CHECKPOINT_STEPS=${CHECKPOINT_STEPS:-"2000 10000 18000 26000 34000 40000 48000"}

NUM_MINIBATCHES=${NUM_MINIBATCHES:-4}
SEQUENCES_PER_MINIBATCH=${SEQUENCES_PER_MINIBATCH:-8}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1}
BLOCK_SIZE=${BLOCK_SIZE:-128}
SAMPLES_PER_LAYER=${SAMPLES_PER_LAYER:-65536}
INCLUDE_REGEX=${INCLUDE_REGEX:-}
SEED=${SEED:-42}
CACHE_DIR=${CACHE_DIR:-/work/neu/p2026_0084_neu/dataset/.hf_cache}
SKIP_EXISTING=${SKIP_EXISTING:-1}

# Experiment names can be overridden without editing this file.
AQG_EXPERIMENT_W1=${AQG_EXPERIMENT_W1:-large-llama-3-1b-aqg-w1a16-sigma0.25-scaleTrue}
STE_EXPERIMENT_W1=${STE_EXPERIMENT_W1:-large-llama-3-1b-ste-w1a16}
AQG_EXPERIMENT_W158=${AQG_EXPERIMENT_W158:-large-llama-3-1b-aqg-w1.58a16-sigma0.25-scaleTrue}
STE_EXPERIMENT_W158=${STE_EXPERIMENT_W158:-large-llama-3-1b-ste-stretched-elastic-v3-w1.58a16}
AQG_EXPERIMENT_W2=${AQG_EXPERIMENT_W2:-large-llama-3-1b-aqg-w2a16-sigma0.25-scaleTrue}
STE_EXPERIMENT_W2=${STE_EXPERIMENT_W2:-large-llama-3-1b-ste-w2a16}

read -r -a BIT_ARRAY <<< "${BITS}"
read -r -a STEP_ARRAY <<< "${CHECKPOINT_STEPS}"
if [[ ${#BIT_ARRAY[@]} -eq 0 || ${#STEP_ARRAY[@]} -eq 0 ]]; then
  echo "BITS and CHECKPOINT_STEPS must be nonempty." >&2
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

analysis_runs=0
skipped_existing=0
unavailable_pairs=0
summary_pair_args=()

run_analysis() {
  local experiment=$1
  local step=$2
  local backward=$3
  local checkpoint="${CHECKPOINT_ROOT%/}/${experiment}/checkpoint-${step}"
  local output_dir="${RESULTS_ROOT%/}/${experiment}/checkpoint-${step}/backward-${backward}"
  local result_json="${output_dir}/actual_quantized_update_amplification.json"

  if [[ "${SKIP_EXISTING}" == "1" && -f "${result_json}" ]]; then
    skipped_existing=$((skipped_existing + 1))
    echo "  Skip existing ${experiment}/checkpoint-${step}/backward-${backward}"
    return
  fi

  echo "  Analyze ${experiment}/checkpoint-${step} with ${backward} backward"
  python src/analyze_actual_quantized_update_amplification.py \
    --checkpoint "${checkpoint}" \
    --qat_baseline_override "${backward}" \
    --num_minibatches "${NUM_MINIBATCHES}" \
    --sequences_per_minibatch "${SEQUENCES_PER_MINIBATCH}" \
    --micro_batch_size "${MICRO_BATCH_SIZE}" \
    --block_size "${BLOCK_SIZE}" \
    --samples_per_layer "${SAMPLES_PER_LAYER}" \
    --step_scales 1 \
    --device cuda \
    --cache_dir "${CACHE_DIR}" \
    --seed "${SEED}" \
    --output_dir "${output_dir}" \
    "${extra_args[@]}"
  analysis_runs=$((analysis_runs + 1))
}

echo "AQG versus STE latent/quantized update mismatch analysis"
echo "  bits=${BITS}"
echo "  checkpoint_steps=${CHECKPOINT_STEPS}"
echo "  minibatches=${NUM_MINIBATCHES}"
echo "  sequences_per_minibatch=${SEQUENCES_PER_MINIBATCH}"
echo "  samples_per_layer=${SAMPLES_PER_LAYER}"
echo "  results_root=${RESULTS_ROOT}"

for bit in "${BIT_ARRAY[@]}"; do
  case "${bit}" in
    1|1.0)
      label=W1
      aqg_experiment=${AQG_EXPERIMENT_W1}
      ste_experiment=${STE_EXPERIMENT_W1}
      ;;
    1.58|1.585|0)
      label=W1.58
      aqg_experiment=${AQG_EXPERIMENT_W158}
      ste_experiment=${STE_EXPERIMENT_W158}
      ;;
    2|2.0)
      label=W2
      aqg_experiment=${AQG_EXPERIMENT_W2}
      ste_experiment=${STE_EXPERIMENT_W2}
      ;;
    *)
      echo "Unsupported bit entry ${bit}; expected 1, 1.58, or 2." >&2
      exit 2
      ;;
  esac
  summary_pair_args+=(--pair "${label}=${aqg_experiment},${ste_experiment}")

  for step in "${STEP_ARRAY[@]}"; do
    if [[ ! "${step}" =~ ^[0-9]+$ ]]; then
      echo "Invalid checkpoint step: ${step}" >&2
      exit 2
    fi
    aqg_checkpoint="${CHECKPOINT_ROOT%/}/${aqg_experiment}/checkpoint-${step}"
    ste_checkpoint="${CHECKPOINT_ROOT%/}/${ste_experiment}/checkpoint-${step}"
    if [[ ! -d "${aqg_checkpoint}" || ! -d "${ste_checkpoint}" ]]; then
      unavailable_pairs=$((unavailable_pairs + 1))
      echo "Skip unavailable pair ${label}/checkpoint-${step}"
      continue
    fi
    for checkpoint in "${aqg_checkpoint}" "${ste_checkpoint}"; do
      for required in model.safetensors optimizer.pt training_args.bin streaming_state_complete.json streaming_state_rank0.pt; do
        if [[ ! -f "${checkpoint}/${required}" ]]; then
          echo "Missing ${checkpoint}/${required}" >&2
          exit 1
        fi
      done
    done

    echo "Pair ${label}/checkpoint-${step}"
    # The four runs form the state x backward-rule factorial comparison.
    run_analysis "${aqg_experiment}" "${step}" aqg
    run_analysis "${aqg_experiment}" "${step}" ste
    run_analysis "${ste_experiment}" "${step}" aqg
    run_analysis "${ste_experiment}" "${step}" ste
  done
done

echo "Finished measurements: new_runs=${analysis_runs}, skipped_existing=${skipped_existing}, unavailable_pairs=${unavailable_pairs}"
python src/summarize_aqg_update_mismatch.py \
  --results_root "${RESULTS_ROOT}" \
  "${summary_pair_args[@]}"
