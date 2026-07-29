#!/bin/bash
#SBATCH --job-name=quest-hessian-slq
#SBATCH --partition=rtx-batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out

# Read-only QAT checkpoint analysis. No optimizer/training step is performed.
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "This is a Slurm submission script. Run it with:" >&2
  echo "  sbatch src/submit/submit_checkpoint_surrogate_hessian_slq.sh" >&2
  echo "Do not run it with bash; #SBATCH resource requests would be ignored." >&2
  exit 1
fi
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Slurm did not expose the requested GPU." >&2
  exit 1
fi

module load miniforge3
module load cuda
source /home/zhang_zhens_neu/miniforge3/etc/profile.d/conda.sh
conda activate qat

cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian

CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-/scratch/zhang_zhens_neu/QAT/checkpoint}
# EXPERIMENT_NAME=${EXPERIMENT_NAME:-large-qwen-3-1.7b-ste-w1a16}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-large-llama-3-1b-ste-w1a16}
# EXPERIMENT_NAME=${EXPERIMENT_NAME:-large-llama-3-1b-ste-stretched-elastic-v3-w1.58a16}
# EXPERIMENT_NAME=${EXPERIMENT_NAME:-large-llama-3-1b-aqg-w1a16-sigma0.25-scaleTrue}
EXPERIMENT_DIR=${EXPERIMENT_DIR:-${CHECKPOINT_ROOT%/}/${EXPERIMENT_NAME}}
EXPERIMENT_LABEL=${EXPERIMENT_DIR%/}
EXPERIMENT_LABEL=${EXPERIMENT_LABEL##*/}
RESULTS_ROOT=${RESULTS_ROOT:-./results/surrogate_hessian_slq}
CHECKPOINT_STEPS=${CHECKPOINT_STEPS:-"52000"}
NUM_LANCZOS=${NUM_LANCZOS:-30}
NUM_PROBES=${NUM_PROBES:-20}
NUM_BATCHES=${NUM_BATCHES:-1}
BLOCK_SIZE=${BLOCK_SIZE:-2048}
SEED=${SEED:-42}
CACHE_DIR=${CACHE_DIR:-/work/neu/p2026_0084_neu/dataset/.hf_cache}
INCLUDE_REGEX=${INCLUDE_REGEX:-}
EXCLUDE_REGEX=${EXCLUDE_REGEX:-}
REORTHOGONALIZE=${REORTHOGONALIZE:-0}

export HF_HOME=${HF_HOME:-${CACHE_DIR}}
export HF_HUB_CACHE=${HF_HUB_CACHE:-${HF_HOME}/hub}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-${HF_HOME}/datasets}
export TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}
export TOKENIZERS_PARALLELISM=false
mkdir -p "${HF_HUB_CACHE}" "${HF_DATASETS_CACHE}" "${TRANSFORMERS_CACHE}"

EXTRA_ARGS=()
if [[ -n "${INCLUDE_REGEX}" ]]; then
  EXTRA_ARGS+=(--include_regex "${INCLUDE_REGEX}")
fi
if [[ -n "${EXCLUDE_REGEX}" ]]; then
  EXTRA_ARGS+=(--exclude_regex "${EXCLUDE_REGEX}")
fi
if [[ "${REORTHOGONALIZE}" == "1" ]]; then
  EXTRA_ARGS+=(--reorthogonalize)
fi

read -r -a STEP_ARRAY <<< "${CHECKPOINT_STEPS}"
if [[ ${#STEP_ARRAY[@]} -eq 0 ]]; then
  echo "CHECKPOINT_STEPS must contain at least one checkpoint step." >&2
  exit 1
fi

echo "QAT checkpoint surrogate Hessian spectra (SLQ)"
echo "  experiment_dir=${EXPERIMENT_DIR}"
echo "  results_root=${RESULTS_ROOT%/}/${EXPERIMENT_LABEL}"
echo "  checkpoint_steps=${CHECKPOINT_STEPS}"
echo "  SLQ=${NUM_PROBES} probes x ${NUM_LANCZOS} Lanczos steps"
echo "  calibration=${NUM_BATCHES} x ${BLOCK_SIZE} tokens"
echo "  include_regex=${INCLUDE_REGEX:-<all quantized weights>}"
echo "  exclude_regex=${EXCLUDE_REGEX:-<none>}"
echo "  reorthogonalize=${REORTHOGONALIZE}"

for step in "${STEP_ARRAY[@]}"; do
  if [[ ! "${step}" =~ ^[0-9]+$ ]]; then
    echo "Invalid checkpoint step: ${step}" >&2
    exit 1
  fi
  checkpoint="${EXPERIMENT_DIR%/}/checkpoint-${step}"
  if [[ "${step}" != "0" ]]; then
    state_path="${checkpoint}/streaming_state_rank0.pt"
    if [[ ! -f "${checkpoint}/model.safetensors" ]]; then
      echo "Missing checkpoint model: ${checkpoint}/model.safetensors" >&2
      exit 1
    fi
    if [[ ! -f "${checkpoint}/streaming_state_complete.json" || ! -f "${state_path}" ]]; then
      echo "Checkpoint lacks completed streaming state: ${checkpoint}" >&2
      echo "Use checkpoints from the updated run, not ste-w2-old." >&2
      exit 1
    fi
  elif [[ ! -f "${EXPERIMENT_DIR%/}/large_run_config.json" ]]; then
    echo "checkpoint-0 requires ${EXPERIMENT_DIR%/}/large_run_config.json" >&2
    exit 1
  fi

  output_dir="${RESULTS_ROOT%/}/${EXPERIMENT_LABEL}/checkpoint-${step}"
  echo "Analyzing ${checkpoint}"
  echo "  output_dir=${output_dir}"
  python src/analyze_checkpoint_surrogate_hessian_spectrum.py \
    --checkpoint "${checkpoint}" \
    --num_lanczos "${NUM_LANCZOS}" \
    --num_probes "${NUM_PROBES}" \
    --num_batches "${NUM_BATCHES}" \
    --block_size "${BLOCK_SIZE}" \
    --seed "${SEED}" \
    --device cuda \
    --cache_dir "${CACHE_DIR}" \
    --output_dir "${output_dir}" \
    "${EXTRA_ARGS[@]}"
done
