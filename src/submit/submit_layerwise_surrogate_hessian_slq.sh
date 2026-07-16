#!/bin/bash
#SBATCH --job-name=layer-hessian-slq
#SBATCH --partition=rtx-batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out

# Single-GPU, non-array runner.  It can be submitted directly to rtx-batch or
# run with bash after entering an interactive Slurm GPU allocation.  The script
# loops over all requested experiments/checkpoints/scopes on the current node.
#
# Batch:
#   sbatch src/submit/submit_layerwise_surrogate_hessian_slq.sh
# Interactive allocation:
#   bash src/submit/submit_layerwise_surrogate_hessian_slq.sh
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Submit with sbatch or run inside an interactive Slurm allocation." >&2
  echo "Do not run this script directly on the login node." >&2
  exit 1
fi
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  echo "This is a non-array single-GPU runner; do not use --array." >&2
  exit 1
fi
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "The Slurm allocation did not expose the requested GPU." >&2
  exit 1
fi

module load miniforge3
module load cuda
source /home/zhang_zhens_neu/miniforge3/etc/profile.d/conda.sh
conda activate qat

cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian

CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-/scratch/zhang_zhens_neu/QAT/checkpoint}
EXPERIMENT_NAMES=${EXPERIMENT_NAMES:-"large-llama-3-1b-ste-w1a16 large-llama-3-1b-ste-w2a16 large-llama-3-1b-ste-w4a16"}
CHECKPOINT_STEPS=${CHECKPOINT_STEPS:-"2000 10000 18000"}

# SCOPE_MODE=block measures one principal Hessian block per transformer block.
# SCOPE_MODE=projection instead groups the same projection across all blocks.
SCOPE_MODE=${SCOPE_MODE:-block}
NUM_BLOCKS=${NUM_BLOCKS:-16}
BLOCK_INDICES=${BLOCK_INDICES:-}
PROJECTION_NAMES=${PROJECTION_NAMES:-"q_proj k_proj v_proj o_proj gate_proj up_proj down_proj"}

RESULTS_ROOT=${RESULTS_ROOT:-./results/surrogate_hessian_slq_layerwise}
NUM_LANCZOS=${NUM_LANCZOS:-30}
NUM_PROBES=${NUM_PROBES:-3}
NUM_BATCHES=${NUM_BATCHES:-1}
BLOCK_SIZE=${BLOCK_SIZE:-128}
SEED=${SEED:-42}
CACHE_DIR=${CACHE_DIR:-/work/neu/p2026_0084_neu/dataset/.hf_cache}
REORTHOGONALIZE=${REORTHOGONALIZE:-0}
SKIP_EXISTING=${SKIP_EXISTING:-1}

read -r -a EXPERIMENT_ARRAY <<< "${EXPERIMENT_NAMES}"
read -r -a STEP_ARRAY <<< "${CHECKPOINT_STEPS}"
if [[ ${#EXPERIMENT_ARRAY[@]} -eq 0 ]]; then
  echo "EXPERIMENT_NAMES must contain at least one experiment." >&2
  exit 1
fi
if [[ ${#STEP_ARRAY[@]} -eq 0 ]]; then
  echo "CHECKPOINT_STEPS must contain at least one checkpoint." >&2
  exit 1
fi

SCOPE_LABELS=()
INCLUDE_REGEXES=()
case "${SCOPE_MODE}" in
  block)
    if [[ -n "${BLOCK_INDICES}" ]]; then
      read -r -a REQUESTED_BLOCKS <<< "${BLOCK_INDICES}"
    else
      REQUESTED_BLOCKS=()
      for ((block = 0; block < NUM_BLOCKS; block++)); do
        REQUESTED_BLOCKS+=("${block}")
      done
    fi
    for block in "${REQUESTED_BLOCKS[@]}"; do
      if [[ ! "${block}" =~ ^[0-9]+$ ]] || ((block < 0 || block >= NUM_BLOCKS)); then
        echo "Invalid block index ${block}; expected an integer in [0, $((NUM_BLOCKS - 1))]." >&2
        exit 1
      fi
      printf -v scope_label "block-%02d" "${block}"
      SCOPE_LABELS+=("${scope_label}")
      INCLUDE_REGEXES+=("^model\\.layers\\.${block}\\.")
    done
    ;;
  projection)
    read -r -a REQUESTED_PROJECTIONS <<< "${PROJECTION_NAMES}"
    for projection in "${REQUESTED_PROJECTIONS[@]}"; do
      if [[ ! "${projection}" =~ ^[A-Za-z0-9_]+$ ]]; then
        echo "Invalid projection name: ${projection}" >&2
        exit 1
      fi
      SCOPE_LABELS+=("projection-${projection}")
      INCLUDE_REGEXES+=("\\.${projection}$")
    done
    ;;
  *)
    echo "SCOPE_MODE must be block or projection, got: ${SCOPE_MODE}" >&2
    exit 1
    ;;
esac
if [[ ${#SCOPE_LABELS[@]} -eq 0 ]]; then
  echo "No Hessian scopes were requested." >&2
  exit 1
fi

export HF_HOME=${HF_HOME:-${CACHE_DIR}}
export HF_HUB_CACHE=${HF_HUB_CACHE:-${HF_HOME}/hub}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-${HF_HOME}/datasets}
export TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}
export TOKENIZERS_PARALLELISM=false
mkdir -p "${HF_HUB_CACHE}" "${HF_DATASETS_CACHE}" "${TRANSFORMERS_CACHE}"

extra_args=()
if [[ "${REORTHOGONALIZE}" == "1" ]]; then
  extra_args+=(--reorthogonalize)
fi

total_runs=$((${#EXPERIMENT_ARRAY[@]} * ${#STEP_ARRAY[@]} * ${#SCOPE_LABELS[@]}))
run_index=0
completed=0
skipped=0

echo "Sequential principal-block surrogate Hessian analysis"
echo "  slurm_job_id=${SLURM_JOB_ID}"
echo "  cuda_visible_devices=${CUDA_VISIBLE_DEVICES}"
echo "  experiments=${EXPERIMENT_NAMES}"
echo "  checkpoint_steps=${CHECKPOINT_STEPS}"
echo "  scope_mode=${SCOPE_MODE}"
echo "  scopes=${SCOPE_LABELS[*]}"
echo "  total_runs=${total_runs}"
echo "  SLQ=${NUM_PROBES} probes x ${NUM_LANCZOS} Lanczos steps"
echo "  skip_existing=${SKIP_EXISTING}"

for experiment in "${EXPERIMENT_ARRAY[@]}"; do
  for step in "${STEP_ARRAY[@]}"; do
    if [[ ! "${step}" =~ ^[0-9]+$ ]]; then
      echo "Invalid checkpoint step: ${step}" >&2
      exit 1
    fi
    checkpoint="${CHECKPOINT_ROOT%/}/${experiment}/checkpoint-${step}"
    if [[ ! -f "${checkpoint}/model.safetensors" ]]; then
      echo "Missing checkpoint model: ${checkpoint}/model.safetensors" >&2
      exit 1
    fi
    if [[ ! -f "${checkpoint}/streaming_state_complete.json" || ! -f "${checkpoint}/streaming_state_rank0.pt" ]]; then
      echo "Checkpoint lacks completed streaming state: ${checkpoint}" >&2
      exit 1
    fi

    for scope_index in "${!SCOPE_LABELS[@]}"; do
      run_index=$((run_index + 1))
      scope_label=${SCOPE_LABELS[scope_index]}
      include_regex=${INCLUDE_REGEXES[scope_index]}
      output_dir="${RESULTS_ROOT%/}/${experiment}/checkpoint-${step}/${scope_label}"
      result_json="${output_dir}/surrogate_hessian_slq.json"

      if [[ "${SKIP_EXISTING}" == "1" && -f "${result_json}" ]]; then
        skipped=$((skipped + 1))
        echo "[${run_index}/${total_runs}] Skip existing ${experiment}/checkpoint-${step}/${scope_label}"
        continue
      fi

      echo "[${run_index}/${total_runs}] Analyze ${experiment}/checkpoint-${step}/${scope_label}"
      echo "  include_regex=${include_regex}"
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
        --include_regex "${include_regex}" \
        --output_dir "${output_dir}" \
        "${extra_args[@]}"
      completed=$((completed + 1))
    done
  done
done

echo "Finished sequential Hessian analysis: completed=${completed}, skipped=${skipped}, total=${total_runs}"
