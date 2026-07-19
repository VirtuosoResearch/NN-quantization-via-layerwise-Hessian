#!/bin/bash
#SBATCH --job-name=jump-curvature
#SBATCH --partition=rtx-batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out

# Single-GPU, non-array runner for jump-aligned Rayleigh quotients and the
# within- versus cross-layer quadratic-form decomposition.
#
# Batch:
#   sbatch src/submit/submit_jump_aligned_surrogate_curvature.sh
# Interactive allocation:
#   bash src/submit/submit_jump_aligned_surrogate_curvature.sh
#
# Override examples:
#   CHECKPOINT_PAIRS="2000:4000 8000:10000 16000:18000" \
#     sbatch src/submit/submit_jump_aligned_surrogate_curvature.sh
#   DECOMPOSITION_METHOD=exact DECOMPOSITION_GROUP=block \
#     sbatch src/submit/submit_jump_aligned_surrogate_curvature.sh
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
  echo "The Slurm allocation did not expose the requested GPU." >&2
  exit 1
fi

module load miniforge3
module load cuda
source /home/zhang_zhens_neu/miniforge3/etc/profile.d/conda.sh
conda activate qat

cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian

CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-/scratch/zhang_zhens_neu/QAT/checkpoint}
EXPERIMENT_NAMES=${EXPERIMENT_NAMES:-"large-llama-3-1b-ste-w1a16 large-llama-3-1b-ste-stretched-elastic-v2-w1.58a16 large-llama-3-1b-ste-w2a16 large-llama-3-1b-ste-w4a16"}
# The default is one matched training phase for all four quantizers.  Add more
# A:B pairs after checking the first job's runtime; every pair performs several
# full-model exact HVPs.
CHECKPOINT_PAIRS=${CHECKPOINT_PAIRS:-"16000:18000"}

RESULTS_ROOT=${RESULTS_ROOT:-./results/jump_aligned_surrogate_curvature}
NUM_BATCHES=${NUM_BATCHES:-1}
BLOCK_SIZE=${BLOCK_SIZE:-128}
SEED=${SEED:-42}
CACHE_DIR=${CACHE_DIR:-/work/neu/p2026_0084_neu/dataset/.hf_cache}
INCLUDE_REGEX=${INCLUDE_REGEX:-}
EXCLUDE_REGEX=${EXCLUDE_REGEX:-}

CONTROL_VECTOR=${CONTROL_VECTOR:-code_jump}
NUM_SUPPORT_SIGN_CONTROLS=${NUM_SUPPORT_SIGN_CONTROLS:-3}
NUM_LAYER_RANDOM_CONTROLS=${NUM_LAYER_RANDOM_CONTROLS:-3}
DECOMPOSITION_VECTORS=${DECOMPOSITION_VECTORS:-code_jump}
DECOMPOSITION_GROUP=${DECOMPOSITION_GROUP:-layer}
DECOMPOSITION_METHOD=${DECOMPOSITION_METHOD:-rademacher}
NUM_GROUP_SIGN_PROBES=${NUM_GROUP_SIGN_PROBES:-8}
SKIP_EXISTING=${SKIP_EXISTING:-1}

read -r -a EXPERIMENT_ARRAY <<< "${EXPERIMENT_NAMES}"
read -r -a PAIR_ARRAY <<< "${CHECKPOINT_PAIRS}"
if [[ ${#EXPERIMENT_ARRAY[@]} -eq 0 || ${#PAIR_ARRAY[@]} -eq 0 ]]; then
  echo "EXPERIMENT_NAMES and CHECKPOINT_PAIRS must be nonempty." >&2
  exit 1
fi

case "${DECOMPOSITION_GROUP}" in
  layer|block|projection) ;;
  *)
    echo "DECOMPOSITION_GROUP must be layer, block, or projection." >&2
    exit 1
    ;;
esac
case "${DECOMPOSITION_METHOD}" in
  rademacher|exact) ;;
  *)
    echo "DECOMPOSITION_METHOD must be rademacher or exact." >&2
    exit 1
    ;;
esac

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
if [[ -n "${EXCLUDE_REGEX}" ]]; then
  extra_args+=(--exclude_regex "${EXCLUDE_REGEX}")
fi

total_runs=$((${#EXPERIMENT_ARRAY[@]} * ${#PAIR_ARRAY[@]}))
run_index=0
completed=0
skipped=0

echo "Sequential jump-aligned surrogate-curvature analysis"
echo "  slurm_job_id=${SLURM_JOB_ID}"
echo "  cuda_visible_devices=${CUDA_VISIBLE_DEVICES}"
echo "  experiments=${EXPERIMENT_NAMES}"
echo "  checkpoint_pairs=${CHECKPOINT_PAIRS}"
echo "  controls=support-sign:${NUM_SUPPORT_SIGN_CONTROLS}, layer-random:${NUM_LAYER_RANDOM_CONTROLS}"
echo "  decomposition=${DECOMPOSITION_METHOD}/${DECOMPOSITION_GROUP}, probes=${NUM_GROUP_SIGN_PROBES}"
echo "  total_runs=${total_runs}"

for experiment in "${EXPERIMENT_ARRAY[@]}"; do
  experiment_dir="${CHECKPOINT_ROOT%/}/${experiment}"
  for pair in "${PAIR_ARRAY[@]}"; do
    run_index=$((run_index + 1))
    if [[ ! "${pair}" =~ ^([0-9]+):([0-9]+)$ ]]; then
      echo "Invalid checkpoint pair ${pair}; expected A:B." >&2
      exit 1
    fi
    step_a=${BASH_REMATCH[1]}
    step_b=${BASH_REMATCH[2]}
    if ((step_b <= step_a)); then
      echo "Checkpoint pair must be increasing: ${pair}" >&2
      exit 1
    fi
    checkpoint_a="${experiment_dir}/checkpoint-${step_a}"
    checkpoint_b="${experiment_dir}/checkpoint-${step_b}"
    for checkpoint in "${checkpoint_a}" "${checkpoint_b}"; do
      if [[ ! -f "${checkpoint}/model.safetensors" ]]; then
        echo "Missing checkpoint model: ${checkpoint}/model.safetensors" >&2
        exit 1
      fi
    done
    if [[ ! -f "${checkpoint_b}/streaming_state_complete.json" || ! -f "${checkpoint_b}/streaming_state_rank0.pt" ]]; then
      echo "Checkpoint B lacks completed streaming state: ${checkpoint_b}" >&2
      exit 1
    fi

    output_dir="${RESULTS_ROOT%/}/${experiment}/checkpoint-${step_a}-to-${step_b}"
    result_json="${output_dir}/jump_aligned_surrogate_curvature.json"
    if [[ "${SKIP_EXISTING}" == "1" && -f "${result_json}" ]]; then
      skipped=$((skipped + 1))
      echo "[${run_index}/${total_runs}] Skip existing ${experiment}/${pair}"
      continue
    fi

    echo "[${run_index}/${total_runs}] Analyze ${experiment}/checkpoint-${step_a}->checkpoint-${step_b}"
    echo "  output_dir=${output_dir}"
    python src/analyze_jump_aligned_surrogate_curvature.py \
      --checkpoint_a "${checkpoint_a}" \
      --checkpoint_b "${checkpoint_b}" \
      --num_batches "${NUM_BATCHES}" \
      --block_size "${BLOCK_SIZE}" \
      --device cuda \
      --cache_dir "${CACHE_DIR}" \
      --seed "${SEED}" \
      --control_vector "${CONTROL_VECTOR}" \
      --num_support_sign_controls "${NUM_SUPPORT_SIGN_CONTROLS}" \
      --num_layer_random_controls "${NUM_LAYER_RANDOM_CONTROLS}" \
      --decomposition_vectors "${DECOMPOSITION_VECTORS}" \
      --decomposition_group "${DECOMPOSITION_GROUP}" \
      --decomposition_method "${DECOMPOSITION_METHOD}" \
      --num_group_sign_probes "${NUM_GROUP_SIGN_PROBES}" \
      --output_dir "${output_dir}" \
      "${extra_args[@]}"
    completed=$((completed + 1))
  done
done

echo "Finished: completed=${completed}, skipped=${skipped}, total=${total_runs}"
