#!/bin/bash
# Run serially inside an interactive single-GPU Slurm allocation.
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" || -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Run inside an interactive Slurm GPU allocation, not on the login node." >&2
  exit 1
fi

module load miniforge3
module load cuda
source /home/zhang_zhens_neu/miniforge3/etc/profile.d/conda.sh
conda activate qat
cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian

python -m py_compile \
  src/analyze_one_step_actual_update_residual.py \
  src/summarize_checkpoint_q_directional_derivative.py

CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-/scratch/zhang_zhens_neu/QAT/checkpoint}
RESULTS_ROOT=${RESULTS_ROOT:-./results/checkpoint_q_directional_derivative}
EXPERIMENT_NAMES=${EXPERIMENT_NAMES:-"large-llama-3-1b-ste-w1a16 large-llama-3-1b-ste-w2a16 large-llama-3-1b-ste-w4a16 large-llama-3-1b-aqg-w1a16-sigma0.25-scaleTrue large-llama-3-1b-aqg-w2a16-sigma0.15-scaleTrue"}
CHECKPOINT_STEPS=${CHECKPOINT_STEPS:-"2000 4000 6000 8000 10000 12000 14000 16000 18000 20000 22000 24000 26000 28000 30000 32000 34000 36000 38000 40000 42000 44000 46000 48000 50000"}
NUM_SEQUENCES=${NUM_SEQUENCES:-8}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1}
BLOCK_SIZE=${BLOCK_SIZE:-2048}
INCLUDE_REGEX=${INCLUDE_REGEX:-}
SEED=${SEED:-42}
SKIP_EXISTING=${SKIP_EXISTING:-1}
CACHE_DIR=${CACHE_DIR:-/work/neu/p2026_0084_neu/dataset/.hf_cache}

export HF_HOME=${HF_HOME:-${CACHE_DIR}}
export HF_HUB_CACHE=${HF_HUB_CACHE:-${HF_HOME}/hub}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-${HF_HOME}/datasets}
export TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}
export TOKENIZERS_PARALLELISM=false
mkdir -p "${RESULTS_ROOT}" "${HF_HUB_CACHE}" "${HF_DATASETS_CACHE}" "${TRANSFORMERS_CACHE}"

read -r -a experiments <<< "${EXPERIMENT_NAMES}"
read -r -a steps <<< "${CHECKPOINT_STEPS}"
extra_args=()
if [[ -n "${INCLUDE_REGEX}" ]]; then
  extra_args+=(--include_regex "${INCLUDE_REGEX}")
fi

echo "Checkpoint one-step Q directional-derivative measurement"
echo "  definition=<grad_Q L(Q_old), Q_new-Q_old>"
echo "  finite_q_loss=L(old non-Q params, Q_new)-L(old non-Q params, Q_old)"
echo "  taylor_remainder=finite_q_loss-directional_derivative"
echo "  experiments=${EXPERIMENT_NAMES}"
echo "  checkpoint_steps=${CHECKPOINT_STEPS}"
echo "  num_sequences=${NUM_SEQUENCES}, block_size=${BLOCK_SIZE}"

completed=0
skipped=0
unavailable=0
for experiment in "${experiments[@]}"; do
  for step in "${steps[@]}"; do
    checkpoint="${CHECKPOINT_ROOT%/}/${experiment}/checkpoint-${step}"
    if [[ ! -d "${checkpoint}" ]]; then
      unavailable=$((unavailable + 1))
      continue
    fi
    complete=1
    for required in model.safetensors optimizer.pt training_args.bin streaming_state_complete.json streaming_state_rank0.pt; do
      [[ -f "${checkpoint}/${required}" ]] || complete=0
    done
    if [[ "${complete}" != 1 ]]; then
      echo "Skip incomplete ${experiment}/checkpoint-${step}"
      unavailable=$((unavailable + 1))
      continue
    fi
    output_dir="${RESULTS_ROOT%/}/${experiment}/checkpoint-${step}"
    result="${output_dir}/checkpoint_q_directional_derivative.json"
    if [[ "${SKIP_EXISTING}" == 1 && -s "${result}" ]] \
      && grep -q '"analysis_version": 5' "${result}"; then
      echo "Skip existing ${experiment}/checkpoint-${step}"
      skipped=$((skipped + 1))
      continue
    fi
    echo "Measure ${experiment}/checkpoint-${step}"
    python src/analyze_one_step_actual_update_residual.py \
      --checkpoint "${checkpoint}" \
      --num_sequences "${NUM_SEQUENCES}" \
      --micro_batch_size "${MICRO_BATCH_SIZE}" \
      --block_size "${BLOCK_SIZE}" \
      --device cuda \
      --cache_dir "${CACHE_DIR}" \
      --seed "${SEED}" \
      --output_dir "${output_dir}" \
      "${extra_args[@]}"
    completed=$((completed + 1))
  done
done

python src/summarize_checkpoint_q_directional_derivative.py \
  --results_root "${RESULTS_ROOT}"
echo "Finished: completed=${completed}, skipped=${skipped}, unavailable=${unavailable}"
