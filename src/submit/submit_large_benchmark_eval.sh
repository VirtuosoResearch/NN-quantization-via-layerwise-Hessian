#!/bin/bash
#SBATCH --job-name=qat-benchmark-eval
#SBATCH --partition=rtx-batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=%j-%x.out

set -euo pipefail

# Default: evaluate the last three complete numeric checkpoints for every
# experiment listed in src/scripts/test_exps.txt.
#
# Submit examples:
#   sbatch src/submit/submit_large_benchmark_eval.sh
#   EXPERIMENT_LIST_FILE=/path/to/experiments.txt \
#     sbatch src/submit/submit_large_benchmark_eval.sh
#   EXPERIMENT_NAMES="large-llama-3-1b-ste-w1a16 large-llama-3-1b-ste-w2a16" \
#     sbatch src/submit/submit_large_benchmark_eval.sh
#   EXPERIMENT_NAMES="large-llama-3-1b-ste-w2a16" CHECKPOINT_STEPS="40000" \
#     sbatch src/submit/submit_large_benchmark_eval.sh
#   EXPERIMENT_NAMES="large-llama-3-1b-ste-w2a16" \
#     CHECKPOINT_STEPS="20000,40000,54000" \
#     sbatch src/submit/submit_large_benchmark_eval.sh
#
# Optional positional form:
#   submit_large_benchmark_eval.sh CHECKPOINT_ROOT \
#     "EXPERIMENT_NAME ..." "CHECKPOINT_STEP ..."

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "This is a Slurm submission script. Run it with:" >&2
  echo "  sbatch src/submit/submit_large_benchmark_eval.sh" >&2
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

# Experiment and checkpoint selection.
CHECKPOINT_ROOT=${1:-${CHECKPOINT_ROOT:-/scratch/zhang_zhens_neu/QAT/checkpoint}}
EXPERIMENT_NAMES=${2:-${EXPERIMENT_NAMES:-}}
EXPERIMENT_LIST_FILE=${EXPERIMENT_LIST_FILE:-src/scripts/test_exps.txt}
LAST_N_CHECKPOINTS=${LAST_N_CHECKPOINTS:-3}
CHECKPOINT_STEPS=${3:-${CHECKPOINT_STEPS:-}}
SKIP_EXISTING=${SKIP_EXISTING:-1}

# Standard benchmark configuration.
TASKS=${TASKS:-wikitext,arc_easy,arc_challenge,boolq,piqa,social_iqa,hellaswag,openbookqa,winogrande}
NUM_FEWSHOT=${NUM_FEWSHOT:-0}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-16}
MAX_LENGTH=${MAX_LENGTH:-2048}
BOOTSTRAP_ITERS=${BOOTSTRAP_ITERS:-0}
BF16=${BF16:-True}
LIMIT=${LIMIT:-}
LOG_SAMPLES=${LOG_SAMPLES:-False}
DEVICE=${DEVICE:-cuda}

# W&B receives one aggregate run per experiment, not one run per checkpoint.
LOG_TO_WANDB=${LOG_TO_WANDB:-True}
WANDB_PROJECT=${WANDB_PROJECT:-NN-quantization-large}
WANDB_ENTITY=${WANDB_ENTITY:-}
WANDB_RUN_NAME_SUFFIX=${WANDB_RUN_NAME_SUFFIX:-}
WANDB_MODE=${WANDB_MODE:-online}

# Cache and output locations.
CACHE_DIR=${CACHE_DIR:-/work/neu/p2026_0084_neu/dataset/.hf_cache}
BENCHMARK_CACHE_MARKER=${BENCHMARK_CACHE_MARKER:-"${CACHE_DIR%/}/.benchmark-eval-complete"}
REQUIRE_LOCAL_BENCHMARKS=${REQUIRE_LOCAL_BENCHMARKS:-1}
RESULTS_ROOT=${RESULTS_ROOT:-./results/benchmark_eval}
COLLECTION_JSON=${COLLECTION_JSON:-}
COLLECTION_CSV=${COLLECTION_CSV:-}

if ! [[ "${LAST_N_CHECKPOINTS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "LAST_N_CHECKPOINTS must be a positive integer: ${LAST_N_CHECKPOINTS}" >&2
  exit 1
fi

requested_checkpoint_steps=()
if [[ -n "${CHECKPOINT_STEPS}" ]]; then
  normalized_checkpoint_steps=${CHECKPOINT_STEPS//,/ }
  read -r -a checkpoint_step_values <<< "${normalized_checkpoint_steps}"
  declare -A seen_checkpoint_steps=()
  for checkpoint_step_value in "${checkpoint_step_values[@]}"; do
    checkpoint_step_value=${checkpoint_step_value#checkpoint-}
    if ! [[ "${checkpoint_step_value}" =~ ^[0-9]+$ ]]; then
      echo "CHECKPOINT_STEPS entries must be numeric steps: ${checkpoint_step_value}" >&2
      exit 1
    fi
    checkpoint_step_value=$((10#${checkpoint_step_value}))
    if [[ -n "${seen_checkpoint_steps[${checkpoint_step_value}]:-}" ]]; then
      echo "Duplicate checkpoint step: ${checkpoint_step_value}" >&2
      exit 1
    fi
    seen_checkpoint_steps["${checkpoint_step_value}"]=1
    requested_checkpoint_steps+=("${checkpoint_step_value}")
  done
  if [[ ${#requested_checkpoint_steps[@]} -eq 0 ]]; then
    echo "CHECKPOINT_STEPS did not contain a checkpoint step." >&2
    exit 1
  fi

  checkpoint_step_tag=""
  for checkpoint_step_value in "${requested_checkpoint_steps[@]}"; do
    checkpoint_step_tag+="${checkpoint_step_value}-"
  done
  checkpoint_step_tag=${checkpoint_step_tag%-}
  if [[ ${#requested_checkpoint_steps[@]} -eq 1 ]]; then
    SELECTION_TAG="checkpoint-${checkpoint_step_tag}"
  else
    SELECTION_TAG="checkpoints-${checkpoint_step_tag}"
  fi
  SELECTION_DESCRIPTION="explicit checkpoint steps: ${requested_checkpoint_steps[*]}"
  EXPECTED_CHECKPOINTS=${#requested_checkpoint_steps[@]}
else
  SELECTION_TAG="last-${LAST_N_CHECKPOINTS}"
  SELECTION_DESCRIPTION="last ${LAST_N_CHECKPOINTS} complete numeric checkpoints"
  EXPECTED_CHECKPOINTS=${LAST_N_CHECKPOINTS}
fi

WANDB_RUN_NAME_SUFFIX=${WANDB_RUN_NAME_SUFFIX:-${SELECTION_TAG}-benchmark-eval}
COLLECTION_JSON=${COLLECTION_JSON:-"${RESULTS_ROOT%/}/${SELECTION_TAG}-selected-experiments.json"}
COLLECTION_CSV=${COLLECTION_CSV:-"${RESULTS_ROOT%/}/${SELECTION_TAG}-selected-experiments.csv"}

if [[ ! -d "${CHECKPOINT_ROOT}" ]]; then
  echo "Checkpoint root not found: ${CHECKPOINT_ROOT}" >&2
  exit 1
fi

export HF_HOME="${CACHE_DIR}"
export HF_HUB_CACHE="${HF_HOME}/hub"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE

if [[ "${REQUIRE_LOCAL_BENCHMARKS}" == "1" ]]; then
  if [[ ! -f "${BENCHMARK_CACHE_MARKER}" ]]; then
    echo "Local benchmark cache is not marked complete: ${BENCHMARK_CACHE_MARKER}" >&2
    echo "Submit the download job first:" >&2
    echo "  sbatch src/scripts/submit_download_benchmark_datasets.sh" >&2
    exit 1
  fi
  export HF_HUB_OFFLINE=1
  export HF_DATASETS_OFFLINE=1
fi

mkdir -p \
  "${HF_HUB_CACHE}" \
  "${HF_DATASETS_CACHE}" \
  "${TRANSFORMERS_CACHE}" \
  "${RESULTS_ROOT}"

echo "Large-model benchmark evaluation"
echo "  checkpoint_root=${CHECKPOINT_ROOT}"
echo "  experiment_names=${EXPERIMENT_NAMES:-<from experiment list file>}"
echo "  experiment_list_file=${EXPERIMENT_LIST_FILE}"
echo "  checkpoint_selection=${SELECTION_DESCRIPTION}"
echo "  tasks=${TASKS}"
echo "  batch_size=${EVAL_BATCH_SIZE}"
echo "  max_length=${MAX_LENGTH}"
echo "  bootstrap_iters=${BOOTSTRAP_ITERS}"
echo "  skip_existing=${SKIP_EXISTING}"
echo "  results_root=${RESULTS_ROOT}"
echo "  wandb_enabled=${LOG_TO_WANDB}"
echo "  wandb_project=${WANDB_PROJECT}"
echo "  wandb_entity=${WANDB_ENTITY:-<default>}"
echo "  wandb_mode=${WANDB_MODE}"
echo "  hostname=$(hostname)"
echo "  slurm_job_id=${SLURM_JOB_ID}"
echo "  slurm_job_gpus=${SLURM_JOB_GPUS:-<unset>}"
echo "  cuda_visible_devices=${CUDA_VISIBLE_DEVICES}"
nvidia-smi \
  --query-gpu=index,name,driver_version,memory.total \
  --format=csv,noheader
python -c 'import torch; assert torch.cuda.is_available(), f"PyTorch {torch.__version__} (CUDA {torch.version.cuda}) cannot initialize the allocated GPU"; print(f"PyTorch CUDA check: version={torch.__version__}, runtime={torch.version.cuda}, device={torch.cuda.get_device_name(0)}", flush=True)'

experiment_dirs=()
requested_experiments=()
if [[ -n "${EXPERIMENT_NAMES}" ]]; then
  read -r -a requested_experiments <<< "${EXPERIMENT_NAMES}"
else
  if [[ ! -f "${EXPERIMENT_LIST_FILE}" ]]; then
    echo "Experiment list file not found: ${EXPERIMENT_LIST_FILE}" >&2
    exit 1
  fi
  while IFS= read -r experiment_line || [[ -n "${experiment_line}" ]]; do
    experiment_line=${experiment_line%$'\r'}
    experiment_line=${experiment_line%%#*}
    read -r experiment_name extra_text <<< "${experiment_line}"
    [[ -n "${experiment_name:-}" ]] || continue
    if [[ -n "${extra_text:-}" ]]; then
      echo "Each experiment-list line must contain one directory name: ${experiment_line}" >&2
      exit 1
    fi
    requested_experiments+=("${experiment_name}")
  done < "${EXPERIMENT_LIST_FILE}"
fi

declare -A seen_experiments=()
for experiment_name in "${requested_experiments[@]}"; do
  if [[ -n "${seen_experiments[${experiment_name}]:-}" ]]; then
    echo "Duplicate experiment in selection: ${experiment_name}" >&2
    exit 1
  fi
  seen_experiments["${experiment_name}"]=1
  experiment_dir="${CHECKPOINT_ROOT%/}/${experiment_name}"
  if [[ ! -d "${experiment_dir}" ]]; then
    echo "Requested experiment directory not found: ${experiment_dir}" >&2
    exit 1
  fi
  experiment_dirs+=("${experiment_dir}")
done

if [[ ${#experiment_dirs[@]} -eq 0 ]]; then
  echo "No experiment directories found under ${CHECKPOINT_ROOT}" >&2
  exit 1
fi

collection_summaries=()
evaluated_experiments=0
skipped_experiments=0

for experiment_dir in "${experiment_dirs[@]}"; do
  experiment_name=${experiment_dir##*/}
  checkpoint_records=()
  unset checkpoint_paths_by_step
  declare -A checkpoint_paths_by_step=()

  for checkpoint_dir in "${experiment_dir%/}"/checkpoint-*; do
    [[ -d "${checkpoint_dir}" ]] || continue
    checkpoint_name=${checkpoint_dir##*/}
    checkpoint_step=${checkpoint_name#checkpoint-}
    [[ "${checkpoint_step}" =~ ^[0-9]+$ ]] || continue
    if [[ ! -f "${checkpoint_dir}/trainer_state.json" ]]; then
      continue
    fi
    if [[ ! -f "${checkpoint_dir}/model.safetensors" \
          && ! -f "${checkpoint_dir}/model.safetensors.index.json" \
          && ! -f "${checkpoint_dir}/pytorch_model.bin" \
          && ! -f "${checkpoint_dir}/pytorch_model.bin.index.json" ]]; then
      continue
    fi
    checkpoint_records+=("${checkpoint_step}"$'\t'"${checkpoint_dir}")
    checkpoint_paths_by_step["${checkpoint_step}"]=${checkpoint_dir}
  done

  selected_records=()
  if [[ ${#requested_checkpoint_steps[@]} -gt 0 ]]; then
    for checkpoint_step in "${requested_checkpoint_steps[@]}"; do
      if [[ -z "${checkpoint_paths_by_step[${checkpoint_step}]+x}" ]]; then
        echo "Requested complete checkpoint is missing: ${experiment_dir}/checkpoint-${checkpoint_step}" >&2
        exit 1
      fi
      selected_records+=(
        "${checkpoint_step}"$'\t'"${checkpoint_paths_by_step[${checkpoint_step}]}"
      )
    done
  else
    if (( ${#checkpoint_records[@]} < LAST_N_CHECKPOINTS )); then
      echo "Skip ${experiment_name}: found ${#checkpoint_records[@]} complete numeric checkpoints; need ${LAST_N_CHECKPOINTS}"
      skipped_experiments=$((skipped_experiments + 1))
      continue
    fi

    mapfile -t sorted_records < <(
      printf '%s\n' "${checkpoint_records[@]}" | sort -n -k1,1
    )
    first_selected=$((${#sorted_records[@]} - LAST_N_CHECKPOINTS))
    selected_records=("${sorted_records[@]:${first_selected}:${LAST_N_CHECKPOINTS}}")
  fi

  experiment_results_dir="${RESULTS_ROOT%/}/${experiment_name}"
  mkdir -p "${experiment_results_dir}"
  checkpoint_result_paths=()
  selected_steps=()

  for record in "${selected_records[@]}"; do
    checkpoint_step=${record%%$'\t'*}
    checkpoint_dir=${record#*$'\t'}
    selected_steps+=("${checkpoint_step}")
    output_dir="${experiment_results_dir%/}/checkpoint-${checkpoint_step}"
    output_path="${output_dir%/}/benchmark_eval_results.json"
    # The versioned marker invalidates results produced before evaluation began
    # restoring weight_clip_val dtypes from checkpoint state.
    result_marker="${output_dir%/}/.benchmark-eval-checkpoint-scale-dtype-v1-complete"
    checkpoint_result_paths+=("${output_path}")
    mkdir -p "${output_dir}"

    if [[ "${SKIP_EXISTING}" == "1" \
          && -f "${output_path}" \
          && -f "${result_marker}" ]]; then
      echo "Reuse ${experiment_name}/checkpoint-${checkpoint_step}"
      continue
    fi

    eval_args=(
      --checkpoint_dir "${checkpoint_dir}"
      --tasks "${TASKS}"
      --num_fewshot "${NUM_FEWSHOT}"
      --batch_size "${EVAL_BATCH_SIZE}"
      --max_length "${MAX_LENGTH}"
      --bootstrap_iters "${BOOTSTRAP_ITERS}"
      --bf16 "${BF16}"
      --log_samples "${LOG_SAMPLES}"
      --device "${DEVICE}"
      --cache_dir "${CACHE_DIR}"
      --output_path "${output_path}"
      --log_to_wandb False
    )
    if [[ -n "${LIMIT}" ]]; then
      eval_args+=(--limit "${LIMIT}")
    fi

    echo "Evaluate ${experiment_name}/checkpoint-${checkpoint_step}"
    python src/large_eval.py "${eval_args[@]}"
    touch "${result_marker}"
  done

  summary_path="${experiment_results_dir%/}/${SELECTION_TAG}-summary.json"
  summary_args=(
    experiment
    --experiment_name "${experiment_name}"
    --output_path "${summary_path}"
    --expected_checkpoints "${EXPECTED_CHECKPOINTS}"
    --wandb_project "${WANDB_PROJECT}"
    --wandb_run_name "${experiment_name}-${WANDB_RUN_NAME_SUFFIX}"
  )
  if [[ "${LOG_TO_WANDB}" == "True" || "${LOG_TO_WANDB}" == "true" || "${LOG_TO_WANDB}" == "1" ]]; then
    summary_args+=(--log_to_wandb)
  fi
  if [[ -n "${WANDB_ENTITY}" ]]; then
    summary_args+=(--wandb_entity "${WANDB_ENTITY}")
  fi
  summary_args+=("${checkpoint_result_paths[@]}")

  export WANDB_DIR="${experiment_results_dir%/}/wandb"
  mkdir -p "${WANDB_DIR}"
  python src/summarize_benchmark_evaluations.py "${summary_args[@]}"
  collection_summaries+=("${summary_path}")
  evaluated_experiments=$((evaluated_experiments + 1))
  echo "Completed ${experiment_name}: checkpoints ${selected_steps[*]}"
done

if [[ ${#collection_summaries[@]} -eq 0 ]]; then
  echo "No experiment satisfied checkpoint selection: ${SELECTION_DESCRIPTION}." >&2
  exit 1
fi

python src/summarize_benchmark_evaluations.py collection \
  --output_json "${COLLECTION_JSON}" \
  --output_csv "${COLLECTION_CSV}" \
  "${collection_summaries[@]}"

echo "Finished evaluation (${SELECTION_DESCRIPTION}): evaluated=${evaluated_experiments}, skipped=${skipped_experiments}"
echo "Collection JSON: ${COLLECTION_JSON}"
echo "Collection CSV: ${COLLECTION_CSV}"
