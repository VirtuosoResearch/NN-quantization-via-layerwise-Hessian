#!/bin/bash
#SBATCH --job-name=bag-boundary-dist
#SBATCH --partition=rtx-batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out

# Compare STE and AQG/BAG from identical STE checkpoint states. For every real
# optimizer step, sampled latent coordinates are binned by their pre-update
# normalized distance d=min_j|W/alpha-m_j| to the nearest hard-quantizer
# decision boundary. Runs are sequential to keep GPU memory bounded.
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Submit with sbatch or run inside an interactive Slurm GPU allocation." >&2
  echo "Do not execute project code on the login node." >&2
  exit 1
fi
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  echo "This is a serial non-array runner." >&2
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
source src/scripts/hf_work_env.sh
require_local_large_model llama-3-1b
require_local_fineweb_edu "${FINEWEB_EDU_LOCAL_DIR}" "${FINEWEB_EDU_CONFIG}"

# This executes on the allocated compute node, never on the login node.
python -m unittest src/test_boundary_update_distribution.py

CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-/scratch/zhang_zhens_neu/QAT/checkpoint}
RESULTS_ROOT=${RESULTS_ROOT:-./results/bag_boundary_update_distribution}
CHECKPOINT_STEPS=${CHECKPOINT_STEPS:-"50000"}
PRECISIONS=${PRECISIONS:-"W1 W2"}
BACKWARD_RULES=${BACKWARD_RULES:-"ste aqg"}
SOURCE_EXPERIMENT_W1=${SOURCE_EXPERIMENT_W1:-large-llama-3-1b-ste-w1a16}
SOURCE_EXPERIMENT_W2=${SOURCE_EXPERIMENT_W2:-large-llama-3-1b-ste-w2a16}

EXTRA_STEPS=${EXTRA_STEPS:-100}
TRAINING_MAX_STEPS=${TRAINING_MAX_STEPS:-240000}
MODEL_MAX_LENGTH=${MODEL_MAX_LENGTH:-128}
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-1}
GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-1}
SAMPLES_PER_LAYER=${SAMPLES_PER_LAYER:-65536}
INCLUDE_REGEX=${INCLUDE_REGEX:-}
LOG_BY_LAYER=${LOG_BY_LAYER:-True}
DISTANCE_EDGES=${DISTANCE_EDGES:-"0,0.05,0.1,0.2,0.4,0.8,inf"}
AQG_SIGMA_STEP_RATIO_W1=${AQG_SIGMA_STEP_RATIO_W1:-0.25}
AQG_SIGMA_STEP_RATIO_W2=${AQG_SIGMA_STEP_RATIO_W2:-0.15}
AQG_GAUSSIAN_TRUNCATION=${AQG_GAUSSIAN_TRUNCATION:-6.0}

read -r -a precision_array <<< "${PRECISIONS}"
read -r -a backward_array <<< "${BACKWARD_RULES}"
read -r -a step_array <<< "${CHECKPOINT_STEPS}"
if [[ ${#precision_array[@]} -eq 0 || ${#backward_array[@]} -eq 0 || ${#step_array[@]} -eq 0 ]]; then
  echo "PRECISIONS, BACKWARD_RULES, and CHECKPOINT_STEPS must be nonempty." >&2
  exit 1
fi
if ((EXTRA_STEPS <= 0)); then
  echo "EXTRA_STEPS must be positive." >&2
  exit 1
fi

mkdir -p "${RESULTS_ROOT}"
summary_args=()
total_runs=$((${#precision_array[@]} * ${#backward_array[@]} * ${#step_array[@]}))
run_index=0

echo "Boundary-conditioned latent-update distribution"
echo "  methods=${BACKWARD_RULES} (aqg is BAG)"
echo "  precisions=${PRECISIONS}"
echo "  source_steps=${CHECKPOINT_STEPS}"
echo "  W1_source=${SOURCE_EXPERIMENT_W1}"
echo "  W2_source=${SOURCE_EXPERIMENT_W2}"
echo "  optimizer_steps_per_run=${EXTRA_STEPS}"
echo "  deterministic_samples_per_layer=${SAMPLES_PER_LAYER}"
echo "  distance_edges=${DISTANCE_EDGES}"
echo "  continuation=single-GPU controlled branch; source streaming cursor is not restored"

for precision in "${precision_array[@]}"; do
  case "${precision}" in
    W1|w1)
      precision=W1
      w_bits=1
      weight_quantizer=lsq
      source_experiment=${SOURCE_EXPERIMENT_W1}
      sigma_ratio=${AQG_SIGMA_STEP_RATIO_W1}
      ;;
    W2|w2)
      precision=W2
      w_bits=2
      weight_quantizer=stretched_elastic
      source_experiment=${SOURCE_EXPERIMENT_W2}
      sigma_ratio=${AQG_SIGMA_STEP_RATIO_W2}
      ;;
    *)
      echo "Unsupported precision ${precision}; expected W1 or W2." >&2
      exit 1
      ;;
  esac

  for step in "${step_array[@]}"; do
    if [[ ! "${step}" =~ ^[0-9]+$ ]]; then
      echo "Invalid checkpoint step: ${step}" >&2
      exit 1
    fi
    source_checkpoint="${CHECKPOINT_ROOT%/}/${source_experiment}/checkpoint-${step}"
    for required in model.safetensors optimizer.pt scheduler.pt trainer_state.json; do
      if [[ ! -f "${source_checkpoint}/${required}" ]]; then
        echo "Missing ${source_checkpoint}/${required}" >&2
        exit 1
      fi
    done

    for backward in "${backward_array[@]}"; do
      if [[ "${backward}" != "ste" && "${backward}" != "aqg" ]]; then
        echo "Unsupported backward rule ${backward}; expected ste or aqg." >&2
        exit 1
      fi
      run_index=$((run_index + 1))
      method_label=${backward^^}
      if [[ "${backward}" == "aqg" ]]; then
        method_label=BAG
      fi
      output_dir="${RESULTS_ROOT%/}/${precision}/checkpoint-${step}/${backward}"
      metrics_file="${output_dir}/boundary_update_distribution.jsonl"
      expected_records=$((EXTRA_STEPS + 1))
      summary_args+=(--input "${precision}-${method_label}-step${step}=${metrics_file}")

      if [[ -f "${metrics_file}" ]]; then
        existing_records=$(wc -l < "${metrics_file}")
        if ((existing_records == expected_records)); then
          echo "[${run_index}/${total_runs}] Skip complete ${precision}/${backward}/checkpoint-${step}"
          continue
        fi
        echo "Refusing to append to incomplete output ${metrics_file} " \
             "(${existing_records}/${expected_records} records)." >&2
        echo "Remove that run directory or choose a new RESULTS_ROOT." >&2
        exit 1
      fi

      echo "[${run_index}/${total_runs}] ${precision} checkpoint-${step}: ${backward}"
      extra_args=()
      if [[ -n "${INCLUDE_REGEX}" ]]; then
        extra_args+=(--boundary_update_include_regex "${INCLUDE_REGEX}")
      fi

      set +e
      torchrun --nnodes=1 --nproc_per_node=1 src/large_main.py \
        --model_preset llama-3-1b \
        --dataset_name "${FINEWEB_EDU_LOCAL_DIR}" \
        --dataset_config_name "${FINEWEB_EDU_CONFIG}" \
        --dataset_split train \
        --dataset_text_field text \
        --streaming True \
        --train_tokens 20000000000 \
        --max_steps "${TRAINING_MAX_STEPS}" \
        --output_dir "${output_dir}" \
        --cache_dir "${HF_HOME}" \
        --do_train True \
        --do_eval False \
        --bf16 True \
        --fp16 False \
        --model_max_length "${MODEL_MAX_LENGTH}" \
        --per_device_train_batch_size "${PER_DEVICE_BATCH_SIZE}" \
        --per_device_eval_batch_size 1 \
        --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}" \
        --dataloader_num_workers 0 \
        --learning_rate 2e-5 \
        --weight_decay 0.0 \
        --warmup_ratio 0.0 \
        --lr_scheduler_type cosine \
        --logging_steps 1 \
        --report_to none \
        --save_strategy no \
        --save_final_model False \
        --auto_resume False \
        --resume_streaming_state False \
        --resume_from_checkpoint_path "${source_checkpoint}" \
        --tf32 False \
        --gradient_checkpointing False \
        --share_embedding True \
        --w_bits "${w_bits}" \
        --weight_quantizer "${weight_quantizer}" \
        --a_bits 16 \
        --qat_baseline "${backward}" \
        --aqg_sigma_step_ratio "${sigma_ratio}" \
        --aqg_gaussian_truncation "${AQG_GAUSSIAN_TRUNCATION}" \
        --aqg_analytic_scale_response True \
        --track_boundary_update_distribution True \
        --boundary_update_start_step "${step}" \
        --boundary_update_interval 1 \
        --boundary_update_stop_after_steps "${EXTRA_STEPS}" \
        --boundary_update_samples_per_layer "${SAMPLES_PER_LAYER}" \
        --boundary_update_log_by_layer "${LOG_BY_LAYER}" \
        --boundary_update_distance_edges "${DISTANCE_EDGES}" \
        "${extra_args[@]}"
      train_status=$?
      set -e

      actual_records=0
      if [[ -f "${metrics_file}" ]]; then
        actual_records=$(wc -l < "${metrics_file}")
      fi
      if ((actual_records != expected_records)); then
        echo "Run produced ${actual_records}/${expected_records} records." >&2
        if ((train_status != 0)); then
          exit "${train_status}"
        fi
        exit 1
      fi
      if ((train_status != 0)); then
        echo "torchrun returned ${train_status} after completing the diagnostic; continuing." >&2
      fi
    done
  done
done

python src/summarize_boundary_update_distribution.py \
  "${summary_args[@]}" \
  --output_dir "${RESULTS_ROOT%/}/summary"

echo "Finished ${total_runs} runs."
echo "Summary: ${RESULTS_ROOT%/}/summary/boundary_update_summary.csv"
echo "Plot: ${RESULTS_ROOT%/}/summary/boundary_update_summary.png"
