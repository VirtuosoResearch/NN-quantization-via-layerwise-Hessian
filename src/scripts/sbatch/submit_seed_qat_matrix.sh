#!/usr/bin/env bash
# Submit multi-seed uniform vs two_point QAT in 3 batches (QOS-friendly, max 4 GPUs).
#
# Batch 1 — 2 jobs:  FP32 + analysis + DP for seed1 and seed2
# Batch 2 — 1 array: seed1 QAT matrix (6 tasks, at most 4 GPUs via %4)
# Batch 3 — 1 array: seed2 QAT matrix (6 tasks, at most 4 GPUs via %4)
#
# Usage (Explorer login node):
#   bash src/scripts/sbatch/submit_seed_qat_matrix.sh 1
#   bash src/scripts/sbatch/submit_seed_qat_matrix.sh 2
#   bash src/scripts/sbatch/submit_seed_qat_matrix.sh 3
#
# Or run all steps interactively (waits for batch 1 between 2 and 3):
#   bash src/scripts/sbatch/submit_seed_qat_matrix.sh all

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${REPO_ROOT}"

PREP_SBATCH="${SCRIPT_DIR}/run_seed_qat_prepare.sbatch"
QAT_ARRAY_SBATCH="${SCRIPT_DIR}/run_seed_qat_qat_array.sbatch"
JOB_IDS_FILE="${JOB_IDS_FILE:-logs/seed_qat_job_ids.env}"

declare -A DATA_SEEDS=(
  [1]=7331
  [2]=8342
)

usage() {
  cat <<'EOF'
Usage: bash src/scripts/sbatch/submit_seed_qat_matrix.sh {1|2|3|all}

  1   Submit prepare only (seed1 + seed2, 2 sbatch jobs).
      Writes PREP1/PREP2 job IDs to logs/seed_qat_job_ids.env

  2   Submit seed1 QAT array (1 sbatch job, 6 tasks, max 4 GPUs).
      Needs PREP1 job id, or SKIP_DEP=1 / prepare artifacts on disk.

  3   Submit seed2 QAT array (1 sbatch job, 6 tasks, max 4 GPUs).
      Needs PREP2 job id, or SKIP_DEP=1 / prepare artifacts on disk.

  all Run 1, wait for both prepares, then 2 and 3.

Environment overrides:
  PREP1, PREP2   prepare job ids (skip reading job_ids file)
  SKIP_DEP=1     submit QAT without PREP job id or dependency (artifacts recommended)
  JOB_IDS_FILE   path to store/load prepare job ids (default: logs/seed_qat_job_ids.env)
EOF
}

submit_batch1() {
  mkdir -p logs
  local prep1 prep2
  prep1="$(sbatch --parsable \
    --export=ALL,SEED=1,DATA_SEED="${DATA_SEEDS[1]}" \
    --job-name="qat_prep_s1" \
    "${PREP_SBATCH}")"
  prep2="$(sbatch --parsable \
    --export=ALL,SEED=2,DATA_SEED="${DATA_SEEDS[2]}" \
    --job-name="qat_prep_s2" \
    "${PREP_SBATCH}")"
  cat > "${JOB_IDS_FILE}" <<EOF
PREP1=${prep1}
PREP2=${prep2}
EOF
  echo "Batch 1 submitted (2 prepare jobs):"
  echo "  seed1 prepare: ${prep1} (DATA_SEED=${DATA_SEEDS[1]})"
  echo "  seed2 prepare: ${prep2} (DATA_SEED=${DATA_SEEDS[2]})"
  echo "Job IDs saved to ${JOB_IDS_FILE}"
  echo ""
  echo "When both finish, run:"
  echo "  bash src/scripts/sbatch/submit_seed_qat_matrix.sh 2"
  echo "  bash src/scripts/sbatch/submit_seed_qat_matrix.sh 3"
}

load_prep_ids() {
  PREP1="${PREP1:-}"
  PREP2="${PREP2:-}"
  if [[ -z "${PREP1}" || -z "${PREP2}" ]] && [[ -f "${JOB_IDS_FILE}" ]]; then
    # shellcheck disable=SC1090
    source "${JOB_IDS_FILE}"
  fi
}

prepare_ready() {
  local seed="$1"
  [[ -f "exps/seed${seed}/layerwise/bit_config_two_point.json" ]] \
    && [[ -f "results/ckpts/ste_fp32_pretrain_wiki_500_seed${seed}/latest/main.pt" ]]
}

prep_job_state() {
  local prep_id="$1"
  sacct -n -X -j "${prep_id}" -o State 2>/dev/null | head -1 | tr -d ' '
}

submit_qat_array() {
  local seed="$1"
  local prep_id="$2"
  local data_seed="${DATA_SEEDS[$seed]}"
  local dep_args=() arr_id prep_state

  if [[ "${SKIP_DEP:-0}" == "1" ]]; then
    if ! prepare_ready "${seed}"; then
      echo "WARNING: seed${seed} prepare artifacts look missing; QAT tasks may fail." >&2
    fi
    echo "seed${seed}: SKIP_DEP=1; submitting QAT without dependency."
  elif prepare_ready "${seed}"; then
    echo "seed${seed}: prepare artifacts present; submitting QAT without dependency."
  else
    if [[ -z "${prep_id}" ]]; then
      echo "ERROR: PREP${seed} not set and prepare artifacts missing for seed${seed}." >&2
      echo "  Run batch 1, export PREP${seed}=<job_id>, or set SKIP_DEP=1 if artifacts exist." >&2
      return 1
    fi
    prep_state="$(prep_job_state "${prep_id}")"
    case "${prep_state}" in
      COMPLETED)
        echo "seed${seed}: prepare job ${prep_id} COMPLETED; submitting QAT."
        ;;
      FAILED|CANCELLED|TIMEOUT|NODE_FAIL|OUT_OF_MEMORY|"")
        echo "ERROR: prepare job ${prep_id} state=${prep_state:-UNKNOWN}." >&2
        echo "  Fix: re-run prepare for seed${seed}, or if artifacts exist set SKIP_DEP=1." >&2
        echo "  Check: sacct -j ${prep_id} --format=JobID,JobName,State,ExitCode" >&2
        return 1
        ;;
      *)
        dep_args=(--dependency=afterok:"${prep_id}")
        echo "seed${seed}: prepare job ${prep_id} is ${prep_state}; QAT waits for afterok."
        ;;
    esac
  fi

  arr_id="$(sbatch --parsable \
    "${dep_args[@]}" \
    --export=ALL,SEED="${seed}",DATA_SEED="${data_seed}" \
    --job-name="qat_arr_s${seed}" \
    "${QAT_ARRAY_SBATCH}")"
  echo "Batch QAT seed${seed}: array job ${arr_id}"
  echo "  6 tasks (ste/cage/winq × uniform/two_point), max 4 GPUs concurrent"
}

submit_batch2() {
  load_prep_ids
  submit_qat_array 1 "${PREP1:-}"
}

submit_batch3() {
  load_prep_ids
  submit_qat_array 2 "${PREP2:-}"
}

wait_for_jobs() {
  local -a ids=("$@")
  echo "Waiting for job(s): ${ids[*]}"
  while true; do
    local pending=0 id state
    for id in "${ids[@]}"; do
      state="$(squeue -h -j "${id}" -o "%T" 2>/dev/null | head -1 || true)"
      if [[ -n "${state}" && "${state}" != "COMPLETED" && "${state}" != "FAILED" && "${state}" != "CANCELLED" && "${state}" != "TIMEOUT" ]]; then
        pending=1
      fi
    done
    if [[ "${pending}" -eq 0 ]]; then
      break
    fi
    sleep 60
  done
  echo "Prepare job(s) finished."
}

STEP="${1:-}"
case "${STEP}" in
  1) submit_batch1 ;;
  2) submit_batch2 ;;
  3) submit_batch3 ;;
  all)
    submit_batch1
    load_prep_ids
    wait_for_jobs "${PREP1}" "${PREP2}"
    submit_batch2
    submit_batch3
    ;;
  -h|--help|help|"")
    usage
    [[ -n "${STEP}" ]] || exit 0
    ;;
  *)
    echo "Unknown step: ${STEP}" >&2
    usage
    exit 1
    ;;
esac

if [[ "${STEP}" == "2" || "${STEP}" == "3" || "${STEP}" == "all" ]]; then
  echo ""
  echo "After all arrays finish, rsync exps/seed* and run:"
  echo "  python src/scripts/summarize_seed_qat_matrix.py --seeds 0 1 2"
fi
