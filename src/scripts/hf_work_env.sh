#!/usr/bin/env bash

# Shared Hugging Face locations for Quest.  Source this file before invoking
# any Hugging Face CLI or large-model training entry point.
HF_WORK_ROOT=${HF_WORK_ROOT:-/work/neu/p2026_0084_neu/dataset}

export HF_HOME=${HF_HOME:-${HF_WORK_ROOT}/.hf_cache}
export HF_HUB_CACHE=${HF_HUB_CACHE:-${HF_HOME}/hub}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-${HF_HOME}/datasets}
export TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}
export HF_XET_CACHE=${HF_XET_CACHE:-${HF_HOME}/xet}
export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}

export FINEWEB_EDU_LOCAL_DIR=${FINEWEB_EDU_LOCAL_DIR:-${HF_WORK_ROOT}/fineweb-edu}
export FINEWEB_EDU_CONFIG=${FINEWEB_EDU_CONFIG:-sample-100BT}
export LLAMA_3_1B_MODEL_PATH=${LLAMA_3_1B_MODEL_PATH:-${HF_WORK_ROOT}/models/meta-llama/Llama-3.2-1B}
export QWEN_3_1_7B_MODEL_PATH=${QWEN_3_1_7B_MODEL_PATH:-${HF_WORK_ROOT}/models/Qwen/Qwen3-1.7B}

mkdir -p \
  "${HF_HUB_CACHE}" \
  "${HF_DATASETS_CACHE}" \
  "${TRANSFORMERS_CACHE}" \
  "${HF_XET_CACHE}"

require_local_fineweb_edu() {
  local dataset_dir=${1:-${FINEWEB_EDU_LOCAL_DIR}}
  local dataset_config=${2:-${FINEWEB_EDU_CONFIG}}
  local data_subdir

  case "${dataset_config}" in
    sample-10BT) data_subdir=sample/10BT ;;
    sample-100BT) data_subdir=sample/100BT ;;
    sample-350BT) data_subdir=sample/350BT ;;
    *)
      echo "Unsupported local FineWeb-Edu config: ${dataset_config}" >&2
      return 1
      ;;
  esac

  if [[ ! -f "${dataset_dir}/README.md" ]]; then
    echo "Local FineWeb-Edu metadata not found: ${dataset_dir}/README.md" >&2
    echo "Submit src/scripts/submit_download_finewebedu.sh first." >&2
    return 1
  fi

  if [[ ! -f "${dataset_dir}/.complete-${dataset_config}" ]]; then
    echo "Local FineWeb-Edu download is not marked complete: ${dataset_dir}/.complete-${dataset_config}" >&2
    echo "Submit src/scripts/submit_download_finewebedu.sh; rerunning it safely resumes the download." >&2
    return 1
  fi

  shopt -s nullglob
  local parquet_files=("${dataset_dir}/${data_subdir}"/*.parquet)
  shopt -u nullglob
  if ((${#parquet_files[@]} == 0)); then
    echo "No local FineWeb-Edu Parquet files found in ${dataset_dir}/${data_subdir}" >&2
    echo "Submit src/scripts/submit_download_finewebedu.sh first." >&2
    return 1
  fi
}

require_local_large_model() {
  local model_preset=$1
  local model_dir

  case "${model_preset}" in
    llama-3-1b) model_dir=${LLAMA_3_1B_MODEL_PATH} ;;
    qwen-3-1.7b) model_dir=${QWEN_3_1_7B_MODEL_PATH} ;;
    *) return 0 ;;
  esac

  if [[ ! -f "${model_dir}/.complete" || ! -f "${model_dir}/config.json" ]]; then
    echo "Local model download is incomplete: ${model_dir}" >&2
    echo "Submit src/scripts/submit_download_large_models.sh first." >&2
    return 1
  fi
}
