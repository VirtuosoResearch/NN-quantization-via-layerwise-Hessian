#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 CHECKPOINT_DIR [TEST_JSONL]" >&2
  exit 1
fi

CHECKPOINT_DIR=$1
TEST_JSONL=${2:-}
DEVICE=${DEVICE:-cuda}
BF16_VALUE=${BF16:-True}
BATCH_SIZE=${BATCH_SIZE:-1}
MODEL_MAX_LENGTH=${MODEL_MAX_LENGTH:-1024}
OUTPUT_PATH=${OUTPUT_PATH:-"${CHECKPOINT_DIR%/}/test_eval_results.json"}
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)

if [[ ! -d "${CHECKPOINT_DIR}" ]]; then
  echo "Checkpoint directory not found: ${CHECKPOINT_DIR}" >&2
  exit 1
fi
if [[ -n "${TEST_JSONL}" && ! -f "${TEST_JSONL}" ]]; then
  echo "Test JSONL not found: ${TEST_JSONL}" >&2
  exit 1
fi

ARGS=(
  --checkpoint_dir "${CHECKPOINT_DIR}"
  --device "${DEVICE}"
  --bf16 "${BF16_VALUE}"
  --batch_size "${BATCH_SIZE}"
  --model_max_length "${MODEL_MAX_LENGTH}"
  --output_path "${OUTPUT_PATH}"
)

if [[ -n "${TEST_JSONL}" ]]; then
  ARGS+=(--test_jsonl "${TEST_JSONL}")
fi
if [[ -n "${MAX_RECORDS:-}" ]]; then
  ARGS+=(--max_records "${MAX_RECORDS}")
fi
if [[ -n "${MAX_BATCHES:-}" ]]; then
  ARGS+=(--max_batches "${MAX_BATCHES}")
fi

python "${REPO_ROOT}/src/large_test_eval.py" "${ARGS[@]}"
