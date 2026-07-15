#!/usr/bin/env bash
# Validate local FineWeb-Edu loading on an interactive CPU compute node.
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Run this validation on an interactive compute node, not a login node." >&2
  echo "Example:" >&2
  echo "  srun --partition=cpu --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=16G --time=01:00:00 --pty bash -l" >&2
  exit 1
fi

module load miniforge3
source /home/zhang_zhens_neu/miniforge3/etc/profile.d/conda.sh
conda activate qat

cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian
source src/scripts/hf_work_env.sh

# Make any accidental Hub access fail, proving that the test is fully local.
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

MODEL_PRESET=${MODEL_PRESET:-llama-3-1b}
case "${MODEL_PRESET}" in
  llama-3-1b) MODEL_PATH=${LLAMA_3_1B_MODEL_PATH} ;;
  qwen-3-1.7b) MODEL_PATH=${QWEN_3_1_7B_MODEL_PATH} ;;
  *)
    echo "Unsupported MODEL_PRESET=${MODEL_PRESET}; use llama-3-1b or qwen-3-1.7b." >&2
    exit 1
    ;;
esac

export MODEL_PRESET MODEL_PATH

echo "Node: $(hostname)"
echo "Slurm job: ${SLURM_JOB_ID}"
echo "Dataset: ${FINEWEB_EDU_LOCAL_DIR} (${FINEWEB_EDU_CONFIG})"
echo "Tokenizer: ${MODEL_PATH}"
echo "Hugging Face offline mode: enabled"

require_local_fineweb_edu
require_local_large_model "${MODEL_PRESET}"

python -u - <<'PY'
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from datasets import load_dataset
from transformers import AutoTokenizer

from src.large_qat.data import close_lm_dataset, load_lm_datasets

dataset_root = Path(os.environ["FINEWEB_EDU_LOCAL_DIR"])
dataset_config = os.environ["FINEWEB_EDU_CONFIG"]
model_path = os.environ["MODEL_PATH"]

if not dataset_config.startswith("sample-"):
    raise ValueError(f"Expected a sample config, got {dataset_config!r}")
sample_size = dataset_config.removeprefix("sample-")
parquet_files = sorted(dataset_root.glob(f"sample/{sample_size}/*.parquet"))

print("\n[1/3] Raw local Parquet validation", flush=True)
print(f"Found {len(parquet_files)} Parquet files", flush=True)
if dataset_config == "sample-100BT" and len(parquet_files) != 140:
    raise RuntimeError(
        f"Expected 140 files for sample-100BT, found {len(parquet_files)}"
    )
if not parquet_files:
    raise RuntimeError("No local Parquet files found")

raw_dataset = load_dataset(
    "parquet",
    data_files={"train": [str(path) for path in parquet_files]},
    split="train",
    streaming=True,
    cache_dir=os.environ["HF_HOME"],
)
record = next(iter(raw_dataset))
if "text" not in record:
    raise RuntimeError(f"The first record has no text field: {sorted(record)}")
print(f"Columns: {sorted(record)}", flush=True)
print(f"First text length: {len(record['text'])}", flush=True)
print("Raw local Parquet loading: OK", flush=True)

print("\n[2/3] Project streaming/token-packing validation", flush=True)
tokenizer = AutoTokenizer.from_pretrained(
    model_path,
    local_files_only=True,
    model_max_length=2048,
)
data_args = SimpleNamespace(
    train_jsonl=None,
    eval_jsonl=None,
    eval_holdout_records=10_000,
    dataset_name=str(dataset_root),
    dataset_config_name=dataset_config,
    dataset_split="train",
    dataset_text_field="text",
    streaming=True,
)
training_args = SimpleNamespace(
    model_max_length=2048,
    cache_dir=os.environ["HF_HOME"],
)

def make_datasets():
    return load_lm_datasets(data_args, training_args, tokenizer)


# Match the production topology closely enough to exercise rank-zero sharding
# and validate the checkpoint metadata against a four-rank training run.
os.environ["RANK"] = "0"
os.environ["WORLD_SIZE"] = "4"

train_dataset, eval_dataset = make_datasets()
try:
    train_iterator = iter(train_dataset)
    first_batch = next(train_iterator)
    input_shape = tuple(first_batch["input_ids"].shape)
    label_shape = tuple(first_batch["labels"].shape)
    print(f"input_ids shape: {input_shape}", flush=True)
    print(f"labels shape: {label_shape}", flush=True)
    print(f"dtype: {first_batch['input_ids'].dtype}", flush=True)
    if input_shape != (2048,) or label_shape != (2048,):
        raise RuntimeError(
            f"Unexpected packed shapes: input_ids={input_shape}, labels={label_shape}"
        )

    streaming_state = train_dataset.streaming_state_dict()
    if streaming_state is None:
        raise RuntimeError("Rank zero did not produce a streaming checkpoint state")
    expected_next_batch = next(train_iterator)
finally:
    close_lm_dataset(train_dataset)
    close_lm_dataset(eval_dataset)

print("Packed local batch loading: OK", flush=True)

print("\n[3/3] Exact streaming-cursor resume validation", flush=True)
resumed_train_dataset, resumed_eval_dataset = make_datasets()
try:
    resumed_train_dataset.load_streaming_state_dict(streaming_state)
    resumed_batch = next(iter(resumed_train_dataset))
    if not torch.equal(expected_next_batch["input_ids"], resumed_batch["input_ids"]):
        raise RuntimeError("Resumed input_ids do not match the expected next batch")
    if not torch.equal(expected_next_batch["labels"], resumed_batch["labels"]):
        raise RuntimeError("Resumed labels do not match the expected next batch")
finally:
    close_lm_dataset(resumed_train_dataset)
    close_lm_dataset(resumed_eval_dataset)

print("Exact streaming-cursor resume: OK", flush=True)
print("\nALL LOCAL DATA VALIDATIONS PASSED", flush=True)
PY
