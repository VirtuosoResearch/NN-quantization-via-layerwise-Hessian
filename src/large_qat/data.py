from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch


def load_jsonl_splits(
    train_path: str,
    eval_path: Optional[str] = None,
    eval_holdout_records: int = 10000,
) -> Tuple[List[Dict], List[Dict]]:
    train_records = list(_read_jsonl(train_path))
    if eval_path is not None:
        return train_records, list(_read_jsonl(eval_path))

    holdout = min(eval_holdout_records, max(0, len(train_records) - 1))
    return train_records[holdout:], train_records[:holdout]


def _read_jsonl(path: str) -> Iterable[Dict]:
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                if "text" not in record:
                    raise ValueError(f"Missing 'text' in JSONL record from {path}")
                yield record


class JsonBlockDataset(torch.utils.data.Dataset):
    """WinQ-style JSON text packing for Hugging Face causal-LM training."""

    def __init__(
        self,
        records: Sequence[Dict],
        tokenizer,
        block_size: int,
        text_field: str = "text",
    ):
        tokenized = [tokenizer(record[text_field]) for record in records]
        grouped = self._group_texts(tokenized, block_size)
        self.input_ids = grouped["input_ids"]
        self.labels = grouped["labels"]

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, index):
        return {
            "input_ids": self.input_ids[index],
            "labels": self.labels[index],
        }

    @staticmethod
    def _group_texts(examples: Sequence[Dict], block_size: int) -> Dict[str, List[List[int]]]:
        concatenated: Dict[str, List[int]] = {}
        for example in examples:
            for key, values in example.items():
                concatenated.setdefault(key, []).extend(values)

        total_length = len(concatenated.get("input_ids", []))
        total_length = (total_length // block_size) * block_size
        result = {
            key: [values[i : i + block_size] for i in range(0, total_length, block_size)]
            for key, values in concatenated.items()
        }
        result["labels"] = list(result.get("input_ids", []))
        return result


class TextBlockIterableDataset(torch.utils.data.IterableDataset):
    """Stream text records and pack them into fixed-length causal-LM blocks."""

    def __init__(self, records, tokenizer, block_size: int, text_field: str = "text"):
        self.records = records
        self.tokenizer = tokenizer
        self.block_size = block_size
        self.text_field = text_field

    def __iter__(self):
        buffer: List[int] = []
        for record in _iter_sharded_records(self.records):
            text = record.get(self.text_field)
            if text is None:
                raise ValueError(f"Missing '{self.text_field}' in dataset record")
            buffer.extend(self.tokenizer(text)["input_ids"])
            while len(buffer) >= self.block_size:
                block = buffer[: self.block_size]
                buffer = buffer[self.block_size :]
                yield {
                    "input_ids": torch.tensor(block, dtype=torch.long),
                    "labels": torch.tensor(block, dtype=torch.long),
                }


def load_lm_datasets(data_args, training_args, tokenizer):
    if data_args.train_jsonl is not None:
        train_records, eval_records = load_jsonl_splits(
            data_args.train_jsonl,
            data_args.eval_jsonl,
            eval_holdout_records=data_args.eval_holdout_records,
        )
        train_dataset = JsonBlockDataset(
            train_records,
            tokenizer,
            block_size=training_args.model_max_length,
            text_field=data_args.dataset_text_field,
        )
        eval_dataset = JsonBlockDataset(
            eval_records,
            tokenizer,
            block_size=min(training_args.model_max_length, 1024),
            text_field=data_args.dataset_text_field,
        )
        return train_dataset, eval_dataset

    return load_hf_lm_datasets(data_args, training_args, tokenizer)


def load_hf_lm_datasets(data_args, training_args, tokenizer):
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "datasets is required for --dataset_name based large-model training"
        ) from exc

    dataset_kwargs = {
        "path": data_args.dataset_name,
        "name": data_args.dataset_config_name,
        "split": data_args.dataset_split,
        "streaming": data_args.streaming,
        "cache_dir": training_args.cache_dir,
    }
    dataset_kwargs = {key: value for key, value in dataset_kwargs.items() if value is not None}
    dataset = load_dataset(**dataset_kwargs)

    if data_args.streaming:
        eval_records = dataset.take(data_args.eval_holdout_records)
        train_records = dataset.skip(data_args.eval_holdout_records)
        return (
            TextBlockIterableDataset(
                train_records,
                tokenizer,
                block_size=training_args.model_max_length,
                text_field=data_args.dataset_text_field,
            ),
            TextBlockIterableDataset(
                eval_records,
                tokenizer,
                block_size=min(training_args.model_max_length, 1024),
                text_field=data_args.dataset_text_field,
            ),
        )

    holdout = min(data_args.eval_holdout_records, max(0, len(dataset) - 1))
    eval_records = dataset.select(range(holdout))
    train_records = dataset.select(range(holdout, len(dataset)))
    return (
        JsonBlockDataset(
            train_records,
            tokenizer,
            block_size=training_args.model_max_length,
            text_field=data_args.dataset_text_field,
        ),
        JsonBlockDataset(
            eval_records,
            tokenizer,
            block_size=min(training_args.model_max_length, 1024),
            text_field=data_args.dataset_text_field,
        ),
    )


def _iter_sharded_records(records):
    rank, world_size = _distributed_info()
    worker = torch.utils.data.get_worker_info()
    worker_id = 0 if worker is None else worker.id
    num_workers = 1 if worker is None else worker.num_workers
    num_shards = max(1, world_size * num_workers)
    shard_index = rank * num_workers + worker_id

    shard = getattr(records, "shard", None)
    if callable(shard):
        yield from records.shard(num_shards=num_shards, index=shard_index)
        return

    for idx, record in enumerate(records):
        if idx % num_shards == shard_index:
            yield record


def _distributed_info() -> Tuple[int, int]:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank(), torch.distributed.get_world_size()
    return 0, 1
