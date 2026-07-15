from __future__ import annotations

import json
import os
import weakref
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
        self._active_iterators = weakref.WeakSet()
        self._current_records = None
        self._current_buffer: List[int] = []
        self._pending_streaming_state = None

    def __iter__(self):
        iterator = self._iter_blocks()
        self._active_iterators.add(iterator)
        return iterator

    def _iter_blocks(self):
        sharded_records = _shard_records(self.records)
        pending_state = self._pending_streaming_state
        self._pending_streaming_state = None
        if pending_state is not None:
            records_state = pending_state.get("records_state")
            load_state_dict = getattr(sharded_records, "load_state_dict", None)
            if records_state is not None and not callable(load_state_dict):
                raise RuntimeError(
                    "The streaming dataset does not support load_state_dict(); "
                    "it cannot resume from its saved data position."
                )
            if records_state is not None:
                load_state_dict(records_state)
            self._current_buffer = list(pending_state.get("buffer", []))
        else:
            self._current_buffer = []

        self._current_records = sharded_records
        records_iterator = iter(sharded_records)
        try:
            for record in records_iterator:
                text = record.get(self.text_field)
                if text is None:
                    raise ValueError(f"Missing '{self.text_field}' in dataset record")
                self._current_buffer.extend(self.tokenizer(text)["input_ids"])
                while len(self._current_buffer) >= self.block_size:
                    block = self._current_buffer[: self.block_size]
                    del self._current_buffer[: self.block_size]
                    yield {
                        "input_ids": torch.tensor(block, dtype=torch.long),
                        "labels": torch.tensor(block, dtype=torch.long),
                    }
        finally:
            close = getattr(records_iterator, "close", None)
            if callable(close):
                close()

    def streaming_state_dict(self) -> Optional[Dict]:
        """Return the exact next-token position for checkpointing this rank."""
        if self._current_records is None:
            # With Accelerate's DataLoaderDispatcher only rank zero consumes the
            # underlying iterable; the other ranks receive broadcast batches.
            return None
        state_dict = getattr(self._current_records, "state_dict", None)
        if not callable(state_dict):
            raise RuntimeError(
                "The streaming dataset does not support state_dict(); exact resume "
                "without replay is unavailable."
            )
        rank, world_size = _distributed_info()
        return {
            "version": 1,
            "rank": rank,
            "world_size": world_size,
            "block_size": self.block_size,
            "text_field": self.text_field,
            "records_state": state_dict(),
            "buffer": list(self._current_buffer),
        }

    def load_streaming_state_dict(self, state: Dict) -> None:
        """Stage a per-rank streaming position for the next iterator."""
        rank, world_size = _distributed_info()
        if state.get("version") != 1:
            raise ValueError(f"Unsupported streaming state version: {state.get('version')}")
        if state.get("rank") != rank or state.get("world_size") != world_size:
            raise ValueError(
                "Streaming checkpoint topology mismatch: "
                f"saved rank/world_size={state.get('rank')}/{state.get('world_size')}, "
                f"current={rank}/{world_size}."
            )
        if state.get("block_size") != self.block_size:
            raise ValueError(
                "Streaming checkpoint block-size mismatch: "
                f"saved={state.get('block_size')}, current={self.block_size}."
            )
        if state.get("text_field") != self.text_field:
            raise ValueError(
                "Streaming checkpoint text-field mismatch: "
                f"saved={state.get('text_field')!r}, current={self.text_field!r}."
            )
        self._pending_streaming_state = state

    def close(self) -> None:
        """Close partially-consumed streaming iterators deterministically."""
        for iterator in tuple(self._active_iterators):
            iterator.close()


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

    local_data_files = _resolve_local_parquet_files(
        data_args.dataset_name,
        data_args.dataset_config_name,
    )
    if local_data_files is not None:
        # `load_dataset(local_repo_root, name=...)` only infers formats from
        # files directly below the root and does not follow FineWeb-Edu's
        # sample/<size> nesting. Use the Parquet builder with an explicit,
        # stable file order so streaming and checkpoint cursors stay local.
        dataset_kwargs = {
            "path": "parquet",
            "data_files": {data_args.dataset_split: local_data_files},
            "split": data_args.dataset_split,
            "streaming": data_args.streaming,
            "cache_dir": training_args.cache_dir,
        }
        rank, _ = _distributed_info()
        if rank == 0:
            print(
                f"Loading {len(local_data_files)} local Parquet files from "
                f"{data_args.dataset_name} ({data_args.dataset_config_name})."
            )
    else:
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


def _resolve_local_parquet_files(
    dataset_name: Optional[str],
    dataset_config_name: Optional[str],
) -> Optional[List[str]]:
    """Return deterministically ordered Parquet files for a local HF repo."""
    if dataset_name is None:
        return None
    dataset_root = Path(dataset_name).expanduser()
    if not dataset_root.is_dir():
        return None

    if dataset_config_name is None or dataset_config_name == "default":
        pattern = "data/*/*.parquet"
    elif dataset_config_name.startswith("sample-"):
        sample_size = dataset_config_name.removeprefix("sample-")
        pattern = f"sample/{sample_size}/*.parquet"
    elif dataset_config_name.startswith("CC-MAIN-"):
        pattern = f"data/{dataset_config_name}/*.parquet"
    else:
        raise ValueError(
            "Unsupported local FineWeb-Edu config "
            f"{dataset_config_name!r} for {dataset_root}"
        )

    parquet_files = sorted(dataset_root.glob(pattern))
    if not parquet_files:
        raise FileNotFoundError(
            f"No local Parquet files matched {dataset_root / pattern}"
        )
    return [str(path) for path in parquet_files]


def _shard_records(records):
    rank, world_size = _distributed_info()
    worker = torch.utils.data.get_worker_info()
    worker_id = 0 if worker is None else worker.id
    num_workers = 1 if worker is None else worker.num_workers
    num_shards = max(1, world_size * num_workers)
    shard_index = rank * num_workers + worker_id

    shard = getattr(records, "shard", None)
    if callable(shard):
        return records.shard(num_shards=num_shards, index=shard_index)

    return _ModuloShardedRecords(records, num_shards, shard_index)


class _ModuloShardedRecords:
    """Fallback sharding for iterables without Hugging Face's shard method."""

    def __init__(self, records, num_shards: int, shard_index: int):
        self.records = records
        self.num_shards = num_shards
        self.shard_index = shard_index

    def __iter__(self):
        iterator = iter(self.records)
        try:
            for idx, record in enumerate(iterator):
                if idx % self.num_shards == self.shard_index:
                    yield record
        finally:
            close = getattr(iterator, "close", None)
            if callable(close):
                close()


def _distributed_info() -> Tuple[int, int]:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank(), torch.distributed.get_world_size()
    return int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))


def close_lm_dataset(dataset) -> None:
    """Release resources held by an iterable LM dataset, if any."""
    close = getattr(dataset, "close", None)
    if callable(close):
        close()
