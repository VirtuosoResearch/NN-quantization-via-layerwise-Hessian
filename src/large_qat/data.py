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

    def __init__(self, records: Sequence[Dict], tokenizer, block_size: int):
        tokenized = [tokenizer(record["text"]) for record in records]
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
