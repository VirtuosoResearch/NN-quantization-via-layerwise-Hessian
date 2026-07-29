from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Dict, Iterable, Iterator, Optional, Tuple

import fire
import torch
import torch.nn.functional as F
import transformers
from torch.utils.data import DataLoader, IterableDataset
from tqdm.auto import tqdm

from large_eval import (
    QUANTIZATION_SCALE_DTYPE_POLICY,
    _load_quantized_model,
    _load_run_config,
    _resolve_model_name,
    _weight_clip_dtype_names,
)
from large_qat.data import _resolve_local_parquet_files


class PackedTextDataset(IterableDataset):
    """Pack a text-record stream into fixed-length causal-LM test blocks."""

    def __init__(
        self,
        records: Iterable[Dict],
        tokenizer,
        block_size: int,
        text_field: str,
    ) -> None:
        super().__init__()
        self.records = records
        self.tokenizer = tokenizer
        self.block_size = block_size
        self.text_field = text_field

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        buffer = []
        for record in self.records:
            text = record.get(self.text_field)
            if text is None:
                raise ValueError(
                    f"Test record is missing the configured text field "
                    f"{self.text_field!r}"
                )
            buffer.extend(self.tokenizer(text)["input_ids"])
            while len(buffer) >= self.block_size:
                block = buffer[: self.block_size]
                del buffer[: self.block_size]
                yield {"input_ids": torch.tensor(block, dtype=torch.long)}


def _read_jsonl(path: str) -> Iterator[Dict]:
    with Path(path).expanduser().open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected a JSON object at {path}:{line_number}, "
                    f"got {type(record).__name__}"
                )
            yield record


def _take_records(records: Iterable[Dict], limit: Optional[int]) -> Iterable[Dict]:
    if limit is None:
        return records
    if limit <= 0:
        raise ValueError("--max_records must be positive")
    take = getattr(records, "take", None)
    if callable(take):
        return take(limit)

    def limited() -> Iterator[Dict]:
        for index, record in enumerate(records):
            if index >= limit:
                break
            yield record

    return limited()


def _load_hf_records(
    dataset_name: str,
    dataset_config_name: Optional[str],
    dataset_split: str,
    streaming: bool,
    cache_dir: Optional[str],
) -> Iterable[Dict]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "datasets is required when evaluating a Hugging Face dataset"
        ) from exc

    local_files = _resolve_local_parquet_files(
        dataset_name,
        dataset_config_name,
    )
    if local_files is None:
        kwargs = {
            "path": dataset_name,
            "name": dataset_config_name,
            "split": dataset_split,
            "streaming": streaming,
            "cache_dir": cache_dir,
        }
    else:
        kwargs = {
            "path": "parquet",
            "data_files": {dataset_split: local_files},
            "split": dataset_split,
            "streaming": streaming,
            "cache_dir": cache_dir,
        }
    return load_dataset(
        **{key: value for key, value in kwargs.items() if value is not None}
    )


def _resolve_test_records(
    run_config: Dict,
    test_jsonl: Optional[str],
    dataset_name: Optional[str],
    dataset_config_name: Optional[str],
    dataset_split: Optional[str],
    streaming: Optional[bool],
    cache_dir: Optional[str],
    max_records: Optional[int],
) -> Tuple[Iterable[Dict], Dict]:
    saved_data_args = run_config.get("data_args", {})
    explicit_hf_source = dataset_name is not None or dataset_split is not None

    if test_jsonl is not None:
        path = str(Path(test_jsonl).expanduser())
        return _take_records(_read_jsonl(path), max_records), {
            "kind": "jsonl",
            "path": path,
            "selection": "all records",
        }

    saved_eval_jsonl = saved_data_args.get("eval_jsonl")
    if not explicit_hf_source and saved_eval_jsonl:
        path = str(Path(saved_eval_jsonl).expanduser())
        return _take_records(_read_jsonl(path), max_records), {
            "kind": "jsonl",
            "path": path,
            "selection": "saved eval records",
        }

    saved_train_jsonl = saved_data_args.get("train_jsonl")
    if not explicit_hf_source and saved_train_jsonl:
        holdout = int(saved_data_args.get("eval_holdout_records", 10000))
        record_limit = holdout if max_records is None else min(holdout, max_records)
        path = str(Path(saved_train_jsonl).expanduser())
        return _take_records(_read_jsonl(path), record_limit), {
            "kind": "jsonl",
            "path": path,
            "selection": "saved eval holdout prefix",
            "holdout_records": holdout,
        }

    resolved_dataset_name = dataset_name or saved_data_args.get("dataset_name")
    if resolved_dataset_name is None:
        raise ValueError(
            "No test data could be resolved. Pass --test_jsonl or --dataset_name, "
            "or evaluate a checkpoint whose large_run_config.json records eval data."
        )

    resolved_config = dataset_config_name
    if dataset_name is None and resolved_config is None:
        resolved_config = saved_data_args.get("dataset_config_name")
    resolved_streaming = (
        bool(streaming)
        if streaming is not None
        else bool(saved_data_args.get("streaming", True))
    )
    if explicit_hf_source:
        resolved_split = dataset_split or "test"
        records = _load_hf_records(
            resolved_dataset_name,
            resolved_config,
            resolved_split,
            resolved_streaming,
            cache_dir,
        )
        records = _take_records(records, max_records)
        selection = "explicit dataset split"
        holdout = None
    else:
        resolved_split = dataset_split or saved_data_args.get("dataset_split", "train")
        records = _load_hf_records(
            resolved_dataset_name,
            resolved_config,
            resolved_split,
            resolved_streaming,
            cache_dir,
        )
        holdout = int(saved_data_args.get("eval_holdout_records", 10000))
        record_limit = holdout if max_records is None else min(holdout, max_records)
        records = _take_records(records, record_limit)
        selection = "saved eval holdout prefix"

    source = {
        "kind": "huggingface",
        "dataset_name": resolved_dataset_name,
        "dataset_config_name": resolved_config,
        "dataset_split": resolved_split,
        "streaming": resolved_streaming,
        "selection": selection,
    }
    if holdout is not None:
        source["holdout_records"] = holdout
    return records, source


def _resolve_checkpoint_settings(
    checkpoint_dir: str,
    model_preset: Optional[str],
    base_model_name_or_path: Optional[str],
    w_bits: Optional[int],
    a_bits: Optional[int],
    qat_baseline: Optional[str],
    cache_dir: Optional[str],
) -> Tuple[Dict, str, int, Optional[int], Optional[str], Optional[str]]:
    run_config = _load_run_config(checkpoint_dir)
    saved_model_args = run_config.get("model_args", {})
    saved_training_args = run_config.get("training_args", {})

    if base_model_name_or_path is not None:
        resolved_base_model = _resolve_model_name(
            None,
            base_model_name_or_path,
        )
    elif model_preset is not None:
        resolved_base_model = _resolve_model_name(model_preset, None)
    else:
        resolved_base_model = _resolve_model_name(
            saved_model_args.get("model_preset"),
            saved_model_args.get("input_model_name_or_path"),
        )

    resolved_w_bits = w_bits
    if resolved_w_bits is None:
        resolved_w_bits = saved_model_args.get("w_bits")
    if resolved_w_bits is None:
        raise ValueError(
            "Could not infer the checkpoint weight bit width; pass --w_bits."
        )

    resolved_a_bits = a_bits
    if resolved_a_bits is None:
        resolved_a_bits = saved_model_args.get("a_bits")
    if resolved_a_bits is None:
        resolved_a_bits = 16
    resolved_baseline = (
        qat_baseline
        or saved_training_args.get("qat_baseline")
        or "winq"
    )
    resolved_cache_dir = cache_dir or saved_training_args.get("cache_dir")
    return (
        run_config,
        resolved_base_model,
        int(resolved_w_bits),
        None if resolved_a_bits is None else int(resolved_a_bits),
        resolved_baseline,
        resolved_cache_dir,
    )


@torch.inference_mode()
def evaluate_test_set(
    model,
    dataloader: DataLoader,
    device: torch.device,
    use_bf16: bool,
    max_batches: Optional[int],
) -> Dict[str, float]:
    model.eval()
    total_nll = 0.0
    total_correct = 0
    total_tokens = 0
    total_blocks = 0
    progress = tqdm(dataloader, desc="Test evaluation")
    for batch_index, batch in enumerate(progress):
        if max_batches is not None and batch_index >= max_batches:
            break
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=device.type == "cuda" and use_bf16,
        ):
            logits = model(input_ids=input_ids, use_cache=False).logits

        shift_logits = logits[:, :-1, :].float()
        shift_labels = input_ids[:, 1:]
        token_count = shift_labels.numel()
        total_nll += F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
            reduction="sum",
        ).item()
        total_correct += (
            shift_logits.argmax(dim=-1) == shift_labels
        ).sum().item()
        total_tokens += token_count
        total_blocks += input_ids.size(0)

    if total_tokens == 0:
        raise RuntimeError(
            "The test source did not produce a complete block. Reduce "
            "--model_max_length or provide more test text."
        )

    test_loss = total_nll / total_tokens
    try:
        perplexity = math.exp(test_loss)
    except OverflowError:
        perplexity = float("inf")
    return {
        "test_loss": test_loss,
        "perplexity": perplexity,
        "test_accuracy": total_correct / total_tokens,
        "num_test_tokens": total_tokens,
        "num_test_blocks": total_blocks,
    }


def main(
    checkpoint_dir: str,
    test_jsonl: Optional[str] = None,
    dataset_name: Optional[str] = None,
    dataset_config_name: Optional[str] = None,
    dataset_split: Optional[str] = None,
    dataset_text_field: Optional[str] = None,
    streaming: Optional[bool] = None,
    max_records: Optional[int] = None,
    max_batches: Optional[int] = None,
    model_preset: Optional[str] = None,
    base_model_name_or_path: Optional[str] = None,
    w_bits: Optional[int] = None,
    a_bits: Optional[int] = None,
    qat_baseline: Optional[str] = None,
    quest_hadamard_block_size: Optional[int] = None,
    quest_weight_trust: Optional[float] = None,
    quest_activation_trust: Optional[float] = None,
    model_max_length: Optional[int] = None,
    batch_size: int = 1,
    output_path: Optional[str] = None,
    cache_dir: Optional[str] = None,
    device: str = "cuda",
    bf16: bool = True,
) -> Dict:
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError(
            "large_test_eval.py currently uses one process. Launch it with "
            "python on a single GPU rather than torchrun."
        )
    if batch_size <= 0:
        raise ValueError("--batch_size must be positive")
    if max_batches is not None and max_batches <= 0:
        raise ValueError("--max_batches must be positive")

    (
        run_config,
        base_model,
        resolved_w_bits,
        resolved_a_bits,
        resolved_baseline,
        resolved_cache_dir,
    ) = _resolve_checkpoint_settings(
        checkpoint_dir,
        model_preset,
        base_model_name_or_path,
        w_bits,
        a_bits,
        qat_baseline,
        cache_dir,
    )
    saved_model_args = run_config.get("model_args", {})
    saved_data_args = run_config.get("data_args", {})
    saved_training_args = run_config.get("training_args", {})
    text_field = (
        dataset_text_field
        or (
            saved_data_args.get("dataset_text_field")
            if dataset_name is None
            else None
        )
        or "text"
    )
    block_size = int(
        model_max_length
        or min(int(saved_training_args.get("model_max_length", 1024)), 1024)
    )
    if block_size < 2:
        raise ValueError("--model_max_length must be at least 2")

    records, test_source = _resolve_test_records(
        run_config=run_config,
        test_jsonl=test_jsonl,
        dataset_name=dataset_name,
        dataset_config_name=dataset_config_name,
        dataset_split=dataset_split,
        streaming=streaming,
        cache_dir=resolved_cache_dir,
        max_records=max_records,
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        base_model,
        cache_dir=resolved_cache_dir,
        padding_side="right",
        add_bos_token=bool(saved_model_args.get("add_bos_token", False)),
        add_eos_token=bool(saved_model_args.get("add_eos_token", False)),
    )
    dataset = PackedTextDataset(
        records,
        tokenizer,
        block_size=block_size,
        text_field=text_field,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=0,
        pin_memory=torch.device(device).type == "cuda",
    )

    torch_device = torch.device(device)
    dtype = (
        torch.bfloat16
        if bf16 and torch_device.type == "cuda"
        else torch.float32
    )
    model = _load_quantized_model(
        base_model_name_or_path=base_model,
        checkpoint_dir=checkpoint_dir,
        w_bits=resolved_w_bits,
        a_bits=resolved_a_bits,
        qat_baseline=resolved_baseline,
        quest_hadamard_block_size=quest_hadamard_block_size,
        quest_weight_trust=quest_weight_trust,
        quest_activation_trust=quest_activation_trust,
        dtype=dtype,
        cache_dir=resolved_cache_dir,
    )
    model.to(torch_device)

    metrics = evaluate_test_set(
        model=model,
        dataloader=dataloader,
        device=torch_device,
        use_bf16=bf16,
        max_batches=max_batches,
    )
    results = {
        "checkpoint_dir": str(Path(checkpoint_dir).expanduser().resolve()),
        "base_model_name_or_path": base_model,
        "qat_baseline": resolved_baseline,
        "w_bits": resolved_w_bits,
        "a_bits": resolved_a_bits,
        "quantization_scale_dtype_policy": QUANTIZATION_SCALE_DTYPE_POLICY,
        "weight_clip_val_dtypes": list(_weight_clip_dtype_names(model)),
        "model_max_length": block_size,
        "batch_size": batch_size,
        "max_records": max_records,
        "max_batches": max_batches,
        "test_source": test_source,
        **metrics,
    }

    result_path = (
        Path(output_path).expanduser()
        if output_path
        else Path(checkpoint_dir).expanduser() / "test_eval_results.json"
    )
    result_path.parent.mkdir(parents=True, exist_ok=True)
    with result_path.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    print(f"Perplexity: {metrics['perplexity']:.6f}")
    print(f"Test accuracy: {metrics['test_accuracy']:.6f}")
    print(f"Test results: {result_path}")
    return results


if __name__ == "__main__":
    fire.Fire(main)
