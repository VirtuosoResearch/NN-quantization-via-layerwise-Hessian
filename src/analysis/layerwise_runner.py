from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
import sys
from typing import List, Optional

import torch

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from analysis.layerwise_analysis import analyze_layerwise, write_outputs


def parse_args():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--analysis-path", choices=["small", "large"], required=True)
    parser.add_argument("--metrics", default="quant_error,loss_damage")
    parser.add_argument("--bits", default=None, help="Comma-separated bits. Defaults to each module's current bits.")
    parser.add_argument("--include-regex", default=None)
    parser.add_argument("--exclude-regex", default=None)
    parser.add_argument("--max-modules", type=int, default=None)
    parser.add_argument("--num-batches", type=int, default=8)
    parser.add_argument("--hutchinson-probes", type=int, default=0)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-csv", default=None)
    args, remainder = parser.parse_known_args()

    if args.analysis_path == "small":
        from config import parse_args_with_format

        small_parser = argparse.ArgumentParser(allow_abbrev=False)
        small_parser.add_argument("--config_format", default="base", choices=["base"])
        small_namespace, small_remainder = small_parser.parse_known_args(remainder)
        args.small_args = parse_args_with_format(
            format=small_namespace.config_format,
            base_parser=small_parser,
            args=small_remainder,
            namespace=small_namespace,
        )
    else:
        large_parser = argparse.ArgumentParser(allow_abbrev=False)
        large_parser.add_argument("--input_model_name_or_path", required=True)
        large_parser.add_argument("--train_jsonl", default=None)
        large_parser.add_argument("--eval_jsonl", default=None)
        large_parser.add_argument("--eval_holdout_records", type=int, default=10000)
        large_parser.add_argument("--cache_dir", default=None)
        large_parser.add_argument("--model_max_length", type=int, default=2048)
        large_parser.add_argument("--per_device_eval_batch_size", type=int, default=1)
        large_parser.add_argument("--w_bits", type=int, default=4)
        large_parser.add_argument("--qat_baseline", choices=["ste", "quest", "cage", "winq"], default="winq")
        large_parser.add_argument("--contain_weight_clip_val", action="store_true")
        large_parser.add_argument("--share_embedding", action="store_true")
        large_parser.add_argument("--add_bos_token", action="store_true")
        large_parser.add_argument("--add_eos_token", action="store_true")
        large_parser.add_argument("--bf16", action="store_true")
        large_parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
        large_parser.add_argument("--cage_lambda", type=float, default=0.1)
        large_parser.add_argument("--cage_silence_ratio", type=float, default=0.9)
        large_parser.add_argument("--cage_schedule", default="linear_ramp")
        large_parser.add_argument("--winq_reinit_steps", type=int, default=200)
        large_parser.add_argument("--winq_reinit_alpha", type=float, default=0.2)
        large_parser.add_argument("--winq_noise_sigma", type=float, default=0.0)
        large_parser.add_argument("--winq_clip_noise_sigma", type=float, default=0.0)
        large_parser.add_argument("--winq_noise_location", choices=["none", "pre", "post", "both"], default="none")
        large_parser.add_argument("--winq_freeze_noise", action="store_true")
        args.large_args = large_parser.parse_args(remainder)
    return args


def main():
    args = parse_args()
    metrics = [item.strip() for item in args.metrics.split(",") if item.strip()]
    bits = _parse_bits(args.bits)

    if args.analysis_path == "small":
        payload = run_small(args, metrics, bits)
    else:
        payload = run_large(args, metrics, bits)

    write_outputs(payload, args.out_json, args.out_csv)
    print(f"[layerwise] wrote {args.out_json}")
    if args.out_csv:
        print(f"[layerwise] wrote {args.out_csv}")


def run_small(args, metrics: List[str], bits: List[Optional[float]]):
    from data.utils import DataReader, get_dataset
    from models.utils import get_model

    cfg = args.small_args
    if _needs_batches(metrics):
        _configure_hf_cache(cfg)
    if str(cfg.device).startswith("cuda") and not torch.cuda.is_available():
        print(f"[layerwise] CUDA is unavailable; using CPU instead of {cfg.device}")
        cfg.device = "cpu"
    torch.manual_seed(cfg.seed)
    model = get_model(cfg).to(cfg.device)
    if cfg.resume_from:
        ckpt_path = Path(cfg.resume_from)
        if ckpt_path.is_dir():
            ckpt_path = ckpt_path / "main.pt"
        _load_model_checkpoint(model, ckpt_path, cfg.device)
    model.eval()

    batches = []
    if _needs_batches(metrics):
        data_srcs = get_dataset(cfg)
        readers = {
            "train": DataReader(
                data_src=data_srcs["train"],
                batch_size=cfg.batch_size,
                sequence_length=cfg.sequence_length,
                seed=cfg.data_seed,
                with_replacement=False,
                auto_shard=True,
                keep_in_ram=cfg.data_in_ram,
            ),
            "val": DataReader(
                data_src=data_srcs["val"],
                batch_size=cfg.batch_size,
                sequence_length=cfg.sequence_length,
                seed=cfg.data_seed,
                with_replacement=False,
                auto_shard=False,
                keep_in_ram=cfg.data_in_ram,
            ),
        }
        print(f"Num validation tokens: {readers['val'].num_tokens}")
        val_reader = readers["val"]
        val_reader.set_step(0)
        batches = [_get_batch(val_reader, device=cfg.device) for _ in range(args.num_batches)]
    ctx = _autocast_context(cfg.device, cfg.dtype)

    def loss_from_batch(model, batch):
        x, y = batch
        with ctx:
            return model(x, targets=y)["loss"]

    result = analyze_layerwise(
        model=model,
        batches=batches,
        loss_from_batch=loss_from_batch,
        bits=bits,
        metrics=metrics,
        include_regex=args.include_regex,
        exclude_regex=args.exclude_regex,
        max_modules=args.max_modules,
        hutchinson_probes=args.hutchinson_probes,
    )
    result["run"] = {
        "analysis_path": "small",
        "dataset": cfg.dataset,
        "model": cfg.model,
        "checkpoint": cfg.resume_from,
        "qat_baseline": cfg.qat_baseline,
        "num_batches": args.num_batches,
    }
    return result


def run_large(args, metrics: List[str], bits: List[Optional[float]]):
    import transformers
    from transformers import default_data_collator
    from torch.utils.data import DataLoader

    from large_qat.data import JsonBlockDataset, load_jsonl_splits
    from large_qat.models import quantize_llama_linears
    from large_qat.train import _configure_winq_config, _initialize_weight_clip_values

    cfg = args.large_args
    device = torch.device(cfg.device)
    dtype = torch.bfloat16 if cfg.bf16 else torch.float32
    config = transformers.AutoConfig.from_pretrained(cfg.input_model_name_or_path)
    _configure_winq_config(config, cfg, cfg)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        cfg.input_model_name_or_path,
        config=config,
        cache_dir=cfg.cache_dir,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    quantize_llama_linears(model, cfg.w_bits, config)
    if cfg.share_embedding:
        model.tie_weights()
    if not cfg.contain_weight_clip_val:
        _initialize_weight_clip_values(model, cfg.w_bits)
    model.config.use_cache = False
    model.to(device)
    model.eval()

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        cfg.input_model_name_or_path,
        cache_dir=cfg.cache_dir,
        model_max_length=cfg.model_max_length,
        padding_side="right",
        add_bos_token=cfg.add_bos_token,
        add_eos_token=cfg.add_eos_token,
    )
    batches = []
    if _needs_batches(metrics):
        data_path = cfg.eval_jsonl or cfg.train_jsonl
        if data_path is None:
            raise ValueError("--eval_jsonl or --train_jsonl is required for requested metrics")
        train_records, eval_records = load_jsonl_splits(
            cfg.train_jsonl or data_path,
            cfg.eval_jsonl,
            eval_holdout_records=cfg.eval_holdout_records,
        )
        records = eval_records or train_records
        dataset = JsonBlockDataset(records, tokenizer, block_size=min(cfg.model_max_length, 1024))
        loader = DataLoader(
            dataset,
            batch_size=cfg.per_device_eval_batch_size,
            shuffle=False,
            collate_fn=default_data_collator,
        )
        for batch in loader:
            batches.append({key: value.to(device) for key, value in batch.items()})
            if len(batches) >= args.num_batches:
                break
        if not batches:
            raise RuntimeError("No evaluation batches were produced.")

    def loss_from_batch(model, batch):
        return model(**batch).loss

    result = analyze_layerwise(
        model=model,
        batches=batches,
        loss_from_batch=loss_from_batch,
        bits=bits,
        metrics=metrics,
        include_regex=args.include_regex,
        exclude_regex=args.exclude_regex,
        max_modules=args.max_modules,
        hutchinson_probes=args.hutchinson_probes,
    )
    result["run"] = {
        "analysis_path": "large",
        "model": cfg.input_model_name_or_path,
        "eval_jsonl": cfg.eval_jsonl,
        "train_jsonl": cfg.train_jsonl,
        "qat_baseline": cfg.qat_baseline,
        "num_batches": args.num_batches,
    }
    return result


def _parse_bits(raw: Optional[str]) -> List[Optional[float]]:
    if raw is None or raw.strip() == "":
        return []
    out: List[Optional[float]] = []
    for item in raw.split(","):
        item = item.strip()
        if item.lower() in {"current", "none"}:
            out.append(None)
        elif "." in item:
            out.append(float(item))
        else:
            out.append(int(item))
    return out


def _get_batch(datareader, device="cpu"):
    x, y = datareader.sample_batch()
    if "cuda" in torch.device(device).type:
        x = x.pin_memory().to(device, non_blocking=True)
        y = y.pin_memory().to(device, non_blocking=True)
    else:
        x = x.to(device)
        y = y.to(device)
    return x, y


def _load_model_checkpoint(model, ckpt_path: Path, device: str) -> None:
    checkpoint = torch.load(ckpt_path, map_location=device)
    state = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
    model.load_state_dict(state)


def _configure_hf_cache(args) -> None:
    import os

    cache_dir = Path(args.hf_cache_dir).expanduser().resolve()
    datasets_cache = cache_dir / "datasets"
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        datasets_cache.mkdir(parents=True, exist_ok=True)
    except OSError:
        cache_dir = Path("/tmp/nn_quant_hf_cache")
        datasets_cache = cache_dir / "datasets"
        cache_dir.mkdir(parents=True, exist_ok=True)
        datasets_cache.mkdir(parents=True, exist_ok=True)
        args.hf_cache_dir = str(cache_dir)
        print(f"[layerwise] default HF cache is not writable; using {cache_dir}")
    os.environ["HF_HOME"] = str(cache_dir)
    os.environ["HF_DATASETS_CACHE"] = str(datasets_cache)
    print(f"Hugging Face cache: {cache_dir}")


def _needs_batches(metrics: List[str]) -> bool:
    batch_metrics = {
        "loss_damage",
        "grad_dot_delta",
        "directional_hessian",
        "hutchinson_trace",
    }
    return any(metric in batch_metrics for metric in metrics)


def _autocast_context(device: str, dtype_name: str):
    if "cuda" not in str(device):
        return nullcontext()
    return torch.amp.autocast(
        device_type="cuda",
        dtype={
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }[dtype_name],
    )


if __name__ == "__main__":
    main()
