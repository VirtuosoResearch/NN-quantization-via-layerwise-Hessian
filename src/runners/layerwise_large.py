"""Large-model (HF) entry path for layerwise_runner."""

from __future__ import annotations

from typing import Dict, List, Optional

import torch


def run_large(args, metrics: List[str], bits: List[Optional[float]]) -> Dict:
    import transformers
    from torch.utils.data import DataLoader
    from transformers import default_data_collator

    from analysis.analyze import analyze_layerwise
    from large_qat.data import JsonBlockDataset, load_jsonl_splits
    from large_qat.models import quantize_llama_linears
    from large_qat.train import _configure_winq_config, _initialize_weight_clip_values
    from runners.layerwise_support import needs_batches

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
    if needs_batches(metrics):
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
