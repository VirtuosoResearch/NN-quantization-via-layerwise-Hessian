from __future__ import annotations

import math
from pathlib import Path

import torch
import transformers
from transformers import Trainer, default_data_collator

from .args import parse_large_args
from .callbacks import SharedQATAlgorithmCallback
from .data import JsonBlockDataset, load_jsonl_splits
from .models import quantize_llama_linears


def _configure_winq_config(config, model_args, training_args) -> None:
    config.w_bits = model_args.w_bits
    config.share_embedding = model_args.share_embedding
    if model_args.share_embedding:
        config.tie_word_embeddings = True

    noise_enabled = (
        training_args.qat_baseline == "winq"
        and training_args.winq_noise_sigma != 0.0
        and training_args.winq_noise_location != "none"
    )
    config.noise_injection = noise_enabled
    config.pre_quantization_noise = training_args.winq_noise_location in {"pre", "both"}
    config.post_quantization_noise = training_args.winq_noise_location in {"post", "both"}
    config.initialize_noise = training_args.winq_freeze_noise
    config.trainable_noise_scale = False
    config.noise_sigma_weights = training_args.winq_noise_sigma
    config.noise_sigma_clipvals = training_args.winq_clip_noise_sigma


@torch.no_grad()
def _initialize_weight_clip_values(model, w_bits: int) -> None:
    params = dict(model.named_parameters())
    for name, clip_value in params.items():
        if "weight_clip_val" not in name:
            continue
        weight = params[name.replace("weight_clip_val", "weight")]
        if w_bits == 1:
            scale = torch.mean(weight.abs(), dim=-1, keepdim=True)
        elif w_bits in {0, 2}:
            scale, _ = torch.max(torch.abs(weight), dim=-1, keepdim=True)
        elif w_bits in {3, 4}:
            scale, _ = torch.max(torch.abs(weight), dim=-1, keepdim=True)
            scale = scale / (2 ** (w_bits - 1) - 1)
        else:
            raise NotImplementedError(f"Clip initialization unsupported for w_bits={w_bits}")
        clip_value.copy_(scale)


def _load_datasets(data_args, training_args, tokenizer):
    train_records, eval_records = load_jsonl_splits(
        data_args.train_jsonl,
        data_args.eval_jsonl,
        eval_holdout_records=data_args.eval_holdout_records,
    )
    train_dataset = JsonBlockDataset(
        train_records,
        tokenizer,
        block_size=training_args.model_max_length,
    )
    eval_dataset = JsonBlockDataset(
        eval_records,
        tokenizer,
        block_size=min(training_args.model_max_length, 1024),
    )
    return train_dataset, eval_dataset


def main():
    model_args, data_args, training_args = parse_large_args()
    dtype = torch.bfloat16 if training_args.bf16 else torch.float32

    config = transformers.AutoConfig.from_pretrained(model_args.input_model_name_or_path)
    _configure_winq_config(config, model_args, training_args)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_args.input_model_name_or_path,
        config=config,
        cache_dir=training_args.cache_dir,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    quantize_llama_linears(model, model_args.w_bits, config)
    if model_args.share_embedding:
        model.tie_weights()
    if not model_args.contain_weight_clip_val:
        _initialize_weight_clip_values(model, model_args.w_bits)
    model.config.use_cache = False

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args.input_model_name_or_path,
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        add_bos_token=model_args.add_bos_token,
        add_eos_token=model_args.add_eos_token,
    )
    train_dataset, eval_dataset = _load_datasets(data_args, training_args, tokenizer)

    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=train_dataset if training_args.do_train else None,
        eval_dataset=eval_dataset if training_args.do_eval else None,
        data_collator=default_data_collator,
        callbacks=[SharedQATAlgorithmCallback(training_args)],
    )

    if training_args.do_train:
        trainer.train()
        trainer.save_state()
        trainer.save_model(model_args.output_model_dir or training_args.output_dir)

    if training_args.do_eval:
        metrics = trainer.evaluate()
        try:
            metrics["perplexity"] = math.exp(metrics["eval_loss"])
        except OverflowError:
            metrics["perplexity"] = float("inf")
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)


if __name__ == "__main__":
    main()
