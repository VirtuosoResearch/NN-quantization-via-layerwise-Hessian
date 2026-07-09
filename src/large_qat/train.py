from __future__ import annotations

import json
import math
import os
from dataclasses import asdict
from pathlib import Path

import torch
import transformers
from transformers import Trainer, default_data_collator
from transformers.trainer_utils import get_last_checkpoint

from .args import parse_large_args
from .callbacks import SharedQATAlgorithmCallback
from .data import load_lm_datasets
from .models import quantize_lm_projection_linears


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


def _resolve_resume_checkpoint(training_args):
    if training_args.resume_from_checkpoint_path:
        return training_args.resume_from_checkpoint_path
    if not training_args.auto_resume:
        return None
    if not Path(training_args.output_dir).exists():
        return None
    return get_last_checkpoint(training_args.output_dir)


def _save_run_config(model_args, data_args, training_args) -> None:
    output_dir = Path(training_args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        "model_args": asdict(model_args),
        "data_args": asdict(data_args),
        "training_args": training_args.to_dict(),
    }
    with (output_dir / "large_run_config.json").open("w", encoding="utf-8") as handle:
        json.dump(run_config, handle, indent=2, default=str)


def _configure_wandb(training_args) -> None:
    report_to = training_args.report_to
    if report_to is None:
        reports = set()
    elif isinstance(report_to, str):
        reports = {item.strip().lower() for item in report_to.split(",")}
    else:
        reports = {str(item).lower() for item in report_to}
    if "wandb" in reports and training_args.wandb_project:
        os.environ["WANDB_PROJECT"] = training_args.wandb_project


def main():
    model_args, data_args, training_args = parse_large_args()
    _configure_wandb(training_args)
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
    quantize_lm_projection_linears(model, model_args.w_bits, config)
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
    train_dataset, eval_dataset = load_lm_datasets(data_args, training_args, tokenizer)

    callbacks = []
    if training_args.qat_baseline in {"winq", "cage"}:
        callbacks.append(SharedQATAlgorithmCallback(training_args))

    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset if training_args.do_train else None,
        "eval_dataset": eval_dataset if training_args.do_eval else None,
        "data_collator": default_data_collator,
        "callbacks": callbacks,
    }
    try:
        trainer = Trainer(**trainer_kwargs, processing_class=tokenizer)
    except TypeError as exc:
        if "processing_class" not in str(exc):
            raise
        trainer = Trainer(**trainer_kwargs, tokenizer=tokenizer)
    if trainer.is_world_process_zero():
        _save_run_config(model_args, data_args, training_args)

    if training_args.do_train:
        resume_from_checkpoint = _resolve_resume_checkpoint(training_args)
        trainer.train(resume_from_checkpoint=resume_from_checkpoint)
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
