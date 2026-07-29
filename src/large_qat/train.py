from __future__ import annotations

import json
import math
import os
from dataclasses import asdict
from pathlib import Path

import torch
import transformers
from transformers import Trainer, default_data_collator
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR, get_last_checkpoint

from .args import parse_large_args
from .data import close_lm_dataset, load_lm_datasets
from .models import quantize_lm_projection_linears
from .models.utils_quant import stretched_ternary_alpha_from_weight
from .quantization_scheme import infer_weight_quantizer


STREAMING_STATE_NAME = "streaming_state_rank{rank}.pt"
STREAMING_STATE_COMPLETE = "streaming_state_complete.json"


class StreamingCheckpointTrainer(Trainer):
    """Trainer that stores each distributed rank's streaming-data position."""

    def _run_epoch(self, *args, **kwargs):
        resume_from_checkpoint = kwargs.get("resume_from_checkpoint")
        if (
            resume_from_checkpoint is not None
            and self.args.ignore_data_skip
            and not getattr(self, "_resume_rng_loaded_without_replay", False)
        ):
            self._load_rng_state(resume_from_checkpoint)
            self._resume_rng_loaded_without_replay = True
        return super()._run_epoch(*args, **kwargs)

    def _save_checkpoint(self, model, trial):
        self.state.train_batch_size = self._train_batch_size
        super()._save_checkpoint(model, trial)

        state_dict = getattr(self.train_dataset, "streaming_state_dict", None)
        if not callable(state_dict):
            return

        run_dir = Path(self._get_output_dir(trial=trial))
        output_dir = run_dir / f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}"
        output_dir.mkdir(parents=True, exist_ok=True)
        rank = self.args.process_index
        state = state_dict() or {
            "version": 1,
            "rank": rank,
            "world_size": self.args.world_size,
            "inactive": True,
        }
        state["global_step"] = self.state.global_step
        state["per_device_train_batch_size"] = self.args.per_device_train_batch_size
        state["gradient_accumulation_steps"] = self.args.gradient_accumulation_steps

        destination = output_dir / STREAMING_STATE_NAME.format(rank=rank)
        temporary = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
        torch.save(state, temporary)
        os.replace(temporary, destination)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()
        if rank == 0:
            marker = output_dir / STREAMING_STATE_COMPLETE
            temporary = marker.with_name(f".{marker.name}.tmp-{os.getpid()}")
            with temporary.open("w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "version": 1,
                        "global_step": self.state.global_step,
                        "world_size": self.args.world_size,
                    },
                    handle,
                )
            os.replace(temporary, marker)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()


def _load_streaming_checkpoint_state(dataset, checkpoint, training_args) -> bool:
    """Load this rank's data cursor and report whether replay must be disabled."""
    load_state_dict = getattr(dataset, "load_streaming_state_dict", None)
    if checkpoint is None or not callable(load_state_dict):
        return False

    marker_path = Path(checkpoint) / STREAMING_STATE_COMPLETE
    if not marker_path.is_file():
        return False
    with marker_path.open(encoding="utf-8") as handle:
        marker = json.load(handle)
    expected_step = int(Path(checkpoint).name.rsplit("-", 1)[-1])
    if marker.get("version") != 1 or marker.get("global_step") != expected_step:
        raise ValueError(f"Invalid streaming completion marker: {marker_path}")
    if marker.get("world_size") != training_args.world_size:
        raise ValueError("Streaming checkpoint world size does not match this run")

    rank = training_args.process_index
    state_path = Path(checkpoint) / STREAMING_STATE_NAME.format(rank=rank)
    if not state_path.is_file():
        raise FileNotFoundError(f"Missing streaming state for rank {rank}: {state_path}")
    state = torch.load(state_path, map_location="cpu", weights_only=False)
    expected_metadata = (
        state.get("version") == 1
        and state.get("rank") == rank
        and state.get("global_step") == expected_step
        and state.get("world_size") == training_args.world_size
    )
    if not expected_metadata:
        raise ValueError(f"Invalid streaming state metadata: {state_path}")
    if state.get("per_device_train_batch_size") != training_args.per_device_train_batch_size:
        raise ValueError("Streaming checkpoint batch size does not match this run")
    if state.get("gradient_accumulation_steps") != training_args.gradient_accumulation_steps:
        raise ValueError("Streaming checkpoint gradient accumulation does not match this run")
    if not state.get("inactive", False):
        load_state_dict(state)
    return True


def _configure_quantization(config, model_args, training_args) -> None:
    config.w_bits = model_args.w_bits
    config.weight_quantizer = infer_weight_quantizer(model_args)
    config.a_bits = model_args.a_bits
    config.qat_algorithm = training_args.qat_algorithm
    config.bagrad_sigma_step_ratio = training_args.bagrad_sigma_step_ratio
    config.bagrad_gaussian_truncation = training_args.bagrad_gaussian_truncation
    config.share_embedding = model_args.share_embedding
    if model_args.share_embedding:
        config.tie_word_embeddings = True


@torch.no_grad()
def _initialize_quantization_scales(model, w_bits: int) -> None:
    parameters = dict(model.named_parameters())
    for name, scale_parameter in parameters.items():
        if "weight_clip_val" not in name:
            continue
        weight = parameters[name.replace("weight_clip_val", "weight")]
        if w_bits == 1:
            scale = torch.mean(weight.abs(), dim=-1, keepdim=True)
        elif w_bits == 0:
            scale = stretched_ternary_alpha_from_weight(weight)
        elif w_bits == 2:
            scale = torch.max(torch.abs(weight), dim=-1, keepdim=True).values
        elif w_bits in {3, 4}:
            scale = torch.max(torch.abs(weight), dim=-1, keepdim=True).values
            scale = scale / (2 ** (w_bits - 1) - 1)
        else:
            raise NotImplementedError(f"Scale initialization is unsupported for W{w_bits}")
        scale_parameter.copy_(scale)


def _resolve_resume_checkpoint(training_args):
    if training_args.resume_from_checkpoint_path:
        return training_args.resume_from_checkpoint_path
    if training_args.auto_resume and Path(training_args.output_dir).exists():
        return get_last_checkpoint(training_args.output_dir)
    return None


def _validate_resume_quantizer(resume_from_checkpoint, model_args) -> None:
    if resume_from_checkpoint is None:
        return
    checkpoint = Path(resume_from_checkpoint).resolve()
    for directory in (checkpoint, *checkpoint.parents):
        run_config_path = directory / "run_config.json"
        if run_config_path.is_file():
            break
    else:
        return
    with run_config_path.open("r", encoding="utf-8") as handle:
        saved_model_args = json.load(handle).get("model_args", {})
    requested = infer_weight_quantizer(model_args)
    previous = infer_weight_quantizer(saved_model_args)
    if requested != previous:
        raise ValueError(
            "Cannot resume with a different weight quantizer: "
            f"checkpoint={previous}, requested={requested}"
        )


def _save_run_config(model_args, data_args, training_args) -> None:
    output_dir = Path(training_args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        "model_args": asdict(model_args),
        "data_args": asdict(data_args),
        "training_args": training_args.to_dict(),
    }
    with (output_dir / "run_config.json").open("w", encoding="utf-8") as handle:
        json.dump(run_config, handle, indent=2, default=str)


def _configure_wandb(training_args) -> None:
    report_to = training_args.report_to
    if report_to is None:
        reports = set()
    elif isinstance(report_to, str):
        reports = {item.strip().lower() for item in report_to.split(",")}
    else:
        reports = {str(item).strip().lower() for item in report_to}
    if "wandb" in reports and training_args.wandb_project:
        os.environ["WANDB_PROJECT"] = training_args.wandb_project


def main():
    model_args, data_args, training_args = parse_large_args()
    _configure_wandb(training_args)
    resume_from_checkpoint = _resolve_resume_checkpoint(training_args)
    _validate_resume_quantizer(resume_from_checkpoint, model_args)
    dtype = torch.bfloat16 if training_args.bf16 else torch.float32

    config = transformers.AutoConfig.from_pretrained(model_args.input_model_name_or_path)
    _configure_quantization(config, model_args, training_args)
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
    if model_args.initialize_quantization_scales:
        _initialize_quantization_scales(model, model_args.w_bits)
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
    if training_args.dataloader_num_workers != 0 and callable(
        getattr(train_dataset, "streaming_state_dict", None)
    ):
        raise ValueError("Streaming checkpoint resume requires dataloader_num_workers=0")
    if training_args.resume_streaming_state and _load_streaming_checkpoint_state(
        train_dataset, resume_from_checkpoint, training_args
    ):
        training_args.ignore_data_skip = True
    elif resume_from_checkpoint is not None and not training_args.resume_streaming_state:
        training_args.ignore_data_skip = True

    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset if training_args.do_train else None,
        "eval_dataset": eval_dataset if training_args.do_eval else None,
        "data_collator": default_data_collator,
    }
    try:
        trainer = StreamingCheckpointTrainer(
            **trainer_kwargs, processing_class=tokenizer
        )
    except TypeError as exc:
        if "processing_class" not in str(exc):
            raise
        trainer = StreamingCheckpointTrainer(**trainer_kwargs, tokenizer=tokenizer)

    if trainer.is_world_process_zero():
        _save_run_config(model_args, data_args, training_args)
    if training_args.do_train:
        try:
            trainer.train(resume_from_checkpoint=resume_from_checkpoint)
            trainer.save_state()
            if training_args.save_final_model:
                trainer.save_model(model_args.output_model_dir or training_args.output_dir)
        finally:
            close_lm_dataset(train_dataset)
    if training_args.do_eval:
        try:
            metrics = trainer.evaluate()
            try:
                metrics["perplexity"] = math.exp(metrics["eval_loss"])
            except OverflowError:
                metrics["perplexity"] = float("inf")
            trainer.log_metrics("eval", metrics)
            trainer.save_metrics("eval", metrics)
        finally:
            close_lm_dataset(eval_dataset)


if __name__ == "__main__":
    main()
