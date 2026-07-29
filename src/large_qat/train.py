from __future__ import annotations

import json
import math
import os
import shutil
from dataclasses import asdict
from pathlib import Path

import torch
import transformers
from transformers import Trainer, default_data_collator
from transformers.trainer_utils import (
    PREFIX_CHECKPOINT_DIR,
    get_last_checkpoint,
    sort_checkpoints,
)

from .args import parse_large_args
from .callbacks import (
    BoundaryUpdateDistributionCallback,
    CPJS_STATE_NAME,
    JACQUANT_STATE_NAME,
    QTRUST_STATE_NAME,
    QWeightJumpCallback,
    SharedQATAlgorithmCallback,
)
from .data import close_lm_dataset, load_lm_datasets
from .models import quantize_lm_projection_linears
from .models.utils_quant import stretched_ternary_alpha_from_weight
from .quantization_scheme import infer_weight_quantizer


STREAMING_STATE_NAME = "streaming_state_rank{rank}.pt"
STREAMING_STATE_COMPLETE = "streaming_state_complete.json"


class StreamingCheckpointTrainer(Trainer):
    """Trainer that stores each DDP rank's exact streaming-data position."""

    def __init__(self, *args, qat_algorithm_callback=None, **kwargs):
        self.qat_algorithm_callback = qat_algorithm_callback
        super().__init__(*args, **kwargs)

    def _clip_grad_norm(self, model):
        # Accelerate normally unscales FP16 gradients inside clip_grad_norm_.
        # CPJS must observe those unscaled gradients, so perform the unscale
        # explicitly and avoid asking GradScaler to do it a second time.
        fp16_amp = (
            self.accelerator.native_amp
            and self.accelerator.mixed_precision == "fp16"
        )
        if fp16_amp:
            self.accelerator.unscale_gradients(optimizer=self.optimizer)
        if self.qat_algorithm_callback is not None:
            self.qat_algorithm_callback.before_gradient_clipping()
        if fp16_amp:
            return torch.nn.utils.clip_grad_norm_(
                model.parameters(), self.args.max_grad_norm
            )
        return super()._clip_grad_norm(model)

    def _run_epoch(self, *args, **kwargs):
        resume_from_checkpoint = kwargs.get("resume_from_checkpoint")
        if (
            resume_from_checkpoint is not None
            and self.args.ignore_data_skip
            and not getattr(self, "_resume_rng_loaded_without_replay", False)
        ):
            # Upstream Trainer only restores RNG while replaying skipped data, or
            # when the resumed step is zero. Stateful streaming resume deliberately
            # disables replay, so restore it explicitly immediately before iteration.
            self._load_rng_state(resume_from_checkpoint)
            self._resume_rng_loaded_without_replay = True
        return super()._run_epoch(*args, **kwargs)

    def _save_checkpoint(self, model, trial):
        # TrainerState loaded from an older run can retain a stale batch-size
        # value indefinitely. Refresh it before writing the next checkpoint.
        self.state.train_batch_size = self._train_batch_size
        protected_steps = self._winq_reinit_checkpoint_steps()
        save_total_limit = self.args.save_total_limit
        if protected_steps:
            # Upstream rotation cannot express permanently retained checkpoints.
            # Defer it until the checkpoint and all per-rank streaming state are
            # complete, then rotate only the ordinary checkpoints below.
            self.args.save_total_limit = None
        try:
            super()._save_checkpoint(model, trial)
        finally:
            self.args.save_total_limit = save_total_limit
        run_dir = Path(self._get_output_dir(trial=trial))
        output_dir = run_dir / f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}"
        output_dir.mkdir(parents=True, exist_ok=True)
        if self.args.should_save and self.qat_algorithm_callback is not None:
            controller = self.qat_algorithm_callback.controller
            if controller is not None and controller.cpjs is not None:
                destination = output_dir / CPJS_STATE_NAME
                temporary = destination.with_name(
                    f".{destination.name}.tmp-{os.getpid()}"
                )
                torch.save(controller.cpjs.state_dict(), temporary)
                os.replace(temporary, destination)
            if controller is not None and controller.jacquant is not None:
                destination = output_dir / JACQUANT_STATE_NAME
                temporary = destination.with_name(
                    f".{destination.name}.tmp-{os.getpid()}"
                )
                torch.save(controller.jacquant.state_dict(), temporary)
                os.replace(temporary, destination)
            if controller is not None and controller.qtrust is not None:
                destination = output_dir / QTRUST_STATE_NAME
                temporary = destination.with_name(
                    f".{destination.name}.tmp-{os.getpid()}"
                )
                torch.save(controller.qtrust.state_dict(), temporary)
                os.replace(temporary, destination)

        state_dict = getattr(self.train_dataset, "streaming_state_dict", None)
        if not callable(state_dict):
            self._finish_winq_reinit_checkpoint_save(
                run_dir, protected_steps, save_total_limit
            )
            return
        rank = self.args.process_index
        state = state_dict()
        if state is None:
            state = {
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
            marker_temporary = marker.with_name(f".{marker.name}.tmp-{os.getpid()}")
            with marker_temporary.open("w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "version": 1,
                        "global_step": self.state.global_step,
                        "world_size": self.args.world_size,
                    },
                    handle,
                )
            os.replace(marker_temporary, marker)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()

        self._finish_winq_reinit_checkpoint_save(
            run_dir, protected_steps, save_total_limit
        )

    def _finish_winq_reinit_checkpoint_save(
        self, run_dir: Path, protected_steps, save_total_limit
    ) -> None:
        if not self.args.should_save:
            return
        self._rotate_checkpoints_preserving_winq_reinit(
            run_dir, protected_steps, save_total_limit
        )
        if self.qat_algorithm_callback is not None:
            self.qat_algorithm_callback.record_saved_winq_checkpoint(
                int(self.state.global_step)
            )

    def _winq_reinit_checkpoint_steps(self):
        if self.qat_algorithm_callback is None:
            return set()
        return set(self.qat_algorithm_callback.winq_reinit_checkpoint_steps)

    def _rotate_checkpoints_preserving_winq_reinit(
        self, run_dir: Path, protected_steps, save_total_limit
    ) -> None:
        if not protected_steps or save_total_limit is None or save_total_limit <= 0:
            return
        checkpoints = sort_checkpoints(
            output_dir=str(run_dir),
            use_mtime=True,
            best_model_checkpoint=self.state.best_model_checkpoint,
        )
        permanent = {
            str(run_dir / f"{PREFIX_CHECKPOINT_DIR}-{step}")
            for step in protected_steps
        }.intersection(checkpoints)
        protected = set(permanent)
        if checkpoints:
            protected.add(checkpoints[-1])
        if self.state.best_model_checkpoint is not None:
            best_model_checkpoint = str(Path(self.state.best_model_checkpoint))
            if best_model_checkpoint in checkpoints:
                protected.add(best_model_checkpoint)

        # The permanent WinQ checkpoints do not consume the user's ordinary
        # save_total_limit budget.
        num_to_keep = max(save_total_limit + len(permanent), len(protected))
        remaining = len(checkpoints)
        for checkpoint in checkpoints:
            if remaining <= num_to_keep:
                break
            if checkpoint not in protected:
                shutil.rmtree(checkpoint, ignore_errors=True)
                remaining -= 1


def _load_streaming_checkpoint_state(dataset, checkpoint, training_args) -> bool:
    """Load this rank's data cursor, returning whether replay must be disabled."""
    load_state_dict = getattr(dataset, "load_streaming_state_dict", None)
    if checkpoint is None or not callable(load_state_dict):
        return False

    marker_path = Path(checkpoint) / STREAMING_STATE_COMPLETE
    if not marker_path.is_file():
        return False
    with marker_path.open(encoding="utf-8") as handle:
        marker = json.load(handle)
    expected_step = int(Path(checkpoint).name.rsplit("-", 1)[-1])
    if marker.get("version") != 1:
        raise ValueError(
            f"Unsupported streaming completion marker version: {marker.get('version')}"
        )
    if marker.get("global_step") != expected_step:
        raise ValueError(
            f"Streaming completion marker {marker_path} belongs to global step "
            f"{marker.get('global_step')}, expected {expected_step}."
        )
    if marker.get("world_size") != training_args.world_size:
        raise ValueError(
            "Streaming checkpoint world-size mismatch: "
            f"saved={marker.get('world_size')}, current={training_args.world_size}."
        )

    rank = training_args.process_index
    state_path = Path(checkpoint) / STREAMING_STATE_NAME.format(rank=rank)
    if not state_path.is_file():
        raise FileNotFoundError(
            f"Completed streaming checkpoint is missing rank {rank} state: {state_path}"
        )

    state = torch.load(state_path, map_location="cpu", weights_only=False)
    if state.get("version") != 1 or state.get("rank") != rank:
        raise ValueError(
            f"Invalid streaming state metadata in {state_path}: "
            f"version/rank={state.get('version')}/{state.get('rank')}, "
            f"expected=1/{rank}."
        )
    if state.get("global_step") != expected_step:
        raise ValueError(
            f"Streaming state {state_path} belongs to global step "
            f"{state.get('global_step')}, expected {expected_step}."
        )
    if state.get("world_size") != training_args.world_size:
        raise ValueError(
            "Streaming checkpoint world-size mismatch: "
            f"saved={state.get('world_size')}, current={training_args.world_size}."
        )
    saved_batch_size = state.get("per_device_train_batch_size")
    if saved_batch_size != training_args.per_device_train_batch_size:
        raise ValueError(
            "Streaming checkpoint per-device batch-size mismatch: "
            f"saved={saved_batch_size}, "
            f"current={training_args.per_device_train_batch_size}."
        )
    saved_accumulation = state.get("gradient_accumulation_steps")
    if saved_accumulation != training_args.gradient_accumulation_steps:
        raise ValueError(
            "Streaming checkpoint gradient-accumulation mismatch: "
            f"saved={saved_accumulation}, "
            f"current={training_args.gradient_accumulation_steps}."
        )
    if not state.get("inactive", False):
        load_state_dict(state)
    return True


def _configure_winq_config(config, model_args, training_args) -> None:
    config.w_bits = model_args.w_bits
    config.weight_quantizer = infer_weight_quantizer(model_args)
    config.a_bits = getattr(model_args, "a_bits", 4)
    config.qat_baseline = training_args.qat_baseline
    # Analysis and evaluation entry points may pass a lightweight args object
    # created from an older run config. Keep those checkpoints loadable when
    # method-specific training options are added.
    config.aqg_sigma_step_ratio = getattr(
        training_args, "aqg_sigma_step_ratio", 0.25
    )
    config.aqg_gaussian_truncation = getattr(
        training_args, "aqg_gaussian_truncation", 6.0
    )
    config.aqg_analytic_scale_response = getattr(
        training_args, "aqg_analytic_scale_response", True
    )
    config.aqg_weight_backward = getattr(
        training_args, "aqg_weight_backward", None
    ) or "aqg"
    config.aqg_scale_backward = getattr(
        training_args, "aqg_scale_backward", None
    )
    config.jacquant_group_size = getattr(training_args, "jacquant_group_size", 128)
    config.quest_hadamard_block_size = getattr(
        model_args, "quest_hadamard_block_size", 128
    )
    config.quest_weight_trust = getattr(model_args, "quest_weight_trust", None)
    config.quest_activation_trust = getattr(
        model_args, "quest_activation_trust", None
    )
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
        elif w_bits == 0:
            scale = stretched_ternary_alpha_from_weight(weight)
        elif w_bits == 2:
            scale, _ = torch.max(torch.abs(weight), dim=-1, keepdim=True)
        elif w_bits in {3, 4}:
            scale, _ = torch.max(torch.abs(weight), dim=-1, keepdim=True)
            scale = scale / (2 ** (w_bits - 1) - 1)
        else:
            raise NotImplementedError(f"Clip initialization unsupported for w_bits={w_bits}")
        clip_value.copy_(scale)


def _resolve_resume_checkpoint(training_args):
    if training_args.resume_from_checkpoint_path:
        return training_args.resume_from_checkpoint_path, False

    # Once the WinQ run has written a checkpoint, resume it without applying
    # the one-time STE -> WinQ interpolation again.
    if training_args.auto_resume and Path(training_args.output_dir).exists():
        checkpoint = get_last_checkpoint(training_args.output_dir)
        if checkpoint is not None:
            return checkpoint, False

    if (
        training_args.qat_baseline == "winq"
        and training_args.winq_ste_checkpoint_path
    ):
        return training_args.winq_ste_checkpoint_path, True
    return None, False


def _validate_resume_weight_quantizer(resume_from_checkpoint, model_args) -> None:
    if resume_from_checkpoint is None:
        return
    checkpoint = Path(resume_from_checkpoint).resolve()
    run_config_path = None
    for directory in (checkpoint, *checkpoint.parents):
        candidate = directory / "large_run_config.json"
        if candidate.is_file():
            run_config_path = candidate
            break
    if run_config_path is None:
        return
    with run_config_path.open("r", encoding="utf-8") as handle:
        saved = json.load(handle).get("model_args", {})
    requested = infer_weight_quantizer(model_args)
    previous = infer_weight_quantizer(saved)
    if requested != previous:
        raise ValueError(
            "Refusing to resume with a different weight quantizer: "
            f"checkpoint={previous}, requested={requested}, config={run_config_path}. "
            "Use a new output directory and train from scratch."
        )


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
    resume_from_checkpoint, interpolate_on_train_begin = _resolve_resume_checkpoint(
        training_args
    )
    _validate_resume_weight_quantizer(resume_from_checkpoint, model_args)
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
    if training_args.dataloader_num_workers != 0 and callable(
        getattr(train_dataset, "streaming_state_dict", None)
    ):
        raise ValueError(
            "Exact streaming checkpoint resume currently requires "
            "--dataloader_num_workers 0."
        )
    if training_args.resume_streaming_state and _load_streaming_checkpoint_state(
        train_dataset, resume_from_checkpoint, training_args
    ):
        # The dataset is already positioned at the exact next block. Letting Trainer
        # also skip global_step batches would advance it a second time.
        training_args.ignore_data_skip = True
        if training_args.process_index == 0:
            print(
                f"Loaded streaming data position from {resume_from_checkpoint}; "
                "disabling Trainer data replay."
            )
    elif resume_from_checkpoint is not None and not training_args.resume_streaming_state:
        training_args.ignore_data_skip = True
        if training_args.process_index == 0:
            print(
                "Streaming cursor restoration explicitly disabled; using newly "
                "read streaming batches without Trainer replay."
            )

    callbacks = []
    qat_algorithm_callback = None
    if training_args.qat_baseline in {
        "winq",
        "cage",
        "cpjs",
        "jacquant",
        "qtrust",
    }:
        qat_algorithm_callback = SharedQATAlgorithmCallback(
            training_args,
            interpolate_on_train_begin=interpolate_on_train_begin,
            resume_from_checkpoint=resume_from_checkpoint,
        )
        callbacks.append(qat_algorithm_callback)
    if training_args.track_qweight_jumps:
        # Placing this after algorithm callbacks observes the final post-step state.
        callbacks.append(QWeightJumpCallback(training_args))
    if training_args.track_boundary_update_distribution:
        # This callback compares the retained pre-step snapshot with the final
        # state after the real optimizer step and any post-step QAT controller.
        callbacks.append(BoundaryUpdateDistributionCallback(training_args))

    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset if training_args.do_train else None,
        "eval_dataset": eval_dataset if training_args.do_eval else None,
        "data_collator": default_data_collator,
        "callbacks": callbacks,
        "qat_algorithm_callback": qat_algorithm_callback,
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
