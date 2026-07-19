"""Measure one-step optimizer-model fidelity for a QAT checkpoint.

This diagnostic restores the checkpoint's Hugging Face AdamW state and uses a
fixed deterministic calibration batch to compute one gradient and one in-memory
optimizer step.  It never writes model or optimizer state back to the source
checkpoint.

The experiment compares

    predicted_delta = grad L(theta)^T (theta_after - theta_before)

with the actual same-batch forward loss change.  It also measures sampled
W/Q(W) changes and evaluates a counterfactual post-step loss in which every
quantized linear keeps its pre-step Q(W).  The latter gives the exact sequential
decomposition

    total loss delta
      = non-Q-forward update effect + quantized-weight forward-change effect.

The gradient batch is intentionally configurable and may use shorter blocks
than training.  This is a controlled checkpoint-state AdamW probe, not a claim
to reproduce the next distributed training step or its original minibatch.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import re
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Optional

import torch
import transformers

from algorithms.adapters import iter_quantized_weight_handles
from analyze_checkpoint_surrogate_hessian_spectrum import (
    build_checkpoint_streaming_batches,
)
from analyze_winq_gradient_contribution import load_model, load_run_config
from large_qat.jump_tracking import (
    QWeightJumpTracker,
    _add_raw,
    _compare_layer,
    _empty_raw,
    _finalize,
    _new_transition_history,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Restore a checkpoint AdamW state and compare its one-step STE "
            "prediction with the same-batch QAT forward loss change."
        )
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num_sequences", type=int, default=8)
    parser.add_argument("--micro_batch_size", type=int, default=1)
    parser.add_argument("--block_size", type=int, default=128)
    parser.add_argument("--samples_per_layer", type=int, default=65536)
    parser.add_argument("--include_regex", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cache_dir", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.num_sequences <= 0:
        parser.error("--num_sequences must be positive")
    if args.micro_batch_size <= 0:
        parser.error("--micro_batch_size must be positive")
    if args.block_size <= 1:
        parser.error("--block_size must be greater than one")
    if args.samples_per_layer < 0:
        parser.error("--samples_per_layer must be non-negative")
    return args


def checkpoint_step(path: Path) -> int:
    match = re.fullmatch(r"checkpoint-(\d+)", path.name)
    if match is None:
        raise ValueError(f"Expected checkpoint-<step>, got {path}")
    return int(match.group(1))


def autocast_context(device: torch.device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def collate_micro_batches(
    raw_blocks: list[dict[str, torch.Tensor]], micro_batch_size: int
) -> list[dict[str, torch.Tensor]]:
    batches = []
    for start in range(0, len(raw_blocks), micro_batch_size):
        chunk = raw_blocks[start : start + micro_batch_size]
        batches.append(
            {
                "input_ids": torch.cat([record["input_ids"] for record in chunk]),
                "labels": torch.cat([record["labels"] for record in chunk]),
            }
        )
    return batches


def move_batch(batch: dict[str, torch.Tensor], device: torch.device):
    return {key: value.to(device) for key, value in batch.items()}


def forward_loss(model, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    return model(input_ids=batch["input_ids"], labels=batch["labels"]).loss


@torch.no_grad()
def mean_fixed_loss(model, batches, device: torch.device) -> tuple[float, list[float]]:
    values = []
    for cpu_batch in batches:
        batch = move_batch(cpu_batch, device)
        with autocast_context(device):
            loss = forward_loss(model, batch)
        values.append(float(loss.float().item()))
        del batch, loss
    return sum(values) / len(values), values


def restore_checkpoint_optimizer(
    model: torch.nn.Module, checkpoint: Path
) -> tuple[torch.optim.Optimizer, transformers.Trainer, object]:
    """Recreate Trainer's parameter groups before loading optimizer.pt."""
    args_path = checkpoint / "training_args.bin"
    optimizer_path = checkpoint / "optimizer.pt"
    if not args_path.is_file() or not optimizer_path.is_file():
        raise FileNotFoundError(
            f"Full optimizer replay requires {args_path.name} and {optimizer_path.name}"
        )
    training_args = torch.load(args_path, map_location="cpu", weights_only=False)
    training_args.report_to = []
    training_args.disable_tqdm = True
    trainer = transformers.Trainer(model=model, args=training_args)
    optimizer = trainer.create_optimizer()
    if optimizer is None:
        optimizer = trainer.optimizer
    # The checkpoint is a trusted local Trainer artifact.  weights_only=False
    # remains compatible with optimizer state dicts saved by older PyTorch.
    state = torch.load(optimizer_path, map_location="cpu", weights_only=False)
    optimizer.load_state_dict(state)
    del state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return optimizer, trainer, training_args


def selected_handles(model: torch.nn.Module, include_regex: Optional[str]):
    pattern = re.compile(include_regex) if include_regex else None
    handles = [
        handle
        for handle in iter_quantized_weight_handles(model)
        if pattern is None or pattern.search(handle.name) is not None
    ]
    if not handles:
        raise ValueError("No quantized modules matched --include_regex")
    return handles


def snapshot_full_quantized_weights(handles) -> dict[str, torch.Tensor]:
    result = {}
    with torch.no_grad():
        for handle in handles:
            handle.reset_noise()
            result[handle.name] = handle.quantized_weight().detach().cpu()
    return result


@contextmanager
def override_all_quantized_weights(
    handles,
    replacements_cpu: dict[str, torch.Tensor],
    device: torch.device,
):
    """Temporarily force every selected module to use its pre-step Q(W)."""
    restoration = []
    replacements_device = []
    try:
        for handle in handles:
            module = handle.module
            had_instance_override = "quantized_weight" in module.__dict__
            previous = module.__dict__.get("quantized_weight")
            replacement = replacements_cpu[handle.name].to(device)
            replacements_device.append(replacement)

            def fixed_quantized_weight(
                dtype=None,
                apply_noise=False,
                apply_winq_noise=False,
                replacement=replacement,
                **_kwargs,
            ):
                del apply_noise, apply_winq_noise
                return replacement.to(dtype=dtype or replacement.dtype)

            module.quantized_weight = fixed_quantized_weight
            restoration.append((module, had_instance_override, previous))
        yield
    finally:
        for module, had_instance_override, previous in reversed(restoration):
            if had_instance_override:
                module.__dict__["quantized_weight"] = previous
            else:
                module.__dict__.pop("quantized_weight", None)
        replacements_device.clear()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def sampled_jump_summary(before, after) -> tuple[dict, list[dict]]:
    total = _empty_raw()
    rows = []
    for name, now in after.items():
        old = before[name]
        # This is a single adjacent-snapshot comparison, so it intentionally
        # starts with empty transition history.  Reversal metrics are not used
        # by this diagnostic, while ordinary W/Q(W) transition metrics remain
        # exactly the same as in QWeightJumpTracker.capture().
        raw, _values = _compare_layer(
            old,
            now,
            _new_transition_history(now.weight.numel()),
            step=1,
            oscillation_ema_decay=0.99,
            oscillation_threshold=0.005,
        )
        _add_raw(total, raw)
        rows.append({"layer_name": name, **_finalize(raw)})
    return _finalize(total), rows


def parameter_category(
    name: str,
    parameter: torch.nn.Parameter,
    quantized_weight_ids: set[int],
    quantizer_parameter_ids: set[int],
) -> str:
    if id(parameter) in quantized_weight_ids:
        return "quantized_latent_weight"
    if id(parameter) in quantizer_parameter_ids or name.endswith("weight_clip_val"):
        return "quantizer_parameter"
    return "other_parameter"


def snapshot_trainable_parameters(model) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and parameter.grad is not None
    }


def parameter_step_metrics(
    model,
    before_cpu: dict[str, torch.Tensor],
    quantized_weight_ids: set[int],
    quantizer_parameter_ids: set[int],
    clip_coefficient: float,
) -> tuple[dict, list[dict]]:
    raw = {
        category: {"numel": 0, "delta_sq": 0.0, "clipped_gradient_dot_delta": 0.0}
        for category in (
            "all_parameters",
            "quantized_latent_weight",
            "quantizer_parameter",
            "other_parameter",
        )
    }
    layer_rows = []
    for name, parameter in model.named_parameters():
        if name not in before_cpu or parameter.grad is None:
            continue
        before = before_cpu[name].to(device=parameter.device, dtype=parameter.dtype)
        delta = parameter.detach() - before
        gradient = parameter.grad.detach()
        delta_sq = float(delta.float().square().sum(dtype=torch.float64).item())
        dot = float(
            (gradient.float() * delta.float()).sum(dtype=torch.float64).item()
        )
        category = parameter_category(
            name, parameter, quantized_weight_ids, quantizer_parameter_ids
        )
        for target in (raw["all_parameters"], raw[category]):
            target["numel"] += parameter.numel()
            target["delta_sq"] += delta_sq
            target["clipped_gradient_dot_delta"] += dot
        if category == "quantized_latent_weight":
            layer_rows.append(
                {
                    "parameter_name": name,
                    "optimizer_delta_l2": math.sqrt(max(delta_sq, 0.0)),
                    "clipped_gradient_dot_delta": dot,
                    "raw_gradient_dot_delta": (
                        dot / clip_coefficient if clip_coefficient > 0 else None
                    ),
                }
            )
        del before, delta, gradient

    result = {}
    for category, values in raw.items():
        clipped_dot = values["clipped_gradient_dot_delta"]
        result[category] = {
            "numel": values["numel"],
            "optimizer_delta_l2": math.sqrt(max(values["delta_sq"], 0.0)),
            "clipped_gradient_dot_delta": clipped_dot,
            "raw_gradient_dot_delta": (
                clipped_dot / clip_coefficient if clip_coefficient > 0 else None
            ),
        }
    return result, layer_rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device(args.device)
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    step = checkpoint_step(checkpoint)
    run_config, run_config_path = load_run_config(checkpoint)
    cache_dir = args.cache_dir or run_config["training_args"].get("cache_dir")
    model_args = run_config["model_args"]

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    model = load_model(checkpoint, run_config, args.device, cache_dir)
    model.eval()
    handles = selected_handles(model, args.include_regex)
    quantized_weight_ids = {id(handle.weight) for handle in handles}
    quantizer_parameter_ids = {
        id(parameter)
        for handle in handles
        for parameter in [getattr(handle.module, "weight_clip_val", None)]
        if isinstance(parameter, torch.nn.Parameter)
    }

    optimizer, trainer, training_args = restore_checkpoint_optimizer(model, checkpoint)
    optimizer.zero_grad(set_to_none=True)
    learning_rates = sorted({float(group["lr"]) for group in optimizer.param_groups})

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args["input_model_name_or_path"],
        cache_dir=cache_dir,
        model_max_length=int(
            run_config["training_args"].get("model_max_length", args.block_size)
        ),
        padding_side="right",
        add_bos_token=bool(model_args.get("add_bos_token", False)),
        add_eos_token=bool(model_args.get("add_eos_token", False)),
    )
    raw_blocks, data_cursor = build_checkpoint_streaming_batches(
        run_config,
        tokenizer,
        checkpoint,
        args.block_size,
        args.num_sequences,
        cache_dir,
    )
    batches = collate_micro_batches(raw_blocks, args.micro_batch_size)

    tracker = QWeightJumpTracker(
        model,
        samples_per_layer=args.samples_per_layer,
        include_regex=args.include_regex,
        log_by_layer=True,
        output_file="/dev/null",
    )
    print(
        f"Checkpoint {step}: restored AdamW; lr={learning_rates}; "
        f"{args.num_sequences} sequences x {args.block_size} tokens in "
        f"{len(batches)} micro-batches."
    )
    sampled_before = tracker._snapshot()
    quantized_before = snapshot_full_quantized_weights(handles)

    # Implementation control: replacing every Q(W) by its just-computed value
    # must reproduce the untouched pre-step forward pass.  This catches API or
    # dtype mistakes in the counterfactual override before interpreting it.
    loss_before_reference, losses_before_reference = mean_fixed_loss(
        model, batches, device
    )
    with override_all_quantized_weights(handles, quantized_before, device):
        loss_before_frozen_q, losses_before_frozen_q = mean_fixed_loss(
            model, batches, device
        )
    frozen_q_baseline_max_abs_error = max(
        abs(reference - frozen)
        for reference, frozen in zip(
            losses_before_reference, losses_before_frozen_q, strict=True
        )
    )

    losses_before = []
    for cpu_batch in batches:
        batch = move_batch(cpu_batch, device)
        with autocast_context(device):
            loss = forward_loss(model, batch)
        losses_before.append(float(loss.detach().float().item()))
        (loss / len(batches)).backward()
        del batch, loss
    loss_before = sum(losses_before) / len(losses_before)
    ordinary_forward_repeat_max_abs_error = max(
        abs(reference - repeated)
        for reference, repeated in zip(
            losses_before_reference, losses_before, strict=True
        )
    )

    maximum_norm = float(getattr(training_args, "max_grad_norm", 0.0))
    if maximum_norm > 0:
        raw_gradient_norm_tensor = torch.nn.utils.clip_grad_norm_(
            model.parameters(), maximum_norm
        )
        raw_gradient_norm = float(raw_gradient_norm_tensor.float().item())
        clip_coefficient = min(1.0, maximum_norm / (raw_gradient_norm + 1e-6))
    else:
        raw_gradient_norm = math.sqrt(
            sum(
                float(parameter.grad.float().square().sum(dtype=torch.float64).item())
                for parameter in model.parameters()
                if parameter.grad is not None
            )
        )
        clip_coefficient = 1.0

    parameters_before = snapshot_trainable_parameters(model)
    optimizer.step()
    step_metrics, parameter_rows = parameter_step_metrics(
        model,
        parameters_before,
        quantized_weight_ids,
        quantizer_parameter_ids,
        clip_coefficient,
    )
    del parameters_before

    sampled_after = tracker._snapshot()
    jump_metrics, jump_layer_rows = sampled_jump_summary(
        sampled_before, sampled_after
    )
    jump_by_name = {row["layer_name"]: row for row in jump_layer_rows}
    parameter_by_name = {row["parameter_name"]: row for row in parameter_rows}
    combined_layer_rows = []
    for handle in handles:
        parameter_name = f"{handle.name}.weight"
        combined_layer_rows.append(
            {
                "layer_name": handle.name,
                **jump_by_name.get(handle.name, {}),
                **parameter_by_name.get(parameter_name, {}),
            }
        )

    loss_after, losses_after = mean_fixed_loss(model, batches, device)
    with override_all_quantized_weights(handles, quantized_before, device):
        loss_after_frozen_q, losses_after_frozen_q = mean_fixed_loss(
            model, batches, device
        )

    actual_loss_delta = loss_after - loss_before
    non_q_forward_update_effect = loss_after_frozen_q - loss_before
    quantized_weight_forward_change_effect = loss_after - loss_after_frozen_q
    predicted = step_metrics["all_parameters"]["raw_gradient_dot_delta"]
    relative_error = (
        abs(actual_loss_delta - predicted) / (abs(predicted) + 1e-12)
        if predicted is not None
        else None
    )
    trust_ratio = (
        actual_loss_delta / predicted
        if predicted is not None and abs(predicted) > 1e-12
        else None
    )

    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else checkpoint / "one_step_qat_optimization_fidelity"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "analysis_version": 1,
        "checkpoint": str(checkpoint),
        "experiment": checkpoint.parent.name,
        "checkpoint_step": step,
        "run_config": str(run_config_path),
        "w_bits": int(model_args["w_bits"]),
        "weight_quantizer": getattr(handles[0].module, "weight_quantizer", None),
        "probe_definition": (
            "One in-memory checkpoint-state AdamW step using a deterministic "
            "fixed diagnostic batch and the checkpoint's optimizer moments/LR."
        ),
        "interpretation_warning": (
            "The shorter configurable diagnostic batch is not the original next "
            "distributed training minibatch. The source checkpoint is not modified."
        ),
        "device": args.device,
        "model_dtype": str(next(model.parameters()).dtype),
        "seed": args.seed,
        "num_sequences": args.num_sequences,
        "micro_batch_size": args.micro_batch_size,
        "num_micro_batches": len(batches),
        "block_size": args.block_size,
        "samples_per_layer": args.samples_per_layer,
        "include_regex": args.include_regex,
        "data_cursor": data_cursor,
        "optimizer": {
            "class": type(optimizer).__name__,
            "state_parameter_count": len(optimizer.state),
            "learning_rates": learning_rates,
            "max_grad_norm": maximum_norm,
            "raw_gradient_norm": raw_gradient_norm,
            "gradient_clip_coefficient": clip_coefficient,
        },
        "loss": {
            "loss_before": loss_before,
            "loss_before_reference": loss_before_reference,
            "loss_before_frozen_pre_step_q": loss_before_frozen_q,
            "ordinary_forward_repeat_max_abs_error": (
                ordinary_forward_repeat_max_abs_error
            ),
            "frozen_q_baseline_max_abs_error": frozen_q_baseline_max_abs_error,
            "loss_after": loss_after,
            "loss_after_frozen_pre_step_q": loss_after_frozen_q,
            "actual_loss_delta": actual_loss_delta,
            "first_order_residual": (
                actual_loss_delta - predicted if predicted is not None else None
            ),
            "non_q_forward_update_effect": non_q_forward_update_effect,
            "quantized_weight_forward_change_effect": (
                quantized_weight_forward_change_effect
            ),
            "decomposition_residual": actual_loss_delta
            - non_q_forward_update_effect
            - quantized_weight_forward_change_effect,
            "raw_gradient_first_order_prediction": predicted,
            "prediction_relative_error": relative_error,
            "trust_ratio_actual_over_predicted": trust_ratio,
            "prediction_sign_agrees": (
                predicted is not None and actual_loss_delta * predicted > 0
            ),
            "predicted_decrease_but_actual_increase": (
                predicted is not None and predicted < 0 and actual_loss_delta > 0
            ),
            "per_micro_batch_before": losses_before,
            "per_micro_batch_after": losses_after,
            "per_micro_batch_after_frozen_q": losses_after_frozen_q,
        },
        "parameter_step": step_metrics,
        "sampled_quantized_weight_step": jump_metrics,
        "selected_quantized_layers": len(handles),
        "artifacts": {
            "layer_csv": str(output_dir / "one_step_layers.csv"),
        },
    }
    json_path = output_dir / "one_step_qat_optimization_fidelity.json"
    write_csv(output_dir / "one_step_layers.csv", combined_layer_rows)
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print(json.dumps({"loss": result["loss"], "sampled_jump": jump_metrics}, indent=2))
    print(f"Wrote {json_path}")

    del trainer, optimizer, quantized_before, sampled_before, sampled_after
    optimizer = None
    model.zero_grad(set_to_none=True)


if __name__ == "__main__":
    main()
