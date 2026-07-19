"""Measure finite-jump linearization residuals for fixed-grid QAT updates.

For every independent trial this diagnostic:

1. restores a checkpoint model and its AdamW state;
2. takes one BF16 QAT optimizer step on a fixed update batch;
3. constructs the latent-induced fixed-grid displacement
   ``dq = Q_alpha_old(W_after) - Q_alpha_old(W_before)``;
4. restores every non-quantized parameter to its pre-step value; and
5. evaluates the continuous quantized-weight path ``q(lambda)=q0+lambda*dq``.

The first-order term is the exact autograd directional derivative with respect
to the scalar ``lambda``.  It never substitutes a latent/STE gradient for the
gradient of the loss with respect to the quantized weights.  Update and
evaluation batches are disjoint.  Source checkpoints are never modified.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch
import transformers

from analyze_checkpoint_surrogate_hessian_spectrum import (
    build_checkpoint_streaming_batches,
)
from analyze_one_step_qat_optimization_fidelity import (
    autocast_context,
    checkpoint_step,
    collate_micro_batches,
    forward_loss,
    move_batch,
    restore_checkpoint_optimizer,
    selected_handles,
    write_csv,
)
from analyze_winq_gradient_contribution import load_model, load_run_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Measure actual fixed-grid quantized loss change, its exact "
            "first-order directional prediction, and their residual."
        )
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num_trials", type=int, default=2)
    parser.add_argument("--num_update_sequences", type=int, default=4)
    parser.add_argument("--num_eval_sequences", type=int, default=4)
    parser.add_argument("--micro_batch_size", type=int, default=1)
    parser.add_argument("--block_size", type=int, default=128)
    parser.add_argument(
        "--evaluation_dtype",
        choices=("float32", "bfloat16"),
        default="float32",
        help=(
            "float32 gives a genuinely continuous q(lambda) path and is the "
            "recommended setting; bfloat16 is a lower-memory fallback."
        ),
    )
    parser.add_argument("--derivative_check_epsilon", type=float, default=1e-3)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cache_dir", default=None)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    for name in ("num_trials", "num_update_sequences", "num_eval_sequences"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name} must be positive")
    if args.micro_batch_size <= 0:
        parser.error("--micro_batch_size must be positive")
    if args.block_size <= 1:
        parser.error("--block_size must be greater than one")
    if not 0.0 < args.derivative_check_epsilon < 0.1:
        parser.error("--derivative_check_epsilon must be in (0, 0.1)")
    return args


def reset_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def snapshot_quantized_weights(handles) -> dict[str, torch.Tensor]:
    result = {}
    for handle in handles:
        handle.reset_noise()
        result[handle.name] = handle.quantized_weight().detach().cpu().clone()
    return result


@torch.no_grad()
def snapshot_old_scales(handles) -> dict[str, torch.Tensor]:
    result = {}
    for handle in handles:
        scale = getattr(handle.module, "weight_clip_val", None)
        if not isinstance(scale, torch.nn.Parameter):
            raise RuntimeError(f"{handle.name} has no learnable weight_clip_val")
        result[handle.name] = scale.detach().cpu().clone()
    return result


@torch.no_grad()
def snapshot_nonquantized_parameters(model, quantized_weight_ids: set[int]):
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters()
        if id(parameter) not in quantized_weight_ids
    }


@torch.no_grad()
def restore_nonquantized_parameters(model, snapshot) -> dict[str, float]:
    parameters = dict(model.named_parameters())
    mismatches = 0
    max_abs_error = 0.0
    elements = 0
    for name, value_cpu in snapshot.items():
        parameter = parameters[name]
        parameter.copy_(value_cpu.to(parameter.device, dtype=parameter.dtype))
        error = (parameter.detach().float().cpu() - value_cpu.float()).abs()
        elements += value_cpu.numel()
        mismatches += int(torch.count_nonzero(error).item())
        if error.numel():
            max_abs_error = max(max_abs_error, float(error.max().item()))
    return {
        "restored_nonquantized_elements": elements,
        "restored_nonquantized_mismatches": mismatches,
        "restored_nonquantized_max_abs_error": max_abs_error,
    }


@torch.no_grad()
def fixed_grid_quantized_after(handles, old_scales) -> dict[str, torch.Tensor]:
    """Quantize post-step latent W using the pre-step learned scale."""
    result = {}
    for handle in handles:
        scale = getattr(handle.module, "weight_clip_val")
        scale.copy_(old_scales[handle.name].to(scale.device, dtype=scale.dtype))
        handle.reset_noise()
        result[handle.name] = handle.quantized_weight().detach().cpu().clone()
    return result


def fixed_grid_jump_summary(q_before, q_after) -> tuple[dict, list[dict]]:
    total_numel = 0
    transition_count = 0
    jump_energy = 0.0
    abs_jump = 0.0
    q_before_energy = 0.0
    rows = []
    for name, before in q_before.items():
        after = q_after[name]
        delta = after.float() - before.float()
        numel = before.numel()
        changed = delta != 0
        transitions = int(torch.count_nonzero(changed).item())
        energy = float(delta.square().sum(dtype=torch.float64).item())
        absolute = float(delta.abs().sum(dtype=torch.float64).item())
        before_energy = float(before.float().square().sum(dtype=torch.float64).item())
        total_numel += numel
        transition_count += transitions
        jump_energy += energy
        abs_jump += absolute
        q_before_energy += before_energy
        rows.append(
            {
                "layer_name": name,
                "numel": numel,
                "transition_count": transitions,
                "transition_rate": transitions / max(1, numel),
                "jump_energy": energy,
                "jump_energy_per_weight": energy / max(1, numel),
                "rms_jump": math.sqrt(energy / max(1, numel)),
                "mean_abs_jump": absolute / max(1, numel),
                "q_before_energy": before_energy,
                "relative_jump_energy": energy / (before_energy + 1e-30),
            }
        )
        del delta, changed
    return (
        {
            "quantized_weight_count": total_numel,
            "transition_count": transition_count,
            "transition_rate": transition_count / max(1, total_numel),
            "jump_energy": jump_energy,
            "jump_energy_per_weight": jump_energy / max(1, total_numel),
            "rms_jump": math.sqrt(jump_energy / max(1, total_numel)),
            "mean_abs_jump": abs_jump / max(1, total_numel),
            "q_before_energy": q_before_energy,
            "relative_jump_energy": jump_energy / (q_before_energy + 1e-30),
        },
        rows,
    )


def backward_and_step(model, optimizer, batches, device, maximum_norm: float):
    optimizer.zero_grad(set_to_none=True)
    losses = []
    for cpu_batch in batches:
        batch = move_batch(cpu_batch, device)
        with autocast_context(device):
            loss = forward_loss(model, batch)
        losses.append(float(loss.detach().float().item()))
        (loss / len(batches)).backward()
        del batch, loss
    if maximum_norm > 0:
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), maximum_norm)
        raw_gradient_norm = float(norm.float().item())
        clip_coefficient = min(
            1.0, maximum_norm / (raw_gradient_norm + 1e-6)
        )
    else:
        raw_gradient_norm = math.sqrt(
            sum(
                float(parameter.grad.float().square().sum(dtype=torch.float64).item())
                for parameter in model.parameters()
                if parameter.grad is not None
            )
        )
        clip_coefficient = 1.0
    optimizer.step()
    return {
        "optimizer_batch_loss": sum(losses) / len(losses),
        "raw_gradient_norm": raw_gradient_norm,
        "gradient_clip_coefficient": clip_coefficient,
    }


@contextmanager
def interpolated_quantized_weight_path(
    handles,
    q_before_cpu,
    q_after_cpu,
    device: torch.device,
    evaluation_dtype: torch.dtype,
):
    """Override every QAT linear by q0 + lambda * (q1-q0)."""
    path_parameter = torch.tensor(
        0.0, device=device, dtype=torch.float32, requires_grad=True
    )
    restoration = []
    q0_device = {}
    delta_device = {}
    endpoint_mismatches = 0
    endpoint_max_abs_error = 0.0
    try:
        for handle in handles:
            q0 = q_before_cpu[handle.name].to(
                device=device, dtype=evaluation_dtype
            )
            q1 = q_after_cpu[handle.name].to(
                device=device, dtype=evaluation_dtype
            )
            # Keep the direction in FP32 when requested so lambda=1 reconstructs
            # the realized BF16 endpoint while the interpolation remains smooth.
            delta = q1 - q0
            reconstructed = q0 + delta
            error = (reconstructed - q1).abs()
            endpoint_mismatches += int(torch.count_nonzero(error).item())
            if error.numel():
                endpoint_max_abs_error = max(
                    endpoint_max_abs_error, float(error.max().item())
                )
            q0_device[handle.name] = q0
            delta_device[handle.name] = delta
            module = handle.module
            had_instance_override = "quantized_weight" in module.__dict__
            previous = module.__dict__.get("quantized_weight")

            def path_quantized_weight(
                dtype=None,
                apply_noise=False,
                apply_winq_noise=False,
                q0=q0,
                delta=delta,
                **_kwargs,
            ):
                del apply_noise, apply_winq_noise
                value = q0 + path_parameter * delta
                return value.to(dtype=dtype or evaluation_dtype)

            module.quantized_weight = path_quantized_weight
            restoration.append((module, had_instance_override, previous))
            del q1, reconstructed, error
        yield path_parameter, {
            "endpoint_reconstruction_mismatches": endpoint_mismatches,
            "endpoint_reconstruction_max_abs_error": endpoint_max_abs_error,
        }
    finally:
        for module, had_instance_override, previous in reversed(restoration):
            if had_instance_override:
                module.__dict__["quantized_weight"] = previous
            else:
                module.__dict__.pop("quantized_weight", None)
        q0_device.clear()
        delta_device.clear()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def evaluation_context(device: torch.device, dtype: torch.dtype):
    if device.type == "cuda" and dtype == torch.bfloat16:
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def mean_path_loss(
    model,
    batches,
    device: torch.device,
    path_parameter: torch.Tensor,
    value: float,
    evaluation_dtype: torch.dtype,
) -> float:
    with torch.no_grad():
        path_parameter.fill_(value)
    losses = []
    with torch.no_grad():
        for cpu_batch in batches:
            batch = move_batch(cpu_batch, device)
            with evaluation_context(device, evaluation_dtype):
                loss = forward_loss(model, batch)
            losses.append(float(loss.float().item()))
            del batch, loss
    return sum(losses) / len(losses)


def path_loss_and_directional_derivative(
    model,
    batches,
    device: torch.device,
    path_parameter: torch.Tensor,
    evaluation_dtype: torch.dtype,
) -> tuple[float, float]:
    losses = []
    derivatives = []
    with torch.no_grad():
        path_parameter.zero_()
    for cpu_batch in batches:
        batch = move_batch(cpu_batch, device)
        with evaluation_context(device, evaluation_dtype):
            loss = forward_loss(model, batch)
        derivative = torch.autograd.grad(
            loss, path_parameter, retain_graph=False, create_graph=False
        )[0]
        losses.append(float(loss.detach().float().item()))
        derivatives.append(float(derivative.detach().float().item()))
        del batch, loss, derivative
    return sum(losses) / len(losses), sum(derivatives) / len(derivatives)


def path_statistics(
    model,
    batches,
    device,
    path_parameter,
    evaluation_dtype,
    epsilon,
    jump,
) -> dict[str, float | None]:
    loss_before, first_order = path_loss_and_directional_derivative(
        model, batches, device, path_parameter, evaluation_dtype
    )
    loss_after = mean_path_loss(
        model, batches, device, path_parameter, 1.0, evaluation_dtype
    )
    loss_plus = mean_path_loss(
        model, batches, device, path_parameter, epsilon, evaluation_dtype
    )
    loss_minus = mean_path_loss(
        model, batches, device, path_parameter, -epsilon, evaluation_dtype
    )
    finite_difference = (loss_plus - loss_minus) / (2.0 * epsilon)
    actual_delta = loss_after - loss_before
    regret = actual_delta - first_order
    energy = float(jump["jump_energy"])
    transitions = int(jump["transition_count"])
    return {
        "loss_before": loss_before,
        "loss_after": loss_after,
        "actual_loss_change": actual_delta,
        "first_order_prediction": first_order,
        "quantized_loss_regret": regret,
        "cancellation_ratio": regret / (-first_order) if first_order < 0 else None,
        "jump_aligned_curvature": 2.0 * regret / energy if energy > 0 else None,
        "regret_per_jump_energy": regret / energy if energy > 0 else None,
        "regret_per_crossing": regret / transitions if transitions > 0 else None,
        "finite_difference_first_order": finite_difference,
        "directional_derivative_abs_error": abs(first_order - finite_difference),
        "directional_derivative_relative_error": abs(first_order - finite_difference)
        / (abs(first_order) + 1e-12),
    }


def aggregate_samples(rows: list[dict], domain: str) -> dict:
    selected = [row for row in rows if row["domain"] == domain]
    count = len(selected)
    sum_regret = sum(float(row["quantized_loss_regret"]) for row in selected)
    sum_first_order = sum(float(row["first_order_prediction"]) for row in selected)
    sum_energy = sum(float(row["jump_energy"]) for row in selected)
    sum_transitions = sum(int(row["transition_count"]) for row in selected)
    return {
        "domain": domain,
        "trials": count,
        "mean_actual_loss_change": sum(
            float(row["actual_loss_change"]) for row in selected
        )
        / count,
        "mean_first_order_prediction": sum_first_order / count,
        "mean_quantized_loss_regret": sum_regret / count,
        "positive_regret_fraction": sum(
            float(row["quantized_loss_regret"]) > 0 for row in selected
        )
        / count,
        "negative_first_order_fraction": sum(
            float(row["first_order_prediction"]) < 0 for row in selected
        )
        / count,
        "aggregate_cancellation_ratio": (
            sum_regret / (-sum_first_order) if sum_first_order < 0 else None
        ),
        "energy_weighted_jump_aligned_curvature": (
            2.0 * sum_regret / sum_energy if sum_energy > 0 else None
        ),
        "aggregate_regret_per_crossing": (
            sum_regret / sum_transitions if sum_transitions > 0 else None
        ),
        "mean_jump_energy": sum_energy / count,
        "mean_transition_rate": sum(
            float(row["transition_rate"]) for row in selected
        )
        / count,
        "maximum_directional_derivative_relative_error": max(
            float(row["directional_derivative_relative_error"])
            for row in selected
        ),
    }


def main() -> None:
    args = parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but unavailable")
    device = torch.device(args.device)
    evaluation_dtype = (
        torch.float32 if args.evaluation_dtype == "float32" else torch.bfloat16
    )
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    run_config, run_config_path = load_run_config(checkpoint)
    model_args = run_config["model_args"]
    cache_dir = args.cache_dir or run_config["training_args"].get("cache_dir")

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
    sequences_per_trial = args.num_update_sequences + args.num_eval_sequences
    raw_blocks, data_cursor = build_checkpoint_streaming_batches(
        run_config,
        tokenizer,
        checkpoint,
        args.block_size,
        args.num_trials * sequences_per_trial,
        cache_dir,
    )

    sample_rows = []
    layer_rows = []
    control_rows = []
    for trial in range(args.num_trials):
        print(f"Trial {trial + 1}/{args.num_trials}")
        offset = trial * sequences_per_trial
        update_blocks = raw_blocks[offset : offset + args.num_update_sequences]
        eval_start = offset + args.num_update_sequences
        eval_blocks = raw_blocks[eval_start : eval_start + args.num_eval_sequences]
        update_batches = collate_micro_batches(
            update_blocks, args.micro_batch_size
        )
        eval_batches = collate_micro_batches(eval_blocks, args.micro_batch_size)

        reset_seed(args.seed + trial)
        model = load_model(checkpoint, run_config, args.device, cache_dir)
        model.eval()
        handles = selected_handles(model, None)
        quantized_weight_ids = {id(handle.weight) for handle in handles}
        q_before = snapshot_quantized_weights(handles)
        old_scales = snapshot_old_scales(handles)
        nonquantized_before = snapshot_nonquantized_parameters(
            model, quantized_weight_ids
        )
        optimizer, trainer, training_args = restore_checkpoint_optimizer(
            model, checkpoint
        )
        maximum_norm = float(getattr(training_args, "max_grad_norm", 0.0))
        optimizer_metrics = backward_and_step(
            model, optimizer, update_batches, device, maximum_norm
        )
        q_after = fixed_grid_quantized_after(handles, old_scales)
        jump, jump_layers = fixed_grid_jump_summary(q_before, q_after)
        restore_control = restore_nonquantized_parameters(
            model, nonquantized_before
        )
        model.zero_grad(set_to_none=True)
        trainer.optimizer = None
        del optimizer, trainer, training_args, old_scales, nonquantized_before
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        model.to(dtype=evaluation_dtype)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        model.eval()
        handles = selected_handles(model, None)
        with interpolated_quantized_weight_path(
            handles,
            q_before,
            q_after,
            device,
            evaluation_dtype,
        ) as (path_parameter, endpoint_control):
            train_stats = path_statistics(
                model,
                update_batches,
                device,
                path_parameter,
                evaluation_dtype,
                args.derivative_check_epsilon,
                jump,
            )
            eval_stats = path_statistics(
                model,
                eval_batches,
                device,
                path_parameter,
                evaluation_dtype,
                args.derivative_check_epsilon,
                jump,
            )

        common = {
            "checkpoint": str(checkpoint),
            "experiment": checkpoint.parent.name,
            "checkpoint_step": checkpoint_step(checkpoint),
            "w_bits": int(model_args["w_bits"]),
            "weight_quantizer": getattr(handles[0].module, "weight_quantizer", None),
            "trial": trial,
            **optimizer_metrics,
            **jump,
        }
        sample_rows.append({**common, "domain": "train", **train_stats})
        sample_rows.append({**common, "domain": "evaluation", **eval_stats})
        for layer in jump_layers:
            layer_rows.append(
                {
                    "checkpoint": str(checkpoint),
                    "experiment": checkpoint.parent.name,
                    "checkpoint_step": checkpoint_step(checkpoint),
                    "w_bits": int(model_args["w_bits"]),
                    "trial": trial,
                    **layer,
                }
            )
        control_rows.append(
            {
                "trial": trial,
                **restore_control,
                **endpoint_control,
            }
        )
        del handles, q_before, q_after, model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    aggregate = {
        domain: aggregate_samples(sample_rows, domain)
        for domain in ("train", "evaluation")
    }
    result = {
        "analysis_version": 1,
        "checkpoint": str(checkpoint),
        "experiment": checkpoint.parent.name,
        "checkpoint_step": checkpoint_step(checkpoint),
        "run_config": str(run_config_path),
        "w_bits": int(model_args["w_bits"]),
        "weight_quantizer": sample_rows[0]["weight_quantizer"],
        "definition": {
            "fixed_grid_update": "Q_alpha_old(W_after_BF16) - Q_alpha_old(W_before)",
            "background_parameters": "all non-quantized parameters frozen at pre-step values",
            "first_order": "d/dlambda L(q_before + lambda*dq) at lambda=0",
            "regret": "actual_loss_change - first_order_prediction",
            "continuous_path_note": (
                "Intermediate q(lambda) values need not lie on the discrete "
                "codebook; they define the continuous Taylor path between the "
                "two realized quantized endpoints."
            ),
            "interpretation": (
                "Positive regret is a positive finite-jump curvature correction "
                "relative to local linearization; it does not imply that total "
                "loss change is positive."
            ),
        },
        "device": args.device,
        "training_model_dtype": "torch.bfloat16",
        "evaluation_dtype": args.evaluation_dtype,
        "num_trials": args.num_trials,
        "num_update_sequences": args.num_update_sequences,
        "num_eval_sequences": args.num_eval_sequences,
        "micro_batch_size": args.micro_batch_size,
        "block_size": args.block_size,
        "derivative_check_epsilon": args.derivative_check_epsilon,
        "data_cursor": data_cursor,
        "aggregate": aggregate,
        "implementation_controls": {
            "all_controls_pass": (
                all(
                    row["restored_nonquantized_mismatches"] == 0
                    for row in control_rows
                )
                and all(
                    row["endpoint_reconstruction_mismatches"] == 0
                    for row in control_rows
                )
            ),
            "all_nonquantized_parameters_restored": all(
                row["restored_nonquantized_mismatches"] == 0
                for row in control_rows
            ),
            "all_lambda_one_endpoints_reconstructed": all(
                row["endpoint_reconstruction_mismatches"] == 0
                for row in control_rows
            ),
            "maximum_nonquantized_restore_error": max(
                row["restored_nonquantized_max_abs_error"]
                for row in control_rows
            ),
            "maximum_endpoint_reconstruction_error": max(
                row["endpoint_reconstruction_max_abs_error"]
                for row in control_rows
            ),
            "trial_controls": control_rows,
        },
        "samples": sample_rows,
        "artifacts": {
            "sample_csv": str(output_dir / "quantized_loss_regret_samples.csv"),
            "layer_jump_csv": str(output_dir / "fixed_grid_jump_layers.csv"),
        },
    }
    write_csv(output_dir / "quantized_loss_regret_samples.csv", sample_rows)
    write_csv(output_dir / "fixed_grid_jump_layers.csv", layer_rows)
    with (output_dir / "quantized_loss_regret.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print(json.dumps({"aggregate": aggregate, "controls": result["implementation_controls"]}, indent=2))


if __name__ == "__main__":
    main()
