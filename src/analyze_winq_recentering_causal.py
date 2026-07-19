"""Paired causal probe of WinQ re-centering, boundary crossing, and loss.

The main intervention keeps the source checkpoint, diagnostic tokens, and
effective optimizer update fixed.  For each re-centering coefficient ``r`` it
constructs

    W_r = r W + (1-r) Q(W)

and then applies the *same update measured in the untreated branch*.  Because
WinQ should leave Q(W) unchanged at intervention time, differences after that
fixed update isolate the effect of latent placement relative to quantization
boundaries.  A separate native WinQ one-step branch is reported as an external-
validity check, but is not used for the mediation claim because re-centering can
also change the clipped-STE gradient.

The source checkpoint is never modified.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
from typing import Optional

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
    mean_fixed_loss,
    move_batch,
    restore_checkpoint_optimizer,
    selected_handles,
    snapshot_trainable_parameters,
    write_csv,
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


BOUNDARY_THRESHOLDS = (0.001, 0.01, 0.05, 0.1)


def parse_float_list(value: str) -> list[float]:
    result = [float(item.strip()) for item in value.split(",") if item.strip()]
    if not result:
        raise argparse.ArgumentTypeError("expected a nonempty comma-separated list")
    if any(item < 0.0 or item > 1.0 for item in result):
        raise argparse.ArgumentTypeError("all re-centering alphas must be in [0, 1]")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply a fixed source update after WinQ re-centering doses."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--recenter_alphas", type=parse_float_list, default="1,0.8,0.6,0.4,0.2")
    parser.add_argument(
        "--native_alphas",
        type=parse_float_list,
        default="0.4",
        help="Additional alphas receiving their own native gradient/AdamW step.",
    )
    parser.add_argument("--num_update_sequences", type=int, default=8)
    parser.add_argument("--num_eval_sequences", type=int, default=8)
    parser.add_argument("--micro_batch_size", type=int, default=1)
    parser.add_argument("--block_size", type=int, default=128)
    parser.add_argument("--samples_per_layer", type=int, default=65536)
    parser.add_argument("--include_regex", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cache_dir", default=None)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--control_tolerance", type=float, default=1e-6)
    parser.add_argument("--target_alpha", type=float, default=0.4)
    args = parser.parse_args()
    if args.num_update_sequences <= 0 or args.num_eval_sequences <= 0:
        parser.error("update/evaluation sequence counts must be positive")
    if args.micro_batch_size <= 0:
        parser.error("--micro_batch_size must be positive")
    if args.block_size <= 1:
        parser.error("--block_size must be greater than one")
    if args.samples_per_layer < 0:
        parser.error("--samples_per_layer must be non-negative")
    if args.control_tolerance < 0:
        parser.error("--control_tolerance must be non-negative")
    if not 0.0 <= args.target_alpha <= 1.0:
        parser.error("--target_alpha must be in [0, 1]")
    if 1.0 not in args.recenter_alphas:
        parser.error("--recenter_alphas must contain 1.0 as the untreated control")
    if not any(abs(value - args.target_alpha) < 1e-12 for value in args.recenter_alphas):
        parser.error("--recenter_alphas must contain --target_alpha")
    return args


def reset_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_tracker(model, args) -> QWeightJumpTracker:
    return QWeightJumpTracker(
        model,
        samples_per_layer=args.samples_per_layer,
        include_regex=args.include_regex,
        log_by_layer=False,
        output_file="/dev/null",
    )


@torch.no_grad()
def apply_recentering(handles, alpha: float) -> dict[str, float]:
    """Apply the exact WinQ interpolation while checking full-Q invariance."""
    total = 0
    mismatches = 0
    max_abs_q_difference = 0.0
    latent_delta_sq = 0.0
    for handle in handles:
        handle.reset_noise()
        q_before = handle.quantized_weight().detach()
        before = handle.weight.detach().float()
        handle.weight.mul_(alpha).add_(q_before, alpha=1.0 - alpha)
        handle.reset_noise()
        q_after = handle.quantized_weight().detach()
        difference = (q_after.float() - q_before.float()).abs()
        total += q_before.numel()
        mismatches += int(torch.count_nonzero(difference).item())
        if difference.numel():
            max_abs_q_difference = max(
                max_abs_q_difference, float(difference.max().item())
            )
        latent_delta_sq += float(
            (handle.weight.detach().float() - before).square().sum(dtype=torch.float64).item()
        )
        del q_before, q_after, before, difference
    return {
        "quantized_weights": total,
        "q_mismatch_count": mismatches,
        "q_mismatch_rate": mismatches / max(1, total),
        "q_max_abs_difference": max_abs_q_difference,
        "recentering_latent_l2": math.sqrt(max(0.0, latent_delta_sq)),
    }


def boundary_summary(snapshots) -> tuple[dict[str, float], list[dict]]:
    raw = {
        "represented_weights": 0.0,
        "sampled_weights": 0,
        "boundary_ratio_sum": 0.0,
    }
    for threshold in BOUNDARY_THRESHOLDS:
        raw[f"near_{threshold:g}"] = 0.0
    layer_rows = []
    for name, snapshot in snapshots.items():
        expansion = snapshot.represented_numel / max(1, snapshot.weight.numel())
        ratio = snapshot.boundary_distance / (snapshot.quantization_step + 1e-12)
        row = {
            "layer_name": name,
            "represented_weights": snapshot.represented_numel,
            "sampled_weights": snapshot.weight.numel(),
            "mean_boundary_over_qstep": float(ratio.mean().item()),
        }
        raw["represented_weights"] += snapshot.represented_numel
        raw["sampled_weights"] += snapshot.weight.numel()
        raw["boundary_ratio_sum"] += float(ratio.sum().item()) * expansion
        for threshold in BOUNDARY_THRESHOLDS:
            count = int(torch.count_nonzero(ratio <= threshold).item())
            raw[f"near_{threshold:g}"] += count * expansion
            row[f"fraction_boundary_le_{threshold:g}_qstep"] = count / max(
                1, ratio.numel()
            )
        layer_rows.append(row)
    represented = max(1.0, raw["represented_weights"])
    result = {
        "represented_weights": int(raw["represented_weights"]),
        "sampled_weights": int(raw["sampled_weights"]),
        "mean_boundary_over_qstep": raw["boundary_ratio_sum"] / represented,
    }
    for threshold in BOUNDARY_THRESHOLDS:
        result[f"fraction_boundary_le_{threshold:g}_qstep"] = (
            raw[f"near_{threshold:g}"] / represented
        )
    return result, layer_rows


def transition_summary(before, after) -> tuple[dict, list[dict]]:
    total = _empty_raw()
    rows = []
    for name, now in after.items():
        old = before[name]
        raw, _ = _compare_layer(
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


def backward_and_clip(model, batches, device, maximum_norm: float) -> dict[str, float]:
    model.zero_grad(set_to_none=True)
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
        raw_norm = float(norm.float().item())
        coefficient = min(1.0, maximum_norm / (raw_norm + 1e-6))
    else:
        raw_norm = math.sqrt(
            sum(
                float(parameter.grad.float().square().sum(dtype=torch.float64).item())
                for parameter in model.parameters()
                if parameter.grad is not None
            )
        )
        coefficient = 1.0
    return {
        "loss_before": sum(losses) / len(losses),
        "raw_gradient_norm": raw_norm,
        "gradient_clip_coefficient": coefficient,
    }


def capture_source_update(model, before_cpu, quantized_parameter_names):
    """Store a fixed effective source update without retaining another model."""
    update = {}
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name not in before_cpu:
                continue
            after = parameter.detach().cpu()
            if name in quantized_parameter_names:
                update[name] = (
                    "delta_fp32",
                    after.float() - before_cpu[name].float(),
                )
            else:
                # Non-latent parameters are set to the exact source post-step
                # value, which is equivalent to applying their source update.
                update[name] = ("target", after.clone())
    return update


@torch.no_grad()
def apply_source_update(model, update) -> None:
    parameters = dict(model.named_parameters())
    for name, (kind, tensor_cpu) in update.items():
        parameter = parameters[name]
        if kind == "delta_fp32":
            target = parameter.detach().float() + tensor_cpu.to(
                parameter.device, non_blocking=False
            )
            parameter.copy_(target.to(dtype=parameter.dtype))
            del target
        else:
            parameter.copy_(tensor_cpu.to(parameter.device, dtype=parameter.dtype))


def unload(model=None, optimizer=None, trainer=None) -> None:
    if model is not None:
        model.zero_grad(set_to_none=True)
    del model, optimizer, trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def pearson(rows: list[dict], x_key: str, y_key: str) -> Optional[float]:
    pairs = [
        (float(row[x_key]), float(row[y_key]))
        for row in rows
        if row.get(x_key) is not None and row.get(y_key) is not None
    ]
    if len(pairs) < 2:
        return None
    xs, ys = zip(*pairs)
    x_mean, y_mean = sum(xs) / len(xs), sum(ys) / len(ys)
    numerator = sum((x - x_mean) * (y - y_mean) for x, y in pairs)
    denominator = math.sqrt(
        sum((x - x_mean) ** 2 for x in xs) * sum((y - y_mean) ** 2 for y in ys)
    )
    return numerator / denominator if denominator > 0 else None


def main() -> None:
    args = parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device(args.device)
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    run_config, run_config_path = load_run_config(checkpoint)
    model_args = run_config["model_args"]
    cache_dir = args.cache_dir or run_config["training_args"].get("cache_dir")

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args["input_model_name_or_path"],
        cache_dir=cache_dir,
        model_max_length=int(run_config["training_args"].get("model_max_length", args.block_size)),
        padding_side="right",
        add_bos_token=bool(model_args.get("add_bos_token", False)),
        add_eos_token=bool(model_args.get("add_eos_token", False)),
    )
    total_sequences = args.num_update_sequences + args.num_eval_sequences
    raw_blocks, data_cursor = build_checkpoint_streaming_batches(
        run_config, tokenizer, checkpoint, args.block_size, total_sequences, cache_dir
    )
    update_batches = collate_micro_batches(
        raw_blocks[: args.num_update_sequences], args.micro_batch_size
    )
    eval_batches = collate_micro_batches(
        raw_blocks[args.num_update_sequences :], args.micro_batch_size
    )

    # First obtain the untreated checkpoint's exact effective AdamW update.
    reset_seed(args.seed)
    source_model = load_model(checkpoint, run_config, args.device, cache_dir)
    source_handles = selected_handles(source_model, args.include_regex)
    quantized_parameter_names = {f"{handle.name}.weight" for handle in source_handles}
    source_tracker = make_tracker(source_model, args)
    source_before_snapshot = source_tracker._snapshot()
    source_boundary, _ = boundary_summary(source_before_snapshot)
    source_optimizer, source_trainer, training_args = restore_checkpoint_optimizer(
        source_model, checkpoint
    )
    maximum_norm = float(getattr(training_args, "max_grad_norm", 0.0))
    source_eval_loss_before, _ = mean_fixed_loss(source_model, eval_batches, device)
    source_grad = backward_and_clip(
        source_model, update_batches, device, maximum_norm
    )
    source_parameters_before = snapshot_trainable_parameters(source_model)
    source_optimizer.step()
    source_update = capture_source_update(
        source_model, source_parameters_before, quantized_parameter_names
    )
    del source_parameters_before
    source_after_snapshot = source_tracker._snapshot()
    source_jump, _ = transition_summary(source_before_snapshot, source_after_snapshot)
    source_loss_after, _ = mean_fixed_loss(source_model, eval_batches, device)
    native_rows = [
        {
            "branch": "native_optimizer_step",
            "recenter_alpha": 1.0,
            "recenter_strength": 0.0,
            "q_mismatch_count": 0,
            "q_mismatch_rate": 0.0,
            "q_max_abs_difference": 0.0,
            "recentering_latent_l2": 0.0,
            **source_boundary,
            "update_batch_loss_before": source_grad["loss_before"],
            "eval_loss_before": source_eval_loss_before,
            "raw_gradient_norm": source_grad["raw_gradient_norm"],
            "gradient_clip_coefficient": source_grad["gradient_clip_coefficient"],
            "loss_after": source_loss_after,
            "loss_delta": source_loss_after - source_eval_loss_before,
            **{f"jump_{key}": value for key, value in source_jump.items()},
        }
    ]
    del source_before_snapshot, source_after_snapshot, source_tracker, source_handles
    del source_model, source_optimizer, source_trainer
    unload()

    dose_rows = []
    dose_layer_rows = []
    for alpha in args.recenter_alphas:
        print(f"Fixed-update branch: re-center alpha={alpha:g}")
        reset_seed(args.seed)
        model = load_model(checkpoint, run_config, args.device, cache_dir)
        handles = selected_handles(model, args.include_regex)
        q_invariance = apply_recentering(handles, alpha)
        tracker = make_tracker(model, args)
        before_snapshot = tracker._snapshot()
        boundary, boundary_layers = boundary_summary(before_snapshot)
        loss_before, _ = mean_fixed_loss(model, eval_batches, device)
        apply_source_update(model, source_update)
        after_snapshot = tracker._snapshot()
        jump, jump_layers = transition_summary(before_snapshot, after_snapshot)
        loss_after, _ = mean_fixed_loss(model, eval_batches, device)
        row = {
            "branch": "fixed_source_update",
            "recenter_alpha": alpha,
            "recenter_strength": 1.0 - alpha,
            **q_invariance,
            **boundary,
            "loss_before": loss_before,
            "loss_after": loss_after,
            "loss_delta": loss_after - loss_before,
            **{f"jump_{key}": value for key, value in jump.items()},
        }
        dose_rows.append(row)
        jump_by_layer = {item["layer_name"]: item for item in jump_layers}
        for boundary_row in boundary_layers:
            layer_name = boundary_row["layer_name"]
            dose_layer_rows.append(
                {
                    "recenter_alpha": alpha,
                    "recenter_strength": 1.0 - alpha,
                    **boundary_row,
                    **{
                        f"jump_{key}": value
                        for key, value in jump_by_layer[layer_name].items()
                        if key != "layer_name"
                    },
                }
            )
        del before_snapshot, after_snapshot, tracker, handles, model
        unload()

    # Native WinQ steps answer whether the actual algorithm behaves similarly;
    # they are deliberately kept separate from the fixed-update causal probe.
    for alpha in args.native_alphas:
        if alpha == 1.0:
            continue
        print(f"Native optimizer branch: re-center alpha={alpha:g}")
        reset_seed(args.seed)
        model = load_model(checkpoint, run_config, args.device, cache_dir)
        handles = selected_handles(model, args.include_regex)
        q_invariance = apply_recentering(handles, alpha)
        tracker = make_tracker(model, args)
        before_snapshot = tracker._snapshot()
        boundary, _ = boundary_summary(before_snapshot)
        optimizer, trainer, _ = restore_checkpoint_optimizer(model, checkpoint)
        eval_loss_before, _ = mean_fixed_loss(model, eval_batches, device)
        grad = backward_and_clip(model, update_batches, device, maximum_norm)
        optimizer.step()
        after_snapshot = tracker._snapshot()
        jump, _ = transition_summary(before_snapshot, after_snapshot)
        loss_after, _ = mean_fixed_loss(model, eval_batches, device)
        native_rows.append(
            {
                "branch": "native_optimizer_step",
                "recenter_alpha": alpha,
                "recenter_strength": 1.0 - alpha,
                **q_invariance,
                **boundary,
                "update_batch_loss_before": grad["loss_before"],
                "eval_loss_before": eval_loss_before,
                "raw_gradient_norm": grad["raw_gradient_norm"],
                "gradient_clip_coefficient": grad["gradient_clip_coefficient"],
                "loss_after": loss_after,
                "loss_delta": loss_after - eval_loss_before,
                **{f"jump_{key}": value for key, value in jump.items()},
            }
        )
        del before_snapshot, after_snapshot, tracker, handles
        del model, optimizer, trainer
        unload()

    control = next(row for row in dose_rows if row["recenter_alpha"] == 1.0)
    target_alpha = args.target_alpha
    treatment = next(row for row in dose_rows if row["recenter_alpha"] == target_alpha)
    ordered = sorted(dose_rows, key=lambda row: row["recenter_strength"])
    crossing_monotone = all(
        right["jump_transition_rate"] <= left["jump_transition_rate"] + 1e-15
        for left, right in zip(ordered, ordered[1:])
    )
    baseline_losses = [row["loss_before"] for row in dose_rows]
    baseline_loss_spread = max(baseline_losses) - min(baseline_losses)
    untreated_reproduction_error = abs(control["loss_after"] - source_loss_after)
    implementation_controls_pass = (
        all(row["q_mismatch_count"] == 0 for row in dose_rows)
        and baseline_loss_spread <= args.control_tolerance
        and untreated_reproduction_error <= args.control_tolerance
    )
    summary = {
        "analysis_version": 1,
        "checkpoint": str(checkpoint),
        "checkpoint_step": checkpoint_step(checkpoint),
        "run_config": str(run_config_path),
        "w_bits": int(model_args["w_bits"]),
        "fixed_update_estimand": (
            "Effect of latent re-centering on Q crossing and disjoint fixed-"
            "evaluation loss after injecting the untreated branch's parameter "
            "update."
        ),
        "native_step_warning": (
            "Native WinQ can also change clipped-STE gradients; native rows are "
            "external-validity checks, not pure crossing mediation estimates."
        ),
        "data_cursor": data_cursor,
        "num_update_sequences": args.num_update_sequences,
        "num_eval_sequences": args.num_eval_sequences,
        "block_size": args.block_size,
        "micro_batch_size": args.micro_batch_size,
        "samples_per_layer": args.samples_per_layer,
        "control_tolerance": args.control_tolerance,
        "recenter_alphas": args.recenter_alphas,
        "native_alphas": args.native_alphas,
        "implementation_controls": {
            "all_doses_preserve_full_q": all(row["q_mismatch_count"] == 0 for row in dose_rows),
            "maximum_baseline_loss_spread": baseline_loss_spread,
            "untreated_fixed_update_reproduces_native_post_loss_abs_error": untreated_reproduction_error,
            "all_controls_pass": implementation_controls_pass,
        },
        "winq_alpha_comparison": {
            "treatment_alpha": target_alpha,
            "crossing_rate_control": control["jump_transition_rate"],
            "crossing_rate_treatment": treatment["jump_transition_rate"],
            "crossing_rate_difference": treatment["jump_transition_rate"] - control["jump_transition_rate"],
            "post_loss_control": control["loss_after"],
            "post_loss_treatment": treatment["loss_after"],
            "post_loss_difference": treatment["loss_after"] - control["loss_after"],
        },
        "dose_response": {
            "crossing_rate_nonincreasing_with_recentering": crossing_monotone,
            "pearson_crossing_rate_vs_post_loss": pearson(
                dose_rows, "jump_transition_rate", "loss_after"
            ),
            "pearson_boundary_proximity_vs_crossing_rate": pearson(
                dose_rows, "fraction_boundary_le_0.01_qstep", "jump_transition_rate"
            ),
        },
        "supports_fixed_update_crossing_loss_path_for_alpha_0p4": (
            implementation_controls_pass
            and treatment["jump_transition_rate"] < control["jump_transition_rate"]
            and treatment["loss_after"] < control["loss_after"]
        ),
        "artifacts": {
            "fixed_update_dose_csv": str(output_dir / "fixed_update_dose.csv"),
            "fixed_update_layer_csv": str(output_dir / "fixed_update_layer_dose.csv"),
            "native_step_csv": str(output_dir / "native_step_comparison.csv"),
        },
    }
    write_csv(output_dir / "fixed_update_dose.csv", dose_rows)
    write_csv(output_dir / "fixed_update_layer_dose.csv", dose_layer_rows)
    write_csv(output_dir / "native_step_comparison.csv", native_rows)
    with (output_dir / "winq_recentering_causal_summary.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
