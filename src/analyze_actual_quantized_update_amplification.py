"""Measure actual one-step latent-to-quantized update amplification in QAT.

For one checkpoint and one reconstructed AdamW update, this program constructs
four quantized endpoints on the same sampled weights:

    Q00 = Q_{alpha_old}(W_old)
    Q10 = Q_{alpha_old}(W_next)
    Q01 = Q_{alpha_next}(W_old)
    Q11 = Q_{alpha_next}(W_next)

Q11-Q00 is the actual quantized-weight displacement associated with the joint
W/alpha update.  Q10 and Q01 are counterfactual controls, not substitutes for
the actual endpoint.

The program also uses Q = alpha*r(code) to decompose the actual displacement:

    Q11 - Q00
      = alpha_old * (r(code11)-r(code00))
      + r(code11) * (alpha_next-alpha_old).

The first term is the reconstruction change associated with the actual code
transition; the second is the scale change at the final code.  Their squared
energies are not additive, so the signed cross term is reported explicitly.

Checkpoint parameters and optimizer state are never mutated or written.
"""

from __future__ import annotations

import argparse
import copy
import csv
import gc
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import torch
import transformers

from analyze_checkpoint_surrogate_hessian_spectrum import (
    build_checkpoint_streaming_batches,
)
from analyze_minibatch_quantized_jump_coherence import (
    backward_diagnostic_minibatch,
    make_layer_samples,
    optimizer_groups_by_parameter,
    restore_checkpoint_alpha_dtypes,
    sampled_adamw_delta,
)
from analyze_one_step_qat_optimization_fidelity import (
    checkpoint_step,
    collate_micro_batches,
    restore_checkpoint_optimizer,
    selected_handles,
)
from analyze_winq_gradient_contribution import load_model, load_run_config
from large_qat.jump_tracking import _sampled_quantizer_state


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Measure Q_alpha_next(W_next)-Q_alpha_old(W_old), its amplification "
            "relative to the latent update, and paired W/alpha controls."
        )
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num_minibatches", type=int, default=4)
    parser.add_argument("--sequences_per_minibatch", type=int, default=8)
    parser.add_argument("--micro_batch_size", type=int, default=1)
    parser.add_argument("--block_size", type=int, default=128)
    parser.add_argument("--samples_per_layer", type=int, default=65536)
    parser.add_argument(
        "--step_scales",
        default="1,0.5,0.25,0.125,0.0625",
        help=(
            "Positive multipliers c applied jointly to the reconstructed "
            "AdamW deltas (c*dW,c*dalpha). Must contain 1."
        ),
    )
    parser.add_argument("--include_regex", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cache_dir", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--qat_baseline_override",
        choices=("native", "ste", "aqg"),
        default="native",
        help=(
            "Backward rule used for the reconstructed step. 'native' uses the "
            "checkpoint run configuration. STE/AQG overrides only the backward "
            "rule while retaining checkpoint weights and AdamW state."
        ),
    )
    args = parser.parse_args()

    if args.num_minibatches <= 0:
        parser.error("--num_minibatches must be positive")
    if args.sequences_per_minibatch <= 0:
        parser.error("--sequences_per_minibatch must be positive")
    if args.micro_batch_size <= 0:
        parser.error("--micro_batch_size must be positive")
    if args.sequences_per_minibatch % args.micro_batch_size != 0:
        parser.error(
            "--sequences_per_minibatch must be divisible by --micro_batch_size"
        )
    if args.block_size <= 1:
        parser.error("--block_size must be greater than one")
    if args.samples_per_layer <= 0:
        parser.error("--samples_per_layer must be positive")
    try:
        scales = [float(value) for value in args.step_scales.split(",")]
    except ValueError as error:
        parser.error(f"Invalid --step_scales: {error}")
    if not scales or any(value <= 0 or not math.isfinite(value) for value in scales):
        parser.error("--step_scales must contain finite positive values")
    if len(set(scales)) != len(scales):
        parser.error("--step_scales must not contain duplicates")
    if 1.0 not in scales:
        parser.error("--step_scales must contain 1")
    args.step_scales = scales
    return args


def diagnostic_batches_sha256(diagnostic_batches) -> str:
    """Fingerprint the exact token tensors used by all diagnostic minibatches."""

    digest = hashlib.sha256()
    for minibatch_index, micro_batches in enumerate(diagnostic_batches):
        digest.update(f"minibatch={minibatch_index}\n".encode())
        for microbatch_index, batch in enumerate(micro_batches):
            digest.update(f"microbatch={microbatch_index}\n".encode())
            for key in sorted(batch):
                tensor = batch[key].detach().cpu().contiguous()
                digest.update(key.encode())
                digest.update(str(tuple(tensor.shape)).encode())
                digest.update(str(tensor.dtype).encode())
                digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def empty_raw() -> dict[str, float]:
    return {
        "represented_weights": 0.0,
        "sampled_weights": 0.0,
        "represented_alpha_parameters": 0.0,
        "proposed_weight_update_sq": 0.0,
        "effective_weight_update_sq": 0.0,
        "proposed_weight_update_abs": 0.0,
        "effective_weight_update_abs": 0.0,
        "proposed_alpha_update_sq": 0.0,
        "effective_alpha_update_sq": 0.0,
        "proposed_alpha_update_abs": 0.0,
        "effective_alpha_update_abs": 0.0,
        "actual_quantized_update_sq": 0.0,
        "actual_quantized_update_abs": 0.0,
        "fixed_alpha_quantized_update_sq": 0.0,
        "alpha_only_quantized_update_sq": 0.0,
        "actual_update_sq_on_code_transition": 0.0,
        "actual_update_sq_without_code_transition": 0.0,
        "code_component_sq": 0.0,
        "scale_component_sq": 0.0,
        "code_scale_twice_dot": 0.0,
        "decomposition_residual_sq": 0.0,
        "decomposition_residual_max_abs": 0.0,
        "actual_code_transitions": 0.0,
        "fixed_alpha_code_transitions": 0.0,
        "alpha_only_code_transitions": 0.0,
        "actual_and_fixed_code_transitions": 0.0,
        "actual_only_vs_fixed_code_transitions": 0.0,
        "fixed_only_vs_actual_code_transitions": 0.0,
        "actual_quantized_nonzero_updates": 0.0,
        "fixed_alpha_quantized_nonzero_updates": 0.0,
        "alpha_only_quantized_nonzero_updates": 0.0,
        "q_before_sq": 0.0,
    }


def add_raw(target: dict[str, float], source: dict[str, float]) -> None:
    for key, value in source.items():
        if key == "decomposition_residual_max_abs":
            target[key] = max(target[key], value)
        else:
            target[key] += value


def safe_ratio(numerator: float, denominator: float):
    return numerator / denominator if denominator > 0 else None


def safe_sqrt(value: float):
    return math.sqrt(max(0.0, value))


def finalize_raw(raw: dict[str, float], num_observations: int = 1) -> dict:
    represented = raw["represented_weights"]
    alpha_count = raw["represented_alpha_parameters"]
    observations = max(1, int(num_observations))
    if represented <= 0:
        raise RuntimeError("Cannot finalize an empty update accumulator")

    proposed_w_energy = raw["proposed_weight_update_sq"] / represented
    effective_w_energy = raw["effective_weight_update_sq"] / represented
    actual_q_energy = raw["actual_quantized_update_sq"] / represented
    fixed_q_energy = raw["fixed_alpha_quantized_update_sq"] / represented
    alpha_only_q_energy = raw["alpha_only_quantized_update_sq"] / represented
    code_energy = raw["code_component_sq"] / represented
    scale_energy = raw["scale_component_sq"] / represented
    interaction_energy = raw["code_scale_twice_dot"] / represented
    residual_energy = raw["decomposition_residual_sq"] / represented
    transition_energy = raw["actual_update_sq_on_code_transition"] / represented
    no_transition_energy = (
        raw["actual_update_sq_without_code_transition"] / represented
    )

    result = {
        "num_observations": observations,
        "represented_weights": int(round(represented / observations)),
        "sampled_weights": int(round(raw["sampled_weights"] / observations)),
        "represented_alpha_parameters": int(round(alpha_count / observations)),
        "proposed_weight_update_energy": proposed_w_energy,
        "effective_weight_update_energy": effective_w_energy,
        "proposed_weight_update_rms": safe_sqrt(proposed_w_energy),
        "effective_weight_update_rms": safe_sqrt(effective_w_energy),
        "proposed_weight_update_mean_abs": raw["proposed_weight_update_abs"]
        / represented,
        "effective_weight_update_mean_abs": raw["effective_weight_update_abs"]
        / represented,
        "proposed_alpha_update_energy_per_parameter": (
            raw["proposed_alpha_update_sq"] / alpha_count
            if alpha_count > 0
            else None
        ),
        "effective_alpha_update_energy_per_parameter": (
            raw["effective_alpha_update_sq"] / alpha_count
            if alpha_count > 0
            else None
        ),
        "proposed_alpha_update_rms_per_parameter": (
            safe_sqrt(raw["proposed_alpha_update_sq"] / alpha_count)
            if alpha_count > 0
            else None
        ),
        "effective_alpha_update_rms_per_parameter": (
            safe_sqrt(raw["effective_alpha_update_sq"] / alpha_count)
            if alpha_count > 0
            else None
        ),
        "proposed_alpha_update_mean_abs_per_parameter": (
            raw["proposed_alpha_update_abs"] / alpha_count
            if alpha_count > 0
            else None
        ),
        "effective_alpha_update_mean_abs_per_parameter": (
            raw["effective_alpha_update_abs"] / alpha_count
            if alpha_count > 0
            else None
        ),
        "actual_code_transition_rate": raw["actual_code_transitions"]
        / represented,
        "fixed_alpha_code_transition_rate": raw[
            "fixed_alpha_code_transitions"
        ]
        / represented,
        "alpha_only_code_transition_rate": raw["alpha_only_code_transitions"]
        / represented,
        "actual_and_fixed_code_transition_rate": raw[
            "actual_and_fixed_code_transitions"
        ]
        / represented,
        "actual_only_vs_fixed_code_transition_rate": raw[
            "actual_only_vs_fixed_code_transitions"
        ]
        / represented,
        "fixed_only_vs_actual_code_transition_rate": raw[
            "fixed_only_vs_actual_code_transitions"
        ]
        / represented,
        "fixed_over_actual_code_transition_rate": safe_ratio(
            raw["fixed_alpha_code_transitions"], raw["actual_code_transitions"]
        ),
        "alpha_only_over_actual_code_transition_rate": safe_ratio(
            raw["alpha_only_code_transitions"], raw["actual_code_transitions"]
        ),
        "actual_quantized_nonzero_update_rate": raw[
            "actual_quantized_nonzero_updates"
        ]
        / represented,
        "fixed_alpha_quantized_nonzero_update_rate": raw[
            "fixed_alpha_quantized_nonzero_updates"
        ]
        / represented,
        "alpha_only_quantized_nonzero_update_rate": raw[
            "alpha_only_quantized_nonzero_updates"
        ]
        / represented,
        "actual_quantized_update_energy": actual_q_energy,
        "fixed_alpha_quantized_update_energy": fixed_q_energy,
        "alpha_only_quantized_update_energy": alpha_only_q_energy,
        "actual_quantized_update_rms": safe_sqrt(actual_q_energy),
        "fixed_alpha_quantized_update_rms": safe_sqrt(fixed_q_energy),
        "alpha_only_quantized_update_rms": safe_sqrt(alpha_only_q_energy),
        "actual_quantized_update_mean_abs": raw[
            "actual_quantized_update_abs"
        ]
        / represented,
        "actual_to_proposed_weight_energy_gain": safe_ratio(
            actual_q_energy, proposed_w_energy
        ),
        "actual_to_effective_weight_energy_gain": safe_ratio(
            actual_q_energy, effective_w_energy
        ),
        "actual_to_proposed_weight_rms_gain": (
            safe_sqrt(actual_q_energy / proposed_w_energy)
            if proposed_w_energy > 0
            else None
        ),
        "actual_to_effective_weight_rms_gain": (
            safe_sqrt(actual_q_energy / effective_w_energy)
            if effective_w_energy > 0
            else None
        ),
        "fixed_over_actual_quantized_update_energy": safe_ratio(
            fixed_q_energy, actual_q_energy
        ),
        "alpha_only_over_actual_quantized_update_energy": safe_ratio(
            alpha_only_q_energy, actual_q_energy
        ),
        "actual_update_energy_on_code_transition": transition_energy,
        "actual_update_energy_without_code_transition": no_transition_energy,
        "fraction_actual_update_energy_on_code_transition": safe_ratio(
            transition_energy, actual_q_energy
        ),
        "code_component_energy": code_energy,
        "scale_component_energy": scale_energy,
        "code_scale_interaction_energy": interaction_energy,
        "decomposed_energy_sum": code_energy
        + scale_energy
        + interaction_energy,
        "actual_minus_decomposed_energy": actual_q_energy
        - code_energy
        - scale_energy
        - interaction_energy,
        "decomposition_residual_energy": residual_energy,
        "decomposition_relative_rms_error": (
            safe_sqrt(residual_energy / actual_q_energy)
            if actual_q_energy > 0
            else None
        ),
        "decomposition_max_abs_error": raw[
            "decomposition_residual_max_abs"
        ],
        "q_before_energy": raw["q_before_sq"] / represented,
    }
    return result


def training_dtype_update(
    base: torch.Tensor,
    delta: torch.Tensor,
    scale: float,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    updated = (
        base.to(dtype) + (delta * scale).to(dtype)
    ).to(dtype).float()
    return updated, updated - base


@torch.no_grad()
def measure_layer(
    layer,
    delta_weight: torch.Tensor,
    delta_alpha_full: torch.Tensor,
    scale: float,
) -> dict[str, float]:
    row_indices_cpu = layer.row_indices.detach().cpu()
    base_alpha_parameter_full = layer.alpha.detach().reshape(-1).float().cpu()
    next_alpha_parameter_full, effective_delta_alpha_full = training_dtype_update(
        base_alpha_parameter_full,
        delta_alpha_full,
        scale,
        layer.alpha.dtype,
    )
    next_alpha_full = next_alpha_parameter_full.clamp_min(1e-5)
    next_alpha = next_alpha_full.index_select(0, row_indices_cpu)
    base_alpha = layer.base_alpha

    next_weight, effective_delta_weight = training_dtype_update(
        layer.base_weight,
        delta_weight,
        scale,
        layer.weight.dtype,
    )

    code10, q10, _step10, _boundary10 = _sampled_quantizer_state(
        next_weight,
        base_alpha,
        layer.w_bits,
        layer.weight_quantizer,
    )
    code01, q01, _step01, _boundary01 = _sampled_quantizer_state(
        layer.base_weight,
        next_alpha,
        layer.w_bits,
        layer.weight_quantizer,
    )
    code11, q11, _step11, _boundary11 = _sampled_quantizer_state(
        next_weight,
        next_alpha,
        layer.w_bits,
        layer.weight_quantizer,
    )

    code00 = layer.base_code
    q00 = layer.base_quantized_weight
    actual_transition = code11 != code00
    fixed_transition = code10 != code00
    alpha_only_transition = code01 != code00
    actual_jump = q11 - q00
    fixed_jump = q10 - q00
    alpha_only_jump = q01 - q00

    reconstruction00 = q00 / base_alpha
    reconstruction11 = q11 / next_alpha
    code_component = base_alpha * (reconstruction11 - reconstruction00)
    scale_component = reconstruction11 * (next_alpha - base_alpha)
    residual = actual_jump - code_component - scale_component

    expansion = layer.expansion
    represented = float(layer.represented_weights)
    sampled = float(layer.base_weight.numel())

    def expanded_count(mask: torch.Tensor) -> float:
        return float(torch.count_nonzero(mask).item()) * expansion

    def expanded_sq(value: torch.Tensor) -> float:
        return float(value.double().square().sum().item()) * expansion

    def expanded_abs(value: torch.Tensor) -> float:
        return float(value.double().abs().sum().item()) * expansion

    return {
        "represented_weights": represented,
        "sampled_weights": sampled,
        "represented_alpha_parameters": float(base_alpha_parameter_full.numel()),
        "proposed_weight_update_sq": expanded_sq(delta_weight * scale),
        "effective_weight_update_sq": expanded_sq(effective_delta_weight),
        "proposed_weight_update_abs": expanded_abs(delta_weight * scale),
        "effective_weight_update_abs": expanded_abs(effective_delta_weight),
        "proposed_alpha_update_sq": float(
            (delta_alpha_full.double() * scale).square().sum().item()
        ),
        "effective_alpha_update_sq": float(
            effective_delta_alpha_full.double().square().sum().item()
        ),
        "proposed_alpha_update_abs": float(
            (delta_alpha_full.double() * scale).abs().sum().item()
        ),
        "effective_alpha_update_abs": float(
            effective_delta_alpha_full.double().abs().sum().item()
        ),
        "actual_quantized_update_sq": expanded_sq(actual_jump),
        "actual_quantized_update_abs": expanded_abs(actual_jump),
        "fixed_alpha_quantized_update_sq": expanded_sq(fixed_jump),
        "alpha_only_quantized_update_sq": expanded_sq(alpha_only_jump),
        "actual_update_sq_on_code_transition": expanded_sq(
            torch.where(actual_transition, actual_jump, torch.zeros_like(actual_jump))
        ),
        "actual_update_sq_without_code_transition": expanded_sq(
            torch.where(actual_transition, torch.zeros_like(actual_jump), actual_jump)
        ),
        "code_component_sq": expanded_sq(code_component),
        "scale_component_sq": expanded_sq(scale_component),
        "code_scale_twice_dot": float(
            (2.0 * code_component.double() * scale_component.double()).sum().item()
        )
        * expansion,
        "decomposition_residual_sq": expanded_sq(residual),
        "decomposition_residual_max_abs": float(
            residual.detach().abs().max().item()
        )
        if residual.numel()
        else 0.0,
        "actual_code_transitions": expanded_count(actual_transition),
        "fixed_alpha_code_transitions": expanded_count(fixed_transition),
        "alpha_only_code_transitions": expanded_count(alpha_only_transition),
        "actual_and_fixed_code_transitions": expanded_count(
            actual_transition & fixed_transition
        ),
        "actual_only_vs_fixed_code_transitions": expanded_count(
            actual_transition & ~fixed_transition
        ),
        "fixed_only_vs_actual_code_transitions": expanded_count(
            fixed_transition & ~actual_transition
        ),
        "actual_quantized_nonzero_updates": expanded_count(actual_jump != 0),
        "fixed_alpha_quantized_nonzero_updates": expanded_count(fixed_jump != 0),
        "alpha_only_quantized_nonzero_updates": expanded_count(alpha_only_jump != 0),
        "q_before_sq": expanded_sq(q00),
    }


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
    native_qat_baseline = run_config["training_args"].get("qat_baseline", "ste")
    effective_qat_baseline = (
        native_qat_baseline
        if args.qat_baseline_override == "native"
        else args.qat_baseline_override
    )
    analysis_run_config = copy.deepcopy(run_config)
    analysis_run_config["training_args"]["qat_baseline"] = effective_qat_baseline

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    model = load_model(checkpoint, analysis_run_config, args.device, cache_dir)
    model.eval()
    all_handles = selected_handles(model, None)
    checkpoint_alpha_dtypes = restore_checkpoint_alpha_dtypes(
        checkpoint, all_handles
    )
    handles = selected_handles(model, args.include_regex)
    optimizer, trainer, training_args = restore_checkpoint_optimizer(
        model, checkpoint
    )
    groups = optimizer_groups_by_parameter(optimizer)
    layers = make_layer_samples(handles, args.samples_per_layer)
    for layer in layers:
        if id(layer.weight) not in groups or id(layer.alpha) not in groups:
            raise RuntimeError(f"{layer.name} weight or alpha is absent from AdamW")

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
    total_sequences = args.num_minibatches * args.sequences_per_minibatch
    raw_blocks, data_cursor = build_checkpoint_streaming_batches(
        run_config,
        tokenizer,
        checkpoint,
        args.block_size,
        total_sequences,
        cache_dir,
    )
    diagnostic_batches = []
    for batch_index in range(args.num_minibatches):
        begin = batch_index * args.sequences_per_minibatch
        end = begin + args.sequences_per_minibatch
        diagnostic_batches.append(
            collate_micro_batches(raw_blocks[begin:end], args.micro_batch_size)
        )
    del raw_blocks
    data_sha256 = diagnostic_batches_sha256(diagnostic_batches)

    max_grad_norm = float(getattr(training_args, "max_grad_norm", 0.0))
    aggregate_raw: dict[float, dict[str, float]] = defaultdict(empty_raw)
    layer_aggregate_raw: dict[tuple[str, float], dict[str, float]] = defaultdict(
        empty_raw
    )
    minibatch_rows: list[dict] = []
    batch_scale_rows: list[dict] = []
    layer_scale_rows: list[dict] = []

    print(
        f"Checkpoint {step}: actual quantized-update amplification; "
        f"minibatches={args.num_minibatches}, layers={len(layers)}, "
        f"step_scales={args.step_scales}, backward={effective_qat_baseline}"
    )
    for batch_index, cpu_batches in enumerate(diagnostic_batches):
        loss, raw_grad_norm, clip_coefficient = backward_diagnostic_minibatch(
            model,
            cpu_batches,
            device,
            optimizer,
            max_grad_norm,
        )
        minibatch_rows.append(
            {
                "minibatch": batch_index,
                "loss": loss,
                "raw_gradient_norm": raw_grad_norm,
                "gradient_clip_coefficient": clip_coefficient,
            }
        )
        batch_raw: dict[float, dict[str, float]] = defaultdict(empty_raw)

        for layer in layers:
            delta_weight = sampled_adamw_delta(
                layer.weight,
                layer.flat_indices,
                groups[id(layer.weight)],
                optimizer.state[layer.weight],
            )
            alpha_indices = torch.arange(
                layer.alpha.numel(), device=layer.alpha.device
            )
            delta_alpha_full = sampled_adamw_delta(
                layer.alpha,
                alpha_indices,
                groups[id(layer.alpha)],
                optimizer.state[layer.alpha],
            )
            for scale in args.step_scales:
                raw = measure_layer(
                    layer,
                    delta_weight,
                    delta_alpha_full,
                    scale,
                )
                add_raw(batch_raw[scale], raw)
                add_raw(aggregate_raw[scale], raw)
                add_raw(layer_aggregate_raw[(layer.name, scale)], raw)
                layer_scale_rows.append(
                    {
                        "minibatch": batch_index,
                        "layer_name": layer.name,
                        "step_scale": scale,
                        **finalize_raw(raw),
                    }
                )
            del delta_weight, delta_alpha_full, alpha_indices

        for scale in sorted(batch_raw):
            batch_scale_rows.append(
                {
                    "minibatch": batch_index,
                    "step_scale": scale,
                    **finalize_raw(batch_raw[scale]),
                }
            )
        print(
            f"  minibatch {batch_index + 1}/{args.num_minibatches}: "
            f"loss={loss:.6f}, grad_norm={raw_grad_norm:.6g}, "
            f"clip={clip_coefficient:.6g}"
        )
        optimizer.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    aggregate_rows = [
        {
            "step_scale": scale,
            **finalize_raw(
                aggregate_raw[scale], num_observations=args.num_minibatches
            ),
        }
        for scale in sorted(aggregate_raw)
    ]
    layer_aggregate_rows = [
        {
            "layer_name": layer_name,
            "step_scale": scale,
            **finalize_raw(raw, num_observations=args.num_minibatches),
        }
        for (layer_name, scale), raw in sorted(layer_aggregate_raw.items())
    ]

    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else checkpoint
        / (
            "actual_quantized_update_amplification"
            if args.qat_baseline_override == "native"
            else "actual_quantized_update_amplification_"
            f"backward_{effective_qat_baseline}"
        )
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts = {
        "minibatches_csv": str(output_dir / "minibatches.csv"),
        "batch_scale_metrics_csv": str(output_dir / "batch_scale_metrics.csv"),
        "aggregate_scale_metrics_csv": str(
            output_dir / "aggregate_scale_metrics.csv"
        ),
        "layer_scale_metrics_csv": str(output_dir / "layer_scale_metrics.csv"),
        "layer_aggregate_metrics_csv": str(
            output_dir / "layer_aggregate_metrics.csv"
        ),
    }
    full_step = next(
        row for row in aggregate_rows if abs(row["step_scale"] - 1.0) <= 1e-12
    )
    result = {
        "analysis_version": 2,
        "checkpoint": str(checkpoint),
        "experiment": checkpoint.parent.name,
        "checkpoint_step": step,
        "run_config": str(run_config_path),
        "w_bits": int(model_args["w_bits"]),
        "weight_quantizer": getattr(handles[0].module, "weight_quantizer", None),
        "native_qat_baseline": native_qat_baseline,
        "effective_qat_baseline": effective_qat_baseline,
        "qat_baseline_override": args.qat_baseline_override,
        "aqg_configuration": {
            "sigma_step_ratio": analysis_run_config["training_args"].get(
                "aqg_sigma_step_ratio", 0.25
            ),
            "gaussian_truncation": analysis_run_config["training_args"].get(
                "aqg_gaussian_truncation", 6.0
            ),
            "analytic_scale_response": analysis_run_config["training_args"].get(
                "aqg_analytic_scale_response", True
            ),
            "weight_backward": analysis_run_config["training_args"].get(
                "aqg_weight_backward"
            ) or "aqg",
            "scale_backward": analysis_run_config["training_args"].get(
                "aqg_scale_backward"
            ) or (
                "aqg"
                if analysis_run_config["training_args"].get(
                    "aqg_analytic_scale_response", True
                )
                else "frozen"
            ),
        },
        "primary_definition": (
            "actual/raw quantized update = "
            "Q_alpha_next(W_next)-Q_alpha_old(W_old)"
        ),
        "endpoint_definitions": {
            "Q00": "Q_alpha_old(W_old)",
            "Q10": "Q_alpha_old(W_next), fixed-alpha control",
            "Q01": "Q_alpha_next(W_old), alpha-only counterfactual",
            "Q11": "Q_alpha_next(W_next), actual quantized endpoint",
        },
        "decomposition_definition": (
            "Q11-Q00 = alpha_old*(r(code11)-r(code00)) + "
            "r(code11)*(alpha_next-alpha_old)"
        ),
        "metric_definitions": {
            "actual_code_transition_rate": (
                "fraction of sampled weights whose integer code differs "
                "between Q00 and Q11"
            ),
            "actual_quantized_update_energy": (
                "mean over represented weights of (Q11-Q00)^2"
            ),
            "effective_weight_update_energy": (
                "mean over represented weights of the squared latent-weight "
                "change that remains after training-dtype write-back"
            ),
            "actual_to_effective_weight_rms_gain": (
                "sqrt(actual_quantized_update_energy / "
                "effective_weight_update_energy)"
            ),
            "joint_step_scale": (
                "the same multiplier c applied to both reconstructed dW and "
                "dalpha before training-dtype write-back"
            ),
        },
        "difference_warning": (
            "Fixed-alpha and alpha-only energies are counterfactual and are not "
            "additive contributions to actual squared update energy."
        ),
        "probe_warning": (
            "This reconstructs a deterministic next step from checkpoint AdamW "
            "state and future streaming data; it is not a replay of the original "
            "distributed next training step."
        ),
        "device": args.device,
        "model_dtype": str(next(model.parameters()).dtype),
        "checkpoint_alpha_dtype_numel": checkpoint_alpha_dtypes,
        "num_minibatches": args.num_minibatches,
        "sequences_per_minibatch": args.sequences_per_minibatch,
        "micro_batch_size": args.micro_batch_size,
        "block_size": args.block_size,
        "samples_per_layer": args.samples_per_layer,
        "step_scales": args.step_scales,
        "selected_quantized_layers": len(layers),
        "data_cursor": data_cursor,
        "diagnostic_data_sha256": data_sha256,
        "full_step_metrics": full_step,
        "artifacts": artifacts,
    }
    write_csv(Path(artifacts["minibatches_csv"]), minibatch_rows)
    write_csv(Path(artifacts["batch_scale_metrics_csv"]), batch_scale_rows)
    write_csv(Path(artifacts["aggregate_scale_metrics_csv"]), aggregate_rows)
    write_csv(Path(artifacts["layer_scale_metrics_csv"]), layer_scale_rows)
    write_csv(
        Path(artifacts["layer_aggregate_metrics_csv"]), layer_aggregate_rows
    )
    json_path = output_dir / "actual_quantized_update_amplification.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print(json.dumps(full_step, indent=2))
    print(f"Wrote {json_path}")

    optimizer.zero_grad(set_to_none=True)
    del trainer, optimizer, diagnostic_batches, layers
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
