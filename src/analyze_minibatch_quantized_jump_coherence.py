"""Measure minibatch noise and step-size scaling of QAT quantization jumps.

All diagnostic minibatches start from the same checkpoint parameters and AdamW
state.  For each minibatch this program computes the gradient, applies the
checkpoint's global gradient clipping rule, and reconstructs the next AdamW
update *functionally* without mutating either the model or the optimizer.

The two primary measurements are:

1. Jump coherence across disjoint minibatches.  If ``dW_k`` is the latent
   AdamW update and ``J_k = Q(W + dW_k) - Q(W)``, define

       C(X) = ||mean_k X_k||^2 / mean_k ||X_k||^2.

   ``C(J) / C(dW)`` asks whether quantization preserves the minibatch-shared
   component of the optimizer update, rather than merely counting jumps.

2. Jump-energy scaling.  For c in a configurable scale grid, measure

       E_J(c) = ||Q(W + c dW) - Q(W)||^2 / N

   and fit ``log E_J(c) = intercept + gamma log c``.  Energy, rather than RMS,
   is used because a regular finite boundary density predicts crossing mass and
   jump energy proportional to c at sufficiently small c.

The updated-alpha result is the primary measurement of the quantized model's
actual one-step displacement,

    Q_{alpha_next}(W_next) - Q_{alpha_old}(W_old).

The fixed-alpha result is retained as a counterfactual control that isolates
the effect of the latent-weight update on the old quantization grid.  Both a
training-dtype addition path and an FP32-latent control are evaluated so BF16
update rounding is not silently attributed to the quantizer.

This program never writes to or advances the source checkpoint.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import transformers
from safetensors import safe_open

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
)
from analyze_winq_gradient_contribution import load_model, load_run_config
from large_qat.jump_tracking import _sample_indices, _sampled_quantizer_state
from large_qat.quantization_scheme import STRETCHED_ELASTIC


MAIN_NUMERIC_PATH = "training_dtype"
BOUNDARY_DISTANCE_QSTEP_THRESHOLDS = (0.01, 0.05, 0.1, 0.25, 0.5)
UPDATE_QSTEP_THRESHOLDS = (0.0001, 0.0003, 0.001, 0.003, 0.01)
REACH_RATIO_THRESHOLDS = (0.25, 0.5, 1.0, 2.0, 4.0)


@dataclass
class LayerSample:
    name: str
    weight: torch.nn.Parameter
    alpha: torch.nn.Parameter
    flat_indices: torch.Tensor
    row_indices: torch.Tensor
    represented_weights: int
    expansion: float
    w_bits: int
    weight_quantizer: str
    base_weight: torch.Tensor
    base_alpha: torch.Tensor
    base_code: torch.Tensor
    base_quantized_weight: torch.Tensor
    base_quantization_step: torch.Tensor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "At one checkpoint, compare the coherence and scale law of "
            "minibatch-induced latent updates and Q(W) jumps."
        )
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num_minibatches", type=int, default=8)
    parser.add_argument("--sequences_per_minibatch", type=int, default=8)
    parser.add_argument("--micro_batch_size", type=int, default=1)
    parser.add_argument("--block_size", type=int, default=128)
    parser.add_argument("--samples_per_layer", type=int, default=65536)
    parser.add_argument(
        "--step_scales",
        default="1,0.5,0.25,0.125,0.0625",
        help="Comma-separated positive multipliers applied to each AdamW update.",
    )
    parser.add_argument(
        "--alpha_modes",
        default="fixed,updated",
        help="Comma-separated subset of: fixed,updated.",
    )
    parser.add_argument(
        "--primary_alpha_mode",
        choices=("fixed", "updated"),
        default="updated",
        help=(
            "Mode used for jump coherence and main_metrics. Use updated for "
            "the actual Q_{alpha_next}(W_next)-Q_{alpha_old}(W_old) update; "
            "fixed is only a boundary-crossing control."
        ),
    )
    parser.add_argument("--include_regex", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cache_dir", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.num_minibatches < 2:
        parser.error("--num_minibatches must be at least two")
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
    if not scales or any(not math.isfinite(value) or value <= 0 for value in scales):
        parser.error("--step_scales must contain finite positive values")
    if len(set(scales)) != len(scales):
        parser.error("--step_scales must not contain duplicates")
    if 1.0 not in scales:
        parser.error("--step_scales must include 1 for the coherence measurement")
    args.step_scales = scales

    modes = [value.strip() for value in args.alpha_modes.split(",") if value.strip()]
    if not modes or any(value not in {"fixed", "updated"} for value in modes):
        parser.error("--alpha_modes must be a comma-separated subset of fixed,updated")
    args.alpha_modes = list(dict.fromkeys(modes))
    if args.primary_alpha_mode not in args.alpha_modes:
        parser.error("--primary_alpha_mode must be included in --alpha_modes")
    return args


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


def optimizer_groups_by_parameter(optimizer) -> dict[int, dict]:
    result = {}
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            if id(parameter) in result:
                raise RuntimeError("A parameter occurs in more than one optimizer group")
            result[id(parameter)] = group
    return result


@torch.no_grad()
def restore_checkpoint_alpha_dtypes(checkpoint: Path, handles) -> dict[str, int]:
    """Undo loader-wide dtype promotion when inspecting historical checkpoints.

    New runs save FP32 row scales, while historical runs saved BF16 scales.  A
    diagnostic must use the dtype recorded in its checkpoint rather than the
    dtype policy of the current source tree.
    """
    model_file = checkpoint / "model.safetensors"
    if not model_file.is_file():
        raise FileNotFoundError(model_file)
    counts: dict[str, int] = defaultdict(int)
    with safe_open(str(model_file), framework="pt", device="cpu") as tensors:
        available = set(tensors.keys())
        for handle in handles:
            key = f"{handle.name}.weight_clip_val"
            alpha = getattr(handle.module, "weight_clip_val", None)
            if not isinstance(alpha, torch.nn.Parameter):
                raise RuntimeError(f"{handle.name} has no learned weight_clip_val")
            if key not in available:
                raise KeyError(f"Checkpoint tensor {key!r} is missing from {model_file}")
            checkpoint_dtype = tensors.get_tensor(key).dtype
            alpha.data = alpha.data.to(dtype=checkpoint_dtype)
            counts[str(checkpoint_dtype)] += alpha.numel()
    return dict(counts)


def _state_step_as_int(state: dict) -> int:
    value = state.get("step", 0)
    if isinstance(value, torch.Tensor):
        return int(value.detach().cpu().item())
    return int(value)


@torch.no_grad()
def sampled_adamw_delta(
    parameter: torch.nn.Parameter,
    flat_indices: torch.Tensor,
    group: dict,
    state: dict,
) -> torch.Tensor:
    """Return the sampled next AdamW delta without changing optimizer state.

    Gradients are expected to have already been globally clipped.  Moment
    arithmetic is performed in the saved moment dtype, preserving BF16 moment
    rounding when that is how the checkpoint optimizer was trained.
    """
    if parameter.grad is None:
        return torch.zeros(flat_indices.numel(), dtype=torch.float32)
    if group.get("amsgrad", False):
        required = {"exp_avg", "exp_avg_sq", "max_exp_avg_sq"}
    else:
        required = {"exp_avg", "exp_avg_sq"}
    missing = required.difference(state)
    if missing:
        raise RuntimeError(
            f"Optimizer state for sampled parameter lacks {sorted(missing)}"
        )
    if group.get("maximize", False):
        gradient = -parameter.grad.detach().reshape(-1).index_select(0, flat_indices)
    else:
        gradient = parameter.grad.detach().reshape(-1).index_select(0, flat_indices)

    beta1, beta2 = (float(value) for value in group["betas"])
    exp_avg = (
        state["exp_avg"].detach().reshape(-1).index_select(0, flat_indices).clone()
    )
    exp_avg_sq = (
        state["exp_avg_sq"]
        .detach()
        .reshape(-1)
        .index_select(0, flat_indices)
        .clone()
    )
    gradient = gradient.to(dtype=exp_avg.dtype)
    exp_avg.mul_(beta1).add_(gradient, alpha=1.0 - beta1)
    exp_avg_sq.mul_(beta2).addcmul_(gradient, gradient, value=1.0 - beta2)

    next_step = _state_step_as_int(state) + 1
    bias_correction1 = 1.0 - beta1**next_step
    bias_correction2 = 1.0 - beta2**next_step
    if group.get("amsgrad", False):
        maximum = (
            state["max_exp_avg_sq"]
            .detach()
            .reshape(-1)
            .index_select(0, flat_indices)
            .clone()
        )
        torch.maximum(maximum, exp_avg_sq, out=maximum)
        denominator = maximum.sqrt().div_(math.sqrt(bias_correction2))
    else:
        denominator = exp_avg_sq.sqrt().div_(math.sqrt(bias_correction2))
    denominator.add_(float(group["eps"]))
    adaptive_delta = exp_avg.div(denominator).mul_(
        -float(group["lr"]) / bias_correction1
    )

    weight_decay = float(group.get("weight_decay", 0.0))
    if weight_decay:
        sampled_parameter = (
            parameter.detach().reshape(-1).index_select(0, flat_indices)
        )
        decay_delta = sampled_parameter.mul(-float(group["lr"]) * weight_decay)
        adaptive_delta = adaptive_delta + decay_delta.to(adaptive_delta.dtype)
    return adaptive_delta.float().cpu()


@torch.no_grad()
def make_layer_samples(handles, samples_per_layer: int) -> list[LayerSample]:
    result = []
    for handle in handles:
        module = handle.module
        alpha = getattr(module, "weight_clip_val", None)
        if not isinstance(alpha, torch.nn.Parameter):
            raise RuntimeError(f"{handle.name} has no learned weight_clip_val")
        weight = handle.weight.detach()
        indices = _sample_indices(weight.numel(), samples_per_layer, weight.device)
        rows = torch.div(indices, weight.shape[1], rounding_mode="floor")
        sampled_weight = weight.reshape(-1).index_select(0, indices).float().cpu()
        sampled_alpha = (
            alpha.detach().reshape(-1).index_select(0, rows).float().clamp_min(1e-5).cpu()
        )
        w_bits = int(getattr(module, "w_bits"))
        weight_quantizer = str(getattr(module, "weight_quantizer"))
        code, quantized, quantization_step, _boundary = _sampled_quantizer_state(
            sampled_weight, sampled_alpha, w_bits, weight_quantizer
        )
        result.append(
            LayerSample(
                name=handle.name,
                weight=handle.weight,
                alpha=alpha,
                flat_indices=indices,
                row_indices=rows,
                represented_weights=weight.numel(),
                expansion=weight.numel() / sampled_weight.numel(),
                w_bits=w_bits,
                weight_quantizer=weight_quantizer,
                base_weight=sampled_weight,
                base_alpha=sampled_alpha,
                base_code=code,
                base_quantized_weight=quantized,
                base_quantization_step=quantization_step,
            )
        )
    return result


def threshold_suffix(value: float) -> str:
    return f"{value:g}".replace(".", "p")


def quantizer_code_limits(layer: LayerSample) -> tuple[int, int]:
    if layer.w_bits == 1:
        return -1, 1
    if layer.weight_quantizer == STRETCHED_ELASTIC and layer.w_bits == 0:
        return -1, 1
    if layer.weight_quantizer == STRETCHED_ELASTIC and layer.w_bits == 2:
        return -2, 1
    if layer.w_bits in {0, 2, 3, 4}:
        qn = -1 if layer.w_bits == 0 else -(2 ** (layer.w_bits - 1))
        qp = 1 if layer.w_bits == 0 else 2 ** (layer.w_bits - 1) - 1
        return qn, qp
    raise ValueError(
        f"Unsupported boundary geometry for W{layer.w_bits} "
        f"{layer.weight_quantizer}"
    )


def adjacent_normalized_boundaries(
    layer: LayerSample,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return lower/upper boundary distance and availability for each sample.

    Boundaries are derived from the current code, so exact tie points follow
    the code selected by torch.round: the zero-distance side is considered a
    code-changing boundary only in the direction that leaves the current code.
    Distances are in W/alpha coordinates.
    """
    qn, qp = quantizer_code_limits(layer)
    code = layer.base_code.to(torch.int16)
    normalized_weight = layer.base_weight / layer.base_alpha
    lower_available = code > qn
    upper_available = code < qp

    if layer.w_bits == 1:
        lower_boundary = torch.zeros_like(normalized_weight)
        upper_boundary = torch.zeros_like(normalized_weight)
    elif layer.weight_quantizer == STRETCHED_ELASTIC:
        if layer.w_bits == 0:
            n_levels = 1.5
            shift = 0.0
        else:
            n_levels = float(2 ** (layer.w_bits - 1))
            shift = 0.5
        lower_boundary = (code.float() - 0.5 + shift) / n_levels
        upper_boundary = (code.float() + 0.5 + shift) / n_levels
    else:
        lower_boundary = code.float() - 0.5
        upper_boundary = code.float() + 0.5

    infinity = torch.full_like(normalized_weight, float("inf"))
    lower_distance = torch.where(
        lower_available,
        (normalized_weight - lower_boundary).clamp_min(0.0),
        infinity,
    )
    upper_distance = torch.where(
        upper_available,
        (upper_boundary - normalized_weight).clamp_min(0.0),
        infinity,
    )
    return lower_distance, upper_distance, lower_available, upper_available


def empty_metric_raw() -> dict[str, float]:
    raw = {
        "represented_weights": 0.0,
        "sampled_weights": 0.0,
        "effective_latent_changes": 0.0,
        "estimated_transitions": 0.0,
        "effective_changes_with_directional_boundary": 0.0,
        "effective_changes_pointing_to_nearest_boundary": 0.0,
        "geometry_predicted_crossings": 0.0,
        "geometry_crossing_disagreements": 0.0,
        "nearest_boundary_over_qstep_sum": 0.0,
        "directional_boundary_over_qstep_sum": 0.0,
        "abs_update_over_qstep_sum": 0.0,
        "reach_ratio_sum": 0.0,
        "latent_update_sq": 0.0,
        "quantized_jump_sq": 0.0,
        "latent_update_abs": 0.0,
        "quantized_jump_abs": 0.0,
    }
    for threshold in BOUNDARY_DISTANCE_QSTEP_THRESHOLDS:
        raw[
            f"nearest_boundary_le_{threshold_suffix(threshold)}_qstep"
        ] = 0.0
    for threshold in UPDATE_QSTEP_THRESHOLDS:
        raw[f"abs_update_ge_{threshold_suffix(threshold)}_qstep"] = 0.0
    for threshold in REACH_RATIO_THRESHOLDS:
        raw[f"reach_ratio_le_{threshold_suffix(threshold)}"] = 0.0
    return raw


def add_metric_raw(target: dict[str, float], source: dict[str, float]) -> None:
    for key in target:
        target[key] += source[key]


def finalize_metric_raw(raw: dict[str, float]) -> dict:
    represented = raw["represented_weights"]
    if represented <= 0:
        raise RuntimeError("Cannot finalize an empty metric accumulator")
    latent_energy = raw["latent_update_sq"] / represented
    jump_energy = raw["quantized_jump_sq"] / represented
    effective_changes = raw["effective_latent_changes"]
    reachable_changes = raw["effective_changes_with_directional_boundary"]
    result = {
        "represented_weights": int(round(represented)),
        "sampled_weights": int(round(raw["sampled_weights"])),
        "estimated_effective_latent_changes": raw["effective_latent_changes"],
        "effective_latent_change_rate": raw["effective_latent_changes"]
        / represented,
        "estimated_transitions": raw["estimated_transitions"],
        "transition_rate": raw["estimated_transitions"] / represented,
        "transition_rate_given_effective_latent_change": raw[
            "estimated_transitions"
        ]
        / max(1.0, effective_changes),
        "directional_boundary_available_given_effective_change": reachable_changes
        / max(1.0, effective_changes),
        "points_to_nearest_boundary_given_effective_change": raw[
            "effective_changes_pointing_to_nearest_boundary"
        ]
        / max(1.0, effective_changes),
        "geometry_predicted_crossing_given_effective_change": raw[
            "geometry_predicted_crossings"
        ]
        / max(1.0, effective_changes),
        "geometry_crossing_disagreement_given_effective_change": raw[
            "geometry_crossing_disagreements"
        ]
        / max(1.0, effective_changes),
        "mean_nearest_boundary_distance_over_qstep_given_effective_change": raw[
            "nearest_boundary_over_qstep_sum"
        ]
        / max(1.0, effective_changes),
        "mean_directional_boundary_distance_over_qstep": raw[
            "directional_boundary_over_qstep_sum"
        ]
        / max(1.0, reachable_changes),
        "mean_abs_effective_update_over_qstep": raw[
            "abs_update_over_qstep_sum"
        ]
        / max(1.0, effective_changes),
        "mean_directional_reach_ratio": raw["reach_ratio_sum"]
        / max(1.0, reachable_changes),
        "latent_update_energy": latent_energy,
        "jump_energy": jump_energy,
        "latent_update_rms": math.sqrt(max(0.0, latent_energy)),
        "quantized_jump_rms": math.sqrt(max(0.0, jump_energy)),
        "q_to_w_rms_ratio": math.sqrt(max(0.0, jump_energy))
        / (math.sqrt(max(0.0, latent_energy)) + 1e-30),
        "latent_update_mean_abs": raw["latent_update_abs"] / represented,
        "quantized_jump_mean_abs": raw["quantized_jump_abs"] / represented,
    }
    for threshold in BOUNDARY_DISTANCE_QSTEP_THRESHOLDS:
        suffix = threshold_suffix(threshold)
        result[
            f"nearest_boundary_le_{suffix}_qstep_given_effective_change"
        ] = raw[f"nearest_boundary_le_{suffix}_qstep"] / max(
            1.0, effective_changes
        )
    for threshold in UPDATE_QSTEP_THRESHOLDS:
        suffix = threshold_suffix(threshold)
        result[f"abs_update_ge_{suffix}_qstep_given_effective_change"] = raw[
            f"abs_update_ge_{suffix}_qstep"
        ] / max(1.0, effective_changes)
    for threshold in REACH_RATIO_THRESHOLDS:
        suffix = threshold_suffix(threshold)
        result[f"reach_ratio_le_{suffix}_given_directional_boundary"] = raw[
            f"reach_ratio_le_{suffix}"
        ] / max(1.0, reachable_changes)
    return result


def layer_step_metrics(
    layer: LayerSample,
    delta_weight: torch.Tensor,
    delta_alpha: torch.Tensor,
    scale: float,
    numeric_path: str,
    alpha_mode: str,
) -> tuple[dict[str, float], torch.Tensor, torch.Tensor]:
    if numeric_path == "training_dtype":
        weight_dtype = layer.weight.dtype
        updated_weight = (
            layer.base_weight.to(weight_dtype)
            + (delta_weight * scale).to(weight_dtype)
        ).to(weight_dtype).float()
        effective_delta = updated_weight - layer.base_weight
    elif numeric_path == "fp32_latent":
        updated_weight = layer.base_weight + delta_weight.float() * scale
        effective_delta = updated_weight - layer.base_weight
    else:
        raise ValueError(f"Unknown numeric_path={numeric_path}")

    if alpha_mode == "fixed":
        updated_alpha = layer.base_alpha
    elif alpha_mode == "updated":
        alpha_dtype = layer.alpha.dtype
        if numeric_path == "training_dtype":
            updated_alpha = (
                layer.base_alpha.to(alpha_dtype)
                + (delta_alpha * scale).to(alpha_dtype)
            ).to(alpha_dtype).float()
        else:
            updated_alpha = layer.base_alpha + delta_alpha.float() * scale
        updated_alpha = updated_alpha.clamp_min(1e-5)
    else:
        raise ValueError(f"Unknown alpha_mode={alpha_mode}")

    code, quantized, _step, _boundary = _sampled_quantizer_state(
        updated_weight,
        updated_alpha,
        layer.w_bits,
        layer.weight_quantizer,
    )
    jump = quantized - layer.base_quantized_weight
    effective_changed = effective_delta != 0
    changed = code != layer.base_code
    lower_distance, upper_distance, lower_available, upper_available = (
        adjacent_normalized_boundaries(layer)
    )
    positive_update = effective_delta > 0
    negative_update = effective_delta < 0
    directional_available = (positive_update & upper_available) | (
        negative_update & lower_available
    )
    directional_distance_normalized = torch.where(
        positive_update, upper_distance, lower_distance
    )
    nearest_distance_normalized = torch.minimum(lower_distance, upper_distance)
    points_to_nearest = (
        positive_update & (upper_distance <= lower_distance)
    ) | (negative_update & (lower_distance <= upper_distance))
    alpha_over_qstep = layer.base_alpha / layer.base_quantization_step
    directional_distance_over_qstep = (
        directional_distance_normalized * alpha_over_qstep
    )
    nearest_distance_over_qstep = nearest_distance_normalized * alpha_over_qstep
    abs_update_over_qstep = effective_delta.abs() / layer.base_quantization_step
    reach_ratio = directional_distance_over_qstep / (
        abs_update_over_qstep + 1e-30
    )
    effective_reachable = effective_changed & directional_available
    geometry_predicted = effective_reachable & (reach_ratio <= 1.0)
    geometry_disagreement = effective_changed & (geometry_predicted != changed)
    expansion = layer.expansion
    raw = {
        "represented_weights": float(layer.represented_weights),
        "sampled_weights": float(layer.base_weight.numel()),
        "effective_latent_changes": float(
            torch.count_nonzero(effective_changed).item()
        )
        * expansion,
        "estimated_transitions": float(torch.count_nonzero(changed).item())
        * expansion,
        "effective_changes_with_directional_boundary": float(
            torch.count_nonzero(effective_reachable).item()
        )
        * expansion,
        "effective_changes_pointing_to_nearest_boundary": float(
            torch.count_nonzero(effective_changed & points_to_nearest).item()
        )
        * expansion,
        "geometry_predicted_crossings": float(
            torch.count_nonzero(geometry_predicted).item()
        )
        * expansion,
        "geometry_crossing_disagreements": float(
            torch.count_nonzero(geometry_disagreement).item()
        )
        * expansion,
        "nearest_boundary_over_qstep_sum": float(
            nearest_distance_over_qstep[effective_changed].double().sum().item()
        )
        * expansion,
        "directional_boundary_over_qstep_sum": float(
            directional_distance_over_qstep[effective_reachable]
            .double()
            .sum()
            .item()
        )
        * expansion,
        "abs_update_over_qstep_sum": float(
            abs_update_over_qstep[effective_changed].double().sum().item()
        )
        * expansion,
        "reach_ratio_sum": float(
            reach_ratio[effective_reachable].double().sum().item()
        )
        * expansion,
        "latent_update_sq": float(effective_delta.double().square().sum().item())
        * expansion,
        "quantized_jump_sq": float(jump.double().square().sum().item())
        * expansion,
        "latent_update_abs": float(effective_delta.double().abs().sum().item())
        * expansion,
        "quantized_jump_abs": float(jump.double().abs().sum().item())
        * expansion,
    }
    for threshold in BOUNDARY_DISTANCE_QSTEP_THRESHOLDS:
        suffix = threshold_suffix(threshold)
        raw[f"nearest_boundary_le_{suffix}_qstep"] = float(
            torch.count_nonzero(
                effective_changed & (nearest_distance_over_qstep <= threshold)
            ).item()
        ) * expansion
    for threshold in UPDATE_QSTEP_THRESHOLDS:
        suffix = threshold_suffix(threshold)
        raw[f"abs_update_ge_{suffix}_qstep"] = float(
            torch.count_nonzero(
                effective_changed & (abs_update_over_qstep >= threshold)
            ).item()
        ) * expansion
    for threshold in REACH_RATIO_THRESHOLDS:
        suffix = threshold_suffix(threshold)
        raw[f"reach_ratio_le_{suffix}"] = float(
            torch.count_nonzero(
                effective_reachable & (reach_ratio <= threshold)
            ).item()
        ) * expansion
    return raw, effective_delta, jump


def fit_log_slope(points: list[tuple[float, float]]) -> Optional[float]:
    valid = [(x, y) for x, y in points if x > 0 and y > 0 and math.isfinite(y)]
    if len(valid) < 2:
        return None
    xs = [math.log(x) for x, _ in valid]
    ys = [math.log(y) for _, y in valid]
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    denominator = sum((value - mean_x) ** 2 for value in xs)
    if denominator <= 0:
        return None
    return sum(
        (x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True)
    ) / denominator


def safe_ratio(numerator: Optional[float], denominator: Optional[float]):
    if numerator is None or denominator is None or abs(denominator) <= 1e-30:
        return None
    return numerator / denominator


def vector_coherence(vectors: list[torch.Tensor]) -> tuple[Optional[float], float, float]:
    if not vectors:
        return None, 0.0, 0.0
    stacked = torch.stack([value.double() for value in vectors])
    numerator = float(stacked.mean(dim=0).square().sum().item())
    denominator = float(stacked.square().sum(dim=1).mean().item())
    return safe_ratio(numerator, denominator), numerator, denominator


def cosine_parts(left: torch.Tensor, right: torch.Tensor) -> tuple[float, float, float]:
    left64 = left.double()
    right64 = right.double()
    return (
        float((left64 * right64).sum().item()),
        float(left64.square().sum().item()),
        float(right64.square().sum().item()),
    )


def cosine_from_parts(dot: float, left_sq: float, right_sq: float):
    denominator = math.sqrt(max(0.0, left_sq) * max(0.0, right_sq))
    return safe_ratio(dot, denominator)


def backward_diagnostic_minibatch(
    model,
    cpu_batches,
    device: torch.device,
    optimizer,
    max_grad_norm: float,
) -> tuple[float, float, float]:
    optimizer.zero_grad(set_to_none=True)
    total_sequences = sum(int(batch["input_ids"].shape[0]) for batch in cpu_batches)
    mean_loss = 0.0
    for cpu_batch in cpu_batches:
        batch_size = int(cpu_batch["input_ids"].shape[0])
        batch = move_batch(cpu_batch, device)
        with autocast_context(device):
            loss = forward_loss(model, batch)
        weight = batch_size / total_sequences
        mean_loss += float(loss.detach().float().item()) * weight
        (loss * weight).backward()
        del batch, loss

    if max_grad_norm > 0:
        norm_tensor = torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_grad_norm
        )
        raw_norm = float(norm_tensor.detach().float().item())
        clip_coefficient = min(1.0, max_grad_norm / (raw_norm + 1e-6))
    else:
        raw_norm = math.sqrt(
            sum(
                float(parameter.grad.float().square().sum(dtype=torch.float64).item())
                for parameter in model.parameters()
                if parameter.grad is not None
            )
        )
        clip_coefficient = 1.0
    return mean_loss, raw_norm, clip_coefficient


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
    all_handles = selected_handles(model, None)
    checkpoint_alpha_dtypes = restore_checkpoint_alpha_dtypes(
        checkpoint, all_handles
    )
    handles = selected_handles(model, args.include_regex)
    optimizer, trainer, training_args = restore_checkpoint_optimizer(model, checkpoint)
    groups = optimizer_groups_by_parameter(optimizer)
    layer_samples = make_layer_samples(handles, args.samples_per_layer)

    for layer in layer_samples:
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

    max_grad_norm = float(getattr(training_args, "max_grad_norm", 0.0))
    numeric_paths = ("training_dtype", "fp32_latent")
    batch_rows: list[dict] = []
    layer_scale_rows: list[dict] = []
    minibatch_rows: list[dict] = []
    aggregate_raw: dict[tuple, dict] = defaultdict(empty_metric_raw)
    layer_aggregate_raw: dict[tuple, dict] = defaultdict(empty_metric_raw)
    latent_vectors: dict[str, list[torch.Tensor]] = defaultdict(list)
    jump_vectors: dict[str, list[torch.Tensor]] = defaultdict(list)

    learning_rates = sorted({float(group["lr"]) for group in optimizer.param_groups})
    print(
        f"Checkpoint {step}: {args.num_minibatches} independent minibatches, "
        f"{args.sequences_per_minibatch} sequences each; lr={learning_rates}; "
        f"layers={len(layer_samples)}."
    )

    for batch_index, cpu_batches in enumerate(diagnostic_batches):
        loss, raw_grad_norm, clip_coefficient = backward_diagnostic_minibatch(
            model, cpu_batches, device, optimizer, max_grad_norm
        )
        minibatch_rows.append(
            {
                "minibatch": batch_index,
                "loss": loss,
                "raw_gradient_norm": raw_grad_norm,
                "gradient_clip_coefficient": clip_coefficient,
            }
        )
        batch_raw: dict[tuple, dict] = defaultdict(empty_metric_raw)

        for layer in layer_samples:
            delta_weight = sampled_adamw_delta(
                layer.weight,
                layer.flat_indices,
                groups[id(layer.weight)],
                optimizer.state[layer.weight],
            )
            delta_alpha = sampled_adamw_delta(
                layer.alpha,
                layer.row_indices,
                groups[id(layer.alpha)],
                optimizer.state[layer.alpha],
            )
            for numeric_path in numeric_paths:
                for alpha_mode in args.alpha_modes:
                    for scale in args.step_scales:
                        raw, effective_delta, jump = layer_step_metrics(
                            layer,
                            delta_weight,
                            delta_alpha,
                            scale,
                            numeric_path,
                            alpha_mode,
                        )
                        key = (numeric_path, alpha_mode, scale)
                        layer_key = (layer.name, numeric_path, alpha_mode, scale)
                        add_metric_raw(batch_raw[key], raw)
                        add_metric_raw(aggregate_raw[key], raw)
                        add_metric_raw(layer_aggregate_raw[layer_key], raw)
                        layer_scale_rows.append(
                            {
                                "minibatch": batch_index,
                                "layer_name": layer.name,
                                "numeric_path": numeric_path,
                                "alpha_mode": alpha_mode,
                                "step_scale": scale,
                                **finalize_metric_raw(raw),
                            }
                        )
                        if (
                            numeric_path == MAIN_NUMERIC_PATH
                            and alpha_mode == args.primary_alpha_mode
                            and scale == 1.0
                        ):
                            latent_vectors[layer.name].append(effective_delta)
                            jump_vectors[layer.name].append(jump)
            del delta_weight, delta_alpha

        for (numeric_path, alpha_mode, scale), raw in sorted(batch_raw.items()):
            batch_rows.append(
                {
                    "minibatch": batch_index,
                    "numeric_path": numeric_path,
                    "alpha_mode": alpha_mode,
                    "step_scale": scale,
                    **finalize_metric_raw(raw),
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

    for layer in layer_samples:
        if len(latent_vectors[layer.name]) != args.num_minibatches:
            raise RuntimeError(
                f"Expected {args.num_minibatches} primary latent vectors for "
                f"{layer.name}, found {len(latent_vectors[layer.name])}"
            )
        if len(jump_vectors[layer.name]) != args.num_minibatches:
            raise RuntimeError(
                f"Expected {args.num_minibatches} primary jump vectors for "
                f"{layer.name}, found {len(jump_vectors[layer.name])}"
            )

    aggregate_rows = []
    global_scale_points: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    for (numeric_path, alpha_mode, scale), raw in sorted(aggregate_raw.items()):
        metrics = finalize_metric_raw(raw)
        metrics["represented_weights"] //= args.num_minibatches
        metrics["sampled_weights"] //= args.num_minibatches
        metrics["estimated_effective_latent_changes"] /= args.num_minibatches
        metrics["estimated_transitions"] /= args.num_minibatches
        aggregate_rows.append(
            {
                "numeric_path": numeric_path,
                "alpha_mode": alpha_mode,
                "step_scale": scale,
                **metrics,
            }
        )
        global_scale_points[(numeric_path, alpha_mode)].append(
            (scale, metrics["jump_energy"])
        )

    layer_metrics_rows = []
    layer_scale_points: dict[tuple[str, str, str], list[tuple[float, float]]] = defaultdict(list)
    for (layer_name, numeric_path, alpha_mode, scale), raw in sorted(
        layer_aggregate_raw.items()
    ):
        metrics = finalize_metric_raw(raw)
        layer_scale_points[(layer_name, numeric_path, alpha_mode)].append(
            (scale, metrics["jump_energy"])
        )

    global_latent_numerator = 0.0
    global_latent_denominator = 0.0
    global_jump_numerator = 0.0
    global_jump_denominator = 0.0
    layer_expansion = {layer.name: layer.expansion for layer in layer_samples}
    layer_coherence: dict[str, dict] = {}
    for layer in layer_samples:
        latent_c, latent_num, latent_den = vector_coherence(latent_vectors[layer.name])
        jump_c, jump_num, jump_den = vector_coherence(jump_vectors[layer.name])
        expansion = layer.expansion
        global_latent_numerator += latent_num * expansion
        global_latent_denominator += latent_den * expansion
        global_jump_numerator += jump_num * expansion
        global_jump_denominator += jump_den * expansion
        layer_coherence[layer.name] = {
            "latent_update_coherence": latent_c,
            "quantized_jump_coherence": jump_c,
            "jump_over_latent_coherence": safe_ratio(jump_c, latent_c),
        }

    global_latent_coherence = safe_ratio(
        global_latent_numerator, global_latent_denominator
    )
    global_jump_coherence = safe_ratio(global_jump_numerator, global_jump_denominator)

    pairwise_rows = []
    layer_pair_accumulator: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for left_index in range(args.num_minibatches):
        for right_index in range(left_index + 1, args.num_minibatches):
            latent_dot = latent_left_sq = latent_right_sq = 0.0
            jump_dot = jump_left_sq = jump_right_sq = 0.0
            intersection = union = opposite = shared = 0.0
            for layer in layer_samples:
                expansion = layer_expansion[layer.name]
                left_w = latent_vectors[layer.name][left_index]
                right_w = latent_vectors[layer.name][right_index]
                left_j = jump_vectors[layer.name][left_index]
                right_j = jump_vectors[layer.name][right_index]
                w_parts = cosine_parts(left_w, right_w)
                j_parts = cosine_parts(left_j, right_j)
                latent_dot += w_parts[0] * expansion
                latent_left_sq += w_parts[1] * expansion
                latent_right_sq += w_parts[2] * expansion
                jump_dot += j_parts[0] * expansion
                jump_left_sq += j_parts[1] * expansion
                jump_right_sq += j_parts[2] * expansion
                left_support = left_j != 0
                right_support = right_j != 0
                layer_intersection = float(
                    torch.count_nonzero(left_support & right_support).item()
                )
                layer_union = float(
                    torch.count_nonzero(left_support | right_support).item()
                )
                layer_opposite = float(
                    torch.count_nonzero(
                        left_support & right_support & (left_j.sign() != right_j.sign())
                    ).item()
                )
                intersection += layer_intersection * expansion
                union += layer_union * expansion
                opposite += layer_opposite * expansion
                shared += layer_intersection * expansion

                layer_w_cos = cosine_from_parts(*w_parts)
                layer_j_cos = cosine_from_parts(*j_parts)
                layer_jaccard = safe_ratio(layer_intersection, layer_union)
                layer_opposite_rate = safe_ratio(layer_opposite, layer_intersection)
                if layer_w_cos is not None:
                    layer_pair_accumulator[layer.name]["latent_cosine"].append(layer_w_cos)
                if layer_j_cos is not None:
                    layer_pair_accumulator[layer.name]["jump_cosine"].append(layer_j_cos)
                if layer_jaccard is not None:
                    layer_pair_accumulator[layer.name]["support_jaccard"].append(
                        layer_jaccard
                    )
                if layer_opposite_rate is not None:
                    layer_pair_accumulator[layer.name]["opposite_sign_rate"].append(
                        layer_opposite_rate
                    )

            pairwise_rows.append(
                {
                    "left_minibatch": left_index,
                    "right_minibatch": right_index,
                    "latent_update_cosine": cosine_from_parts(
                        latent_dot, latent_left_sq, latent_right_sq
                    ),
                    "quantized_jump_cosine": cosine_from_parts(
                        jump_dot, jump_left_sq, jump_right_sq
                    ),
                    "jump_support_jaccard": safe_ratio(intersection, union),
                    "opposite_sign_rate_on_shared_support": safe_ratio(opposite, shared),
                    "estimated_shared_jump_support": shared,
                    "estimated_union_jump_support": union,
                }
            )

    for (layer_name, numeric_path, alpha_mode), points in sorted(
        layer_scale_points.items()
    ):
        row = {
            "layer_name": layer_name,
            "numeric_path": numeric_path,
            "alpha_mode": alpha_mode,
            "jump_energy_scaling_gamma": fit_log_slope(points),
        }
        if (
            numeric_path == MAIN_NUMERIC_PATH
            and alpha_mode == args.primary_alpha_mode
        ):
            row.update(layer_coherence[layer_name])
            pair_metrics = layer_pair_accumulator[layer_name]
            for source, target in (
                ("latent_cosine", "mean_pairwise_latent_update_cosine"),
                ("jump_cosine", "mean_pairwise_quantized_jump_cosine"),
                ("support_jaccard", "mean_pairwise_jump_support_jaccard"),
                ("opposite_sign_rate", "mean_pairwise_opposite_sign_rate"),
            ):
                values = pair_metrics[source]
                row[target] = sum(values) / len(values) if values else None
        layer_metrics_rows.append(row)

    pairwise_means = {}
    for key in (
        "latent_update_cosine",
        "quantized_jump_cosine",
        "jump_support_jaccard",
        "opposite_sign_rate_on_shared_support",
    ):
        values = [row[key] for row in pairwise_rows if row[key] is not None]
        pairwise_means[f"mean_pairwise_{key}"] = (
            sum(values) / len(values) if values else None
        )

    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else checkpoint / "minibatch_quantized_jump_coherence"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts = {
        "minibatches_csv": str(output_dir / "minibatches.csv"),
        "batch_scale_metrics_csv": str(output_dir / "batch_scale_metrics.csv"),
        "aggregate_scale_metrics_csv": str(
            output_dir / "aggregate_scale_metrics.csv"
        ),
        "pairwise_coherence_csv": str(output_dir / "pairwise_coherence.csv"),
        "layer_metrics_csv": str(output_dir / "layer_metrics.csv"),
        "layer_scale_metrics_csv": str(output_dir / "layer_scale_metrics.csv"),
    }
    main_scale_rows = [
        row
        for row in aggregate_rows
        if row["numeric_path"] == MAIN_NUMERIC_PATH
        and row["alpha_mode"] == args.primary_alpha_mode
    ]
    result = {
        "analysis_version": 4,
        "checkpoint": str(checkpoint),
        "experiment": checkpoint.parent.name,
        "checkpoint_step": step,
        "run_config": str(run_config_path),
        "w_bits": int(model_args["w_bits"]),
        "weight_quantizer": getattr(handles[0].module, "weight_quantizer", None),
        "probe_definition": (
            "Independent minibatches at one unchanged checkpoint; each update is "
            "reconstructed from the checkpoint AdamW moments and clipped gradient."
        ),
        "primary_alpha_mode": args.primary_alpha_mode,
        "primary_result_definition": (
            "training_dtype + updated alpha: "
            "Q_alpha_next(W_next)-Q_alpha_old(W_old), the actual quantized-weight "
            "displacement produced by the reconstructed AdamW step."
            if args.primary_alpha_mode == "updated"
            else
            "training_dtype + fixed alpha: "
            "Q_alpha_old(W_next)-Q_alpha_old(W_old), a counterfactual control."
        ),
        "interpretation_warning": (
            "This is a deterministic checkpoint-state diagnostic using future "
            "streaming data, not a replay of the original distributed next step. "
            "Updated-alpha uses the alpha dtype saved in the checkpoint."
        ),
        "device": args.device,
        "model_dtype": str(next(model.parameters()).dtype),
        "checkpoint_alpha_dtype_numel": checkpoint_alpha_dtypes,
        "seed": args.seed,
        "num_minibatches": args.num_minibatches,
        "sequences_per_minibatch": args.sequences_per_minibatch,
        "micro_batch_size": args.micro_batch_size,
        "block_size": args.block_size,
        "samples_per_layer": args.samples_per_layer,
        "step_scales": args.step_scales,
        "alpha_modes": args.alpha_modes,
        "numeric_paths": list(numeric_paths),
        "include_regex": args.include_regex,
        "selected_quantized_layers": len(layer_samples),
        "data_cursor": data_cursor,
        "optimizer": {
            "class": type(optimizer).__name__,
            "state_parameter_count": len(optimizer.state),
            "learning_rates": learning_rates,
            "max_grad_norm": max_grad_norm,
        },
        "main_metrics": {
            "latent_update_coherence": global_latent_coherence,
            "quantized_jump_coherence": global_jump_coherence,
            "jump_over_latent_coherence": safe_ratio(
                global_jump_coherence, global_latent_coherence
            ),
            "jump_energy_scaling_gamma": fit_log_slope(
                global_scale_points[(MAIN_NUMERIC_PATH, args.primary_alpha_mode)]
            ),
            **pairwise_means,
            "scale_curve": main_scale_rows,
        },
        "all_scaling_gamma": {
            f"{numeric_path}/{alpha_mode}": fit_log_slope(points)
            for (numeric_path, alpha_mode), points in sorted(global_scale_points.items())
        },
        "artifacts": artifacts,
    }
    json_path = output_dir / "minibatch_quantized_jump_coherence.json"
    write_csv(Path(artifacts["minibatches_csv"]), minibatch_rows)
    write_csv(Path(artifacts["batch_scale_metrics_csv"]), batch_rows)
    write_csv(Path(artifacts["aggregate_scale_metrics_csv"]), aggregate_rows)
    write_csv(Path(artifacts["pairwise_coherence_csv"]), pairwise_rows)
    write_csv(Path(artifacts["layer_metrics_csv"]), layer_metrics_rows)
    write_csv(Path(artifacts["layer_scale_metrics_csv"]), layer_scale_rows)
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print(json.dumps(result["main_metrics"], indent=2))
    print(f"Wrote {json_path}")

    optimizer.zero_grad(set_to_none=True)
    del trainer, optimizer, diagnostic_batches, layer_samples
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
