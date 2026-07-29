"""Measure q-space descent residuals after one real training step.

This uses either the checkpoint's native backward rule or an explicit
same-state STE/AQG override, together with the restored optimizer state,
learned alpha, gradient clipping, and a real optimizer.step(). It does not
subtract adjacent saved checkpoints and does not construct a fixed-alpha
endpoint.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch
import transformers

from analyze_checkpoint_surrogate_hessian_spectrum import build_checkpoint_streaming_batches
from analyze_minibatch_quantized_jump_coherence import restore_checkpoint_alpha_dtypes
from analyze_one_step_qat_optimization_fidelity import (
    autocast_context,
    checkpoint_step,
    collate_micro_batches,
    forward_loss,
    mean_fixed_loss,
    move_batch,
    override_all_quantized_weights,
    restore_checkpoint_optimizer,
    selected_handles,
    snapshot_full_quantized_weights,
)
from analyze_one_step_residual_directional_exposure import (
    execute_checkpoint_optimizer_step,
    snapshot_selected_endpoints,
)
from analyze_winq_gradient_contribution import load_model, load_run_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num_sequences", type=int, default=1)
    parser.add_argument("--micro_batch_size", type=int, default=1)
    parser.add_argument("--block_size", type=int, default=2048)
    parser.add_argument("--include_regex", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cache_dir", default=None)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--qat_baseline_override",
        choices=("native", "ste", "aqg"),
        default="native",
        help=(
            "Backward rule for the reconstructed step. The hard forward "
            "quantizer, checkpoint parameters, batch, and AdamW state remain "
            "unchanged."
        ),
    )
    parser.add_argument(
        "--gradient_output_dir",
        default=None,
        help=(
            "Optional directory, normally inside the source checkpoint, in "
            "which layer-sharded q-space and native surrogate gradients are "
            "saved for reuse."
        ),
    )
    parser.add_argument(
        "--gradient_storage_dtype",
        choices=("float32", "bfloat16", "float16"),
        default="bfloat16",
        help="On-disk dtype for saved gradient tensors.",
    )
    parser.add_argument(
        "--aqg_sigma_step_ratio_override",
        type=float,
        default=None,
        help=(
            "Optional AQG Gaussian width in quantization-step units. This is "
            "applied only to the analysis model and does not alter checkpoint "
            "files."
        ),
    )
    parser.add_argument(
        "--negative_curvature_magnitude",
        type=float,
        default=None,
        help=(
            "Optional gamma=-lambda_min(H)>=0 for a separately measured, "
            "scope-compatible q-space Hessian. When supplied together with "
            "--positive_curvature_max, emit the single-step saddle metrics."
        ),
    )
    parser.add_argument(
        "--positive_curvature_max",
        type=float,
        default=None,
        help=(
            "Optional L_+=max(lambda_max(H),0)>=0 for a separately measured, "
            "scope-compatible q-space Hessian."
        ),
    )
    parser.add_argument(
        "--skip_q_hessian_quadratic_form",
        action="store_true",
        help=(
            "Skip the expensive hard-Q Hessian quadratic form "
            "DeltaQ^T H_Q DeltaQ. By default it is measured on the same "
            "diagnostic objective after the real optimizer step."
        ),
    )
    args = parser.parse_args()
    if args.num_sequences <= 0 or args.micro_batch_size <= 0:
        parser.error("batch sizes must be positive")
    if args.num_sequences % args.micro_batch_size:
        parser.error("--num_sequences must be divisible by --micro_batch_size")
    if (args.negative_curvature_magnitude is None) != (
        args.positive_curvature_max is None
    ):
        parser.error(
            "--negative_curvature_magnitude and --positive_curvature_max "
            "must be supplied together"
        )
    if (
        args.negative_curvature_magnitude is not None
        and args.negative_curvature_magnitude < 0.0
    ):
        parser.error("--negative_curvature_magnitude must be nonnegative")
    if (
        args.positive_curvature_max is not None
        and args.positive_curvature_max < 0.0
    ):
        parser.error("--positive_curvature_max must be nonnegative")
    return args


def batch_sha256(batches: list[dict[str, torch.Tensor]]) -> str:
    digest = hashlib.sha256()
    for batch in batches:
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
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def storage_dtype(name: str) -> torch.dtype:
    return {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }[name]


def atomic_torch_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def selected_surrogate_parameter_names(model, handles):
    name_by_id = {
        id(parameter): name for name, parameter in model.named_parameters()
    }
    layers = []
    selected_names = set()
    for handle in handles:
        weight_name = name_by_id.get(id(handle.weight))
        if weight_name is None:
            raise KeyError(f"No model parameter name for {handle.name}.weight")
        scale = getattr(handle.module, "weight_clip_val", None)
        scale_name = (
            name_by_id.get(id(scale))
            if isinstance(scale, torch.nn.Parameter)
            else None
        )
        if isinstance(scale, torch.nn.Parameter) and scale_name is None:
            raise KeyError(
                f"No model parameter name for {handle.name}.weight_clip_val"
            )
        selected_names.add(weight_name)
        if scale_name is not None:
            selected_names.add(scale_name)
        layers.append(
            {
                "layer_name": handle.name,
                "weight_parameter_name": weight_name,
                "scale_parameter_name": scale_name,
            }
        )
    return layers, selected_names


@torch.no_grad()
def snapshot_raw_gradients(
    model,
    selected_names: set[str],
) -> dict[str, torch.Tensor]:
    gradients = {}
    for name, parameter in model.named_parameters():
        if name not in selected_names:
            continue
        if parameter.grad is None:
            raise RuntimeError(f"Native backward produced no gradient for {name}")
        gradients[name] = parameter.grad.detach().float().cpu().clone()
    missing = selected_names - set(gradients)
    if missing:
        raise RuntimeError(f"Missing native surrogate gradients: {sorted(missing)}")
    return gradients


@torch.no_grad()
def snapshot_model_parameters(model) -> dict[str, torch.Tensor]:
    """Keep the pre-step model endpoint on CPU for a q-only loss comparison."""

    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters()
    }


@torch.no_grad()
def restore_model_parameters(
    model, snapshot: dict[str, torch.Tensor]
) -> None:
    for name, parameter in model.named_parameters():
        if name not in snapshot:
            raise KeyError(f"Pre-step parameter snapshot is missing {name}")
        parameter.copy_(snapshot[name].to(device=parameter.device))


@torch.no_grad()
def deterministic_training_mode_loss(
    model,
    batches,
    device: torch.device,
    seed: int,
) -> float:
    """Evaluate the training-mode objective with a reproducible RNG stream."""

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model.train()
    value, _ = mean_fixed_loss(model, batches, device)
    return value


@contextmanager
def independent_quantized_weight_leaves(model, handles, old_quantized, device):
    """Replace hard weights by independent FP32 leaves to obtain grad_Q L."""

    restoration = []
    requires_grad = [(parameter, parameter.requires_grad) for parameter in model.parameters()]
    leaves = {}
    try:
        for parameter, _ in requires_grad:
            parameter.requires_grad_(False)
        for handle in handles:
            module = handle.module
            had_override = "quantized_weight" in module.__dict__
            previous = module.__dict__.get("quantized_weight")
            leaf = old_quantized[handle.name].to(device=device, dtype=torch.float32)
            leaf.requires_grad_(True)
            leaves[handle.name] = leaf

            def q_weight(dtype=None, apply_noise=False, apply_winq_noise=False, leaf=leaf, **_kwargs):
                del apply_noise, apply_winq_noise
                return leaf.to(dtype=dtype or leaf.dtype)

            module.quantized_weight = q_weight
            restoration.append((module, had_override, previous))
        yield leaves
    finally:
        for module, had_override, previous in reversed(restoration):
            if had_override:
                module.__dict__["quantized_weight"] = previous
            else:
                module.__dict__.pop("quantized_weight", None)
        for parameter, value in requires_grad:
            parameter.requires_grad_(value)
        if device.type == "cuda":
            torch.cuda.empty_cache()


def quantized_weight_gradients(model, handles, old_quantized, batches, device):
    """Compute g_Q = grad_Q L(Q_old) on the optimizer-step batch."""

    model.train()
    total = sum(int(batch["input_ids"].shape[0]) for batch in batches)
    with independent_quantized_weight_leaves(model, handles, old_quantized, device) as leaves:
        for batch_cpu in batches:
            batch_size = int(batch_cpu["input_ids"].shape[0])
            batch = move_batch(batch_cpu, device)
            with autocast_context(device):
                loss = forward_loss(model, batch)
            (loss * (batch_size / total)).backward()
            del batch, loss
        gradients = {}
        for name, leaf in leaves.items():
            if leaf.grad is None:
                raise RuntimeError(f"No quantized-space gradient for {name}")
            gradients[name] = leaf.grad.detach().cpu().clone()
    model.zero_grad(set_to_none=True)
    return gradients


def quantized_weight_hessian_quadratic_form(
    model,
    handles,
    old_quantized,
    new_quantized,
    batches,
    device: torch.device,
) -> dict:
    """Measure DeltaQ^T Hessian_Q L(Q_old) DeltaQ by one HVP operator call.

    The diagnostic objective can be microbatched. Since its loss is the
    sample-weighted mean, averaging each microbatch quadratic form is exactly
    equivalent to applying the Hessian of the full diagnostic objective.
    """

    model.train()
    total_samples = sum(
        int(batch["input_ids"].shape[0]) for batch in batches
    )
    if total_samples <= 0:
        raise RuntimeError("Cannot measure a Hessian on an empty batch")
    directions_cpu = {
        handle.name: (
            new_quantized[handle.name].float()
            - old_quantized[handle.name].float()
        )
        for handle in handles
    }
    direction_numel = sum(
        direction.numel() for direction in directions_cpu.values()
    )
    direction_squared_norm = sum(
        float(direction.square().sum(dtype=torch.float64).item())
        for direction in directions_cpu.values()
    )
    weighted_quadratic_form = 0.0
    batch_quadratic_forms = []
    with independent_quantized_weight_leaves(
        model, handles, old_quantized, device
    ) as leaves:
        leaf_tuple = tuple(leaves[handle.name] for handle in handles)
        directions = tuple(
            directions_cpu[handle.name].to(
                device=device, dtype=torch.float32
            )
            for handle in handles
        )
        for batch_cpu in batches:
            batch_size = int(batch_cpu["input_ids"].shape[0])
            batch = move_batch(batch_cpu, device)
            attention_context = nullcontext()
            if device.type == "cuda":
                try:
                    from torch.nn.attention import SDPBackend, sdpa_kernel

                    attention_context = sdpa_kernel(SDPBackend.MATH)
                except (ImportError, AttributeError):
                    attention_context = nullcontext()
            with attention_context:
                with autocast_context(device):
                    loss = forward_loss(model, batch)
            gradients = torch.autograd.grad(
                loss,
                leaf_tuple,
                create_graph=True,
                retain_graph=True,
                allow_unused=True,
            )
            directional_gradient = sum(
                (
                    gradient * direction
                ).sum()
                for gradient, direction in zip(
                    gradients, directions, strict=True
                )
                if gradient is not None
            )
            if (
                not isinstance(directional_gradient, torch.Tensor)
                or not directional_gradient.requires_grad
            ):
                batch_quadratic_form = 0.0
            else:
                raw_hvp = torch.autograd.grad(
                    directional_gradient,
                    leaf_tuple,
                    create_graph=False,
                    retain_graph=False,
                    allow_unused=True,
                )
                batch_quadratic_form = sum(
                    float(
                        (hvp.detach().float() * direction)
                        .sum(dtype=torch.float64)
                        .item()
                    )
                    for hvp, direction in zip(
                        raw_hvp, directions, strict=True
                    )
                    if hvp is not None
                )
                del raw_hvp
            if not math.isfinite(batch_quadratic_form):
                raise FloatingPointError(
                    "Non-finite hard-Q Hessian quadratic form on diagnostic "
                    f"microbatch {len(batch_quadratic_forms)}"
                )
            batch_weight = batch_size / total_samples
            weighted_quadratic_form += (
                batch_weight * batch_quadratic_form
            )
            batch_quadratic_forms.append(batch_quadratic_form)
            del batch, loss, gradients, directional_gradient
            model.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
        del directions, leaf_tuple
    model.zero_grad(set_to_none=True)
    rayleigh_quotient = (
        weighted_quadratic_form / direction_squared_norm
        if direction_squared_norm > 0.0
        else None
    )
    return {
        "q_hessian_quadratic_form": weighted_quadratic_form,
        "negative_q_hessian_quadratic_form": (
            -weighted_quadratic_form
        ),
        "q_update_hessian_rayleigh_quotient": rayleigh_quotient,
        "q_hessian_quadratic_form_per_parameter": (
            weighted_quadratic_form / direction_numel
            if direction_numel > 0
            else None
        ),
        "q_hessian_quadratic_form_batch_values": batch_quadratic_forms,
        "q_hessian_quadratic_form_num_microbatches": len(
            batch_quadratic_forms
        ),
        "q_hessian_quadratic_form_measured": True,
    }


@torch.no_grad()
def measure(
    handles,
    old_weights,
    old_quantized,
    q_gradients,
    learning_rate: float,
    clip_coefficient: float,
    device: torch.device,
):
    dimension = 0
    w_sq = q_sq = raw_e_sq = g_sq = descent_e_sq = clipped_e_sq = q_w_dot = q_g_dot = 0.0
    rows = []
    for handle in handles:
        name = handle.name
        handle.reset_noise()
        old_w = old_weights[name].to(device=device).float()
        old_q = old_quantized[name].to(device=device).float()
        new_w = handle.weight.detach().float()
        new_q = handle.quantized_weight().detach().float()
        delta_w = new_w - old_w
        delta_q = new_q - old_q
        q_gradient = q_gradients[name].to(device=device).float()
        raw_residual = delta_q - delta_w
        ideal_descent = -learning_rate * q_gradient
        clipped_ideal_descent = ideal_descent * clip_coefficient
        descent_residual = delta_q - ideal_descent
        clipped_descent_residual = delta_q - clipped_ideal_descent
        layer_w_sq = float(delta_w.square().sum(dtype=torch.float64).item())
        layer_q_sq = float(delta_q.square().sum(dtype=torch.float64).item())
        layer_raw_e_sq = float(raw_residual.square().sum(dtype=torch.float64).item())
        layer_g_sq = float(q_gradient.square().sum(dtype=torch.float64).item())
        layer_descent_e_sq = float(descent_residual.square().sum(dtype=torch.float64).item())
        layer_clipped_e_sq = float(clipped_descent_residual.square().sum(dtype=torch.float64).item())
        layer_dot = float((delta_q * delta_w).sum(dtype=torch.float64).item())
        layer_q_g_dot = float((delta_q * q_gradient).sum(dtype=torch.float64).item())
        n = raw_residual.numel()
        dimension += n
        w_sq += layer_w_sq
        q_sq += layer_q_sq
        raw_e_sq += layer_raw_e_sq
        g_sq += layer_g_sq
        descent_e_sq += layer_descent_e_sq
        clipped_e_sq += layer_clipped_e_sq
        q_w_dot += layer_dot
        q_g_dot += layer_q_g_dot
        rows.append({
            "layer_name": name,
            "numel": n,
            "q_directional_derivative": layer_q_g_dot,
            "q_directional_derivative_per_parameter": layer_q_g_dot / n,
            "delta_q_negative_q_gradient_cosine": (
                -layer_q_g_dot / math.sqrt(layer_q_sq * layer_g_sq)
                if layer_q_sq and layer_g_sq
                else None
            ),
            "effective_latent_update_energy": layer_w_sq / n,
            "actual_quantized_update_energy": layer_q_sq / n,
            "raw_actual_update_residual_energy": layer_raw_e_sq / n,
            "q_gradient_energy": layer_g_sq / n,
            "descent_residual_energy": layer_descent_e_sq / n,
            "clip_scaled_descent_residual_energy": layer_clipped_e_sq / n,
            "effective_latent_update_rms": math.sqrt(layer_w_sq / n),
            "actual_quantized_update_rms": math.sqrt(layer_q_sq / n),
            "raw_actual_update_residual_rms": math.sqrt(layer_raw_e_sq / n),
            "descent_residual_rms": math.sqrt(layer_descent_e_sq / n),
            "clip_scaled_descent_residual_rms": math.sqrt(layer_clipped_e_sq / n),
        })
    if dimension == 0:
        raise RuntimeError("No selected quantized weights")
    q_gradient_squared_norm = g_sq
    q_effective_step_size = (
        -q_g_dot / q_gradient_squared_norm
        if q_gradient_squared_norm > 0.0
        else None
    )
    orthogonal_sq = None
    orthogonal_g_dot = None
    if q_effective_step_size is not None:
        # Compute the exact projection from already accumulated FP64 scalar
        # products. This avoids a second quantizer call and therefore cannot
        # introduce a different stochastic quantization endpoint.
        orthogonal_sq = max(
            q_sq
            + 2.0 * q_effective_step_size * q_g_dot
            + q_effective_step_size**2 * q_gradient_squared_norm,
            0.0,
        )
        orthogonal_g_dot = (
            q_g_dot + q_effective_step_size * q_gradient_squared_norm
        )
        for row in rows:
            n = int(row["numel"])
            layer_q_sq = float(row["actual_quantized_update_energy"]) * n
            layer_g_sq = float(row["q_gradient_energy"]) * n
            layer_q_g_dot = float(row["q_directional_derivative"])
            layer_orthogonal_sq = max(
                layer_q_sq
                + 2.0 * q_effective_step_size * layer_q_g_dot
                + q_effective_step_size**2 * layer_g_sq,
                0.0,
            )
            layer_orthogonal_g_dot = (
                layer_q_g_dot + q_effective_step_size * layer_g_sq
            )
            layer_aligned_sq = q_effective_step_size**2 * layer_g_sq
            layer_aligned_norm = math.sqrt(layer_aligned_sq)
            layer_orthogonal_norm = math.sqrt(layer_orthogonal_sq)
            row.update(
                {
                    "q_gradient_aligned_update_energy": (
                        layer_aligned_sq / row["numel"]
                    ),
                    "q_gradient_orthogonal_update_energy": (
                        layer_orthogonal_sq / row["numel"]
                    ),
                    "q_gradient_aligned_update_rms": (
                        layer_aligned_norm / math.sqrt(row["numel"])
                    ),
                    "q_gradient_orthogonal_update_rms": (
                        layer_orthogonal_norm / math.sqrt(row["numel"])
                    ),
                    "q_gradient_orthogonal_to_aligned_norm_ratio": (
                        layer_orthogonal_norm / layer_aligned_norm
                        if layer_aligned_norm > 0.0
                        else None
                    ),
                    "q_gradient_orthogonal_inner_product": (
                        layer_orthogonal_g_dot
                    ),
                }
            )

    w_energy, q_energy = w_sq / dimension, q_sq / dimension
    raw_e_energy = raw_e_sq / dimension
    g_energy = g_sq / dimension
    ideal_energy = learning_rate**2 * g_energy
    descent_e_energy = descent_e_sq / dimension
    clipped_e_energy = clipped_e_sq / dimension
    aligned_sq = (
        q_effective_step_size**2 * q_gradient_squared_norm
        if q_effective_step_size is not None
        else None
    )
    aligned_norm = math.sqrt(aligned_sq) if aligned_sq is not None else None
    orthogonal_norm = (
        math.sqrt(orthogonal_sq)
        if orthogonal_sq is not None
        else None
    )
    orthogonal_cosine = (
        orthogonal_g_dot
        / math.sqrt(orthogonal_sq * q_gradient_squared_norm)
        if orthogonal_sq is not None
        and orthogonal_sq > 0.0
        and orthogonal_g_dot is not None
        and q_gradient_squared_norm > 0.0
        else None
    )
    return {
        "dimension": dimension,
        "effective_latent_update_energy": w_energy,
        "actual_quantized_update_energy": q_energy,
        "raw_actual_update_residual_energy": raw_e_energy,
        "q_gradient_energy": g_energy,
        "q_gradient_squared_norm": q_gradient_squared_norm,
        "q_gradient_norm": math.sqrt(q_gradient_squared_norm),
        "actual_quantized_update_squared_norm": q_sq,
        "actual_quantized_update_norm": math.sqrt(q_sq),
        "ideal_q_space_descent_energy": ideal_energy,
        "descent_residual_energy": descent_e_energy,
        "clip_scaled_descent_residual_energy": clipped_e_energy,
        "effective_latent_update_rms": math.sqrt(w_energy),
        "actual_quantized_update_rms": math.sqrt(q_energy),
        "raw_actual_update_residual_rms": math.sqrt(raw_e_energy),
        "ideal_q_space_descent_rms": math.sqrt(ideal_energy),
        "descent_residual_rms": math.sqrt(descent_e_energy),
        "clip_scaled_descent_residual_rms": math.sqrt(clipped_e_energy),
        "descent_residual_to_ideal_energy_ratio": descent_e_energy / ideal_energy if ideal_energy else None,
        "descent_residual_to_ideal_rms_ratio": math.sqrt(descent_e_energy / ideal_energy) if ideal_energy else None,
        "quantized_to_latent_rms_ratio": math.sqrt(q_energy / w_energy) if w_energy else None,
        "q_directional_derivative": q_g_dot,
        "q_directional_derivative_per_parameter": q_g_dot / dimension,
        "first_order_q_space_descent": q_g_dot < 0.0,
        "actual_q_space_effective_step_size": q_effective_step_size,
        "q_gradient_aligned_effective_step_size": q_effective_step_size,
        "q_gradient_aligned_update_squared_norm": aligned_sq,
        "q_gradient_aligned_update_norm": aligned_norm,
        "q_gradient_orthogonal_update_squared_norm": (
            orthogonal_sq
            if orthogonal_sq is not None
            else None
        ),
        "q_gradient_orthogonal_update_norm": orthogonal_norm,
        "orthogonal_residual_norm": orthogonal_norm,
        "q_gradient_orthogonal_to_aligned_norm_ratio": (
            orthogonal_norm / aligned_norm
            if orthogonal_norm is not None
            and aligned_norm is not None
            and aligned_norm > 0.0
            else None
        ),
        "orthogonal_residual_relative_norm": (
            orthogonal_norm / aligned_norm
            if orthogonal_norm is not None
            and aligned_norm is not None
            and aligned_norm > 0.0
            else None
        ),
        "q_gradient_orthogonal_inner_product": (
            orthogonal_g_dot
            if orthogonal_g_dot is not None
            else None
        ),
        "q_gradient_orthogonal_cosine": orthogonal_cosine,
        "delta_q_delta_w_cosine": q_w_dot / math.sqrt(q_sq * w_sq) if q_sq and w_sq else None,
        "delta_q_negative_q_gradient_cosine": -q_g_dot / math.sqrt(q_sq * g_sq) if q_sq and g_sq else None,
    }, rows


@torch.no_grad()
def add_surrogate_linearization_metrics(
    model,
    layer_parameter_names,
    old_model_parameters,
    raw_surrogate_gradients,
    layer_rows,
    device: torch.device,
):
    """Compare the native surrogate prediction with the actual q-space change."""

    parameters = dict(model.named_parameters())
    rows_by_layer = {row["layer_name"]: row for row in layer_rows}
    total_weight_prediction = 0.0
    total_scale_prediction = 0.0
    for layer in layer_parameter_names:
        layer_name = layer["layer_name"]
        weight_name = layer["weight_parameter_name"]
        scale_name = layer["scale_parameter_name"]
        weight = parameters[weight_name]
        old_weight = old_model_parameters[weight_name].to(
            device=weight.device, dtype=torch.float32
        )
        delta_weight = weight.detach().float() - old_weight
        weight_gradient = raw_surrogate_gradients[weight_name].to(
            device=weight.device, dtype=torch.float32
        )
        weight_prediction = float(
            (weight_gradient * delta_weight).sum(dtype=torch.float64).item()
        )
        scale_prediction = 0.0
        if scale_name is not None:
            scale = parameters[scale_name]
            old_scale = old_model_parameters[scale_name].to(
                device=scale.device, dtype=torch.float32
            )
            delta_scale = scale.detach().float() - old_scale
            scale_gradient = raw_surrogate_gradients[scale_name].to(
                device=scale.device, dtype=torch.float32
            )
            scale_prediction = float(
                (scale_gradient * delta_scale)
                .sum(dtype=torch.float64)
                .item()
            )
        surrogate_prediction = weight_prediction + scale_prediction
        row = rows_by_layer[layer_name]
        actual_q_prediction = float(row["q_directional_derivative"])
        error = actual_q_prediction - surrogate_prediction
        denominator = abs(actual_q_prediction) + abs(surrogate_prediction)
        row.update(
            {
                "latent_weight_surrogate_directional_derivative": (
                    weight_prediction
                ),
                "scale_surrogate_directional_derivative": scale_prediction,
                "surrogate_parameter_directional_derivative": (
                    surrogate_prediction
                ),
                "surrogate_linearization_error": error,
                "normalized_alignment_gap": (
                    error / denominator if denominator > 0.0 else 0.0
                ),
                "absolute_normalized_alignment_gap": (
                    abs(error) / denominator if denominator > 0.0 else 0.0
                ),
                "symmetric_relative_surrogate_linearization_error": (
                    2.0 * abs(error) / denominator
                    if denominator > 0.0
                    else 0.0
                ),
                "surrogate_actual_sign_agreement": (
                    actual_q_prediction == 0.0
                    and surrogate_prediction == 0.0
                )
                or actual_q_prediction * surrogate_prediction > 0.0,
            }
        )
        total_weight_prediction += weight_prediction
        total_scale_prediction += scale_prediction

    total_surrogate_prediction = (
        total_weight_prediction + total_scale_prediction
    )
    total_actual_q_prediction = sum(
        float(row["q_directional_derivative"]) for row in layer_rows
    )
    total_error = total_actual_q_prediction - total_surrogate_prediction
    total_denominator = (
        abs(total_actual_q_prediction) + abs(total_surrogate_prediction)
    )
    total_q_gradient_squared_norm = sum(
        float(row["q_gradient_energy"]) * int(row["numel"])
        for row in layer_rows
    )
    signed_calibration_ratio = (
        total_actual_q_prediction / total_surrogate_prediction
        if total_surrogate_prediction != 0.0
        else None
    )
    surrogate_equivalent_q_step_size = (
        -total_surrogate_prediction / total_q_gradient_squared_norm
        if total_q_gradient_squared_norm > 0.0
        else None
    )
    actual_q_step_size = (
        -total_actual_q_prediction / total_q_gradient_squared_norm
        if total_q_gradient_squared_norm > 0.0
        else None
    )
    step_size_identity_error = (
        actual_q_step_size
        - signed_calibration_ratio * surrogate_equivalent_q_step_size
        if actual_q_step_size is not None
        and signed_calibration_ratio is not None
        and surrogate_equivalent_q_step_size is not None
        else None
    )
    return {
        "latent_weight_surrogate_directional_derivative": (
            total_weight_prediction
        ),
        "scale_surrogate_directional_derivative": total_scale_prediction,
        "surrogate_parameter_directional_derivative": (
            total_surrogate_prediction
        ),
        "surrogate_linearization_error": total_error,
        "absolute_surrogate_linearization_error": abs(total_error),
        "normalized_alignment_gap": (
            total_error / total_denominator
            if total_denominator > 0.0
            else 0.0
        ),
        "absolute_normalized_alignment_gap": (
            abs(total_error) / total_denominator
            if total_denominator > 0.0
            else 0.0
        ),
        "symmetric_relative_surrogate_linearization_error": (
            2.0 * abs(total_error) / total_denominator
            if total_denominator > 0.0
            else 0.0
        ),
        "surrogate_actual_sign_agreement": (
            total_actual_q_prediction == 0.0
            and total_surrogate_prediction == 0.0
        )
        or total_actual_q_prediction * total_surrogate_prediction > 0.0,
        "actual_to_surrogate_directional_derivative_ratio": (
            signed_calibration_ratio
        ),
        "signed_surrogate_calibration_ratio": signed_calibration_ratio,
        "surrogate_calibration_magnitude_ratio": (
            abs(signed_calibration_ratio)
            if signed_calibration_ratio is not None
            else None
        ),
        "surrogate_equivalent_q_space_step_size": (
            surrogate_equivalent_q_step_size
        ),
        "surrogate_q_space_effective_step_size": (
            surrogate_equivalent_q_step_size
        ),
        "actual_q_space_effective_step_size": actual_q_step_size,
        "q_gradient_aligned_effective_step_size": actual_q_step_size,
        "q_step_size_calibration_identity_error": step_size_identity_error,
    }


def add_optional_curvature_metrics(
    metrics: dict,
    negative_curvature_magnitude: float | None,
    positive_curvature_max: float | None,
) -> dict:
    """Combine one-step q-space metrics with externally measured Hessian edges."""

    if (
        negative_curvature_magnitude is None
        or positive_curvature_max is None
    ):
        return {
            "negative_curvature_magnitude": None,
            "positive_curvature_max": None,
            "positive_curvature_stability_index": None,
            "positive_curvature_stability_margin": None,
            "negative_curvature_amplification_factor": None,
            "selective_instability_condition": None,
        }
    eta_q = metrics.get("q_gradient_aligned_effective_step_size")
    if eta_q is None:
        raise RuntimeError(
            "Cannot compute curvature metrics because ||grad_Q L|| is zero"
        )
    stability_index = eta_q * positive_curvature_max
    amplification_factor = 1.0 + eta_q * negative_curvature_magnitude
    return {
        "negative_curvature_magnitude": negative_curvature_magnitude,
        "positive_curvature_max": positive_curvature_max,
        "positive_curvature_stability_index": stability_index,
        "positive_curvature_stability_margin": 2.0 - stability_index,
        "negative_curvature_amplification_factor": amplification_factor,
        "selective_instability_condition": (
            0.0 <= stability_index <= 2.0
            and amplification_factor > 1.0
        ),
    }


def save_gradient_artifacts(
    root: Path,
    handles,
    layer_parameter_names,
    q_gradients,
    raw_surrogate_gradients,
    effective_qat_baseline: str,
    dtype_name: str,
    metadata: dict,
) -> dict:
    """Save reusable gradients as one CPU tensor shard per quantized layer."""

    dtype = storage_dtype(dtype_name)
    root.mkdir(parents=True, exist_ok=True)
    q_root = root / "q-gradient"
    surrogate_root = root / f"backward-{effective_qat_baseline}"
    q_root.mkdir(parents=True, exist_ok=True)
    surrogate_root.mkdir(parents=True, exist_ok=True)
    q_manifest_path = q_root / "manifest.json"
    reusable_q_manifest = None
    if q_manifest_path.is_file():
        try:
            candidate = json.loads(
                q_manifest_path.read_text(encoding="utf-8")
            )
        except json.JSONDecodeError:
            candidate = {}
        candidate_layers = candidate.get("layers", [])
        if (
            candidate.get("checkpoint") == metadata.get("checkpoint")
            and candidate.get("diagnostic_data_sha256")
            == metadata.get("diagnostic_data_sha256")
            and candidate.get("storage_dtype") == dtype_name
            and len(candidate_layers) == len(handles)
            and [
                layer.get("layer_name") for layer in candidate_layers
            ]
            == [handle.name for handle in handles]
            and all(Path(layer["file"]).is_file() for layer in candidate_layers)
        ):
            reusable_q_manifest = candidate
    q_layers = (
        list(reusable_q_manifest["layers"])
        if reusable_q_manifest is not None
        else []
    )
    surrogate_layers = []
    q_bytes = (
        int(reusable_q_manifest["estimated_tensor_bytes"])
        if reusable_q_manifest is not None
        else 0
    )
    surrogate_bytes = 0
    for index, (handle, names) in enumerate(
        zip(handles, layer_parameter_names, strict=True)
    ):
        shard_name = f"layer-{index:03d}.pt"
        if reusable_q_manifest is None:
            q_gradient = q_gradients[handle.name].to(
                dtype=dtype
            ).contiguous()
            q_path = q_root / shard_name
            atomic_torch_save(
                {
                    "format_version": 1,
                    "layer_name": handle.name,
                    "gradient_name": "grad_Q",
                    "storage_dtype": dtype_name,
                    "tensor": q_gradient,
                },
                q_path,
            )
            q_bytes += q_gradient.numel() * q_gradient.element_size()
            q_layers.append(
                {
                    "layer_name": handle.name,
                    "file": str(q_path.resolve()),
                    "shape": list(q_gradient.shape),
                }
            )

        weight_name = names["weight_parameter_name"]
        scale_name = names["scale_parameter_name"]
        weight_gradient = raw_surrogate_gradients[weight_name].to(
            dtype=dtype
        ).contiguous()
        scale_gradient = (
            raw_surrogate_gradients[scale_name].to(dtype=dtype).contiguous()
            if scale_name is not None
            else None
        )
        surrogate_path = surrogate_root / shard_name
        atomic_torch_save(
            {
                "format_version": 1,
                "layer_name": handle.name,
                "effective_qat_baseline": effective_qat_baseline,
                "weight_parameter_name": weight_name,
                "scale_parameter_name": scale_name,
                "storage_dtype": dtype_name,
                "latent_weight_gradient": weight_gradient,
                "scale_gradient": scale_gradient,
            },
            surrogate_path,
        )
        surrogate_bytes += (
            weight_gradient.numel() * weight_gradient.element_size()
        )
        if scale_gradient is not None:
            surrogate_bytes += (
                scale_gradient.numel() * scale_gradient.element_size()
            )
        surrogate_layers.append(
            {
                "layer_name": handle.name,
                "file": str(surrogate_path.resolve()),
                "weight_parameter_name": weight_name,
                "scale_parameter_name": scale_name,
            }
        )

    q_manifest = {
        "format_version": 1,
        **metadata,
        "gradient": "grad_Q",
        "storage_dtype": dtype_name,
        "estimated_tensor_bytes": q_bytes,
        "layers": q_layers,
    }
    surrogate_manifest = {
        "format_version": 1,
        **metadata,
        "gradient": "native_surrogate_parameter_gradient",
        "effective_qat_baseline": effective_qat_baseline,
        "storage_dtype": dtype_name,
        "estimated_tensor_bytes": surrogate_bytes,
        "layers": surrogate_layers,
    }
    surrogate_manifest_path = surrogate_root / "manifest.json"
    if reusable_q_manifest is None:
        q_manifest_path.write_text(
            json.dumps(q_manifest, indent=2) + "\n", encoding="utf-8"
        )
    surrogate_manifest_path.write_text(
        json.dumps(surrogate_manifest, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "root": str(root.resolve()),
        "q_gradient_manifest": str(q_manifest_path.resolve()),
        "surrogate_gradient_manifest": str(
            surrogate_manifest_path.resolve()
        ),
        "storage_dtype": dtype_name,
        "estimated_tensor_bytes": q_bytes + surrogate_bytes,
    }


def main() -> None:
    args = parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(args.device)
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    run_config, run_config_path = load_run_config(checkpoint)
    cache_dir = args.cache_dir or run_config["training_args"].get("cache_dir")
    model_args = run_config["model_args"]
    native_qat_baseline = run_config["training_args"].get(
        "qat_baseline", "ste"
    )
    effective_qat_baseline = (
        native_qat_baseline
        if args.qat_baseline_override == "native"
        else args.qat_baseline_override
    )
    analysis_run_config = copy.deepcopy(run_config)
    analysis_run_config["training_args"][
        "qat_baseline"
    ] = effective_qat_baseline
    if args.aqg_sigma_step_ratio_override is not None:
        if args.aqg_sigma_step_ratio_override <= 0.0:
            raise ValueError("--aqg_sigma_step_ratio_override must be positive")
        analysis_run_config["training_args"]["aqg_sigma_step_ratio"] = (
            args.aqg_sigma_step_ratio_override
        )

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args["input_model_name_or_path"],
        cache_dir=cache_dir,
        model_max_length=int(run_config["training_args"].get("model_max_length", args.block_size)),
        padding_side="right",
        add_bos_token=bool(model_args.get("add_bos_token", False)),
        add_eos_token=bool(model_args.get("add_eos_token", False)),
    )
    raw_blocks, data_cursor = build_checkpoint_streaming_batches(
        run_config, tokenizer, checkpoint, args.block_size, args.num_sequences, cache_dir
    )
    cpu_batches = collate_micro_batches(raw_blocks, args.micro_batch_size)
    data_hash = batch_sha256(cpu_batches)

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    model = load_model(
        checkpoint, analysis_run_config, args.device, cache_dir
    )
    all_handles = selected_handles(model, None)
    alpha_dtypes = restore_checkpoint_alpha_dtypes(checkpoint, all_handles)
    handles = selected_handles(model, args.include_regex)
    optimizer, trainer, training_args = restore_checkpoint_optimizer(model, checkpoint)
    selected_weight_ids = {id(handle.weight) for handle in handles}
    selected_learning_rates = {
        float(group["lr"])
        for group in optimizer.param_groups
        if any(id(parameter) in selected_weight_ids for parameter in group["params"])
    }
    if len(selected_learning_rates) != 1:
        raise RuntimeError(
            "Descent residual requires one learning rate for selected weights; "
            f"found {sorted(selected_learning_rates)}"
        )
    learning_rate = next(iter(selected_learning_rates))
    layer_parameter_names, selected_parameter_names = (
        selected_surrogate_parameter_names(model, handles)
    )
    old_model_parameters = snapshot_model_parameters(model)
    old_weights, old_quantized = snapshot_selected_endpoints(handles)
    old_loss = deterministic_training_mode_loss(
        model, cpu_batches, device, args.seed
    )
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    q_gradients = quantized_weight_gradients(
        model, handles, old_quantized, cpu_batches, device
    )
    # Re-establish the same stochastic seed before the real native training step.
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    raw_surrogate_gradients = {}

    def capture_pre_clip_gradients() -> None:
        raw_surrogate_gradients.update(
            snapshot_raw_gradients(model, selected_parameter_names)
        )

    step_metrics = execute_checkpoint_optimizer_step(
        model,
        optimizer,
        training_args,
        cpu_batches,
        device,
        pre_clip_gradient_callback=capture_pre_clip_gradients,
    )
    residual_metrics, layer_rows = measure(
        handles,
        old_weights,
        old_quantized,
        q_gradients,
        learning_rate,
        float(step_metrics["gradient_clip_coefficient"]),
        device,
    )
    surrogate_metrics = add_surrogate_linearization_metrics(
        model,
        layer_parameter_names,
        old_model_parameters,
        raw_surrogate_gradients,
        layer_rows,
        device,
    )
    residual_metrics.update(surrogate_metrics)
    residual_metrics.update(
        add_optional_curvature_metrics(
            residual_metrics,
            args.negative_curvature_magnitude,
            args.positive_curvature_max,
        )
    )
    new_quantized = snapshot_full_quantized_weights(handles)
    post_step_full_model_loss = deterministic_training_mode_loss(
        model, cpu_batches, device, args.seed
    )
    restore_model_parameters(model, old_model_parameters)
    if args.skip_q_hessian_quadratic_form:
        q_hessian_metrics = {
            "q_hessian_quadratic_form": None,
            "negative_q_hessian_quadratic_form": None,
            "q_update_hessian_rayleigh_quotient": None,
            "q_hessian_quadratic_form_per_parameter": None,
            "q_hessian_quadratic_form_batch_values": [],
            "q_hessian_quadratic_form_num_microbatches": 0,
            "q_hessian_quadratic_form_measured": False,
        }
    else:
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed)
        q_hessian_metrics = quantized_weight_hessian_quadratic_form(
            model,
            handles,
            old_quantized,
            new_quantized,
            cpu_batches,
            device,
        )
    residual_metrics.update(q_hessian_metrics)
    with override_all_quantized_weights(handles, new_quantized, device):
        q_new_on_old_model_loss = deterministic_training_mode_loss(
            model, cpu_batches, device, args.seed
        )
    q_only_loss_delta = q_new_on_old_model_loss - old_loss
    full_model_loss_delta = post_step_full_model_loss - old_loss
    q_directional_derivative = float(
        residual_metrics["q_directional_derivative"]
    )
    q_taylor_remainder = q_only_loss_delta - q_directional_derivative
    q_taylor_relative_remainder = (
        abs(q_taylor_remainder) / abs(q_directional_derivative)
        if q_directional_derivative != 0.0
        else None
    )
    q_finite_to_first_order_ratio = (
        q_only_loss_delta / q_directional_derivative
        if q_directional_derivative != 0.0
        else None
    )
    q_hessian_quadratic_form = residual_metrics[
        "q_hessian_quadratic_form"
    ]
    q_second_order_prediction = (
        q_directional_derivative + 0.5 * q_hessian_quadratic_form
        if q_hessian_quadratic_form is not None
        else None
    )
    q_second_order_taylor_remainder = (
        q_only_loss_delta - q_second_order_prediction
        if q_second_order_prediction is not None
        else None
    )
    loss_metrics = {
        "old_model_old_q_loss": old_loss,
        "optimizer_step_pre_update_loss": float(step_metrics["loss"]),
        "optimizer_step_pre_loss_minus_recomputed_old_loss": (
            float(step_metrics["loss"]) - old_loss
        ),
        "old_model_new_q_loss": q_new_on_old_model_loss,
        "post_step_full_model_loss": post_step_full_model_loss,
        "q_only_loss_delta": q_only_loss_delta,
        "full_model_loss_delta": full_model_loss_delta,
        "q_first_order_prediction": q_directional_derivative,
        "q_taylor_remainder": q_taylor_remainder,
        "q_taylor_relative_remainder": q_taylor_relative_remainder,
        "q_finite_to_first_order_ratio": q_finite_to_first_order_ratio,
        "q_second_order_prediction": q_second_order_prediction,
        "q_second_order_taylor_remainder": (
            q_second_order_taylor_remainder
        ),
        "q_first_order_sign_agrees_with_finite_loss_delta": (
            q_only_loss_delta == 0.0
            or q_directional_derivative == 0.0
            or (q_only_loss_delta < 0.0)
            == (q_directional_derivative < 0.0)
        ),
        "q_only_update_decreases_same_batch_loss": q_only_loss_delta < 0.0,
    }

    gradient_artifacts = None
    if args.gradient_output_dir:
        gradient_root = (
            Path(args.gradient_output_dir).expanduser().resolve()
        )
        gradient_artifacts = save_gradient_artifacts(
            gradient_root,
            handles,
            layer_parameter_names,
            q_gradients,
            raw_surrogate_gradients,
            effective_qat_baseline,
            args.gradient_storage_dtype,
            {
                "checkpoint": str(checkpoint),
                "experiment": checkpoint.parent.name,
                "checkpoint_step": checkpoint_step(checkpoint),
                "native_qat_baseline": native_qat_baseline,
                "aqg_sigma_step_ratio": analysis_run_config[
                    "training_args"
                ].get("aqg_sigma_step_ratio", 0.25),
                "gradient_clip_coefficient": float(
                    step_metrics["gradient_clip_coefficient"]
                ),
                "diagnostic_data_sha256": data_hash,
                "num_sequences": args.num_sequences,
                "micro_batch_size": args.micro_batch_size,
                "block_size": args.block_size,
                "seed": args.seed,
            },
        )

    result = {
        "analysis_version": 8,
        "primary_definition": "q directional derivative D_Q = <grad_Q L(Q_old), Delta Q_actual>",
        "surrogate_directional_definition": "D_sur = <native pre-clip surrogate parameter gradient, actual AdamW parameter delta> over latent weights and learned scales",
        "signed_calibration_definition": "c_sur = D_Q / D_sur; when signs agree, C_sur = abs(c_sur)",
        "q_space_step_definition": "eta_Q = -D_Q / ||grad_Q L||^2; eta_sur^Q = -D_sur / ||grad_Q L||^2",
        "orthogonal_decomposition_definition": "Delta Q_actual = -eta_Q*grad_Q L + z with <grad_Q L,z>=0",
        "q_hessian_quadratic_form_definition": "K_Q = -DeltaQ^T Hessian_Q L(Q_old) DeltaQ on the same diagnostic objective and old non-Q model state",
        "curvature_metric_definition": "S=eta_Q*L_plus, stability_margin=2-S, A=1+eta_Q*gamma; emitted only when compatible external Hessian edges are supplied",
        "surrogate_linearization_error_definition": "R_sur = D_Q - D_sur; symmetric relative error = 2*abs(R_sur)/(abs(D_Q)+abs(D_sur))",
        "normalized_alignment_gap_definition": "A_t=(D_Q-D_sur)/(|D_Q|+|D_sur|)",
        "directional_interpretation": "D_Q < 0 is first-order q-space descent; delta_q_negative_q_gradient_cosine > 0 is alignment with -grad_Q L",
        "gradient_definition": "grad_Q is measured with independent hard-quantized-weight leaves on the same diagnostic batch used by the restored native optimizer step",
        "finite_q_loss_definition": "L(old non-Q parameters, Q_new; same batch) - L(old non-Q parameters, Q_old; same batch)",
        "taylor_remainder_definition": "finite q-only loss delta - <grad_Q L(Q_old), Delta Q_actual>",
        "loss_rng_definition": "all compared training-mode loss evaluations restart from the same RNG seed",
        "auxiliary_definition": "raw residual e_raw = Delta Q_actual - Delta W_effective",
        "step_definition": "one real optimizer.step restored from this checkpoint; not a difference between saved checkpoints",
        "descent_reference": "unclipped idealized q-space SGD, matching the stated theory; an actual-clip-scaled auxiliary residual is also reported",
        "checkpoint": str(checkpoint),
        "experiment": checkpoint.parent.name,
        "checkpoint_step": checkpoint_step(checkpoint),
        "run_config": str(run_config_path),
        "native_qat_baseline": native_qat_baseline,
        "effective_qat_baseline": effective_qat_baseline,
        "qat_baseline_override": args.qat_baseline_override,
        "aqg_configuration": {
            "sigma_step_ratio": analysis_run_config["training_args"].get(
                "aqg_sigma_step_ratio", 0.25
            ),
            "gaussian_truncation": analysis_run_config[
                "training_args"
            ].get("aqg_gaussian_truncation", 6.0),
            "analytic_scale_response": analysis_run_config[
                "training_args"
            ].get("aqg_analytic_scale_response", True),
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
        "w_bits": model_args["w_bits"],
        "weight_quantizer": getattr(handles[0].module, "weight_quantizer", None),
        "alpha_endpoint": "actual alpha_old and alpha_new",
        "q_space_descent_learning_rate": learning_rate,
        "external_curvature_edges": {
            "negative_curvature_magnitude": (
                args.negative_curvature_magnitude
            ),
            "positive_curvature_max": args.positive_curvature_max,
            "warning": (
                "Curvature edges must come from the same q-space Hessian "
                "definition and parameter scope as grad_Q. They are not "
                "inferred from the repository's latent-weight surrogate "
                "Hessian SLQ outputs."
            ),
        },
        "num_sequences": args.num_sequences,
        "micro_batch_size": args.micro_batch_size,
        "block_size": args.block_size,
        "diagnostic_data_sha256": data_hash,
        "data_cursor": data_cursor,
        "checkpoint_alpha_dtypes": alpha_dtypes,
        "optimizer_step": {"optimizer_class": type(optimizer).__name__, **step_metrics},
        "metrics": residual_metrics,
        "loss_metrics": loss_metrics,
        "gradient_artifacts": gradient_artifacts,
        "selected_quantized_layers": len(handles),
    }
    write_csv(output_dir / "one_step_actual_update_residual_layers.csv", layer_rows)
    path = output_dir / "one_step_actual_update_residual.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    directional_path = output_dir / "checkpoint_q_directional_derivative.json"
    directional_path.write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "checkpoint": str(checkpoint),
                "metrics": residual_metrics,
                "loss_metrics": loss_metrics,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
