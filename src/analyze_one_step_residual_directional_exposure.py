"""Measure one-step quantized-update residual exposure to negative curvature.

For a QAT checkpoint, this diagnostic performs two in-memory phases on the
same fixed batch:

1. Estimate the most-negative Ritz pair of the checkpoint's STE surrogate
   Hessian with respect to all selected quantized latent weights.
2. Reload the checkpoint, restore its optimizer state, execute one real
   ``optimizer.step()``, and measure

       e = Q_{alpha_next}(W_next) - Q_{alpha_old}(W_old)
           - (W_next - W_old).

The reported directional-exposure coefficient is

       kappa_hat = d * (v_min^T e)^2 / ||e||^2.

The actual learned-alpha endpoints are always used.  No fixed-alpha endpoint or
alternative-optimizer counterfactual is constructed.  The source checkpoint is
read-only.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
from pathlib import Path
from typing import Callable, Optional

import torch
import transformers

from analyze_checkpoint_surrogate_hessian_spectrum import (
    build_checkpoint_streaming_batches,
    select_latent_weights,
    training_loss,
)
from analyze_minibatch_quantized_jump_coherence import (
    restore_checkpoint_alpha_dtypes,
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
from models.quantization import SLQ


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run one real checkpoint-state optimizer step and measure the actual "
            "quantized-update residual along the most-negative Ritz direction."
        )
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num_sequences", type=int, default=1)
    parser.add_argument("--micro_batch_size", type=int, default=1)
    parser.add_argument("--block_size", type=int, default=2048)
    parser.add_argument("--num_lanczos", type=int, default=30)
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
    if args.num_sequences % args.micro_batch_size:
        parser.error("--num_sequences must be divisible by --micro_batch_size")
    if args.block_size <= 1:
        parser.error("--block_size must be greater than one")
    if args.num_lanczos <= 1:
        parser.error("--num_lanczos must be greater than one")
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


def _chunked_fp64_dot(
    left: torch.Tensor,
    right: torch.Tensor,
    chunk_size: int = 16_777_216,
) -> torch.Tensor:
    """Compute a scalar dot product with FP64 reductions and bounded memory."""

    if left.shape != right.shape:
        raise ValueError("Dot-product operands must have identical shapes")
    left_flat = left.reshape(-1)
    right_flat = right.reshape(-1)
    result = torch.zeros((), device=left.device, dtype=torch.float64)
    for start in range(0, left_flat.numel(), chunk_size):
        end = min(start + chunk_size, left_flat.numel())
        result.add_(
            (left_flat[start:end] * right_flat[start:end]).sum(
                dtype=torch.float64
            )
        )
    return result


def _chunked_fp64_norm(vector: torch.Tensor) -> torch.Tensor:
    return _chunked_fp64_dot(vector, vector).sqrt()


def _random_unit_vector(
    dimension: int,
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
) -> torch.Tensor:
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    vector = torch.randn(
        dimension,
        device=device,
        dtype=dtype,
        generator=generator,
    )
    norm = _chunked_fp64_norm(vector)
    if not torch.isfinite(norm) or float(norm.item()) == 0.0:
        raise RuntimeError("Lanczos generated an invalid starting vector")
    return vector.div_(norm)


def minimum_ritz_pair_two_pass(
    matvec,
    dimension: int,
    num_lanczos: int,
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
) -> tuple[float, torch.Tensor, dict[str, float | int]]:
    """Recover the minimum Ritz vector without storing the Lanczos basis.

    Full reorthogonalization would require ``num_lanczos * dimension`` values,
    which is prohibitive for a billion-parameter model.  The first pass builds
    only the tridiagonal matrix.  The second deterministic pass regenerates the
    same Krylov vectors and accumulates the selected Ritz vector.
    """

    steps = min(int(num_lanczos), int(dimension))
    alpha = torch.empty(steps, device=device, dtype=dtype)
    beta = torch.empty(max(steps - 1, 0), device=device, dtype=dtype)
    q = _random_unit_vector(dimension, device, dtype, seed)
    q_previous: Optional[torch.Tensor] = None
    beta_previous = 0.0
    final_beta = 0.0
    completed = steps

    for index in range(steps):
        vector = matvec(q)
        if q_previous is not None:
            vector.add_(q_previous, alpha=-beta_previous)
        diagonal = _chunked_fp64_dot(q, vector)
        alpha[index] = diagonal
        vector.add_(q, alpha=-float(diagonal.item()))
        off_diagonal = _chunked_fp64_norm(vector)
        off_value = float(off_diagonal.item())
        if not math.isfinite(off_value):
            raise RuntimeError(f"Non-finite Lanczos beta at iteration {index}")
        if off_value < 1e-12:
            completed = index + 1
            alpha = alpha[:completed]
            beta = beta[: max(completed - 1, 0)]
            final_beta = 0.0
            del vector
            break
        if index < steps - 1:
            beta[index] = off_diagonal
            q_previous = q
            beta_previous = off_value
            q = vector.div(off_diagonal)
        else:
            final_beta = off_value
            del vector

    tridiagonal = torch.diag(alpha)
    if beta.numel():
        tridiagonal = (
            tridiagonal
            + torch.diag(beta, diagonal=1)
            + torch.diag(beta, diagonal=-1)
        )
    eigenvalues, small_vectors = torch.linalg.eigh(tridiagonal)
    minimum_value = float(eigenvalues[0].item())
    coefficients = small_vectors[:, 0]

    del q, q_previous, tridiagonal, eigenvalues, small_vectors
    if device.type == "cuda":
        torch.cuda.empty_cache()

    q = _random_unit_vector(dimension, device, dtype, seed)
    q_previous = None
    # Keeping another billion-element FP32 vector on the GPU can be the
    # difference between fitting and OOM during an HVP.  Only the Krylov
    # recurrence stays on the GPU; the recovered Ritz vector is accumulated
    # on the host once per Lanczos iteration.
    ritz = torch.zeros(dimension, device="cpu", dtype=torch.float32)
    for index in range(completed):
        ritz.add_(
            q.detach().to(device="cpu", dtype=torch.float32),
            alpha=float(coefficients[index].item()),
        )
        if index == completed - 1:
            break
        vector = matvec(q)
        if q_previous is not None:
            vector.add_(q_previous, alpha=-float(beta[index - 1].item()))
        vector.add_(q, alpha=-float(alpha[index].item()))
        q_previous = q
        q = vector.div(beta[index])

    pre_normalization_norm = float(torch.linalg.vector_norm(ritz).item())
    if not math.isfinite(pre_normalization_norm) or pre_normalization_norm == 0.0:
        raise RuntimeError("Recovered an invalid minimum Ritz vector")
    ritz.div_(pre_normalization_norm)
    residual_estimate = final_beta * abs(float(coefficients[-1].item()))
    metadata: dict[str, float | int] = {
        "requested_lanczos_steps": int(num_lanczos),
        "completed_lanczos_steps": int(completed),
        "ritz_vector_norm_before_normalization": pre_normalization_norm,
        "estimated_ritz_residual_norm": residual_estimate,
        "final_lanczos_beta": final_beta,
    }
    del q, q_previous, coefficients, alpha, beta
    return minimum_value, ritz, metadata


def split_direction_by_parameter(
    flat_direction: torch.Tensor,
    parameter_names: list[str],
    parameters: list[torch.nn.Parameter],
) -> dict[str, torch.Tensor]:
    result: dict[str, torch.Tensor] = {}
    offset = 0
    for name, parameter in zip(parameter_names, parameters, strict=True):
        end = offset + parameter.numel()
        result[name] = (
            flat_direction[offset:end]
            .reshape(parameter.shape)
            .detach()
        )
        offset = end
    if offset != flat_direction.numel():
        raise RuntimeError(
            f"Direction split consumed {offset} of {flat_direction.numel()} entries"
        )
    return result


@torch.no_grad()
def snapshot_selected_endpoints(handles) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    weights: dict[str, torch.Tensor] = {}
    quantized: dict[str, torch.Tensor] = {}
    for handle in handles:
        handle.reset_noise()
        weights[handle.name] = handle.weight.detach().cpu().clone()
        quantized[handle.name] = handle.quantized_weight().detach().cpu().clone()
    return weights, quantized


def execute_checkpoint_optimizer_step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    training_args,
    cpu_batches: list[dict[str, torch.Tensor]],
    device: torch.device,
    pre_clip_gradient_callback: Optional[Callable[[], None]] = None,
) -> dict[str, float | list[float]]:
    """Execute one actual optimizer step using restored checkpoint state."""

    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_sequences = sum(int(batch["input_ids"].shape[0]) for batch in cpu_batches)
    losses = []
    weighted_loss = 0.0
    for cpu_batch in cpu_batches:
        batch_size = int(cpu_batch["input_ids"].shape[0])
        batch = move_batch(cpu_batch, device)
        with autocast_context(device):
            loss = forward_loss(model, batch)
        weight = batch_size / total_sequences
        loss_value = float(loss.detach().float().item())
        losses.append(loss_value)
        weighted_loss += weight * loss_value
        (loss * weight).backward()
        del batch, loss

    if pre_clip_gradient_callback is not None:
        pre_clip_gradient_callback()

    maximum_norm = float(getattr(training_args, "max_grad_norm", 0.0))
    if maximum_norm > 0:
        norm_tensor = torch.nn.utils.clip_grad_norm_(
            model.parameters(), maximum_norm
        )
        raw_norm = float(norm_tensor.detach().float().item())
        clip_coefficient = min(1.0, maximum_norm / (raw_norm + 1e-6))
    else:
        raw_norm = math.sqrt(
            sum(
                float(
                    parameter.grad.detach()
                    .float()
                    .square()
                    .sum(dtype=torch.float64)
                    .item()
                )
                for parameter in model.parameters()
                if parameter.grad is not None
            )
        )
        clip_coefficient = 1.0

    optimizer.step()
    return {
        "loss": weighted_loss,
        "microbatch_losses": losses,
        "raw_gradient_norm": raw_norm,
        "gradient_clip_coefficient": clip_coefficient,
        "max_gradient_norm": maximum_norm,
    }


@torch.no_grad()
def measure_actual_residual_exposure(
    handles,
    direction_by_name: dict[str, torch.Tensor],
    old_weights: dict[str, torch.Tensor],
    old_quantized: dict[str, torch.Tensor],
    device: torch.device,
) -> tuple[dict, list[dict]]:
    dimension = 0
    weight_update_sq = 0.0
    quantized_update_sq = 0.0
    residual_sq = 0.0
    weight_update_dot_direction = 0.0
    quantized_update_dot_direction = 0.0
    residual_dot_direction = 0.0
    sum_absolute_layer_residual_projections = 0.0
    layer_rows = []

    for handle in handles:
        name = handle.name
        if name not in direction_by_name:
            raise KeyError(f"No Ritz-direction chunk for {name}")
        handle.reset_noise()
        old_weight = old_weights[name].to(device=device).float()
        old_q = old_quantized[name].to(device=device).float()
        new_weight = handle.weight.detach().float()
        new_q = handle.quantized_weight().detach().float()
        direction = direction_by_name[name].to(device=device).float()

        latent_update = new_weight - old_weight
        quantized_update = new_q - old_q
        residual = quantized_update - latent_update

        layer_w_sq = float(
            latent_update.square().sum(dtype=torch.float64).item()
        )
        layer_q_sq = float(
            quantized_update.square().sum(dtype=torch.float64).item()
        )
        layer_e_sq = float(residual.square().sum(dtype=torch.float64).item())
        layer_w_dot = float(
            (direction * latent_update).sum(dtype=torch.float64).item()
        )
        layer_q_dot = float(
            (direction * quantized_update).sum(dtype=torch.float64).item()
        )
        layer_dot = float(
            (direction * residual).sum(dtype=torch.float64).item()
        )
        layer_v_sq = float(direction.square().sum(dtype=torch.float64).item())
        layer_dimension = residual.numel()

        dimension += layer_dimension
        weight_update_sq += layer_w_sq
        quantized_update_sq += layer_q_sq
        residual_sq += layer_e_sq
        weight_update_dot_direction += layer_w_dot
        quantized_update_dot_direction += layer_q_dot
        residual_dot_direction += layer_dot
        sum_absolute_layer_residual_projections += abs(layer_dot)
        layer_rows.append(
            {
                "layer_name": name,
                "numel": layer_dimension,
                "ritz_direction_sq_norm": layer_v_sq,
                "effective_latent_update_sq_norm": layer_w_sq,
                "actual_quantized_update_sq_norm": layer_q_sq,
                "actual_residual_sq_norm": layer_e_sq,
                "effective_latent_update_dot_minimum_ritz_direction": layer_w_dot,
                "actual_quantized_update_dot_minimum_ritz_direction": layer_q_dot,
                "actual_residual_dot_minimum_ritz_direction": layer_dot,
            }
        )
        del (
            old_weight,
            old_q,
            new_weight,
            new_q,
            direction,
            latent_update,
            quantized_update,
            residual,
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if dimension <= 0 or residual_sq <= 0:
        raise RuntimeError("The selected actual residual has zero energy")
    weight_rms = math.sqrt(weight_update_sq / dimension)
    quantized_rms = math.sqrt(quantized_update_sq / dimension)
    residual_rms = math.sqrt(residual_sq / dimension)
    magnitude_gap = abs(quantized_rms - weight_rms)
    exposure = dimension * residual_dot_direction**2 / residual_sq
    residual_energy_fraction_in_direction = (
        residual_dot_direction**2 / residual_sq
    )
    # Under an isotropic residual direction and a fixed unit vector,
    # d*(v^T e)^2/||e||^2 converges to chi-square(1).  This is an analytic
    # reference only, not a claim that the trained residual is random.
    isotropic_reference_tail_area = math.erfc(math.sqrt(exposure / 2.0))
    induced_projection_lower_bound = math.sqrt(exposure) * magnitude_gap
    projected_abs = abs(residual_dot_direction)

    result = {
        "dimension": dimension,
        "effective_latent_update_sq_norm": weight_update_sq,
        "actual_quantized_update_sq_norm": quantized_update_sq,
        "actual_residual_sq_norm": residual_sq,
        "effective_latent_update_rms": weight_rms,
        "actual_quantized_update_rms": quantized_rms,
        "actual_residual_rms": residual_rms,
        "actual_quantized_to_latent_rms_ratio": (
            quantized_rms / weight_rms if weight_rms > 0 else None
        ),
        "rms_update_magnitude_gap": magnitude_gap,
        "effective_latent_update_dot_minimum_ritz_direction": (
            weight_update_dot_direction
        ),
        "actual_quantized_update_dot_minimum_ritz_direction": (
            quantized_update_dot_direction
        ),
        "actual_residual_dot_minimum_ritz_direction": residual_dot_direction,
        "projected_actual_residual_abs": projected_abs,
        "sum_absolute_layer_residual_projections": (
            sum_absolute_layer_residual_projections
        ),
        "absolute_global_over_sum_absolute_layer_residual_projections": (
            projected_abs / sum_absolute_layer_residual_projections
            if sum_absolute_layer_residual_projections > 0
            else None
        ),
        "directional_exposure_kappa_hat": exposure,
        "residual_energy_fraction_in_minimum_ritz_direction": (
            residual_energy_fraction_in_direction
        ),
        "isotropic_reference_kappa_mean": 1.0,
        # This is only a geometric reference tail area.  Because the Ritz
        # direction and update use the same batch, it is not an inferential
        # p-value for the trained model.
        "isotropic_reference_chi_square_1_tail_area": (
            isotropic_reference_tail_area
        ),
        "gap_induced_projection_lower_bound": induced_projection_lower_bound,
        "projection_over_gap_lower_bound": (
            projected_abs / induced_projection_lower_bound
            if induced_projection_lower_bound > 0
            else None
        ),
    }
    return result, layer_rows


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

    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else checkpoint / "one_step_residual_directional_exposure"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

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
    cpu_batches = collate_micro_batches(raw_blocks, args.micro_batch_size)
    del raw_blocks

    print(
        f"Checkpoint {step}: estimate minimum Ritz direction with "
        f"{args.num_lanczos} Lanczos steps on "
        f"{args.num_sequences}x{args.block_size} tokens."
    )
    hessian_model = load_model(
        checkpoint,
        run_config,
        args.device,
        cache_dir,
        dtype_override=torch.float32,
        attn_implementation="eager",
    )
    hessian_model.eval()
    hessian_parameters, parameter_names = select_latent_weights(
        hessian_model, args.include_regex, None
    )
    hessian_batches = [
        (batch["input_ids"], batch["labels"]) for batch in cpu_batches
    ]
    estimator = SLQ(
        model=hessian_model,
        data_loader=hessian_batches,
        loss_fn=training_loss,
        device=device,
        mode="hessian",
        loss_reduction="mean",
        loss_uses_model=True,
        parameters=hessian_parameters,
    )
    minimum_eigenvalue, flat_direction, ritz_metadata = minimum_ritz_pair_two_pass(
        estimator.matvec,
        estimator.dim,
        args.num_lanczos,
        device,
        estimator.dtype,
        args.seed,
    )
    direction_by_name = split_direction_by_parameter(
        flat_direction, parameter_names, hessian_parameters
    )
    direction_norm_before_float64_correction = math.sqrt(
        sum(
            float(value.square().sum(dtype=torch.float64).item())
            for value in direction_by_name.values()
        )
    )
    if (
        not math.isfinite(direction_norm_before_float64_correction)
        or direction_norm_before_float64_correction == 0.0
    ):
        raise RuntimeError("Recovered Ritz direction has an invalid FP64 norm")
    # torch.linalg.vector_norm over nearly one billion FP32 entries loses
    # enough reduction accuracy to leave a visible 4--6% norm error.  Correct
    # it with the layer-chunked FP64 sum used by the actual measurement.
    for value in direction_by_name.values():
        value.div_(direction_norm_before_float64_correction)
    direction_norm = math.sqrt(
        sum(
            float(value.square().sum(dtype=torch.float64).item())
            for value in direction_by_name.values()
        )
    )
    ritz_metadata["direction_norm_before_float64_correction"] = (
        direction_norm_before_float64_correction
    )
    print(
        f"  minimum Ritz value={minimum_eigenvalue:.8g}, "
        f"direction_norm={direction_norm:.8g}, "
        f"estimated_residual={ritz_metadata['estimated_ritz_residual_norm']:.6g}"
    )

    del (
        estimator,
        flat_direction,
        hessian_parameters,
        hessian_model,
        hessian_batches,
    )
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("Reload checkpoint and execute one actual checkpoint-optimizer step.")
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    model = load_model(checkpoint, run_config, args.device, cache_dir)
    all_handles = selected_handles(model, None)
    checkpoint_alpha_dtypes = restore_checkpoint_alpha_dtypes(
        checkpoint, all_handles
    )
    handles = selected_handles(model, args.include_regex)
    actual_names = [handle.name for handle in handles]
    if actual_names != parameter_names:
        raise RuntimeError(
            "Hessian and actual-step parameter orders differ: "
            f"hessian={parameter_names[:3]}..., actual={actual_names[:3]}..."
        )
    optimizer, trainer, training_args = restore_checkpoint_optimizer(
        model, checkpoint
    )
    learning_rates = sorted(
        {float(group["lr"]) for group in optimizer.param_groups}
    )
    old_weights, old_quantized = snapshot_selected_endpoints(handles)
    step_summary = execute_checkpoint_optimizer_step(
        model,
        optimizer,
        training_args,
        cpu_batches,
        device,
    )
    exposure, layer_rows = measure_actual_residual_exposure(
        handles,
        direction_by_name,
        old_weights,
        old_quantized,
        device,
    )

    result = {
        "analysis_version": 2,
        "checkpoint": str(checkpoint),
        "experiment": checkpoint.parent.name,
        "checkpoint_step": step,
        "run_config": str(run_config_path),
        "w_bits": int(model_args["w_bits"]),
        "weight_quantizer": getattr(handles[0].module, "weight_quantizer", None),
        "measurement_definition": (
            "one actual in-memory checkpoint-state optimizer.step; "
            "e = Q_alpha_next(W_next)-Q_alpha_old(W_old) "
            "- (W_next-W_old)"
        ),
        "interpretation_warning": (
            "The optimizer step is real and uses the restored checkpoint moments "
            "and learning rate, but its configurable fixed diagnostic batch may "
            "be smaller than the original distributed training batch."
        ),
        "alpha_endpoint": "actual learned alpha_old and alpha_next",
        "optimizer_comparison": "none; no alternative optimizer is constructed",
        "device": args.device,
        "seed": args.seed,
        "num_sequences": args.num_sequences,
        "micro_batch_size": args.micro_batch_size,
        "num_micro_batches": len(cpu_batches),
        "block_size": args.block_size,
        "include_regex": args.include_regex,
        "data_cursor": data_cursor,
        "checkpoint_alpha_parameter_dtypes": checkpoint_alpha_dtypes,
        "optimizer": {
            "class": type(optimizer).__name__,
            "learning_rates": learning_rates,
            "state_parameter_count": len(optimizer.state),
            **step_summary,
        },
        "minimum_ritz_pair": {
            "matrix_definition": (
                "checkpoint STE surrogate Hessian with respect to selected "
                "quantized latent weights on the same diagnostic batch"
            ),
            "estimated_minimum_eigenvalue": minimum_eigenvalue,
            "negative_curvature_detected": minimum_eigenvalue < 0.0,
            "direction_norm": direction_norm,
            **ritz_metadata,
        },
        "actual_residual_exposure": exposure,
        "selected_quantized_layers": len(handles),
        "artifacts": {
            "layer_csv": str(output_dir / "one_step_residual_exposure_layers.csv")
        },
    }
    json_path = output_dir / "one_step_residual_directional_exposure.json"
    write_csv(output_dir / "one_step_residual_exposure_layers.csv", layer_rows)
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print(
        json.dumps(
            {
                "minimum_ritz_pair": result["minimum_ritz_pair"],
                "actual_residual_exposure": exposure,
            },
            indent=2,
        )
    )
    print(f"Wrote {json_path}")

    del (
        trainer,
        optimizer,
        model,
        old_weights,
        old_quantized,
        direction_by_name,
    )
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
