"""Measure the directional relation for the normalized alignment gap.

For one checkpoint and one reconstructed real optimizer step, this diagnostic
measures

    D_Q   = <grad_Q L(Q_old), Delta Q_actual>,
    D_sur = <g_sur, Delta theta>,
    A     = (D_Q - D_sur) / (|D_Q| + |D_sur|),
    nu    = v_min^T (Delta Q_actual + eta * grad_Q L(Q_old)).

Here ``v_min`` is the minimum Ritz direction of the hard-Q Hessian on the same
diagnostic objective.  It is obtained by running the existing two-pass Lanczos
implementation on independent quantized-weight leaves, so the Hessian-vector
products do not use the training-time surrogate Jacobian.

The actual endpoint uses both the updated latent weights and the updated
learned scales.  The source checkpoint and Trainer implementation are not
modified.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import shutil
from pathlib import Path

import torch
import transformers

from analyze_checkpoint_surrogate_hessian_spectrum import (
    build_checkpoint_streaming_batches,
    training_loss,
)
from analyze_minibatch_quantized_jump_coherence import (
    restore_checkpoint_alpha_dtypes,
)
from analyze_one_step_actual_update_residual import (
    batch_sha256,
    independent_quantized_weight_leaves,
    quantized_weight_gradients,
    selected_surrogate_parameter_names,
    snapshot_model_parameters,
    snapshot_raw_gradients,
)
from analyze_one_step_qat_optimization_fidelity import (
    checkpoint_step,
    collate_micro_batches,
    restore_checkpoint_optimizer,
    selected_handles,
)
from analyze_one_step_residual_directional_exposure import (
    execute_checkpoint_optimizer_step,
    minimum_ritz_pair_two_pass,
    snapshot_selected_endpoints,
    split_direction_by_parameter,
)
from analyze_winq_gradient_contribution import load_model, load_run_config
from models.quantization import SLQ


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Measure A and nu=v_min^T(DeltaQ+eta*grad_Q L) after one real "
            "checkpoint-state optimizer step."
        )
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--num_sequences", type=int, default=8)
    parser.add_argument("--micro_batch_size", type=int, default=1)
    parser.add_argument("--block_size", type=int, default=2048)
    parser.add_argument("--num_lanczos", type=int, default=30)
    parser.add_argument("--include_regex", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cache_dir", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--qat_baseline_override",
        choices=("native", "ste", "aqg"),
        default="native",
        help=(
            "Backward rule for the real reconstructed step. The checkpoint, "
            "hard forward quantizer, batch, and restored optimizer state are "
            "unchanged."
        ),
    )
    parser.add_argument(
        "--aqg_sigma_step_ratio_override",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--ritz_cache_dir",
        default=None,
        help=(
            "Optional temporary cache for the hard-Q minimum Ritz pair. This "
            "allows same-state STE/AQG measurements to reuse it."
        ),
    )
    parser.add_argument(
        "--ritz_cache_dtype",
        choices=("float32", "bfloat16"),
        default="float32",
    )
    args = parser.parse_args()
    if args.num_sequences <= 0 or args.micro_batch_size <= 0:
        parser.error("batch sizes must be positive")
    if args.num_sequences % args.micro_batch_size:
        parser.error("--num_sequences must be divisible by --micro_batch_size")
    if args.num_lanczos <= 1:
        parser.error("--num_lanczos must be greater than one")
    if (
        args.aqg_sigma_step_ratio_override is not None
        and args.aqg_sigma_step_ratio_override <= 0.0
    ):
        parser.error("--aqg_sigma_step_ratio_override must be positive")
    return args


def cache_dtype(name: str) -> torch.dtype:
    return {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
    }[name]


def normalize_direction(
    direction_by_name: dict[str, torch.Tensor],
) -> float:
    norm = math.sqrt(
        sum(
            float(value.float().square().sum(dtype=torch.float64).item())
            for value in direction_by_name.values()
        )
    )
    if not math.isfinite(norm) or norm == 0.0:
        raise RuntimeError("Minimum Ritz direction has an invalid norm")
    for name, value in direction_by_name.items():
        direction_by_name[name] = value.float().div_(norm)
    return math.sqrt(
        sum(
            float(value.square().sum(dtype=torch.float64).item())
            for value in direction_by_name.values()
        )
    )


def load_ritz_cache(
    root: Path,
    expected: dict,
    parameter_names: list[str],
) -> tuple[float, dict[str, torch.Tensor], dict] | None:
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    for key, value in expected.items():
        if manifest.get(key) != value:
            return None
    layers = manifest.get("layers", [])
    if [layer.get("name") for layer in layers] != parameter_names:
        return None
    direction = {}
    for layer in layers:
        path = root / layer["file"]
        if not path.is_file():
            return None
        payload = torch.load(path, map_location="cpu", weights_only=True)
        direction[layer["name"]] = payload["direction"].float()
    direction_norm = normalize_direction(direction)
    metadata = dict(manifest["ritz_metadata"])
    metadata["direction_norm_after_cache_load"] = direction_norm
    metadata["loaded_from_cache"] = True
    return (
        float(manifest["estimated_minimum_eigenvalue"]),
        direction,
        metadata,
    )


def save_ritz_cache(
    root: Path,
    metadata: dict,
    minimum_eigenvalue: float,
    direction_by_name: dict[str, torch.Tensor],
    ritz_metadata: dict,
    dtype_name: str,
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    shard_root = root / "directions"
    temporary_root = root / "directions.tmp"
    shutil.rmtree(temporary_root, ignore_errors=True)
    temporary_root.mkdir(parents=True, exist_ok=True)
    dtype = cache_dtype(dtype_name)
    layers = []
    for index, (name, direction) in enumerate(direction_by_name.items()):
        filename = f"layer-{index:03d}.pt"
        # Each layer direction is a view into the full flat Ritz tensor.
        # Cloning is required: otherwise torch.save preserves the complete
        # underlying 3.9 GB storage once for every layer view.
        stored_direction = (
            direction.detach()
            .to(device="cpu", dtype=dtype)
            .clone()
            .contiguous()
        )
        torch.save(
            {
                "name": name,
                "direction": stored_direction,
            },
            temporary_root / filename,
        )
        del stored_direction
        layers.append({"name": name, "file": f"directions/{filename}"})
    shutil.rmtree(shard_root, ignore_errors=True)
    temporary_root.replace(shard_root)
    manifest = {
        "format_version": 1,
        **metadata,
        "estimated_minimum_eigenvalue": minimum_eigenvalue,
        "ritz_cache_dtype": dtype_name,
        "ritz_metadata": ritz_metadata,
        "layers": layers,
    }
    temporary_manifest = root / "manifest.json.tmp"
    temporary_manifest.write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    temporary_manifest.replace(root / "manifest.json")


def estimate_or_load_minimum_ritz_pair(
    checkpoint: Path,
    run_config: dict,
    cache_dir: str | None,
    cpu_batches: list[dict[str, torch.Tensor]],
    data_hash: str,
    args: argparse.Namespace,
) -> tuple[float, dict[str, torch.Tensor], dict, list[str]]:
    device = torch.device(args.device)
    model = load_model(
        checkpoint,
        run_config,
        args.device,
        cache_dir,
        attn_implementation="eager",
    )
    model.train()
    all_handles = selected_handles(model, None)
    restore_checkpoint_alpha_dtypes(checkpoint, all_handles)
    handles = selected_handles(model, args.include_regex)
    parameter_names = [handle.name for handle in handles]
    expected_cache_metadata = {
        "checkpoint": str(checkpoint),
        "diagnostic_data_sha256": data_hash,
        "num_sequences": args.num_sequences,
        "micro_batch_size": args.micro_batch_size,
        "block_size": args.block_size,
        "num_lanczos": args.num_lanczos,
        "include_regex": args.include_regex,
        "seed": args.seed,
        "matrix_definition": (
            "hard-Q Hessian with respect to independent quantized-weight "
            "leaves on the diagnostic batch"
        ),
    }
    cache_root = (
        Path(args.ritz_cache_dir).expanduser().resolve()
        if args.ritz_cache_dir
        else None
    )
    cached = (
        load_ritz_cache(cache_root, expected_cache_metadata, parameter_names)
        if cache_root is not None
        else None
    )
    if cached is not None:
        minimum_eigenvalue, direction, metadata = cached
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return minimum_eigenvalue, direction, metadata, parameter_names

    batches = [(batch["input_ids"], batch["labels"]) for batch in cpu_batches]
    old_quantized = {
        handle.name: handle.quantized_weight().detach().cpu().clone()
        for handle in handles
    }
    with independent_quantized_weight_leaves(
        model, handles, old_quantized, device
    ) as leaves:
        parameters = [leaves[name] for name in parameter_names]
        estimator = SLQ(
            model=model,
            data_loader=batches,
            loss_fn=training_loss,
            device=device,
            mode="hessian",
            loss_reduction="mean",
            loss_uses_model=True,
            parameters=parameters,
        )
        base_matvec = estimator.matvec

        def deterministic_matvec(vector: torch.Tensor) -> torch.Tensor:
            # Lanczos requires one fixed linear operator. Reusing the seed
            # makes any training-mode stochasticity identical for every HVP.
            torch.manual_seed(args.seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(args.seed)
            return base_matvec(vector)

        minimum_eigenvalue, flat_direction, metadata = (
            minimum_ritz_pair_two_pass(
                deterministic_matvec,
                estimator.dim,
                args.num_lanczos,
                device,
                estimator.dtype,
                args.seed,
            )
        )
        direction = split_direction_by_parameter(
            flat_direction, parameter_names, parameters
        )
    metadata["direction_norm_after_fp64_correction"] = normalize_direction(
        direction
    )
    metadata["loaded_from_cache"] = False
    if cache_root is not None:
        try:
            save_ritz_cache(
                cache_root,
                expected_cache_metadata,
                minimum_eigenvalue,
                direction,
                metadata,
                args.ritz_cache_dtype,
            )
            metadata["cache_write_succeeded"] = True
        except (OSError, RuntimeError) as error:
            # Caching only avoids recomputing the same state direction for a
            # second backward rule. It must not invalidate the completed
            # Lanczos measurement when a filesystem is full or unavailable.
            metadata["cache_write_succeeded"] = False
            metadata["cache_write_error"] = str(error)
            print(
                "Warning: Ritz cache write failed; continue with the "
                f"in-memory direction. Error: {error}"
            )
            shutil.rmtree(cache_root / "directions.tmp", ignore_errors=True)
    del (
        estimator,
        flat_direction,
        parameters,
        model,
        batches,
        old_quantized,
    )
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return minimum_eigenvalue, direction, metadata, parameter_names


@torch.no_grad()
def measure_alignment_gap_and_projection(
    model,
    handles,
    layer_parameter_names,
    direction_by_name,
    old_model_parameters,
    old_weights,
    old_quantized,
    q_gradients,
    raw_surrogate_gradients,
    learning_rate: float,
    clip_coefficient: float,
    device: torch.device,
) -> tuple[dict, list[dict]]:
    parameters = dict(model.named_parameters())
    names_by_layer = {
        row["layer_name"]: row for row in layer_parameter_names
    }
    dimension = 0
    d_q = 0.0
    d_sur_weight = 0.0
    d_sur_scale = 0.0
    nu = 0.0
    nu_clip_scaled = 0.0
    update_gap_sq = 0.0
    clip_scaled_update_gap_sq = 0.0
    layer_rows = []

    for handle in handles:
        name = handle.name
        handle.reset_noise()
        old_q = old_quantized[name].to(device=device, dtype=torch.float32)
        new_q = handle.quantized_weight().detach().float()
        delta_q = new_q - old_q
        q_gradient = q_gradients[name].to(
            device=device, dtype=torch.float32
        )
        direction = direction_by_name[name].to(
            device=device, dtype=torch.float32
        )
        update_gap = delta_q + learning_rate * q_gradient
        clip_scaled_update_gap = (
            delta_q
            + learning_rate * clip_coefficient * q_gradient
        )

        parameter_names = names_by_layer[name]
        weight_name = parameter_names["weight_parameter_name"]
        weight = parameters[weight_name]
        old_weight = old_model_parameters[weight_name].to(
            device=weight.device, dtype=torch.float32
        )
        delta_weight = weight.detach().float() - old_weight
        weight_gradient = raw_surrogate_gradients[weight_name].to(
            device=weight.device, dtype=torch.float32
        )
        layer_d_q = float(
            (q_gradient * delta_q).sum(dtype=torch.float64).item()
        )
        layer_d_weight = float(
            (weight_gradient * delta_weight)
            .sum(dtype=torch.float64)
            .item()
        )
        layer_d_scale = 0.0
        scale_name = parameter_names["scale_parameter_name"]
        if scale_name is not None:
            scale = parameters[scale_name]
            old_scale = old_model_parameters[scale_name].to(
                device=scale.device, dtype=torch.float32
            )
            delta_scale = scale.detach().float() - old_scale
            scale_gradient = raw_surrogate_gradients[scale_name].to(
                device=scale.device, dtype=torch.float32
            )
            layer_d_scale = float(
                (scale_gradient * delta_scale)
                .sum(dtype=torch.float64)
                .item()
            )
        layer_nu = float(
            (direction * update_gap).sum(dtype=torch.float64).item()
        )
        layer_nu_clip = float(
            (direction * clip_scaled_update_gap)
            .sum(dtype=torch.float64)
            .item()
        )
        layer_gap_sq = float(
            update_gap.square().sum(dtype=torch.float64).item()
        )
        layer_clip_gap_sq = float(
            clip_scaled_update_gap.square()
            .sum(dtype=torch.float64)
            .item()
        )
        n = delta_q.numel()
        dimension += n
        d_q += layer_d_q
        d_sur_weight += layer_d_weight
        d_sur_scale += layer_d_scale
        nu += layer_nu
        nu_clip_scaled += layer_nu_clip
        update_gap_sq += layer_gap_sq
        clip_scaled_update_gap_sq += layer_clip_gap_sq
        layer_rows.append(
            {
                "layer_name": name,
                "numel": n,
                "q_directional_derivative": layer_d_q,
                "latent_weight_surrogate_directional_derivative": (
                    layer_d_weight
                ),
                "scale_surrogate_directional_derivative": layer_d_scale,
                "projected_update_gap": layer_nu,
                "clip_scaled_projected_update_gap": layer_nu_clip,
                "update_gap_squared_norm": layer_gap_sq,
                "clip_scaled_update_gap_squared_norm": layer_clip_gap_sq,
            }
        )
        del (
            old_q,
            new_q,
            delta_q,
            q_gradient,
            direction,
            update_gap,
            clip_scaled_update_gap,
            old_weight,
            delta_weight,
            weight_gradient,
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()

    d_sur_all = d_sur_weight + d_sur_scale

    def normalized_gap(left: float, right: float) -> float:
        denominator = abs(left) + abs(right)
        return (left - right) / denominator if denominator > 0.0 else 0.0

    alignment_gap = normalized_gap(d_q, d_sur_all)
    weight_only_alignment_gap = normalized_gap(d_q, d_sur_weight)
    update_gap_norm = math.sqrt(update_gap_sq)
    clip_scaled_update_gap_norm = math.sqrt(clip_scaled_update_gap_sq)
    update_gap_rms = math.sqrt(update_gap_sq / dimension)
    clip_scaled_update_gap_rms = math.sqrt(
        clip_scaled_update_gap_sq / dimension
    )
    return {
        "dimension": dimension,
        "q_directional_derivative": d_q,
        "surrogate_parameter_directional_derivative": d_sur_all,
        "latent_weight_surrogate_directional_derivative": d_sur_weight,
        "scale_surrogate_directional_derivative": d_sur_scale,
        "normalized_alignment_gap": alignment_gap,
        "weight_only_normalized_alignment_gap": (
            weight_only_alignment_gap
        ),
        "projected_update_gap_nu": nu,
        "absolute_projected_update_gap_nu": abs(nu),
        "update_gap_squared_norm": update_gap_sq,
        "update_gap_norm": update_gap_norm,
        "update_gap_rms": update_gap_rms,
        "projected_update_gap_cosine": (
            nu / update_gap_norm if update_gap_norm > 0.0 else 0.0
        ),
        "projected_update_gap_over_update_gap_rms": (
            nu / update_gap_rms if update_gap_rms > 0.0 else 0.0
        ),
        "single_step_kappa_A": (
            abs(nu) / abs(alignment_gap)
            if alignment_gap != 0.0
            else None
        ),
        "clip_scaled_projected_update_gap_nu": nu_clip_scaled,
        "clip_scaled_update_gap_squared_norm": (
            clip_scaled_update_gap_sq
        ),
        "clip_scaled_update_gap_norm": clip_scaled_update_gap_norm,
        "clip_scaled_update_gap_rms": clip_scaled_update_gap_rms,
        "clip_scaled_projected_update_gap_cosine": (
            nu_clip_scaled / clip_scaled_update_gap_norm
            if clip_scaled_update_gap_norm > 0.0
            else 0.0
        ),
        "clip_scaled_single_step_kappa_A": (
            abs(nu_clip_scaled) / abs(alignment_gap)
            if alignment_gap != 0.0
            else None
        ),
    }, layer_rows


def write_layer_csv(path: Path, rows: list[dict]) -> None:
    import csv

    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(args.device)
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    run_config, run_config_path = load_run_config(checkpoint)
    cache_dir = args.cache_dir or run_config["training_args"].get(
        "cache_dir"
    )
    model_args = run_config["model_args"]
    native_qat_baseline = run_config["training_args"].get(
        "qat_baseline", "ste"
    )
    effective_qat_baseline = (
        native_qat_baseline
        if args.qat_baseline_override == "native"
        else args.qat_baseline_override
    )
    analysis_config = copy.deepcopy(run_config)
    analysis_config["training_args"]["qat_baseline"] = (
        effective_qat_baseline
    )
    if args.aqg_sigma_step_ratio_override is not None:
        analysis_config["training_args"]["aqg_sigma_step_ratio"] = (
            args.aqg_sigma_step_ratio_override
        )

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args["input_model_name_or_path"],
        cache_dir=cache_dir,
        model_max_length=int(
            run_config["training_args"].get(
                "model_max_length", args.block_size
            )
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
    cpu_batches = collate_micro_batches(
        raw_blocks, args.micro_batch_size
    )
    data_hash = batch_sha256(cpu_batches)
    del raw_blocks

    print(
        f"Estimate/reuse hard-Q minimum Ritz pair for "
        f"{checkpoint.parent.name}/checkpoint-{checkpoint_step(checkpoint)}."
    )
    (
        minimum_eigenvalue,
        direction_by_name,
        ritz_metadata,
        parameter_names,
    ) = estimate_or_load_minimum_ritz_pair(
        checkpoint,
        run_config,
        cache_dir,
        cpu_batches,
        data_hash,
        args,
    )

    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    model = load_model(
        checkpoint, analysis_config, args.device, cache_dir
    )
    all_handles = selected_handles(model, None)
    alpha_dtypes = restore_checkpoint_alpha_dtypes(
        checkpoint, all_handles
    )
    handles = selected_handles(model, args.include_regex)
    if [handle.name for handle in handles] != parameter_names:
        raise RuntimeError(
            "Hard-Q Hessian and real-step parameter orders differ"
        )
    optimizer, trainer, training_args = restore_checkpoint_optimizer(
        model, checkpoint
    )
    selected_weight_ids = {id(handle.weight) for handle in handles}
    learning_rates = {
        float(group["lr"])
        for group in optimizer.param_groups
        if any(
            id(parameter) in selected_weight_ids
            for parameter in group["params"]
        )
    }
    if len(learning_rates) != 1:
        raise RuntimeError(
            "Expected one learning rate for selected weights, found "
            f"{sorted(learning_rates)}"
        )
    learning_rate = next(iter(learning_rates))
    layer_parameter_names, selected_parameter_names = (
        selected_surrogate_parameter_names(model, handles)
    )
    old_model_parameters = snapshot_model_parameters(model)
    old_weights, old_quantized = snapshot_selected_endpoints(handles)

    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    q_gradients = quantized_weight_gradients(
        model, handles, old_quantized, cpu_batches, device
    )
    raw_surrogate_gradients = {}

    def capture_pre_clip_gradients() -> None:
        raw_surrogate_gradients.update(
            snapshot_raw_gradients(model, selected_parameter_names)
        )

    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    step_metrics = execute_checkpoint_optimizer_step(
        model,
        optimizer,
        training_args,
        cpu_batches,
        device,
        pre_clip_gradient_callback=capture_pre_clip_gradients,
    )
    metrics, layer_rows = measure_alignment_gap_and_projection(
        model,
        handles,
        layer_parameter_names,
        direction_by_name,
        old_model_parameters,
        old_weights,
        old_quantized,
        q_gradients,
        raw_surrogate_gradients,
        learning_rate,
        float(step_metrics["gradient_clip_coefficient"]),
        device,
    )
    result = {
        "analysis_version": 1,
        "checkpoint": str(checkpoint),
        "experiment": checkpoint.parent.name,
        "checkpoint_step": checkpoint_step(checkpoint),
        "run_config": str(run_config_path),
        "w_bits": model_args["w_bits"],
        "native_qat_baseline": native_qat_baseline,
        "effective_qat_baseline": effective_qat_baseline,
        "qat_baseline_override": args.qat_baseline_override,
        "step_definition": (
            "one real optimizer.step with restored checkpoint optimizer "
            "state, actual learned-alpha endpoints, and one fixed diagnostic "
            "batch"
        ),
        "normalized_alignment_gap_definition": (
            "A=(D_Q-D_sur)/(|D_Q|+|D_sur|), D_Q=<grad_Q L,DeltaQ_actual>, "
            "D_sur=<native pre-clip surrogate gradient,actual optimizer "
            "parameter delta> over selected latent weights and learned scales"
        ),
        "projected_update_gap_definition": (
            "nu=v_min^T(DeltaQ_actual+eta*grad_Q L), where eta is the "
            "checkpoint optimizer learning rate and v_min is a unit minimum "
            "Ritz direction of the hard-Q Hessian on the same batch"
        ),
        "kappa_A_definition": (
            "For this T=1 local test, the largest admissible kappa_A is "
            "|nu|/|A|. The cross-checkpoint summarizer also reports "
            "sqrt(sum nu^2/sum A^2) as a pooled diagnostic. Because each "
            "checkpoint has its own local v_min, the pooled value is not a "
            "literal T-step fixed-v_min trajectory estimate. kappa_A has the "
            "units of a quantized weight."
        ),
        "dimensionless_control_definition": (
            "nu/||DeltaQ+eta*grad_Q L||_2 is the signed cosine between the "
            "update-gap vector and v_min; its RMS relation to A is reported "
            "only as a scale-free control, not as the manuscript kappa_A."
        ),
        "eta_definition": (
            "nominal learning rate of the restored optimizer parameter group; "
            "the real endpoint still comes from AdamW"
        ),
        "num_sequences": args.num_sequences,
        "micro_batch_size": args.micro_batch_size,
        "block_size": args.block_size,
        "diagnostic_data_sha256": data_hash,
        "data_cursor": data_cursor,
        "checkpoint_alpha_parameter_dtypes": alpha_dtypes,
        "optimizer_step": {
            "optimizer_class": type(optimizer).__name__,
            "learning_rate": learning_rate,
            **step_metrics,
        },
        "minimum_ritz_pair": {
            "matrix_definition": (
                "hard-Q Hessian with respect to independent quantized-weight "
                "leaves on the same diagnostic batch"
            ),
            "estimated_minimum_eigenvalue": minimum_eigenvalue,
            "negative_curvature_detected": minimum_eigenvalue < 0.0,
            **ritz_metadata,
        },
        "metrics": metrics,
        "selected_quantized_layers": len(handles),
        "artifacts": {
            "layer_csv": str(
                (
                    output_dir
                    / "alignment_gap_kappa_layers.csv"
                ).resolve()
            )
        },
    }
    write_layer_csv(
        output_dir / "alignment_gap_kappa_layers.csv", layer_rows
    )
    output_path = output_dir / "alignment_gap_kappa.json"
    output_path.write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "checkpoint": str(checkpoint),
                "effective_qat_baseline": effective_qat_baseline,
                "minimum_eigenvalue": minimum_eigenvalue,
                "metrics": metrics,
            },
            indent=2,
        )
    )
    print(f"Wrote {output_path}")
    del (
        trainer,
        optimizer,
        model,
        direction_by_name,
        old_model_parameters,
        old_weights,
        old_quantized,
        q_gradients,
        raw_surrogate_gradients,
    )
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
