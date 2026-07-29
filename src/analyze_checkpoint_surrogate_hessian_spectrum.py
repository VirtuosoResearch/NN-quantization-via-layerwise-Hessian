"""Estimate a QAT checkpoint's surrogate-loss Hessian spectrum with SLQ.

The Hessian coordinates are the latent weights of quantized linear modules.
The forward pass uses Q(W), while Hessian-vector products differentiate twice
through the project's custom STE. This is therefore the local Hessian of the
STE-induced surrogate gradient field, rather than the classical Hessian of the
piecewise-constant hard-quantized objective L(Q(W)).

The script is read-only with respect to the checkpoint and performs no
optimizer or training step.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import transformers

from algorithms.adapters import iter_quantized_weight_handles
from analyze_winq_gradient_contribution import (
    load_model,
    load_run_config,
)
from large_qat.data import TextBlockIterableDataset, _resolve_local_parquet_files
from models.quantization import SLQ


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Estimate a QAT checkpoint surrogate Hessian spectrum with SLQ."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num_lanczos", type=int, default=30)
    parser.add_argument("--num_probes", type=int, default=3)
    parser.add_argument("--num_batches", type=int, default=1)
    parser.add_argument("--block_size", type=int, default=128)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cache_dir", default=None)
    parser.add_argument(
        "--include_regex",
        default=None,
        help="Only include matching quantized latent-weight tensors.",
    )
    parser.add_argument(
        "--exclude_regex",
        default=None,
        help="Exclude matching quantized latent-weight tensors.",
    )
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--reorthogonalize",
        action="store_true",
        help=(
            "Use full Lanczos reorthogonalization. This stores every full-size "
            "Lanczos vector and is expensive for the complete 1B model."
        ),
    )
    parser.add_argument(
        "--zero_relative_threshold",
        type=float,
        default=1e-3,
        help="Near-zero cutoff as a fraction of the estimated spectral radius.",
    )
    parser.add_argument(
        "--eigenvalue_weight_threshold",
        type=float,
        default=0.0,
        help=(
            "Report additional spectral endpoints using only SLQ quadrature "
            "nodes whose weight is strictly greater than this threshold."
        ),
    )
    parser.add_argument("--no_plot", action="store_true")
    args = parser.parse_args()

    for name in ("num_lanczos", "num_probes", "num_batches"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name} must be positive")
    if args.block_size <= 1:
        parser.error("--block_size must be greater than 1")
    if args.zero_relative_threshold < 0:
        parser.error("--zero_relative_threshold must be non-negative")
    if args.eigenvalue_weight_threshold < 0:
        parser.error("--eigenvalue_weight_threshold must be non-negative")
    return args


def _checkpoint_step(checkpoint_dir: Path) -> int:
    match = re.fullmatch(r"checkpoint-(\d+)", checkpoint_dir.name)
    if match is None:
        raise ValueError(
            f"Checkpoint directory must be named checkpoint-<step>: {checkpoint_dir}"
        )
    return int(match.group(1))


def _initial_training_world_size(experiment_dir: Path) -> tuple[int, Optional[Path]]:
    """Infer the original data topology from the earliest saved checkpoint."""
    candidates = []
    for path in experiment_dir.glob("checkpoint-*/streaming_state_complete.json"):
        match = re.fullmatch(r"checkpoint-(\d+)", path.parent.name)
        if match is not None and int(match.group(1)) > 0:
            candidates.append((int(match.group(1)), path))
    for _, marker_path in sorted(candidates):
        with marker_path.open(encoding="utf-8") as handle:
            marker = json.load(handle)
        world_size = int(marker.get("world_size", 0))
        if marker.get("version") == 1 and world_size > 0:
            return world_size, marker_path
    # A single-process stream is the only topology that can be reconstructed
    # without a saved marker. Multi-GPU runs normally have at least one marker.
    return 1, None


def build_checkpoint_streaming_batches(
    run_config: dict,
    tokenizer,
    checkpoint_dir: Path,
    block_size: int,
    num_batches: int,
    cache_dir: Optional[str],
) -> tuple[list[dict[str, torch.Tensor]], dict]:
    """Read blocks at the training start or a saved checkpoint data cursor.

    The saved run used multiple data ranks. This single-GPU analysis recreates
    the selected rank's original dataset shard before applying its records
    state. The saved token buffer is retained, while its block size is changed
    to the shorter analysis length so the first analysis token is still the
    exact next token at the checkpoint.
    """
    checkpoint_step = _checkpoint_step(checkpoint_dir)
    data_process_index = 0
    if checkpoint_step == 0:
        saved_world_size, topology_marker_path = _initial_training_world_size(
            checkpoint_dir.parent
        )
        marker_path = None
        state_path = None
        state = None
        saved_block_size = int(
            run_config["training_args"].get("model_max_length", block_size)
        )
    else:
        marker_path = checkpoint_dir / "streaming_state_complete.json"
        if not marker_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint has no completed streaming-data state: {marker_path}. "
                "Use a checkpoint created by the updated training code, not the old run."
            )
        with marker_path.open(encoding="utf-8") as handle:
            marker = json.load(handle)
        saved_world_size = int(marker.get("world_size", 0))
        if marker.get("version") != 1 or marker.get("global_step") != checkpoint_step:
            raise ValueError(f"Invalid streaming completion marker: {marker_path}")
        topology_marker_path = marker_path
        # With the training DataLoaderDispatcher, rank zero owns the underlying
        # iterable and the other ranks receive dispatched batches. Consequently
        # rank zero is the only active saved data cursor. This is a data-process
        # identifier, unrelated to Hessian matrix rank.
        state_path = checkpoint_dir / "streaming_state_rank0.pt"
        if not state_path.is_file():
            raise FileNotFoundError(state_path)
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        if (
            state.get("version") != 1
            or state.get("rank") != data_process_index
            or state.get("world_size") != saved_world_size
            or state.get("global_step") != checkpoint_step
        ):
            raise ValueError(f"Invalid streaming state metadata: {state_path}")
        if state.get("inactive", False):
            raise ValueError(f"Saved streaming rank is inactive: {state_path}")
        saved_block_size = int(state["block_size"])

    data_args = run_config["data_args"]
    if data_args.get("train_jsonl") is not None:
        raise ValueError("Checkpoint streaming-state analysis expects a HF dataset")
    if not bool(data_args.get("streaming", False)):
        raise ValueError("Checkpoint run did not use a streaming dataset")

    from datasets import load_dataset

    dataset_name = data_args["dataset_name"]
    dataset_config_name = data_args.get("dataset_config_name")
    dataset_split = data_args.get("dataset_split", "train")
    local_data_files = _resolve_local_parquet_files(
        dataset_name,
        dataset_config_name,
    )
    if local_data_files is not None:
        # Match large_qat.data.load_hf_lm_datasets exactly. In particular,
        # local FineWeb-Edu stores Parquet shards below sample/<size>/, which
        # load_dataset(local_repo_root, name=...) does not discover reliably.
        # Keeping the same sorted shard list is required for the saved
        # streaming cursor to identify the exact next training token.
        dataset_kwargs = {
            "path": "parquet",
            "data_files": {dataset_split: local_data_files},
            "split": dataset_split,
            "streaming": True,
            "cache_dir": cache_dir,
        }
        dataset_source = {
            "kind": "local_parquet",
            "dataset_root": str(Path(dataset_name).expanduser().resolve()),
            "dataset_config_name": dataset_config_name,
            "num_parquet_files": len(local_data_files),
        }
    else:
        dataset_kwargs = {
            "path": dataset_name,
            "name": dataset_config_name,
            "split": dataset_split,
            "streaming": True,
            "cache_dir": cache_dir,
        }
        dataset_source = {
            "kind": "huggingface_dataset",
            "dataset_name": dataset_name,
            "dataset_config_name": dataset_config_name,
        }
    dataset_kwargs = {
        key: value for key, value in dataset_kwargs.items() if value is not None
    }
    records = load_dataset(**dataset_kwargs)
    records = records.skip(int(data_args.get("eval_holdout_records", 10000)))
    block_dataset = TextBlockIterableDataset(
        records,
        tokenizer,
        block_size=block_size,
        text_field=data_args.get("dataset_text_field", "text"),
    )

    staged_state = None if state is None else dict(state)
    if staged_state is not None:
        staged_state["block_size"] = block_size
    old_rank = os.environ.get("RANK")
    old_world_size = os.environ.get("WORLD_SIZE")
    os.environ["RANK"] = str(data_process_index)
    os.environ["WORLD_SIZE"] = str(saved_world_size)
    batches = []
    try:
        if staged_state is not None:
            block_dataset.load_streaming_state_dict(staged_state)
        for block in block_dataset:
            batches.append(
                {
                    "input_ids": block["input_ids"].unsqueeze(0),
                    "labels": block["labels"].unsqueeze(0),
                }
            )
            if len(batches) >= num_batches:
                break
    finally:
        block_dataset.close()
        if old_rank is None:
            os.environ.pop("RANK", None)
        else:
            os.environ["RANK"] = old_rank
        if old_world_size is None:
            os.environ.pop("WORLD_SIZE", None)
        else:
            os.environ["WORLD_SIZE"] = old_world_size
    if len(batches) != num_batches:
        raise RuntimeError(f"Requested {num_batches} batches, produced {len(batches)}")

    metadata = {
        "source": (
            "training_stream_start"
            if checkpoint_step == 0
            else "checkpoint_streaming_state"
        ),
        "state_path": None if state_path is None else str(state_path),
        "topology_marker_path": (
            None if topology_marker_path is None else str(topology_marker_path)
        ),
        "saved_data_process_index": data_process_index,
        "saved_data_process_note": (
            "Data cursor owner only; unrelated to Hessian matrix rank"
        ),
        "saved_world_size": saved_world_size,
        "saved_training_block_size": saved_block_size,
        "analysis_block_size": block_size,
        "starts_at_exact_checkpoint_next_token": checkpoint_step > 0,
        "starts_at_training_stream_beginning": checkpoint_step == 0,
        "dataset": dataset_source,
    }
    return batches, metadata


def select_latent_weights(
    model: torch.nn.Module,
    include_regex: Optional[str],
    exclude_regex: Optional[str],
) -> tuple[list[torch.nn.Parameter], list[str]]:
    include = re.compile(include_regex) if include_regex else None
    exclude = re.compile(exclude_regex) if exclude_regex else None
    parameters = []
    names = []
    for handle in iter_quantized_weight_handles(model):
        if include is not None and include.search(handle.name) is None:
            continue
        if exclude is not None and exclude.search(handle.name) is not None:
            continue
        parameters.append(handle.weight)
        names.append(handle.name)
    if not parameters:
        raise ValueError("No quantized latent-weight tensors matched the filters")
    return parameters, names


def skip_aqg_scale_gradient_graph(model: torch.nn.Module) -> int:
    """Disable AQG's scale-gradient branch for a weight-only Hessian.

    This analysis differentiates only with respect to latent weights; learned
    quantization scales are fixed auxiliary parameters.  AQG's latent-weight
    response does not depend on ``aqg_scale_backward``, so omitting
    the separate scale-gradient branch leaves the selected H_WW operator
    unchanged while avoiding its model-sized ``erf``/CDF double-backward graph.
    """
    disabled_modules = 0
    for module in model.modules():
        if (
            getattr(module, "qat_baseline", None) == "aqg"
            and getattr(module, "aqg_scale_backward", "frozen") != "frozen"
        ):
            module.aqg_scale_backward = "frozen"
            module.aqg_analytic_scale_response = False
            disabled_modules += 1
    return disabled_modules


def training_loss(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    return model(input_ids=input_ids, labels=labels).loss


@torch.no_grad()
def fixed_batch_loss(
    model: torch.nn.Module,
    batches: list[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> tuple[float, list[float]]:
    losses = []
    for input_ids, labels in batches:
        loss = model(
            input_ids=input_ids.to(device),
            labels=labels.to(device),
        ).loss
        losses.append(float(loss.float().item()))
    return sum(losses) / len(losses), losses


def fixed_batch_gradient_summary(
    model: torch.nn.Module,
    batches: list[tuple[torch.Tensor, torch.Tensor]],
    parameters: list[torch.nn.Parameter],
    device: torch.device,
) -> dict[str, object]:
    """Measure selected-parameter gradient norms on the fixed calibration data.

    The per-batch values avoid allocating a second full-size parameter vector.
    This is an optimization-state control: a model with a smaller residual
    gradient can have a more positive full Hessian even without a quantization-
    boundary mechanism.
    """
    parameter_numel = sum(parameter.numel() for parameter in parameters)
    batch_l2 = []
    batch_rms = []
    batch_max_abs = []
    for input_ids, labels in batches:
        model.zero_grad(set_to_none=True)
        loss = training_loss(
            model,
            input_ids.to(device),
            labels.to(device),
        )
        gradients = torch.autograd.grad(loss, parameters, create_graph=False)
        squared_l2 = sum(
            float(gradient.detach().float().square().sum().item())
            for gradient in gradients
        )
        maximum = max(
            float(gradient.detach().float().abs().max().item())
            for gradient in gradients
        )
        l2 = math.sqrt(max(squared_l2, 0.0))
        batch_l2.append(l2)
        batch_rms.append(l2 / math.sqrt(parameter_numel))
        batch_max_abs.append(maximum)
        del loss, gradients
        model.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return {
        "definition": (
            "gradient of each fixed-calibration batch loss with respect to the "
            "selected latent quantized weights"
        ),
        "selected_parameter_numel": parameter_numel,
        "batch_gradient_l2": batch_l2,
        "batch_gradient_rms": batch_rms,
        "batch_gradient_max_abs": batch_max_abs,
        "mean_batch_gradient_l2": sum(batch_l2) / len(batch_l2),
        "mean_batch_gradient_rms": sum(batch_rms) / len(batch_rms),
        "mean_batch_gradient_max_abs": sum(batch_max_abs) / len(batch_max_abs),
    }


def reset_rng(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def summarize_spectrum(
    nodes: torch.Tensor,
    weights: torch.Tensor,
    dimension: int,
    zero_relative_threshold: float,
    eigenvalue_weight_threshold: float,
) -> dict[str, float | int]:
    normalized_weights = weights / weights.sum()
    mean = float(torch.dot(normalized_weights, nodes).item())
    mean_abs = float(torch.dot(normalized_weights, nodes.abs()).item())
    second_moment = float(
        torch.dot(normalized_weights, nodes.square()).item()
    )
    minimum = float(nodes.min().item())
    maximum = float(nodes.max().item())
    radius = max(abs(minimum), abs(maximum))
    zero_threshold = zero_relative_threshold * radius
    negative = nodes < -zero_threshold
    positive = nodes > zero_threshold
    near_zero = ~(negative | positive)
    weight_filter = weights > eigenvalue_weight_threshold
    weight_filtered_count = int(weight_filter.sum().item())
    if weight_filtered_count == 0:
        raise ValueError(
            "No SLQ quadrature nodes have weight greater than "
            f"{eigenvalue_weight_threshold:.6g}"
        )
    weight_filtered_nodes = nodes[weight_filter]
    weight_filtered_minimum = float(weight_filtered_nodes.min().item())
    weight_filtered_maximum = float(weight_filtered_nodes.max().item())

    positive_moment = float(
        torch.dot(normalized_weights, torch.clamp(nodes, min=0)).item()
    )
    negative_moment_abs = float(
        torch.dot(normalized_weights, torch.clamp(-nodes, min=0)).item()
    )
    moment_denominator = positive_moment + negative_moment_abs
    negative_edge_abs = max(-minimum, 0.0)
    positive_edge = max(maximum, 0.0)
    edge_denominator = positive_edge + negative_edge_abs
    nonzero_mass = float(
        normalized_weights[negative].sum().item()
        + normalized_weights[positive].sum().item()
    )
    positive_mass = float(normalized_weights[positive].sum().item())
    negative_mass = float(normalized_weights[negative].sum().item())

    return {
        "dimension": dimension,
        "num_quadrature_nodes": nodes.numel(),
        "quadrature_weight_sum": float(weights.sum().item()),
        "estimated_minimum_eigenvalue": minimum,
        "estimated_maximum_eigenvalue": maximum,
        "estimated_spectral_radius": radius,
        "eigenvalue_weight_threshold": eigenvalue_weight_threshold,
        "num_nodes_above_weight_threshold": weight_filtered_count,
        "spectral_mass_above_weight_threshold": float(
            normalized_weights[weight_filter].sum().item()
        ),
        "weight_filtered_minimum_eigenvalue": weight_filtered_minimum,
        "weight_filtered_maximum_eigenvalue": weight_filtered_maximum,
        "weight_filtered_spectral_radius": max(
            abs(weight_filtered_minimum), abs(weight_filtered_maximum)
        ),
        "mean_eigenvalue": mean,
        "mean_absolute_eigenvalue": mean_abs,
        "positive_curvature_moment": positive_moment,
        "negative_curvature_moment_abs": negative_moment_abs,
        "positive_to_negative_curvature_moment_ratio": (
            positive_moment / negative_moment_abs
            if negative_moment_abs > 0
            else math.inf
        ),
        "curvature_moment_asymmetry": (
            (positive_moment - negative_moment_abs) / moment_denominator
            if moment_denominator > 0
            else 0.0
        ),
        "positive_edge_magnitude": positive_edge,
        "negative_edge_magnitude_abs": negative_edge_abs,
        "positive_to_negative_edge_ratio": (
            positive_edge / negative_edge_abs if negative_edge_abs > 0 else math.inf
        ),
        "edge_asymmetry": (
            (positive_edge - negative_edge_abs) / edge_denominator
            if edge_denominator > 0
            else 0.0
        ),
        "second_spectral_moment": second_moment,
        "trace_estimate": dimension * mean,
        "hessian_frobenius_norm_estimate": math.sqrt(
            max(dimension * second_moment, 0.0)
        ),
        "zero_absolute_threshold": zero_threshold,
        "negative_spectral_mass": negative_mass,
        "near_zero_spectral_mass": float(normalized_weights[near_zero].sum().item()),
        "positive_spectral_mass": positive_mass,
        "positive_fraction_among_nonzero_spectral_mass": (
            positive_mass / nonzero_mass if nonzero_mass > 0 else 0.0
        ),
    }


def write_nodes_csv(
    path: Path,
    nodes: torch.Tensor,
    weights: torch.Tensor,
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["node_index", "estimated_eigenvalue", "weight"]
        )
        writer.writeheader()
        for index, (node, weight) in enumerate(zip(nodes.tolist(), weights.tolist())):
            writer.writerow(
                {
                    "node_index": index,
                    "estimated_eigenvalue": node,
                    "weight": weight,
                }
            )


def plot_spectrum(
    path: Path,
    nodes: torch.Tensor,
    weights: torch.Tensor,
    title: str = "QAT checkpoint surrogate Hessian spectrum",
) -> float:
    """Plot the Gaussian-broadened SLQ empirical spectral density.

    SLQ returns quadrature nodes (Ritz values) and their spectral weights, not
    one eigenvalue per model parameter. Gaussian broadening turns those weighted
    impulses into the conventional Hessian spectral-density visualization.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nodes_np = nodes.detach().double().cpu().numpy()
    weights_np = weights.detach().double().cpu().numpy()
    order = np.argsort(nodes_np)
    nodes_np = nodes_np[order]
    weights_np = weights_np[order]
    weights_np = weights_np / weights_np.sum()
    x_grid = _spectrum_grid(nodes_np)
    bandwidth = _spectrum_bandwidth(nodes_np)
    density = _gaussian_broadened_density(
        x_grid, nodes_np, weights_np, bandwidth
    )
    density = np.maximum(density, np.finfo(np.float64).tiny)
    density_floor = max(float(density.max()) * 1e-12, np.finfo(np.float64).tiny)

    figure, (density_axis, node_axis) = plt.subplots(
        2,
        1,
        figsize=(9, 6),
        dpi=160,
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )
    figure.suptitle(title)
    density_axis.plot(x_grid, density, color="#245c9a", linewidth=1.7)
    density_axis.fill_between(x_grid, density, color="#5b8ec1", alpha=0.22)
    density_axis.axvline(0.0, color="#b42318", linewidth=1.0, linestyle="--")
    density_axis.set_ylabel("Smoothed spectral density")
    density_axis.set_yscale("log")
    density_axis.set_ylim(bottom=density_floor, top=float(density.max()) * 10)
    density_axis.grid(axis="both", alpha=0.25)

    positive_weight = weights_np > 0
    markerline, stemlines, _ = node_axis.stem(
        nodes_np[positive_weight],
        weights_np[positive_weight],
        linefmt="#8aa4bf",
        markerfmt="o",
        basefmt=" ",
    )
    plt.setp(markerline, markersize=3, markerfacecolor="#245c9a", markeredgewidth=0)
    plt.setp(stemlines, linewidth=0.7, alpha=0.75)
    node_axis.axvline(0.0, color="#b42318", linewidth=1.0, linestyle="--")
    node_axis.set_ylabel("SLQ weight")
    node_axis.set_xlabel("Estimated Hessian eigenvalue λ")
    node_axis.set_yscale("log")
    max_weight = float(weights_np[positive_weight].max())
    node_axis.set_ylim(bottom=max(max_weight * 1e-12, 1e-20), top=max_weight * 10)
    node_axis.grid(axis="both", alpha=0.25)

    nonzero_abs = np.abs(nodes_np[np.nonzero(nodes_np)])
    linthresh = (
        max(float(np.percentile(nonzero_abs, 20)), 1e-8)
        if nonzero_abs.size
        else 1e-8
    )
    for axis in (density_axis, node_axis):
        axis.set_xscale("symlog", linthresh=linthresh)

    density_axis.text(
        0.98,
        0.95,
        (
            f"estimated λmin={nodes_np.min():.4g}\n"
            f"estimated λmax={nodes_np.max():.4g}\n"
            f"bandwidth={bandwidth:.4g}"
        ),
        transform=density_axis.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.85},
    )
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)
    return bandwidth


def _spectrum_grid(nodes: np.ndarray, num_points: int = 4096) -> np.ndarray:
    lower = float(nodes.min())
    upper = float(nodes.max())
    if lower == upper:
        padding = max(1.0, abs(lower))
        lower -= padding
        upper += padding
    padding = 0.05 * (upper - lower)
    return np.linspace(lower - padding, upper + padding, num_points)


def _spectrum_bandwidth(nodes: np.ndarray) -> float:
    if nodes.size <= 1:
        return 1.0
    unique_nodes = np.unique(nodes)
    spacings = np.diff(unique_nodes)
    positive_spacings = spacings[spacings > 0]
    median_spacing = (
        float(np.median(positive_spacings)) if positive_spacings.size else 0.0
    )
    span = float(nodes.max() - nodes.min())
    std = float(np.std(nodes))
    silverman = 1.06 * std * nodes.size ** (-0.2) if std > 0 else 0.0
    candidates = [
        value for value in (median_spacing, silverman, span / 200) if value > 0
    ]
    if not candidates:
        return 1.0
    return max(min(candidates), span * 1e-6, 1e-8)


def _gaussian_broadened_density(
    grid: np.ndarray,
    nodes: np.ndarray,
    weights: np.ndarray,
    bandwidth: float,
) -> np.ndarray:
    normalized_distance = (grid[:, None] - nodes[None, :]) / bandwidth
    kernels = np.exp(-0.5 * normalized_distance**2) / (
        bandwidth * np.sqrt(2 * np.pi)
    )
    return kernels @ weights


def main() -> None:
    args = parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device(args.device)

    checkpoint_dir = Path(args.checkpoint).expanduser().resolve()
    checkpoint_step = _checkpoint_step(checkpoint_dir)
    initialization_state = checkpoint_step == 0
    run_config, run_config_path = load_run_config(checkpoint_dir)
    cache_dir = args.cache_dir or run_config["training_args"].get("cache_dir")
    qat_baseline = run_config["training_args"].get("qat_baseline", "ste")

    # FP32 probes and HVPs avoid BF16 loss of precision in double backward.
    # Eager attention is used because fused attention kernels may not implement
    # the required second derivatives.
    model = load_model(
        checkpoint_dir,
        run_config,
        args.device,
        cache_dir,
        dtype_override=torch.float32,
        attn_implementation="eager",
        initialize_from_base_model=initialization_state,
    )
    checkpoint_aqg_scale_backward = run_config["training_args"].get(
        "aqg_scale_backward"
    )
    if checkpoint_aqg_scale_backward is None:
        checkpoint_aqg_scale_backward = (
            "aqg"
            if bool(
                run_config["training_args"].get(
                    "aqg_analytic_scale_response", True
                )
            )
            else "frozen"
        )
    checkpoint_aqg_analytic_scale_response = (
        checkpoint_aqg_scale_backward == "aqg"
    )
    aqg_scale_gradient_modules_skipped = skip_aqg_scale_gradient_graph(model)
    if (
        qat_baseline == "aqg"
        and checkpoint_aqg_analytic_scale_response
        and aqg_scale_gradient_modules_skipped == 0
    ):
        raise RuntimeError(
            "AQG scale-gradient graph was enabled by the checkpoint but no "
            "quantized AQG modules were found to disable"
        )
    model_args = run_config["model_args"]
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
    raw_batches, data_cursor = build_checkpoint_streaming_batches(
        run_config,
        tokenizer,
        checkpoint_dir,
        args.block_size,
        args.num_batches,
        cache_dir,
    )
    batches = [(batch["input_ids"], batch["labels"]) for batch in raw_batches]

    parameters, parameter_names = select_latent_weights(
        model, args.include_regex, args.exclude_regex
    )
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
    mean_loss, batch_losses = fixed_batch_loss(model, batches, device)
    gradient_control = fixed_batch_gradient_summary(
        model, batches, parameters, device
    )
    reset_rng(args.seed)
    nodes, weights = estimator.spectral_density(
        num_lanczos=args.num_lanczos,
        num_probes=args.num_probes,
        reorthogonalize=args.reorthogonalize,
    )
    nodes = nodes.detach().float().cpu()
    weights = weights.detach().float().cpu()
    summary = summarize_spectrum(
        nodes,
        weights,
        estimator.dim,
        args.zero_relative_threshold,
        args.eigenvalue_weight_threshold,
    )

    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else checkpoint_dir / "surrogate_hessian_slq"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "surrogate_hessian_slq.json"
    tensor_path = output_dir / "surrogate_hessian_slq_nodes.pt"
    csv_path = output_dir / "surrogate_hessian_slq_nodes.csv"
    plot_path = output_dir / "surrogate_hessian_slq.png"

    result = {
        "analysis_version": 5,
        "checkpoint": str(checkpoint_dir),
        "checkpoint_step": checkpoint_step,
        "model_source": (
            "base_pretrained_model_with_qat_initialization"
            if initialization_state
            else "saved_checkpoint"
        ),
        "checkpoint_zero_definition": (
            (
                "input_model_name_or_path after quantized Linear replacement and "
                "training-equivalent weight_clip_val initialization, before any "
                "optimizer step; configured resume checkpoints are not applied"
            )
            if initialization_state
            else None
        ),
        "checkpoint_zero_initialization_dtype": (
            "bfloat16_then_float32_analysis"
            if initialization_state
            and bool(run_config["training_args"].get("bf16", True))
            else ("float32" if initialization_state else None)
        ),
        "run_config": str(run_config_path),
        "qat_baseline": qat_baseline,
        "matrix_definition": (
            "local Hessian of the fixed-calibration QAT surrogate gradient "
            "field for the checkpoint's configured baseline, with respect to "
            "selected latent quantized weights"
        ),
        "interpretation_warning": (
            "This is not the classical Hessian of the piecewise-constant hard-"
            "quantized loss L(Q(W)). SLQ assumes the local surrogate HVP is "
            "symmetric; auxiliary quantizer parameters are excluded."
        ),
        "parameter_scope": "quantized linear latent weights only",
        "aqg_checkpoint_analytic_scale_response": (
            checkpoint_aqg_analytic_scale_response
        ),
        "aqg_checkpoint_scale_backward": checkpoint_aqg_scale_backward,
        "aqg_scale_gradient_graph_skipped": (
            aqg_scale_gradient_modules_skipped > 0
        ),
        "aqg_scale_gradient_modules_skipped": (
            aqg_scale_gradient_modules_skipped
        ),
        "aqg_scale_gradient_graph_note": (
            "Learned quantization scales are fixed auxiliary parameters in "
            "this weight-only H_WW analysis. Omitting their separate AQG "
            "gradient branch does not change the latent-weight response."
        ),
        "selected_parameter_tensors": len(parameters),
        "selected_parameter_numel": estimator.dim,
        "selected_layer_names": parameter_names,
        "include_regex": args.include_regex,
        "exclude_regex": args.exclude_regex,
        "model_dtype": "float32",
        "attention_implementation": "eager",
        "device": args.device,
        "model_mode": "eval_with_grad",
        "num_batches": args.num_batches,
        "block_size": args.block_size,
        "data_cursor": data_cursor,
        "batch_losses": batch_losses,
        "mean_loss": mean_loss,
        "gradient_control": gradient_control,
        "num_lanczos": args.num_lanczos,
        "num_probes": args.num_probes,
        "probe_seed": args.seed,
        "reorthogonalize": args.reorthogonalize,
        "zero_relative_threshold": args.zero_relative_threshold,
        "eigenvalue_weight_threshold": args.eigenvalue_weight_threshold,
        "spectrum": summary,
        "artifacts": {
            "nodes_pt": str(tensor_path),
            "nodes_csv": str(csv_path),
            "plot_png": None if args.no_plot else str(plot_path),
        },
    }

    torch.save(
        {"nodes": nodes, "weights": weights, "dimension": estimator.dim},
        tensor_path,
    )
    write_nodes_csv(csv_path, nodes, weights)
    plot_bandwidth = None
    if not args.no_plot:
        plot_bandwidth = plot_spectrum(
            plot_path,
            nodes,
            weights,
            title=(
                f"{checkpoint_dir.name} {qat_baseline.upper()} "
                "surrogate Hessian spectrum"
            ),
        )
        result["plot_gaussian_bandwidth"] = plot_bandwidth
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")

    print(json.dumps({"mean_loss": mean_loss, "spectrum": summary}, indent=2))
    print(f"Wrote {json_path}")
    print(f"Wrote {tensor_path}")
    print(f"Wrote {csv_path}")
    if not args.no_plot:
        print(f"Wrote {plot_path}")


if __name__ == "__main__":
    main()
