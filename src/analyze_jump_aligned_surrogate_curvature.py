"""Test whether checkpoint-to-checkpoint quantization jumps align with curvature.

The analysis loads checkpoint B as the differentiable QAT model and constructs
directions from checkpoint A -> B for the selected latent quantized weights.
It then evaluates fixed-data surrogate-Hessian Rayleigh quotients with exact
Hessian-vector products.

Two questions are tested:

1. Is the observed code-jump direction more negatively curved than matched
   controls with the same coordinate magnitudes or the same per-layer norms?
2. Does its quadratic form come from within-layer Hessian blocks or from
   cross-layer coupling?

The default cross-layer decomposition is an unbiased Rademacher estimator.  If
``d = sum_l d_l`` and independent signs eps_l are attached to whole layers,

    E[(sum_l eps_l d_l)^T H (sum_l eps_l d_l)]
        = sum_l d_l^T H_ll d_l.

Subtracting this estimate from ``d^T H d`` estimates the cross-layer term.  An
exact, one-HVP-per-group mode is also available.

No optimizer or training step is performed.  Endpoint differences still miss
any quantization changes that reverse between saved checkpoints.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Optional

import torch
import transformers
from safetensors import safe_open

from algorithms.adapters import iter_quantized_weight_handles
from analyze_checkpoint_surrogate_hessian_spectrum import (
    build_checkpoint_streaming_batches,
    training_loss,
)
from analyze_qweight_checkpoint_dynamics import quantize
from analyze_winq_gradient_contribution import load_model, load_run_config
from large_qat.quantization_scheme import STRETCHED_ELASTIC, infer_weight_quantizer
from models.quantization import SLQ


VECTOR_NAMES = (
    "code_jump",
    "zero_crossing_code_jump",
    "quantized_endpoint_delta",
    "latent_update",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Measure surrogate-Hessian curvature along observed quantization "
            "jump directions and decompose within- versus cross-layer terms."
        )
    )
    parser.add_argument("--checkpoint_a", required=True)
    parser.add_argument("--checkpoint_b", required=True)
    parser.add_argument("--num_batches", type=int, default=1)
    parser.add_argument("--block_size", type=int, default=128)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cache_dir", default=None)
    parser.add_argument("--include_regex", default=None)
    parser.add_argument("--exclude_regex", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--control_vector",
        choices=VECTOR_NAMES,
        default="code_jump",
        help="Base direction used for matched random controls.",
    )
    parser.add_argument(
        "--num_support_sign_controls",
        type=int,
        default=3,
        help="Controls preserving the support and absolute coordinate values.",
    )
    parser.add_argument(
        "--num_layer_random_controls",
        type=int,
        default=3,
        help="Dense random controls preserving every layer's direction norm.",
    )
    parser.add_argument(
        "--decomposition_vectors",
        default="code_jump",
        help=f"Comma-separated subset of: {', '.join(VECTOR_NAMES)}.",
    )
    parser.add_argument(
        "--decomposition_group",
        choices=("layer", "block", "projection"),
        default="layer",
        help="Groups defining diagonal Hessian blocks in the decomposition.",
    )
    parser.add_argument(
        "--decomposition_method",
        choices=("rademacher", "exact"),
        default="rademacher",
        help=(
            "Rademacher is unbiased and uses num_group_sign_probes HVPs; exact "
            "uses one HVP per nonzero group."
        ),
    )
    parser.add_argument("--num_group_sign_probes", type=int, default=8)
    args = parser.parse_args()

    if args.num_batches <= 0:
        parser.error("--num_batches must be positive")
    if args.block_size <= 1:
        parser.error("--block_size must be greater than one")
    for name in (
        "num_support_sign_controls",
        "num_layer_random_controls",
        "num_group_sign_probes",
    ):
        if getattr(args, name) < 0:
            parser.error(f"--{name} must be non-negative")
    if args.decomposition_method == "rademacher" and args.num_group_sign_probes <= 0:
        parser.error("Rademacher decomposition requires positive group-sign probes")

    requested = [value.strip() for value in args.decomposition_vectors.split(",")]
    if not requested or any(value not in VECTOR_NAMES for value in requested):
        parser.error(
            "--decomposition_vectors must be a nonempty comma-separated subset of "
            + ", ".join(VECTOR_NAMES)
        )
    args.decomposition_vectors = list(dict.fromkeys(requested))
    return args


def checkpoint_step(path: Path) -> int:
    match = re.fullmatch(r"checkpoint-(\d+)", path.name)
    if match is None:
        raise ValueError(f"Expected checkpoint-<step>, got {path}")
    return int(match.group(1))


def select_handles(
    model: torch.nn.Module,
    include_regex: Optional[str],
    exclude_regex: Optional[str],
):
    include = re.compile(include_regex) if include_regex else None
    exclude = re.compile(exclude_regex) if exclude_regex else None
    handles = []
    for handle in iter_quantized_weight_handles(model):
        if include is not None and include.search(handle.name) is None:
            continue
        if exclude is not None and exclude.search(handle.name) is not None:
            continue
        handles.append(handle)
    if not handles:
        raise ValueError("No quantized latent-weight tensors matched the filters")
    return handles


def layer_identity(name: str) -> tuple[Optional[int], str]:
    match = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", name)
    block = int(match.group(1)) if match else None
    projection = name.rsplit(".", maxsplit=1)[-1]
    return block, projection


def group_name(segment: dict, mode: str) -> str:
    if mode == "layer":
        return str(segment["layer_name"])
    if mode == "block":
        block = segment["block_index"]
        return f"block-{block:02d}" if block is not None else "block-other"
    if mode == "projection":
        return str(segment["projection"])
    raise ValueError(mode)


def tensor_sum_squares(tensor: torch.Tensor) -> float:
    return float(tensor.float().square().sum(dtype=torch.float64).item())


def vector_sum_squares(vector: torch.Tensor) -> float:
    # Keeping the accumulation in float64 avoids loss of precision for a 1B
    # coordinate vector without materializing a float64 copy.
    return float(vector.square().sum(dtype=torch.float64).item())


def normalized_level_from_code(
    code: torch.Tensor, w_bits: int, weight_quantizer: str
) -> torch.Tensor:
    """Return the exact reconstruction coefficient Q(W) / alpha."""
    if w_bits == 1:
        return code.float()
    if weight_quantizer == STRETCHED_ELASTIC and w_bits == 0:
        return code.float() / 1.5
    if weight_quantizer == STRETCHED_ELASTIC and w_bits == 2:
        return (code.float() + 0.5) / 2.0
    return code.float()


def build_checkpoint_directions(
    checkpoint_a: Path,
    checkpoint_b: Path,
    handles,
    w_bits: int,
    weight_quantizer: str,
) -> tuple[dict[str, torch.Tensor], list[dict], dict[str, int | float]]:
    """Build CPU FP32 directions in exactly the model/HVP parameter order.

    ``code_jump`` uses endpoint code indices but reconstructs both indices on
    checkpoint B's grid.  It is therefore zero when the code is unchanged and
    excludes the dense change in Q caused solely by learned-scale drift.
    """
    path_a = checkpoint_a / "model.safetensors"
    path_b = checkpoint_b / "model.safetensors"
    pieces: dict[str, list[torch.Tensor]] = {name: [] for name in VECTOR_NAMES}
    segments = []
    totals: dict[str, int | float] = {
        "selected_numel": 0,
        "code_transition_count": 0,
        "latent_zero_crossing_count": 0,
        "zero_crossing_code_transition_count": 0,
        "code_jump_squared_norm": 0.0,
        "zero_crossing_code_jump_squared_norm": 0.0,
        "quantized_endpoint_delta_squared_norm": 0.0,
        "latent_update_squared_norm": 0.0,
    }
    offset = 0
    with safe_open(str(path_a), framework="pt", device="cpu") as file_a, safe_open(
        str(path_b), framework="pt", device="cpu"
    ) as file_b:
        keys_a = set(file_a.keys())
        keys_b = set(file_b.keys())
        for handle in handles:
            weight_key = f"{handle.name}.weight"
            clip_key = f"{handle.name}.weight_clip_val"
            missing = {weight_key, clip_key} - keys_a | {weight_key, clip_key} - keys_b
            if missing:
                raise KeyError(f"Missing checkpoint tensors: {sorted(missing)}")

            weight_a = file_a.get_tensor(weight_key).float()
            weight_b = file_b.get_tensor(weight_key).float()
            clip_a = file_a.get_tensor(clip_key).float().clamp_min(1e-5)
            clip_b = file_b.get_tensor(clip_key).float().clamp_min(1e-5)
            if tuple(weight_b.shape) != tuple(handle.weight.shape):
                raise ValueError(
                    f"Shape mismatch for {handle.name}: checkpoint {weight_b.shape}, "
                    f"model {handle.weight.shape}"
                )

            code_a, quantized_a = quantize(
                weight_a, clip_a, w_bits, weight_quantizer
            )
            code_b, quantized_b = quantize(
                weight_b, clip_b, w_bits, weight_quantizer
            )
            normalized_level_a = normalized_level_from_code(
                code_a, w_bits, weight_quantizer
            )
            normalized_level_b = normalized_level_from_code(
                code_b, w_bits, weight_quantizer
            )
            code_jump = (normalized_level_b - normalized_level_a) * clip_b
            quantized_endpoint_delta = quantized_b.float() - quantized_a.float()
            latent_update = weight_b - weight_a
            zero_crossing = ((weight_a < 0) & (weight_b > 0)) | (
                (weight_a > 0) & (weight_b < 0)
            )
            code_changed = code_a != code_b
            zero_crossing_code_jump = code_jump * zero_crossing

            layer_vectors = {
                "code_jump": code_jump,
                "zero_crossing_code_jump": zero_crossing_code_jump,
                "quantized_endpoint_delta": quantized_endpoint_delta,
                "latent_update": latent_update,
            }
            for name, tensor in layer_vectors.items():
                pieces[name].append(tensor.reshape(-1).contiguous())
                totals[f"{name}_squared_norm"] = float(
                    totals[f"{name}_squared_norm"]
                ) + tensor_sum_squares(tensor)

            numel = weight_a.numel()
            block, projection = layer_identity(handle.name)
            segments.append(
                {
                    "layer_name": handle.name,
                    "block_index": block,
                    "projection": projection,
                    "start": offset,
                    "stop": offset + numel,
                    "numel": numel,
                    **{
                        f"{name}_squared_norm": tensor_sum_squares(tensor)
                        for name, tensor in layer_vectors.items()
                    },
                }
            )
            offset += numel
            totals["selected_numel"] = int(totals["selected_numel"]) + numel
            totals["code_transition_count"] = int(
                totals["code_transition_count"]
            ) + int(torch.count_nonzero(code_changed).item())
            totals["latent_zero_crossing_count"] = int(
                totals["latent_zero_crossing_count"]
            ) + int(torch.count_nonzero(zero_crossing).item())
            totals["zero_crossing_code_transition_count"] = int(
                totals["zero_crossing_code_transition_count"]
            ) + int(torch.count_nonzero(zero_crossing & code_changed).item())

            del (
                weight_a,
                weight_b,
                clip_a,
                clip_b,
                code_a,
                code_b,
                quantized_a,
                quantized_b,
                normalized_level_a,
                normalized_level_b,
                code_jump,
                quantized_endpoint_delta,
                latent_update,
                zero_crossing,
                code_changed,
                zero_crossing_code_jump,
            )

    vectors = {name: torch.cat(values) for name, values in pieces.items()}
    expected = sum(handle.weight.numel() for handle in handles)
    if any(vector.numel() != expected for vector in vectors.values()):
        raise RuntimeError("Direction length does not match selected Hessian dimension")
    return vectors, segments, totals


def evaluate_direction(
    name: str,
    kind: str,
    vector: torch.Tensor,
    matvec,
    device: torch.device,
) -> dict[str, object]:
    norm_sq = vector_sum_squares(vector)
    nonzero = int(torch.count_nonzero(vector).item())
    row: dict[str, object] = {
        "direction_name": name,
        "direction_kind": kind,
        "dimension": vector.numel(),
        "nonzero_count": nonzero,
        "nonzero_fraction": nonzero / max(1, vector.numel()),
        "direction_l2": math.sqrt(max(norm_sq, 0.0)),
        "valid": norm_sq > 0,
        "rayleigh_quotient": None,
        "unit_hvp_l2": None,
        "direction_hvp_cosine": None,
    }
    if norm_sq <= 0:
        print(f"  skip zero direction: {name}")
        return row

    print(f"  HVP direction: {name}")
    direction = vector.to(device=device, dtype=torch.float32)
    direction.mul_(1.0 / math.sqrt(norm_sq))
    hvp = matvec(direction)
    rayleigh = float(torch.dot(direction, hvp).item())
    hvp_l2 = float(torch.linalg.vector_norm(hvp.float()).item())
    row.update(
        {
            "rayleigh_quotient": rayleigh,
            "unit_hvp_l2": hvp_l2,
            "direction_hvp_cosine": rayleigh / hvp_l2 if hvp_l2 > 0 else 0.0,
        }
    )
    del direction, hvp
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return row


def support_sign_control(
    base: torch.Tensor,
    segments: Iterable[dict],
    generator: torch.Generator,
) -> torch.Tensor:
    control = base.abs()
    for segment in segments:
        start, stop = int(segment["start"]), int(segment["stop"])
        signs = torch.randint(
            0,
            2,
            (stop - start,),
            dtype=torch.int8,
            generator=generator,
        )
        signs = signs.to(torch.float32).mul_(2).sub_(1)
        control[start:stop].mul_(signs)
    return control


def layer_random_control(
    base: torch.Tensor,
    segments: Iterable[dict],
    generator: torch.Generator,
) -> torch.Tensor:
    """Draw a dense random direction with every layer's base-vector norm."""
    control = torch.zeros_like(base)
    for segment in segments:
        start, stop = int(segment["start"]), int(segment["stop"])
        target_sq = vector_sum_squares(base[start:stop])
        if target_sq <= 0:
            continue
        sample = torch.randn(stop - start, generator=generator, dtype=torch.float32)
        sample_sq = vector_sum_squares(sample)
        sample.mul_(math.sqrt(target_sq / sample_sq))
        control[start:stop].copy_(sample)
    return control


def build_groups(segments: list[dict], mode: str) -> dict[str, list[tuple[int, int]]]:
    groups: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for segment in segments:
        groups[group_name(segment, mode)].append(
            (int(segment["start"]), int(segment["stop"]))
        )
    return dict(sorted(groups.items()))


def group_norm_rows(
    vector_name: str,
    vector: torch.Tensor,
    groups: dict[str, list[tuple[int, int]]],
) -> list[dict[str, object]]:
    total_sq = vector_sum_squares(vector)
    rows = []
    for name, slices in groups.items():
        squared_norm = sum(vector_sum_squares(vector[start:stop]) for start, stop in slices)
        rows.append(
            {
                "vector_name": vector_name,
                "group_name": name,
                "num_slices": len(slices),
                "squared_norm": squared_norm,
                "norm_fraction": squared_norm / total_sq if total_sq > 0 else 0.0,
            }
        )
    return rows


def rademacher_diagonal_decomposition(
    vector_name: str,
    vector: torch.Tensor,
    groups: dict[str, list[tuple[int, int]]],
    actual_rayleigh: float,
    num_probes: int,
    generator: torch.Generator,
    matvec,
    device: torch.device,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    probe_rows = []
    group_items = list(groups.items())
    for probe_index in range(num_probes):
        probe = vector.clone()
        signs = torch.randint(
            0, 2, (len(group_items),), dtype=torch.int8, generator=generator
        )
        signs = signs.to(torch.float32).mul_(2).sub_(1)
        for sign, (_, slices) in zip(signs.tolist(), group_items):
            if sign < 0:
                for start, stop in slices:
                    probe[start:stop].neg_()
        row = evaluate_direction(
            f"{vector_name}_group_sign_probe_{probe_index:03d}",
            "decomposition_probe",
            probe,
            matvec,
            device,
        )
        probe_rows.append(
            {
                "vector_name": vector_name,
                "probe_index": probe_index,
                "quadratic_form": row["rayleigh_quotient"],
            }
        )
        del probe

    values = [float(row["quadratic_form"]) for row in probe_rows]
    mean = sum(values) / len(values)
    variance = (
        sum((value - mean) ** 2 for value in values) / (len(values) - 1)
        if len(values) > 1
        else 0.0
    )
    standard_error = math.sqrt(variance / len(values))
    cross = actual_rayleigh - mean
    denominator = abs(mean) + abs(cross)
    summary = {
        "vector_name": vector_name,
        "method": "rademacher",
        "num_groups": len(groups),
        "num_probes": num_probes,
        "total_rayleigh_quotient": actual_rayleigh,
        "group_diagonal_quadratic_estimate": mean,
        "group_diagonal_standard_error": standard_error,
        "group_diagonal_ci95_low": mean - 1.96 * standard_error,
        "group_diagonal_ci95_high": mean + 1.96 * standard_error,
        "cross_group_quadratic_estimate": cross,
        "cross_group_standard_error": standard_error,
        "cross_group_ci95_low": cross - 1.96 * standard_error,
        "cross_group_ci95_high": cross + 1.96 * standard_error,
        "cross_group_fraction_of_absolute_components": (
            cross / denominator if denominator > 0 else 0.0
        ),
    }
    return summary, probe_rows


def exact_diagonal_decomposition(
    vector_name: str,
    vector: torch.Tensor,
    groups: dict[str, list[tuple[int, int]]],
    actual_rayleigh: float,
    matvec,
    device: torch.device,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    total_sq = vector_sum_squares(vector)
    contribution_rows = []
    diagonal = 0.0
    workspace = torch.zeros_like(vector)
    for index, (name, slices) in enumerate(groups.items()):
        workspace.zero_()
        group_sq = 0.0
        for start, stop in slices:
            workspace[start:stop].copy_(vector[start:stop])
            group_sq += vector_sum_squares(vector[start:stop])
        if group_sq <= 0:
            contribution_rows.append(
                {
                    "vector_name": vector_name,
                    "group_index": index,
                    "group_name": name,
                    "squared_norm": 0.0,
                    "norm_fraction": 0.0,
                    "group_rayleigh_quotient": None,
                    "total_normalized_diagonal_contribution": 0.0,
                }
            )
            continue
        row = evaluate_direction(
            f"{vector_name}_exact_group_{name}",
            "exact_decomposition_group",
            workspace,
            matvec,
            device,
        )
        rayleigh = float(row["rayleigh_quotient"])
        contribution = rayleigh * group_sq / total_sq
        diagonal += contribution
        contribution_rows.append(
            {
                "vector_name": vector_name,
                "group_index": index,
                "group_name": name,
                "squared_norm": group_sq,
                "norm_fraction": group_sq / total_sq,
                "group_rayleigh_quotient": rayleigh,
                "total_normalized_diagonal_contribution": contribution,
            }
        )
    del workspace
    cross = actual_rayleigh - diagonal
    denominator = abs(diagonal) + abs(cross)
    summary = {
        "vector_name": vector_name,
        "method": "exact",
        "num_groups": len(groups),
        "num_probes": len(groups),
        "total_rayleigh_quotient": actual_rayleigh,
        "group_diagonal_quadratic_estimate": diagonal,
        "group_diagonal_standard_error": 0.0,
        "group_diagonal_ci95_low": diagonal,
        "group_diagonal_ci95_high": diagonal,
        "cross_group_quadratic_estimate": cross,
        "cross_group_standard_error": 0.0,
        "cross_group_ci95_low": cross,
        "cross_group_ci95_high": cross,
        "cross_group_fraction_of_absolute_components": (
            cross / denominator if denominator > 0 else 0.0
        ),
    }
    return summary, contribution_rows


def summarize_controls(
    rows: list[dict[str, object]], actual_rayleigh: Optional[float]
) -> dict[str, dict[str, float | int | None]]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row["direction_kind"] not in {
            "support_sign_control",
            "layer_random_control",
        }:
            continue
        if row["rayleigh_quotient"] is not None:
            grouped[str(row["direction_kind"])].append(
                float(row["rayleigh_quotient"])
            )
    summaries = {}
    for name, values in grouped.items():
        mean = sum(values) / len(values)
        variance = (
            sum((value - mean) ** 2 for value in values) / (len(values) - 1)
            if len(values) > 1
            else 0.0
        )
        summaries[name] = {
            "num_controls": len(values),
            "mean_rayleigh_quotient": mean,
            "sample_std_rayleigh_quotient": math.sqrt(variance),
            "minimum_rayleigh_quotient": min(values),
            "maximum_rayleigh_quotient": max(values),
            "observed_minus_control_mean": (
                actual_rayleigh - mean if actual_rayleigh is not None else None
            ),
        }
    return summaries


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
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
    checkpoint_a = Path(args.checkpoint_a).expanduser().resolve()
    checkpoint_b = Path(args.checkpoint_b).expanduser().resolve()
    step_a = checkpoint_step(checkpoint_a)
    step_b = checkpoint_step(checkpoint_b)
    if step_b <= step_a:
        raise ValueError("checkpoint_b must follow checkpoint_a")

    run_config_a, run_config_path_a = load_run_config(checkpoint_a)
    run_config_b, run_config_path_b = load_run_config(checkpoint_b)
    if run_config_a["model_args"] != run_config_b["model_args"]:
        raise ValueError("Checkpoint model configurations differ")
    run_config = run_config_b
    cache_dir = args.cache_dir or run_config["training_args"].get("cache_dir")
    model_args = run_config["model_args"]
    w_bits = int(model_args["w_bits"])
    weight_quantizer = infer_weight_quantizer(model_args)

    model = load_model(
        checkpoint_b,
        run_config,
        args.device,
        cache_dir,
        dtype_override=torch.float32,
        attn_implementation="eager",
    )
    handles = select_handles(model, args.include_regex, args.exclude_regex)
    parameters = [handle.weight for handle in handles]
    parameter_names = [handle.name for handle in handles]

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
        checkpoint_b,
        args.block_size,
        args.num_batches,
        cache_dir,
    )
    batches = [(batch["input_ids"], batch["labels"]) for batch in raw_batches]

    print(
        f"Building directions for checkpoint-{step_a} -> checkpoint-{step_b}; "
        f"{len(handles)} selected layers, W{w_bits} {weight_quantizer}."
    )
    vectors, segments, transition_summary = build_checkpoint_directions(
        checkpoint_a,
        checkpoint_b,
        handles,
        w_bits,
        weight_quantizer,
    )
    selected_numel = max(1, int(transition_summary["selected_numel"]))
    latent_crossings = max(
        1, int(transition_summary["latent_zero_crossing_count"])
    )
    transition_summary.update(
        {
            "code_transition_rate": int(
                transition_summary["code_transition_count"]
            )
            / selected_numel,
            "latent_zero_crossing_rate": int(
                transition_summary["latent_zero_crossing_count"]
            )
            / selected_numel,
            "zero_crossing_code_transition_rate": int(
                transition_summary["zero_crossing_code_transition_count"]
            )
            / selected_numel,
            "zero_crossing_to_code_transition_probability": int(
                transition_summary["zero_crossing_code_transition_count"]
            )
            / latent_crossings,
        }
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
    if estimator.dim != vectors["code_jump"].numel():
        raise RuntimeError("Hessian dimension does not match checkpoint directions")

    direction_rows = []
    actual_rows = {}
    for vector_name in VECTOR_NAMES:
        row = evaluate_direction(
            vector_name,
            "observed",
            vectors[vector_name],
            estimator.matvec,
            device,
        )
        direction_rows.append(row)
        actual_rows[vector_name] = row

    generator = torch.Generator(device="cpu")
    generator.manual_seed(args.seed)
    control_base = vectors[args.control_vector]
    for index in range(args.num_support_sign_controls):
        control = support_sign_control(control_base, segments, generator)
        direction_rows.append(
            evaluate_direction(
                f"{args.control_vector}_support_sign_{index:03d}",
                "support_sign_control",
                control,
                estimator.matvec,
                device,
            )
        )
        del control
    for index in range(args.num_layer_random_controls):
        control = layer_random_control(control_base, segments, generator)
        direction_rows.append(
            evaluate_direction(
                f"{args.control_vector}_layer_random_{index:03d}",
                "layer_random_control",
                control,
                estimator.matvec,
                device,
            )
        )
        del control

    groups = build_groups(segments, args.decomposition_group)
    decomposition_rows = []
    probe_rows = []
    exact_group_rows = []
    norm_rows = []
    for vector_name in args.decomposition_vectors:
        vector = vectors[vector_name]
        norm_rows.extend(group_norm_rows(vector_name, vector, groups))
        actual_rayleigh = actual_rows[vector_name]["rayleigh_quotient"]
        if actual_rayleigh is None:
            decomposition_rows.append(
                {
                    "vector_name": vector_name,
                    "method": args.decomposition_method,
                    "num_groups": len(groups),
                    "valid": False,
                    "reason": "zero direction",
                }
            )
            continue
        if args.decomposition_method == "rademacher":
            summary, rows = rademacher_diagonal_decomposition(
                vector_name,
                vector,
                groups,
                float(actual_rayleigh),
                args.num_group_sign_probes,
                generator,
                estimator.matvec,
                device,
            )
            probe_rows.extend(rows)
        else:
            summary, rows = exact_diagonal_decomposition(
                vector_name,
                vector,
                groups,
                float(actual_rayleigh),
                estimator.matvec,
                device,
            )
            exact_group_rows.extend(rows)
        summary["valid"] = True
        summary["group_definition"] = args.decomposition_group
        decomposition_rows.append(summary)

    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else checkpoint_b / f"jump_curvature_from_{step_a}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "analysis_version": 1,
        "checkpoint_a": str(checkpoint_a),
        "checkpoint_b": str(checkpoint_b),
        "step_a": step_a,
        "step_b": step_b,
        "step_gap": step_b - step_a,
        "run_config_a": str(run_config_path_a),
        "run_config_b": str(run_config_path_b),
        "w_bits": w_bits,
        "weight_quantizer": weight_quantizer,
        "matrix_definition": (
            "checkpoint-B fixed-calibration local surrogate Hessian with respect "
            "to selected latent quantized weights"
        ),
        "direction_definitions": {
            "code_jump": (
                "Endpoint code-level change reconstructed on checkpoint B's grid; "
                "zero for unchanged codes and excludes pure learned-scale drift."
            ),
            "zero_crossing_code_jump": (
                "code_jump restricted to coordinates whose latent weights change sign."
            ),
            "quantized_endpoint_delta": "Q_B(W_B)-Q_A(W_A), including scale drift.",
            "latent_update": "W_B-W_A.",
            "rayleigh_quotient": "d^T H_sur(B) d / ||d||^2.",
        },
        "interpretation_warning": (
            "Checkpoint endpoints miss reversed intermediate jumps. A negative "
            "Rayleigh quotient establishes local negative curvature alignment at B, "
            "not that the jump created the negative eigenvalue."
        ),
        "selected_parameter_tensors": len(parameters),
        "selected_parameter_numel": estimator.dim,
        "selected_layer_names": parameter_names,
        "include_regex": args.include_regex,
        "exclude_regex": args.exclude_regex,
        "model_dtype": "float32",
        "attention_implementation": "eager",
        "device": args.device,
        "num_batches": args.num_batches,
        "block_size": args.block_size,
        "data_cursor": data_cursor,
        "seed": args.seed,
        "control_vector": args.control_vector,
        "num_support_sign_controls": args.num_support_sign_controls,
        "num_layer_random_controls": args.num_layer_random_controls,
        "decomposition_group": args.decomposition_group,
        "decomposition_method": args.decomposition_method,
        "num_group_sign_probes": args.num_group_sign_probes,
        "transition_summary": transition_summary,
        "directions": direction_rows,
        "control_summaries": summarize_controls(
            direction_rows,
            (
                float(actual_rows[args.control_vector]["rayleigh_quotient"])
                if actual_rows[args.control_vector]["rayleigh_quotient"] is not None
                else None
            ),
        ),
        "decompositions": decomposition_rows,
        "artifacts": {
            "directions_csv": str(output_dir / "directional_curvature.csv"),
            "decomposition_probes_csv": (
                str(output_dir / "decomposition_probes.csv") if probe_rows else None
            ),
            "exact_group_contributions_csv": (
                str(output_dir / "exact_group_contributions.csv")
                if exact_group_rows
                else None
            ),
            "group_norms_csv": str(output_dir / "group_norms.csv"),
        },
    }

    json_path = output_dir / "jump_aligned_surrogate_curvature.json"
    write_csv(output_dir / "directional_curvature.csv", direction_rows)
    write_csv(output_dir / "decomposition_probes.csv", probe_rows)
    write_csv(output_dir / "exact_group_contributions.csv", exact_group_rows)
    write_csv(output_dir / "group_norms.csv", norm_rows)
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print(json.dumps({"directions": direction_rows, "decompositions": decomposition_rows}, indent=2))
    print(f"Wrote {json_path}")


if __name__ == "__main__":
    main()
