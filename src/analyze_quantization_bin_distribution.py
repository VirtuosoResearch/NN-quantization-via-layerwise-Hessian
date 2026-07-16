"""Plot latent weights and their signed distance to quantization bin centers.

The large-QAT quantizer learns one ``alpha`` per output row.  Raw bin centers
therefore differ from row to row, so this analysis uses the comparable
coordinates

    latent coordinate = W / alpha
    center residual = (Q(W) - W) / qstep

where ``qstep`` is the distance between adjacent reconstruction levels.  The
center residual is in [-0.5, 0.5] for weights inside a non-saturated cell.
Weights outside the plotted ranges are counted explicitly in the JSON output.

The script reads one layer at a time from ``model.safetensors`` and never loads
or runs the language model.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Dict, Iterable, Optional

import torch
from safetensors import safe_open

from large_qat.quantization_scheme import (
    STRETCHED_ELASTIC,
    WEIGHT_QUANTIZERS,
    infer_weight_quantizer,
    normalize_weight_quantizer,
)


SUPPORTED_BITS = {0, 1, 2, 3, 4}
CENTER_THRESHOLDS = (0.01, 0.05, 0.1)
BOUNDARY_THRESHOLDS = (0.01, 0.05, 0.1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Histogram W/alpha and the signed distance (Q(W)-W)/qstep from "
            "latent weights to their closest quantization bin center."
        )
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Checkpoint directory or its model.safetensors file.",
    )
    parser.add_argument(
        "--w_bits",
        type=int,
        default=None,
        help="Default bit width; inferred from large_run_config.json when omitted.",
    )
    parser.add_argument(
        "--weight_quantizer",
        choices=("auto", *WEIGHT_QUANTIZERS),
        default="auto",
        help=(
            "Quantizer family metadata. auto reads large_run_config.json and "
            "otherwise uses fixed routing: W0/W2 stretched_elastic, other widths LSQ."
        ),
    )
    parser.add_argument(
        "--layerwise_bit_config",
        default=None,
        help="Optional JSON assigning bits per module; unspecified layers use --w_bits.",
    )
    parser.add_argument(
        "--include_regex", default=None, help="Only include matching quantized layers."
    )
    parser.add_argument(
        "--exclude_regex", default=None, help="Exclude matching quantized layers."
    )
    parser.add_argument("--bins", type=int, default=100)
    parser.add_argument(
        "--latent_range",
        default=None,
        help="Optional LOW,HIGH range for W/alpha; defaults to quantizer support.",
    )
    parser.add_argument(
        "--residual_range",
        default="-0.5,0.5",
        help="LOW,HIGH range for (Q(W)-W)/qstep.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Device used for one layer at a time (normally cpu).",
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Defaults to CHECKPOINT/quantization_bin_distribution.",
    )
    parser.add_argument(
        "--plot_per_layer",
        action="store_true",
        help="Also write a two-panel PNG for every matched layer.",
    )
    parser.add_argument("--no_plot", action="store_true")
    args = parser.parse_args()
    if args.bins <= 0:
        parser.error("--bins must be positive")
    if args.w_bits is not None and args.w_bits not in SUPPORTED_BITS:
        parser.error("--w_bits must be one of 0, 1, 2, 3, 4")
    return args


def resolve_model_path(checkpoint: str) -> tuple[Path, Path]:
    path = Path(checkpoint).expanduser().resolve()
    if path.is_dir():
        checkpoint_dir = path
        model_path = path / "model.safetensors"
    else:
        model_path = path
        checkpoint_dir = path.parent
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    return model_path, checkpoint_dir


def find_run_config(checkpoint_dir: Path) -> Optional[Path]:
    for directory in (checkpoint_dir, *checkpoint_dir.parents):
        candidate = directory / "large_run_config.json"
        if candidate.is_file():
            return candidate
    return None


def resolve_default_w_bits(explicit: Optional[int], checkpoint_dir: Path) -> int:
    if explicit is not None:
        return explicit
    config_path = find_run_config(checkpoint_dir)
    if config_path is None:
        raise ValueError(
            "Could not find large_run_config.json above the checkpoint; pass --w_bits."
        )
    with config_path.open(encoding="utf-8") as handle:
        config = json.load(handle)
    try:
        w_bits = int(config["model_args"]["w_bits"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Could not infer w_bits from {config_path}") from exc
    if w_bits not in SUPPORTED_BITS:
        raise ValueError(f"Unsupported w_bits={w_bits}; expected one of 0, 1, 2, 3, 4")
    return w_bits


def resolve_weight_quantizer(explicit: str, checkpoint_dir: Path, w_bits: int) -> str:
    if explicit != "auto":
        return normalize_weight_quantizer(explicit, w_bits)
    config_path = find_run_config(checkpoint_dir)
    if config_path is None:
        return infer_weight_quantizer({"w_bits": w_bits})
    with config_path.open(encoding="utf-8") as handle:
        model_args = json.load(handle).get("model_args", {})
    model_args.setdefault("w_bits", w_bits)
    return infer_weight_quantizer(model_args)


def load_bits_by_layer(path: Optional[str]) -> Dict[str, int]:
    if path is None:
        return {}
    config_path = Path(path).expanduser().resolve()
    with config_path.open(encoding="utf-8") as handle:
        config = json.load(handle)
    if "modules" in config:
        result = {item["name"]: int(item["bits"]) for item in config["modules"]}
    elif "blocks" in config:
        result = {item["name"]: int(item["bits"]) for item in config["blocks"]}
    else:
        result = {
            name: int(bits) for name, bits in config.get("bits_by_module", {}).items()
        }
    invalid = {name: bits for name, bits in result.items() if bits not in SUPPORTED_BITS}
    if invalid:
        first_name, first_bits = next(iter(invalid.items()))
        raise ValueError(f"Unsupported bits={first_bits} for layer {first_name}")
    return result


def matched_layer_names(
    keys: Iterable[str], include_regex: Optional[str], exclude_regex: Optional[str]
) -> list[str]:
    keys = set(keys)
    include = re.compile(include_regex) if include_regex else None
    exclude = re.compile(exclude_regex) if exclude_regex else None
    suffix = ".weight_clip_val"
    names = []
    for key in keys:
        if not key.endswith(suffix):
            continue
        name = key[: -len(suffix)]
        if f"{name}.weight" not in keys:
            continue
        if include and not include.search(name):
            continue
        if exclude and exclude.search(name):
            continue
        names.append(name)
    if not names:
        raise ValueError("No quantized layers matched the requested filters")
    return sorted(names)


def _resolve_quantizer_for_bits(weight_quantizer: str, w_bits: int) -> str:
    if weight_quantizer == "auto":
        return infer_weight_quantizer({"w_bits": w_bits})
    return normalize_weight_quantizer(weight_quantizer, w_bits)


def normalized_bin_centers(
    w_bits: int, weight_quantizer: str = "auto"
) -> list[float]:
    weight_quantizer = _resolve_quantizer_for_bits(weight_quantizer, w_bits)
    if w_bits == 1:
        return [-1.0, 1.0]
    if weight_quantizer == STRETCHED_ELASTIC and w_bits in {0, 2}:
        n_levels = 1.5 if w_bits == 0 else 2.0
        shift = 0.0 if w_bits == 0 else 0.5
        codes = (-1, 0, 1) if w_bits == 0 else (-2, -1, 0, 1)
        return [(code + shift) / n_levels for code in codes]
    qn = -1 if w_bits == 0 else -(2 ** (w_bits - 1))
    qp = 1 if w_bits == 0 else 2 ** (w_bits - 1) - 1
    return [float(code) for code in range(qn, qp + 1)]


def normalized_decision_boundaries(
    w_bits: int, weight_quantizer: str = "auto"
) -> list[float]:
    """Return every finite code-change threshold in units of row-wise alpha."""
    centers = normalized_bin_centers(w_bits, weight_quantizer)
    return [
        0.5 * (left + right) for left, right in zip(centers[:-1], centers[1:])
    ]


def step_over_alpha(w_bits: int, weight_quantizer: str = "auto") -> float:
    weight_quantizer = _resolve_quantizer_for_bits(weight_quantizer, w_bits)
    if w_bits == 1:
        return 2.0
    if weight_quantizer == STRETCHED_ELASTIC and w_bits == 0:
        return 1.0 / 1.5
    if weight_quantizer == STRETCHED_ELASTIC and w_bits == 2:
        return 0.5
    return 1.0


def quantization_coordinates(
    weight: torch.Tensor,
    clip: torch.Tensor,
    w_bits: int,
    weight_quantizer: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return W/alpha, center residual, and exact boundary distance/qstep."""
    weight_quantizer = _resolve_quantizer_for_bits(weight_quantizer, w_bits)
    alpha = clip.float().clamp_min(1e-5)
    latent = weight.float() / alpha
    if w_bits == 1:
        quantized_over_alpha = weight.float().sign()
        boundary_over_alpha = latent.abs()
    elif weight_quantizer == STRETCHED_ELASTIC and w_bits in {0, 2}:
        n_levels = 1.5 if w_bits == 0 else 2.0
        shift = 0.0 if w_bits == 0 else 0.5
        code = torch.round(
            torch.clamp(latent, -(1 - 1e-2), 1 - 1e-2) * n_levels - shift
        )
        quantized_over_alpha = (code + shift) / n_levels
        if w_bits == 0:
            boundary_over_alpha = torch.minimum(
                (latent + 1.0 / 3.0).abs(),
                (latent - 1.0 / 3.0).abs(),
            )
        else:
            boundary_over_alpha = torch.minimum(
                latent.abs(),
                torch.minimum((latent + 0.5).abs(), (latent - 0.5).abs()),
            )
    elif w_bits in {0, 2, 3, 4}:
        qn = -1 if w_bits == 0 else -(2 ** (w_bits - 1))
        qp = 1 if w_bits == 0 else 2 ** (w_bits - 1) - 1
        code = torch.round(latent).clamp(qn, qp)
        quantized_over_alpha = code
        nearest_boundary = (torch.round(latent - 0.5) + 0.5).clamp(
            qn + 0.5, qp - 0.5
        )
        boundary_over_alpha = (latent - nearest_boundary).abs()
    else:
        raise ValueError(f"Unsupported w_bits={w_bits}")
    normalized_step = step_over_alpha(w_bits, weight_quantizer)
    residual = (quantized_over_alpha - latent) / normalized_step
    boundary_distance = boundary_over_alpha / normalized_step
    return latent, residual, boundary_distance


def parse_range(value: str, option: str) -> tuple[float, float]:
    try:
        low_text, high_text = value.split(",", maxsplit=1)
        low, high = float(low_text), float(high_text)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"{option} must have the form LOW,HIGH") from exc
    if not math.isfinite(low) or not math.isfinite(high) or low >= high:
        raise ValueError(f"{option} must contain finite values with LOW < HIGH")
    return low, high


def automatic_latent_range(
    bits: Iterable[int], weight_quantizer: str = "auto"
) -> tuple[float, float]:
    low, high = math.inf, -math.inf
    for w_bits in set(bits):
        centers = normalized_bin_centers(w_bits, weight_quantizer)
        half_step = step_over_alpha(w_bits, weight_quantizer) / 2.0
        low = min(low, centers[0] - half_step)
        high = max(high, centers[-1] + half_step)
    return low, high


def histogram(
    values: torch.Tensor, bins: int, value_range: tuple[float, float]
) -> tuple[list[int], list[float], Dict[str, int]]:
    flat = values.reshape(-1)
    finite = torch.isfinite(flat)
    finite_values = flat[finite]
    low, high = value_range
    below = int(torch.count_nonzero(finite_values < low).item())
    above = int(torch.count_nonzero(finite_values > high).item())
    within = finite_values[(finite_values >= low) & (finite_values <= high)]
    counts, edges = torch.histogram(within.cpu(), bins=bins, range=(low, high))
    coverage = {
        "finite_count": int(finite_values.numel()),
        "nonfinite_count": int(flat.numel() - finite_values.numel()),
        "below_range_count": below,
        "above_range_count": above,
        "within_range_count": int(within.numel()),
    }
    return [int(value) for value in counts.tolist()], edges.tolist(), coverage


def empty_moments() -> Dict[str, float]:
    moments: Dict[str, float] = {
        "numel": 0,
        "finite_count": 0,
        "residual_sum": 0.0,
        "residual_abs_sum": 0.0,
        "residual_sq_sum": 0.0,
        "boundary_distance_sum": 0.0,
        "boundary_distance_sq_sum": 0.0,
    }
    for threshold in CENTER_THRESHOLDS:
        moments[f"center_within_{suffix(threshold)}_qstep"] = 0
    for threshold in BOUNDARY_THRESHOLDS:
        moments[f"boundary_within_{suffix(threshold)}_qstep"] = 0
    return moments


def residual_moments(
    residual: torch.Tensor, boundary_distance: torch.Tensor
) -> Dict[str, float]:
    flat = residual.reshape(-1)
    flat_boundary = boundary_distance.reshape(-1)
    finite = torch.isfinite(flat) & torch.isfinite(flat_boundary)
    finite_values = flat[finite]
    finite_boundary = flat_boundary[finite]
    moments = empty_moments()
    moments["numel"] = int(flat.numel())
    moments["finite_count"] = int(finite_values.numel())
    if not finite_values.numel():
        return moments
    moments["residual_sum"] = float(
        torch.sum(finite_values, dtype=torch.float64).item()
    )
    moments["residual_abs_sum"] = float(
        torch.sum(finite_values.abs(), dtype=torch.float64).item()
    )
    moments["residual_sq_sum"] = float(
        torch.sum(finite_values.square(), dtype=torch.float64).item()
    )
    moments["boundary_distance_sum"] = float(
        torch.sum(finite_boundary, dtype=torch.float64).item()
    )
    moments["boundary_distance_sq_sum"] = float(
        torch.sum(finite_boundary.square(), dtype=torch.float64).item()
    )
    absolute = finite_values.abs()
    for threshold in CENTER_THRESHOLDS:
        moments[f"center_within_{suffix(threshold)}_qstep"] = int(
            torch.count_nonzero(absolute <= threshold).item()
        )
    for threshold in BOUNDARY_THRESHOLDS:
        moments[f"boundary_within_{suffix(threshold)}_qstep"] = int(
            torch.count_nonzero(finite_boundary <= threshold).item()
        )
    return moments


def boundary_alignment_statistics(
    latent: torch.Tensor,
    w_bits: int,
    weight_quantizer: str = "auto",
) -> tuple[Dict[str, object], list[Dict[str, object]]]:
    """Measure latent density at each actual code-change decision boundary.

    Density is reported in inverse quantization-step units.  For example,
    ``density_qstep`` at threshold 0.05 is

        P(|W/alpha - boundary| <= 0.05 * qstep/alpha) / 0.1.

    This makes W1, ternary W1.58 (internal W0), W2, and W4 comparable even
    though their learned alpha and reconstruction-level spacing differ.
    """
    weight_quantizer = _resolve_quantizer_for_bits(weight_quantizer, w_bits)
    centers = normalized_bin_centers(w_bits, weight_quantizer)
    boundaries = normalized_decision_boundaries(w_bits, weight_quantizer)
    if not boundaries:
        raise ValueError(f"Quantizer W{w_bits} has no finite decision boundaries")

    flat = latent.reshape(-1)
    finite_values = flat[torch.isfinite(flat)]
    finite_count = int(finite_values.numel())
    step = step_over_alpha(w_bits, weight_quantizer)
    boundary_tensor = torch.tensor(
        boundaries, device=finite_values.device, dtype=finite_values.dtype
    )

    if finite_count:
        insertion = torch.bucketize(finite_values, boundary_tensor)
        left_index = (insertion - 1).clamp(0, len(boundaries) - 1)
        right_index = insertion.clamp(0, len(boundaries) - 1)
        left_distance = (finite_values - boundary_tensor[left_index]).abs()
        right_distance = (finite_values - boundary_tensor[right_index]).abs()
        choose_right = right_distance < left_distance
        nearest_index = torch.where(choose_right, right_index, left_index)
        nearest_distance_qstep = torch.where(
            choose_right, right_distance, left_distance
        ) / step
    else:
        nearest_index = torch.empty(0, dtype=torch.long, device=flat.device)
        nearest_distance_qstep = torch.empty(0, device=flat.device)

    zero_center_index = next(
        (index for index, value in enumerate(centers) if abs(value) < 1e-12), None
    )
    if zero_center_index is None:
        zero_cell_count = 0
    else:
        lower = (
            boundaries[zero_center_index - 1]
            if zero_center_index > 0
            else -math.inf
        )
        upper = (
            boundaries[zero_center_index]
            if zero_center_index < len(boundaries)
            else math.inf
        )
        zero_cell_count = int(
            torch.count_nonzero(
                (finite_values >= lower) & (finite_values < upper)
            ).item()
        )
    summary: Dict[str, object] = {
        "num_decision_boundaries": len(boundaries),
        "zero_is_decision_boundary": any(abs(value) < 1e-12 for value in boundaries),
        "zero_is_bin_center": zero_center_index is not None,
        "fraction_in_zero_cell": zero_cell_count / max(1, finite_count),
        "zero_to_nearest_boundary_qstep": min(abs(value) for value in boundaries)
        / step,
    }
    records: list[Dict[str, object]] = []
    denominator = max(1, finite_count)
    for threshold in BOUNDARY_THRESHOLDS:
        near = nearest_distance_qstep <= threshold
        counts = torch.bincount(
            nearest_index[near], minlength=len(boundaries)
        ).tolist()
        zero_count = int(
            torch.count_nonzero(finite_values.abs() <= threshold * step).item()
        )
        zero_density = zero_count / denominator / (2.0 * threshold)
        densities = [count / denominator / (2.0 * threshold) for count in counts]
        total_count = int(sum(counts))
        key = suffix(threshold)
        central_index = next(
            (index for index, value in enumerate(boundaries) if abs(value) < 1e-12),
            None,
        )
        central_count = counts[central_index] if central_index is not None else 0
        peak_density = max(densities, default=0.0)
        summary.update(
            {
                f"fraction_within_{key}_qstep_of_any_boundary": total_count
                / denominator,
                f"boundary_density_sum_{key}_qstep": sum(densities),
                f"boundary_density_mean_{key}_qstep": sum(densities)
                / len(boundaries),
                f"boundary_density_peak_{key}_qstep": peak_density,
                f"zero_density_{key}_qstep": zero_density,
                f"peak_boundary_to_zero_density_ratio_{key}_qstep": peak_density
                / zero_density
                if zero_density
                else math.nan,
                f"central_boundary_share_{key}_qstep": central_count / total_count
                if total_count
                else math.nan,
            }
        )
        for boundary_index, (boundary, count, density) in enumerate(
            zip(boundaries, counts, densities)
        ):
            records.append(
                {
                    "boundary_index": boundary_index,
                    "boundary_over_alpha": boundary,
                    "boundary_over_qstep": boundary / step,
                    "left_center_over_alpha": centers[boundary_index],
                    "right_center_over_alpha": centers[boundary_index + 1],
                    "is_zero_boundary": abs(boundary) < 1e-12,
                    "threshold_qstep": threshold,
                    "count": int(count),
                    "fraction_of_weights": count / denominator,
                    "density_qstep": density,
                    "zero_reference_count": zero_count,
                    "zero_cell_count": zero_cell_count,
                    "zero_reference_density_qstep": zero_density,
                    "boundary_to_zero_density_ratio": density / zero_density
                    if zero_density
                    else math.nan,
                    "finite_count": finite_count,
                }
            )
    return summary, records


def aggregate_boundary_alignment(
    layer_records: list[Dict[str, object]], finite_by_bits: Dict[int, int]
) -> tuple[Dict[str, object], list[Dict[str, object]]]:
    """Aggregate boundary-specific counts without averaging layers equally."""
    grouped: Dict[tuple[int, int, float], Dict[str, object]] = {}
    zero_counts: Dict[tuple[int, float], int] = {}
    zero_cell_counts: Dict[int, int] = {}
    for record in layer_records:
        w_bits = int(record["w_bits"])
        threshold = float(record["threshold_qstep"])
        boundary_index = int(record["boundary_index"])
        key = (w_bits, boundary_index, threshold)
        if key not in grouped:
            grouped[key] = dict(record)
            grouped[key]["count"] = 0
        grouped[key]["count"] = int(grouped[key]["count"]) + int(record["count"])
        if boundary_index == 0:
            zero_key = (w_bits, threshold)
            zero_counts[zero_key] = zero_counts.get(zero_key, 0) + int(
                record["zero_reference_count"]
            )
            if threshold == BOUNDARY_THRESHOLDS[0]:
                zero_cell_counts[w_bits] = zero_cell_counts.get(w_bits, 0) + int(
                    record["zero_cell_count"]
                )

    global_records: list[Dict[str, object]] = []
    for (w_bits, _, threshold), record in sorted(grouped.items()):
        denominator = max(1, finite_by_bits[w_bits])
        count = int(record["count"])
        zero_count = zero_counts[(w_bits, threshold)]
        density = count / denominator / (2.0 * threshold)
        zero_density = zero_count / denominator / (2.0 * threshold)
        record.update(
            {
                "scope": "global",
                "layer_name": "__all__",
                "finite_count": finite_by_bits[w_bits],
                "fraction_of_weights": count / denominator,
                "density_qstep": density,
                "zero_reference_count": zero_count,
                "zero_cell_count": zero_cell_counts[w_bits],
                "zero_reference_density_qstep": zero_density,
                "boundary_to_zero_density_ratio": density / zero_density
                if zero_density
                else math.nan,
            }
        )
        global_records.append(record)

    total_finite = max(1, sum(finite_by_bits.values()))
    quantizer_by_bits = {
        w_bits: str(
            next(
                record["weight_quantizer"]
                for record in layer_records
                if int(record["w_bits"]) == w_bits
            )
        )
        for w_bits in finite_by_bits
    }
    grids = {
        w_bits: normalized_decision_boundaries(w_bits, quantizer_by_bits[w_bits])
        for w_bits in finite_by_bits
    }
    steps = {
        w_bits: step_over_alpha(w_bits, quantizer_by_bits[w_bits])
        for w_bits in finite_by_bits
    }
    centers_by_bits = {
        w_bits: normalized_bin_centers(w_bits, quantizer_by_bits[w_bits])
        for w_bits in finite_by_bits
    }
    summary: Dict[str, object] = {
        "zero_is_decision_boundary": all(
            any(abs(boundary) < 1e-12 for boundary in grid)
            for grid in grids.values()
        ),
        "zero_is_bin_center": all(
            any(abs(center) < 1e-12 for center in centers)
            for centers in centers_by_bits.values()
        ),
        "fraction_in_zero_cell": sum(zero_cell_counts.values()) / total_finite,
        "zero_to_nearest_boundary_qstep": min(
            min(abs(boundary) for boundary in grids[w_bits]) / steps[w_bits]
            for w_bits in grids
        ),
        "num_decision_boundaries": sum(len(grid) for grid in grids.values()),
    }
    for threshold in BOUNDARY_THRESHOLDS:
        selected = [
            record
            for record in global_records
            if float(record["threshold_qstep"]) == threshold
        ]
        total_count = sum(int(record["count"]) for record in selected)
        central_count = sum(
            int(record["count"])
            for record in selected
            if bool(record["is_zero_boundary"])
        )
        total_zero_count = sum(
            zero_counts.get((w_bits, threshold), 0) for w_bits in finite_by_bits
        )
        zero_density = total_zero_count / total_finite / (2.0 * threshold)
        peak_density = max(
            (float(record["density_qstep"]) for record in selected), default=0.0
        )
        key = suffix(threshold)
        summary.update(
            {
                f"fraction_within_{key}_qstep_of_any_boundary": total_count
                / total_finite,
                f"boundary_density_sum_{key}_qstep": total_count
                / total_finite
                / (2.0 * threshold),
                f"boundary_density_mean_{key}_qstep": (
                    sum(float(record["density_qstep"]) for record in selected)
                    / max(1, len(selected))
                ),
                f"boundary_density_peak_{key}_qstep": peak_density,
                f"zero_density_{key}_qstep": zero_density,
                f"peak_boundary_to_zero_density_ratio_{key}_qstep": peak_density
                / zero_density
                if zero_density
                else math.nan,
                f"central_boundary_share_{key}_qstep": central_count / total_count
                if total_count
                else math.nan,
            }
        )
    return summary, global_records


def add_moments(target: Dict[str, float], source: Dict[str, float]) -> None:
    for key in target:
        target[key] += source[key]


def finalize_moments(raw: Dict[str, float]) -> Dict[str, float]:
    count = max(1, int(raw["finite_count"]))
    summary = {
        "numel": int(raw["numel"]),
        "finite_count": int(raw["finite_count"]),
        "nonfinite_count": int(raw["numel"] - raw["finite_count"]),
        "signed_center_residual_mean_qstep": raw["residual_sum"] / count,
        "absolute_center_distance_mean_qstep": raw["residual_abs_sum"] / count,
        "center_residual_rms_qstep": math.sqrt(raw["residual_sq_sum"] / count),
        "boundary_distance_mean_qstep": raw["boundary_distance_sum"] / count,
        "boundary_distance_rms_qstep": math.sqrt(
            raw["boundary_distance_sq_sum"] / count
        ),
    }
    for threshold in CENTER_THRESHOLDS:
        key = f"center_within_{suffix(threshold)}_qstep"
        summary[f"fraction_{key}"] = raw[key] / count
    for threshold in BOUNDARY_THRESHOLDS:
        key = f"boundary_within_{suffix(threshold)}_qstep"
        summary[f"fraction_{key}"] = raw[key] / count
    return summary


def suffix(value: float) -> str:
    return f"{value:g}".replace(".", "p")


def add_histogram(target: list[int], source: list[int]) -> None:
    for index, count in enumerate(source):
        target[index] += count


def histogram_rows(
    scope: str,
    layer_name: str,
    w_bits: str,
    edges: list[float],
    counts: list[int],
) -> list[Dict[str, object]]:
    total = max(1, sum(counts))
    return [
        {
            "scope": scope,
            "layer_name": layer_name,
            "w_bits": w_bits,
            "bin_index": index,
            "bin_left": edges[index],
            "bin_right": edges[index + 1],
            "count": count,
            "probability_within_plot_range": count / total,
        }
        for index, count in enumerate(counts)
    ]


def write_csv(path: Path, rows: list[Dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def safe_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def plot_histograms(
    path: Path,
    latent_edges: list[float],
    latent_counts: list[int],
    residual_edges: list[float],
    residual_counts: list[int],
    centers: Iterable[float],
    boundaries: Iterable[float],
    title_suffix: str,
) -> None:
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    latent_widths = [
        latent_edges[index + 1] - latent_edges[index]
        for index in range(len(latent_counts))
    ]
    residual_widths = [
        residual_edges[index + 1] - residual_edges[index]
        for index in range(len(residual_counts))
    ]
    axes[0].bar(
        latent_edges[:-1], latent_counts, width=latent_widths, align="edge", linewidth=0
    )
    first = True
    for center in sorted(set(centers)):
        axes[0].axvline(
            center,
            color="red",
            linestyle="--",
            linewidth=0.8,
            alpha=0.7,
            label="bin centers" if first else None,
        )
        first = False
    first = True
    for boundary in sorted(set(boundaries)):
        axes[0].axvline(
            boundary,
            color="black",
            linestyle=":",
            linewidth=0.9,
            alpha=0.8,
            label="decision boundaries" if first else None,
        )
        first = False
    axes[0].set_title("Latent weight distribution")
    axes[0].set_xlabel(r"$W / \alpha$")
    axes[0].set_ylabel("count")
    axes[0].legend()

    axes[1].bar(
        residual_edges[:-1],
        residual_counts,
        width=residual_widths,
        align="edge",
        linewidth=0,
    )
    axes[1].set_title("Signed distance to closest bin center")
    axes[1].set_xlabel(r"$(Q(W)-W) / \Delta_q$")
    axes[1].set_ylabel("count")
    figure.suptitle(title_suffix, fontsize=10)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    model_path, checkpoint_dir = resolve_model_path(args.checkpoint)
    default_w_bits = resolve_default_w_bits(args.w_bits, checkpoint_dir)
    weight_quantizer = resolve_weight_quantizer(
        args.weight_quantizer, checkpoint_dir, default_w_bits
    )
    configured_bits = load_bits_by_layer(args.layerwise_bit_config)
    output_dir = Path(
        args.output_dir or checkpoint_dir / "quantization_bin_distribution"
    ).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    with safe_open(str(model_path), framework="pt", device="cpu") as handle:
        layers = matched_layer_names(
            handle.keys(), args.include_regex, args.exclude_regex
        )
    bits_by_layer = {
        name: configured_bits.get(name, default_w_bits) for name in layers
    }
    unmatched_config_layers = sorted(set(configured_bits) - set(layers))
    latent_range = (
        parse_range(args.latent_range, "--latent_range")
        if args.latent_range
        else automatic_latent_range(bits_by_layer.values(), weight_quantizer)
    )
    residual_range = parse_range(args.residual_range, "--residual_range")
    unique_bits = sorted(set(bits_by_layer.values()))
    centers = [
        center
        for w_bits in unique_bits
        for center in normalized_bin_centers(w_bits, weight_quantizer)
    ]
    boundaries = [
        boundary
        for w_bits in unique_bits
        for boundary in normalized_decision_boundaries(w_bits, weight_quantizer)
    ]

    global_latent_counts = [0] * args.bins
    global_residual_counts = [0] * args.bins
    global_moments = empty_moments()
    global_latent_coverage = {
        "finite_count": 0,
        "nonfinite_count": 0,
        "below_range_count": 0,
        "above_range_count": 0,
        "within_range_count": 0,
    }
    global_residual_coverage = dict(global_latent_coverage)
    latent_rows: list[Dict[str, object]] = []
    residual_rows: list[Dict[str, object]] = []
    boundary_rows: list[Dict[str, object]] = []
    layer_summaries = []
    finite_by_bits: Dict[int, int] = {}
    latent_edges: list[float] = []
    residual_edges: list[float] = []

    print(
        f"Analyzing {len(layers)} layers from {model_path} on {args.device}; "
        f"bits={unique_bits}, weight_quantizer={weight_quantizer}."
    )
    with safe_open(str(model_path), framework="pt", device="cpu") as handle:
        for index, layer_name in enumerate(layers, start=1):
            w_bits = bits_by_layer[layer_name]
            print(f"  [{index}/{len(layers)}] {layer_name} (w_bits={w_bits})")
            weight = handle.get_tensor(f"{layer_name}.weight").to(args.device)
            clip = handle.get_tensor(f"{layer_name}.weight_clip_val").to(args.device)
            latent, residual, boundary_distance = quantization_coordinates(
                weight, clip, w_bits, weight_quantizer
            )
            layer_latent_counts, latent_edges, latent_coverage = histogram(
                latent, args.bins, latent_range
            )
            layer_residual_counts, residual_edges, residual_coverage = histogram(
                residual, args.bins, residual_range
            )
            moments = residual_moments(residual, boundary_distance)
            alignment, layer_boundary_records = boundary_alignment_statistics(
                latent, w_bits, weight_quantizer
            )
            for record in layer_boundary_records:
                record.update(
                    {
                        "scope": "layer",
                        "layer_name": layer_name,
                        "w_bits": w_bits,
                        "weight_quantizer": weight_quantizer,
                    }
                )
            boundary_rows.extend(layer_boundary_records)
            finite_by_bits[w_bits] = finite_by_bits.get(w_bits, 0) + int(
                moments["finite_count"]
            )
            add_histogram(global_latent_counts, layer_latent_counts)
            add_histogram(global_residual_counts, layer_residual_counts)
            add_moments(global_moments, moments)
            for key in global_latent_coverage:
                global_latent_coverage[key] += latent_coverage[key]
                global_residual_coverage[key] += residual_coverage[key]

            latent_rows.extend(
                histogram_rows(
                    "layer",
                    layer_name,
                    str(w_bits),
                    latent_edges,
                    layer_latent_counts,
                )
            )
            residual_rows.extend(
                histogram_rows(
                    "layer",
                    layer_name,
                    str(w_bits),
                    residual_edges,
                    layer_residual_counts,
                )
            )
            layer_summaries.append(
                {
                    "layer_name": layer_name,
                    "w_bits": w_bits,
                    **finalize_moments(moments),
                    **alignment,
                    "latent_histogram_coverage": latent_coverage,
                    "center_residual_histogram_coverage": residual_coverage,
                }
            )
            if args.plot_per_layer and not args.no_plot:
                plot_histograms(
                    output_dir / "layers" / f"{safe_filename(layer_name)}.png",
                    latent_edges,
                    layer_latent_counts,
                    residual_edges,
                    layer_residual_counts,
                    normalized_bin_centers(w_bits, weight_quantizer),
                    normalized_decision_boundaries(w_bits, weight_quantizer),
                    f"{layer_name} (w_bits={w_bits})",
                )

    global_alignment, global_boundary_records = aggregate_boundary_alignment(
        boundary_rows, finite_by_bits
    )
    boundary_rows[0:0] = global_boundary_records
    global_bits_label = ",".join(str(value) for value in unique_bits)
    latent_rows[0:0] = histogram_rows(
        "global", "__all__", global_bits_label, latent_edges, global_latent_counts
    )
    residual_rows[0:0] = histogram_rows(
        "global", "__all__", global_bits_label, residual_edges, global_residual_counts
    )
    write_csv(output_dir / "latent_weight_histogram.csv", latent_rows)
    write_csv(output_dir / "center_residual_histogram.csv", residual_rows)
    write_csv(output_dir / "decision_boundary_density.csv", boundary_rows)

    summary = {
        "metadata": {
            "checkpoint": str(checkpoint_dir),
            "model_path": str(model_path),
            "default_w_bits": default_w_bits,
            "weight_quantizer": weight_quantizer,
            "layerwise_bit_config": args.layerwise_bit_config,
            "include_regex": args.include_regex,
            "exclude_regex": args.exclude_regex,
            "num_layers": len(layers),
            "bits_present": unique_bits,
            "unmatched_bit_config_layers": unmatched_config_layers,
            "bins": args.bins,
            "latent_range": latent_range,
            "center_residual_range": residual_range,
            "definitions": {
                "latent_coordinate": "W / row-wise alpha",
                "signed_center_residual": "(Q(W) - W) / local quantization step",
                "near_center": "absolute signed center residual <= named threshold",
                "near_boundary": (
                    "exact distance to the nearest code-change decision threshold, "
                    "divided by the local quantization step"
                ),
                "boundary_density_qstep": (
                    "P(|W/alpha-boundary| <= threshold*qstep/alpha) / "
                    "(2*threshold)"
                ),
            },
        },
        "global": {
            **finalize_moments(global_moments),
            **global_alignment,
            "latent_histogram_coverage": global_latent_coverage,
            "center_residual_histogram_coverage": global_residual_coverage,
        },
        "layers": layer_summaries,
    }
    with (output_dir / "quantization_bin_distribution.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, indent=2)

    if not args.no_plot:
        plot_histograms(
            output_dir / "quantization_bin_distribution.png",
            latent_edges,
            global_latent_counts,
            residual_edges,
            global_residual_counts,
            centers,
            boundaries,
            f"{checkpoint_dir.name}; {len(layers)} layers; w_bits={global_bits_label}",
        )
    print(f"Wrote results to {output_dir}")


if __name__ == "__main__":
    main()
