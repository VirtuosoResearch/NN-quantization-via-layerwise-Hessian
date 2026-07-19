"""Exploratory, read-only counterfactual quantization-grid phase analysis.

This file deliberately does not import or modify the model quantizer classes.
It reads latent weights and learned row-wise scales from existing checkpoints,
then re-encodes the same tensors with three finite uniform codebooks:

* ``native``: the deterministic codebook used by the saved experiment;
* ``phase_minus_half_step``: every native reconstruction level shifted by
  minus half of one native quantization step;
* ``phase_plus_half_step``: the mirror shift by plus half of one step.

The two shifted variants flip whether zero is a reconstruction center or a
decision boundary.  Both directions are retained because a finite codebook
with a fixed number of levels cannot generally be shifted by half a step while
also preserving both endpoints.  Comparing the mirror pair prevents that
one-sided endpoint asymmetry from being silently treated as a zero-topology
effect.

This is an exploratory post-hoc analysis only.  It never constructs a model,
changes checkpoint tensors, or participates in training/evaluation quantizer
routing.  Output paths must contain ``counterfactual`` or ``exploratory`` and
must not be inside the checkpoint experiment directory.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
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


CHECKPOINT_PATTERN = re.compile(r"^checkpoint-(\d+)$")
SUPPORTED_BITS = {0, 1, 2, 3, 4}
COUNTERFACTUAL_MARKERS = ("counterfactual", "exploratory")


@dataclass(frozen=True)
class GridSpec:
    name: str
    role: str
    offset_qstep: float
    centers_over_alpha: tuple[float, ...]
    boundaries_over_alpha: tuple[float, ...]
    qstep_over_alpha: float
    zero_topology: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read existing QAT checkpoints and compare the native grid with "
            "two exploratory half-step phase shifts."
        )
    )
    parser.add_argument("--experiment_dir", required=True)
    parser.add_argument(
        "--checkpoint_steps",
        default=None,
        help="Optional comma-separated steps; by default use every checkpoint-*.",
    )
    parser.add_argument("--min_step", type=int, default=None)
    parser.add_argument("--max_step", type=int, default=None)
    parser.add_argument("--last_n_pairs", type=int, default=None)
    parser.add_argument(
        "--w_bits",
        type=int,
        default=None,
        help="Defaults to model_args.w_bits in large_run_config.json.",
    )
    parser.add_argument(
        "--weight_quantizer",
        choices=("auto", *WEIGHT_QUANTIZERS),
        default="auto",
        help="Metadata for reconstructing the native saved-checkpoint codebook.",
    )
    parser.add_argument("--include_regex", default=None)
    parser.add_argument("--exclude_regex", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--output_dir",
        default=None,
        help=(
            "Defaults to results/exploratory_counterfactual_grid_phase/EXPERIMENT. "
            "The path must contain 'counterfactual' or 'exploratory'."
        ),
    )
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    if args.last_n_pairs is not None and args.last_n_pairs <= 0:
        parser.error("--last_n_pairs must be positive")
    if args.w_bits is not None and args.w_bits not in SUPPORTED_BITS:
        parser.error("--w_bits must be one of 0, 1, 2, 3, 4")
    return args


def discover_steps(experiment_dir: Path) -> list[int]:
    steps = []
    for path in experiment_dir.iterdir():
        match = CHECKPOINT_PATTERN.match(path.name)
        if match and (path / "model.safetensors").is_file():
            steps.append(int(match.group(1)))
    return sorted(set(steps))


def resolve_steps(args: argparse.Namespace, experiment_dir: Path) -> list[int]:
    if args.checkpoint_steps:
        steps = sorted(
            {int(value.strip()) for value in args.checkpoint_steps.split(",")}
        )
    else:
        steps = discover_steps(experiment_dir)
    if args.min_step is not None:
        steps = [step for step in steps if step >= args.min_step]
    if args.max_step is not None:
        steps = [step for step in steps if step <= args.max_step]
    for step in steps:
        model_path = experiment_dir / f"checkpoint-{step}" / "model.safetensors"
        if not model_path.is_file():
            raise FileNotFoundError(model_path)
    if len(steps) < 2:
        raise ValueError("At least two checkpoints are required")
    return steps


def load_model_args(experiment_dir: Path) -> Dict[str, object]:
    config_path = experiment_dir / "large_run_config.json"
    if not config_path.is_file():
        return {}
    with config_path.open(encoding="utf-8") as handle:
        return dict(json.load(handle).get("model_args", {}))


def resolve_w_bits(args: argparse.Namespace, experiment_dir: Path) -> int:
    if args.w_bits is not None:
        return args.w_bits
    model_args = load_model_args(experiment_dir)
    try:
        w_bits = int(model_args["w_bits"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Could not infer w_bits; pass --w_bits explicitly") from exc
    if w_bits not in SUPPORTED_BITS:
        raise ValueError(f"Unsupported w_bits={w_bits}")
    return w_bits


def resolve_weight_quantizer(
    args: argparse.Namespace, experiment_dir: Path, w_bits: int
) -> str:
    if args.weight_quantizer != "auto":
        return normalize_weight_quantizer(args.weight_quantizer, w_bits)
    model_args = load_model_args(experiment_dir)
    model_args.setdefault("w_bits", w_bits)
    return infer_weight_quantizer(model_args)


def layer_names(
    checkpoint_path: Path,
    include_regex: Optional[str],
    exclude_regex: Optional[str],
) -> list[str]:
    include = re.compile(include_regex) if include_regex else None
    exclude = re.compile(exclude_regex) if exclude_regex else None
    with safe_open(str(checkpoint_path), framework="pt", device="cpu") as handle:
        keys = set(handle.keys())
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


def native_centers_over_alpha(w_bits: int, weight_quantizer: str) -> tuple[float, ...]:
    weight_quantizer = normalize_weight_quantizer(weight_quantizer, w_bits)
    if w_bits == 1:
        return (-1.0, 1.0)
    if weight_quantizer == STRETCHED_ELASTIC and w_bits in {0, 2}:
        n_levels = 1.5 if w_bits == 0 else 2.0
        shift = 0.0 if w_bits == 0 else 0.5
        codes = range(-1, 2) if w_bits == 0 else range(-2, 2)
        return tuple((code + shift) / n_levels for code in codes)
    qn = -1 if w_bits == 0 else -(2 ** (w_bits - 1))
    qp = 1 if w_bits == 0 else 2 ** (w_bits - 1) - 1
    return tuple(float(code) for code in range(qn, qp + 1))


def decision_boundaries(centers: Iterable[float]) -> tuple[float, ...]:
    values = tuple(float(value) for value in centers)
    return tuple(
        0.5 * (left + right) for left, right in zip(values[:-1], values[1:])
    )


def zero_topology(centers: Iterable[float]) -> str:
    centers = tuple(float(value) for value in centers)
    boundaries = decision_boundaries(centers)
    has_center = any(math.isclose(value, 0.0, abs_tol=1e-12) for value in centers)
    has_boundary = any(
        math.isclose(value, 0.0, abs_tol=1e-12) for value in boundaries
    )
    if has_center == has_boundary:
        return "neither_or_ambiguous"
    return "zero_center" if has_center else "zero_boundary"


def make_grid_specs(w_bits: int, weight_quantizer: str) -> tuple[GridSpec, ...]:
    native = native_centers_over_alpha(w_bits, weight_quantizer)
    if len(native) < 2:
        raise ValueError("A counterfactual phase shift requires at least two levels")
    steps = [right - left for left, right in zip(native[:-1], native[1:])]
    qstep = steps[0]
    if not all(math.isclose(step, qstep, abs_tol=1e-12) for step in steps):
        raise ValueError("Only uniform native grids are supported")
    specs = []
    for name, role, offset in (
        ("native", "native", 0.0),
        ("phase_minus_half_step", "counterfactual", -0.5),
        ("phase_plus_half_step", "counterfactual", 0.5),
    ):
        centers = tuple(value + offset * qstep for value in native)
        specs.append(
            GridSpec(
                name=name,
                role=role,
                offset_qstep=offset,
                centers_over_alpha=centers,
                boundaries_over_alpha=decision_boundaries(centers),
                qstep_over_alpha=qstep,
                zero_topology=zero_topology(centers),
            )
        )
    if specs[0].zero_topology not in {"zero_center", "zero_boundary"}:
        raise ValueError(f"Unexpected native zero topology: {specs[0].zero_topology}")
    expected_counterfactual = (
        "zero_boundary"
        if specs[0].zero_topology == "zero_center"
        else "zero_center"
    )
    for spec in specs[1:]:
        if spec.zero_topology != expected_counterfactual:
            raise ValueError(
                f"{spec.name} did not flip zero topology: {spec.zero_topology}"
            )
    return tuple(specs)


def native_encode(
    weight: torch.Tensor,
    clip: torch.Tensor,
    w_bits: int,
    weight_quantizer: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reproduce the saved experiment's deterministic forward quantizer locally."""
    alpha = clip.float().clamp_min(1e-5)
    weight = weight.float()
    if w_bits == 1:
        native_code = weight.sign().to(torch.int8)
        level_index = (native_code > 0).to(torch.int16)
        return level_index, native_code.float() * alpha
    if weight_quantizer == STRETCHED_ELASTIC and w_bits in {0, 2}:
        n_levels = 1.5 if w_bits == 0 else 2.0
        shift = 0.0 if w_bits == 0 else 0.5
        code = torch.round(
            torch.clamp(weight / alpha, -(1 - 1e-2), 1 - 1e-2) * n_levels
            - shift
        ).to(torch.int16)
        minimum_code = -1 if w_bits == 0 else -2
        return code - minimum_code, (code.float() + shift) / n_levels * alpha
    qn = -1 if w_bits == 0 else -(2 ** (w_bits - 1))
    qp = 1 if w_bits == 0 else 2 ** (w_bits - 1) - 1
    code = torch.round(weight / alpha).clamp(qn, qp).to(torch.int16)
    return code - qn, code.float() * alpha


def shifted_encode(
    weight: torch.Tensor, clip: torch.Tensor, spec: GridSpec
) -> tuple[torch.Tensor, torch.Tensor]:
    """Nearest-center finite-grid encoding used only for shifted exploratory grids."""
    alpha = clip.float().clamp_min(1e-5)
    normalized = weight.float() / alpha
    boundaries = torch.tensor(
        spec.boundaries_over_alpha, device=weight.device, dtype=normalized.dtype
    )
    centers = torch.tensor(
        spec.centers_over_alpha, device=weight.device, dtype=normalized.dtype
    )
    level_index = torch.bucketize(normalized.contiguous(), boundaries).to(torch.int16)
    quantized = centers[level_index.to(torch.int64)] * alpha
    return level_index, quantized


def encode(
    weight: torch.Tensor,
    clip: torch.Tensor,
    spec: GridSpec,
    w_bits: int,
    weight_quantizer: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    if spec.role == "native":
        return native_encode(weight, clip, w_bits, weight_quantizer)
    return shifted_encode(weight, clip, spec)


def sum_squares(tensor: torch.Tensor) -> float:
    return float(torch.sum(tensor.float().square(), dtype=torch.float64).item())


def boundary_counts(
    index_a: torch.Tensor,
    index_b: torch.Tensor,
    index_b_fixed: torch.Tensor,
    spec: GridSpec,
) -> list[Dict[str, object]]:
    number_of_levels = len(spec.centers_over_alpha)

    def matrix(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        pair_index = left.reshape(-1).to(torch.int64) * number_of_levels
        pair_index += right.reshape(-1).to(torch.int64)
        return torch.bincount(
            pair_index, minlength=number_of_levels * number_of_levels
        ).reshape(number_of_levels, number_of_levels).cpu()

    actual = matrix(index_a, index_b)
    fixed = matrix(index_a, index_b_fixed)
    nearest = min(abs(value) for value in spec.boundaries_over_alpha)
    records = []
    for boundary_index, boundary in enumerate(spec.boundaries_over_alpha):
        actual_up = int(actual[: boundary_index + 1, boundary_index + 1 :].sum())
        actual_down = int(actual[boundary_index + 1 :, : boundary_index + 1].sum())
        fixed_up = int(fixed[: boundary_index + 1, boundary_index + 1 :].sum())
        fixed_down = int(fixed[boundary_index + 1 :, : boundary_index + 1].sum())
        records.append(
            {
                "boundary_index": boundary_index,
                "boundary_over_alpha": boundary,
                "boundary_over_qstep": boundary / spec.qstep_over_alpha,
                "is_zero_boundary": math.isclose(boundary, 0.0, abs_tol=1e-12),
                "is_nearest_to_zero": math.isclose(
                    abs(boundary), nearest, abs_tol=1e-12
                ),
                "upward_crossing_count": actual_up,
                "downward_crossing_count": actual_down,
                "crossing_count": actual_up + actual_down,
                "fixed_clip_upward_crossing_count": fixed_up,
                "fixed_clip_downward_crossing_count": fixed_down,
                "fixed_clip_crossing_count": fixed_up + fixed_down,
            }
        )
    return records


def summarize_boundaries(
    records: list[Dict[str, object]], numel: int, step_gap: int
) -> Dict[str, float]:
    result: Dict[str, float] = {}
    for prefix in ("", "fixed_clip_"):
        counts = [int(record[f"{prefix}crossing_count"]) for record in records]
        total = sum(counts)
        squared = sum(value * value for value in counts)
        concentration = squared / (total * total) if total else 0.0
        nearest = sum(
            int(record[f"{prefix}crossing_count"])
            for record in records
            if record["is_nearest_to_zero"]
        )
        zero = sum(
            int(record[f"{prefix}crossing_count"])
            for record in records
            if record["is_zero_boundary"]
        )
        directional = sum(
            abs(
                int(record[f"{prefix}upward_crossing_count"])
                - int(record[f"{prefix}downward_crossing_count"])
            )
            for record in records
        )
        result.update(
            {
                f"{prefix}boundary_crossing_count": total,
                f"{prefix}boundary_crossing_rate": total / max(1, numel),
                f"{prefix}boundary_crossing_rate_per_step_lower_bound": total
                / max(1, numel)
                / step_gap,
                f"{prefix}boundary_crossing_effective_count": (
                    1.0 / concentration if concentration else 0.0
                ),
                f"{prefix}boundary_crossing_max_share": (
                    max(counts, default=0) / total if total else 0.0
                ),
                f"{prefix}boundary_crossing_nearest_zero_share": (
                    nearest / total if total else 0.0
                ),
                f"{prefix}zero_boundary_crossing_share": (
                    zero / total if total else 0.0
                ),
                f"{prefix}boundary_crossing_directional_imbalance_l1": (
                    directional / total if total else 0.0
                ),
            }
        )
    return result


def finalize_boundary_records(
    records: list[Dict[str, object]], numel: int, step_gap: int
) -> list[Dict[str, object]]:
    totals = {
        prefix: sum(int(record[f"{prefix}crossing_count"]) for record in records)
        for prefix in ("", "fixed_clip_")
    }
    finalized = []
    for source in records:
        record = dict(source)
        for prefix in ("", "fixed_clip_"):
            count = int(record[f"{prefix}crossing_count"])
            total = totals[prefix]
            record[f"{prefix}crossing_share"] = count / total if total else 0.0
            record[f"{prefix}crossing_rate"] = count / max(1, numel)
            record[f"{prefix}crossing_rate_per_step_lower_bound"] = (
                count / max(1, numel) / step_gap
            )
        finalized.append(record)
    return finalized


def empty_totals() -> Dict[str, float]:
    return {
        "numel": 0,
        "changed": 0,
        "fixed_changed": 0,
        "w_a_sq": 0.0,
        "w_b_sq": 0.0,
        "w_delta_sq": 0.0,
        "q_a_sq": 0.0,
        "q_delta_sq": 0.0,
        "fixed_q_delta_sq": 0.0,
        "quant_error_a_sq": 0.0,
        "quant_error_b_sq": 0.0,
    }


def add_totals(target: Dict[str, float], source: Dict[str, float]) -> None:
    for key in target:
        target[key] += source[key]


def finalize_totals(raw: Dict[str, float], step_gap: int) -> Dict[str, float]:
    numel = max(1, int(raw["numel"]))
    w_delta_l2 = math.sqrt(raw["w_delta_sq"])
    q_delta_l2 = math.sqrt(raw["q_delta_sq"])
    fixed_q_delta_l2 = math.sqrt(raw["fixed_q_delta_sq"])
    return {
        "numel": int(raw["numel"]),
        "code_transition_count": int(raw["changed"]),
        "code_transition_rate": raw["changed"] / numel,
        "transition_rate_per_step_lower_bound": raw["changed"] / numel / step_gap,
        "fixed_clip_code_transition_count": int(raw["fixed_changed"]),
        "fixed_clip_code_transition_rate": raw["fixed_changed"] / numel,
        "fixed_clip_transition_rate_per_step_lower_bound": raw["fixed_changed"]
        / numel
        / step_gap,
        "weight_delta_l2": w_delta_l2,
        "weight_relative_delta": w_delta_l2
        / (math.sqrt(raw["w_a_sq"]) + 1e-12),
        "quantized_delta_l2": q_delta_l2,
        "quantized_relative_delta": q_delta_l2
        / (math.sqrt(raw["q_a_sq"]) + 1e-12),
        "q_to_w_delta_ratio": q_delta_l2 / (w_delta_l2 + 1e-12),
        "fixed_clip_q_to_w_delta_ratio": fixed_q_delta_l2
        / (w_delta_l2 + 1e-12),
        "quantization_error_rmse_a": math.sqrt(raw["quant_error_a_sq"] / numel),
        "quantization_error_rmse_b": math.sqrt(raw["quant_error_b_sq"] / numel),
        "quantization_error_relative_a": math.sqrt(raw["quant_error_a_sq"])
        / (math.sqrt(raw["w_a_sq"]) + 1e-12),
        "quantization_error_relative_b": math.sqrt(raw["quant_error_b_sq"])
        / (math.sqrt(raw["w_b_sq"]) + 1e-12),
    }


def layer_raw_metrics(
    weight_a: torch.Tensor,
    weight_b: torch.Tensor,
    clip_a: torch.Tensor,
    clip_b: torch.Tensor,
    spec: GridSpec,
    w_bits: int,
    weight_quantizer: str,
) -> tuple[Dict[str, float], list[Dict[str, object]]]:
    index_a, q_a = encode(weight_a, clip_a, spec, w_bits, weight_quantizer)
    index_b, q_b = encode(weight_b, clip_b, spec, w_bits, weight_quantizer)
    index_b_fixed, q_b_fixed = encode(
        weight_b, clip_a, spec, w_bits, weight_quantizer
    )
    delta = index_b.to(torch.int32) - index_a.to(torch.int32)
    fixed_delta = index_b_fixed.to(torch.int32) - index_a.to(torch.int32)
    raw = {
        "numel": weight_a.numel(),
        "changed": int(torch.count_nonzero(delta).item()),
        "fixed_changed": int(torch.count_nonzero(fixed_delta).item()),
        "w_a_sq": sum_squares(weight_a),
        "w_b_sq": sum_squares(weight_b),
        "w_delta_sq": sum_squares(weight_b.float() - weight_a.float()),
        "q_a_sq": sum_squares(q_a),
        "q_delta_sq": sum_squares(q_b - q_a),
        "fixed_q_delta_sq": sum_squares(q_b_fixed - q_a),
        "quant_error_a_sq": sum_squares(q_a - weight_a.float()),
        "quant_error_b_sq": sum_squares(q_b - weight_b.float()),
    }
    return raw, boundary_counts(index_a, index_b, index_b_fixed, spec)


def aggregate_boundary_records(
    target: Optional[list[Dict[str, object]]], source: list[Dict[str, object]]
) -> list[Dict[str, object]]:
    count_keys = (
        "upward_crossing_count",
        "downward_crossing_count",
        "crossing_count",
        "fixed_clip_upward_crossing_count",
        "fixed_clip_downward_crossing_count",
        "fixed_clip_crossing_count",
    )
    if target is None:
        target = []
        for source_record in source:
            record = dict(source_record)
            for key in count_keys:
                record[key] = 0
            target.append(record)
    for aggregate, record in zip(target, source):
        for key in count_keys:
            aggregate[key] = int(aggregate[key]) + int(record[key])
    return target


def population_statistics(values: Iterable[float], prefix: str) -> Dict[str, float]:
    values = [float(value) for value in values]
    if not values:
        return {
            f"{prefix}_mean": 0.0,
            f"{prefix}_std": 0.0,
            f"{prefix}_cv": 0.0,
            f"{prefix}_effective_layer_count": 0.0,
            f"{prefix}_effective_layer_fraction": 0.0,
            f"{prefix}_active_layer_count": 0,
        }
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    std = math.sqrt(max(variance, 0.0))
    total = sum(values)
    squared = sum(value * value for value in values)
    effective = total * total / squared if squared else 0.0
    return {
        f"{prefix}_mean": mean,
        f"{prefix}_std": std,
        f"{prefix}_cv": std / abs(mean) if mean else 0.0,
        f"{prefix}_effective_layer_count": effective,
        f"{prefix}_effective_layer_fraction": effective / len(values),
        f"{prefix}_active_layer_count": sum(value > 0 for value in values),
    }


def layer_participation_rows(layer_records: list[Dict[str, object]]) -> list[Dict]:
    grouped: dict[tuple[int, int, str], list[Dict[str, object]]] = defaultdict(list)
    for record in layer_records:
        grouped[
            (int(record["step_a"]), int(record["step_b"]), str(record["grid_variant"]))
        ].append(record)
    rows = []
    for (step_a, step_b, variant), records in sorted(grouped.items()):
        rows.append(
            {
                "step_a": step_a,
                "step_b": step_b,
                "step_gap": step_b - step_a,
                "grid_variant": variant,
                "grid_role": records[0]["grid_role"],
                "zero_topology": records[0]["zero_topology"],
                "num_layers": len(records),
                **population_statistics(
                    (float(record["code_transition_rate"]) for record in records),
                    "code_transition_rate",
                ),
                **population_statistics(
                    (
                        float(record["boundary_crossing_rate"])
                        for record in records
                    ),
                    "boundary_crossing_rate",
                ),
            }
        )
    return rows


def compare_pair(
    path_a: Path,
    path_b: Path,
    step_a: int,
    step_b: int,
    layers: Iterable[str],
    specs: tuple[GridSpec, ...],
    w_bits: int,
    weight_quantizer: str,
    device: str,
) -> tuple[list[Dict], list[Dict], list[Dict]]:
    step_gap = step_b - step_a
    totals = {spec.name: empty_totals() for spec in specs}
    boundary_totals: Dict[str, Optional[list[Dict[str, object]]]] = {
        spec.name: None for spec in specs
    }
    layer_records = []
    with safe_open(str(path_a), framework="pt", device="cpu") as handle_a, safe_open(
        str(path_b), framework="pt", device="cpu"
    ) as handle_b:
        keys_a, keys_b = set(handle_a.keys()), set(handle_b.keys())
        for layer_name in layers:
            required = {f"{layer_name}.weight", f"{layer_name}.weight_clip_val"}
            missing = required - keys_a | required - keys_b
            if missing:
                raise KeyError(f"Missing tensors for {layer_name}: {sorted(missing)}")
            weight_a = handle_a.get_tensor(f"{layer_name}.weight").to(device)
            weight_b = handle_b.get_tensor(f"{layer_name}.weight").to(device)
            clip_a = handle_a.get_tensor(f"{layer_name}.weight_clip_val").to(device)
            clip_b = handle_b.get_tensor(f"{layer_name}.weight_clip_val").to(device)
            block_match = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", layer_name)
            for spec in specs:
                raw, per_boundary = layer_raw_metrics(
                    weight_a,
                    weight_b,
                    clip_a,
                    clip_b,
                    spec,
                    w_bits,
                    weight_quantizer,
                )
                add_totals(totals[spec.name], raw)
                boundary_totals[spec.name] = aggregate_boundary_records(
                    boundary_totals[spec.name], per_boundary
                )
                layer_records.append(
                    {
                        "step_a": step_a,
                        "step_b": step_b,
                        "step_gap": step_gap,
                        "w_bits": w_bits,
                        "source_weight_quantizer": weight_quantizer,
                        "grid_variant": spec.name,
                        "grid_role": spec.role,
                        "offset_qstep": spec.offset_qstep,
                        "zero_topology": spec.zero_topology,
                        "layer_name": layer_name,
                        "block_index": int(block_match.group(1)) if block_match else None,
                        "projection": layer_name.rsplit(".", maxsplit=1)[-1],
                        **finalize_totals(raw, step_gap),
                        **summarize_boundaries(
                            per_boundary, int(raw["numel"]), step_gap
                        ),
                    }
                )
    pair_records, global_boundary_records = [], []
    for spec in specs:
        per_boundary = boundary_totals[spec.name]
        if per_boundary is None:
            raise ValueError(f"No records produced for {spec.name}")
        total = totals[spec.name]
        pair_records.append(
            {
                "step_a": step_a,
                "step_b": step_b,
                "step_gap": step_gap,
                "w_bits": w_bits,
                "source_weight_quantizer": weight_quantizer,
                "grid_variant": spec.name,
                "grid_role": spec.role,
                "offset_qstep": spec.offset_qstep,
                "zero_topology": spec.zero_topology,
                "number_of_levels": len(spec.centers_over_alpha),
                "qstep_over_alpha": spec.qstep_over_alpha,
                **finalize_totals(total, step_gap),
                **summarize_boundaries(
                    per_boundary, int(total["numel"]), step_gap
                ),
            }
        )
        for record in finalize_boundary_records(
            per_boundary, int(total["numel"]), step_gap
        ):
            global_boundary_records.append(
                {
                    "step_a": step_a,
                    "step_b": step_b,
                    "step_gap": step_gap,
                    "w_bits": w_bits,
                    "source_weight_quantizer": weight_quantizer,
                    "grid_variant": spec.name,
                    "grid_role": spec.role,
                    "offset_qstep": spec.offset_qstep,
                    "zero_topology": spec.zero_topology,
                    **record,
                }
            )
    return pair_records, layer_records, global_boundary_records


def write_csv(path: Path, rows: list[Dict]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_plot(
    path: Path,
    pair_records: list[Dict],
    participation_records: list[Dict],
) -> None:
    import matplotlib.pyplot as plt

    styles = {
        "native": {"linestyle": "-", "marker": "o"},
        "phase_minus_half_step": {"linestyle": "--", "marker": "x"},
        "phase_plus_half_step": {"linestyle": ":", "marker": "+"},
    }
    participation = {
        (record["step_a"], record["step_b"], record["grid_variant"]): record
        for record in participation_records
    }
    figure, axes = plt.subplots(4, 1, figsize=(10, 13), sharex=True)
    for variant, style in styles.items():
        records = [r for r in pair_records if r["grid_variant"] == variant]
        x = [r["step_b"] for r in records]
        label = variant.replace("phase_", "CF: ").replace("_", " ")
        axes[0].plot(
            x,
            [r["boundary_crossing_rate_per_step_lower_bound"] for r in records],
            label=label,
            **style,
        )
        axes[1].plot(
            x,
            [r["q_to_w_delta_ratio"] for r in records],
            label=label,
            **style,
        )
        axes[2].plot(
            x,
            [
                participation[(r["step_a"], r["step_b"], variant)][
                    "code_transition_rate_effective_layer_fraction"
                ]
                for r in records
            ],
            label=label,
            **style,
        )
        axes[3].plot(
            x,
            [r["quantization_error_relative_b"] for r in records],
            label=label,
            **style,
        )
    axes[0].set_ylabel("boundary crossings / weight / step\n(endpoint lower bound)")
    axes[1].set_ylabel(r"$||\Delta Q||_2 / ||\Delta W||_2$")
    axes[2].set_ylabel("effective layer fraction")
    axes[3].set_ylabel("relative quantization error")
    axes[3].set_xlabel("checkpoint step B")
    for axis in axes:
        axis.grid(alpha=0.3)
        axis.legend()
    figure.suptitle("EXPLORATORY counterfactual grid-phase analysis")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def guarded_output_dir(args: argparse.Namespace, experiment_dir: Path) -> Path:
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = (
            Path("results/exploratory_counterfactual_grid_phase")
            / experiment_dir.name
        )
    resolved_output = output_dir.expanduser().resolve()
    resolved_experiment = experiment_dir.expanduser().resolve()
    if not any(marker in str(resolved_output).lower() for marker in COUNTERFACTUAL_MARKERS):
        raise ValueError(
            "Exploratory output path must contain 'counterfactual' or 'exploratory'"
        )
    if resolved_output == resolved_experiment or resolved_experiment in resolved_output.parents:
        raise ValueError("Refusing to write exploratory results inside checkpoint data")
    return output_dir


def main() -> None:
    args = parse_args()
    experiment_dir = Path(args.experiment_dir)
    steps = resolve_steps(args, experiment_dir)
    pairs = list(zip(steps[:-1], steps[1:]))
    if args.last_n_pairs is not None:
        pairs = pairs[-args.last_n_pairs :]
    w_bits = resolve_w_bits(args, experiment_dir)
    weight_quantizer = resolve_weight_quantizer(args, experiment_dir, w_bits)
    specs = make_grid_specs(w_bits, weight_quantizer)
    first_path = experiment_dir / f"checkpoint-{pairs[0][0]}" / "model.safetensors"
    layers = layer_names(first_path, args.include_regex, args.exclude_regex)
    output_dir = guarded_output_dir(args, experiment_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("EXPLORATORY ONLY: checkpoint tensors and training quantizers are read-only.")
    print(
        f"Analyzing {len(layers)} layers across {len(pairs)} pairs on {args.device}; "
        f"native W{w_bits} {weight_quantizer} topology={specs[0].zero_topology}."
    )
    pair_records, layer_records, boundary_records = [], [], []
    for step_a, step_b in pairs:
        print(f"  checkpoint-{step_a} -> checkpoint-{step_b}")
        records, layers_for_pair, boundaries_for_pair = compare_pair(
            experiment_dir / f"checkpoint-{step_a}" / "model.safetensors",
            experiment_dir / f"checkpoint-{step_b}" / "model.safetensors",
            step_a,
            step_b,
            layers,
            specs,
            w_bits,
            weight_quantizer,
            args.device,
        )
        pair_records.extend(records)
        layer_records.extend(layers_for_pair)
        boundary_records.extend(boundaries_for_pair)
    participation_records = layer_participation_rows(layer_records)

    metadata = {
        "analysis_version": 1,
        "analysis_status": "EXPLORATORY_COUNTERFACTUAL_ONLY",
        "must_not_be_used_as_training_quantizer": True,
        "checkpoint_access": "read_only",
        "model_constructed": False,
        "experiment_dir": str(experiment_dir),
        "w_bits": w_bits,
        "source_weight_quantizer": weight_quantizer,
        "checkpoint_pairs": pairs,
        "num_layers": len(layers),
        "include_regex": args.include_regex,
        "exclude_regex": args.exclude_regex,
        "grid_specs": [asdict(spec) for spec in specs],
        "interpretation": {
            "native": "Exact local deterministic forward formula for the saved experiment; no model quantizer is called or changed.",
            "counterfactual": "Nearest-center encoding after shifting every native reconstruction level by +/-0.5 native qstep.",
            "mirror_pair": "Both shift directions are reported because a finite fixed-cardinality codebook acquires a one-sided endpoint asymmetry after a half-step shift.",
            "fixed_clip": "Checkpoint-B latent weights encoded with checkpoint-A scale, separating latent endpoint motion from learned-scale motion.",
            "per_step_lower_bound": "Endpoint transition rate divided by checkpoint gap; repeated/reversed transitions between checkpoints are unobserved.",
            "effective_layer_count": "(sum_l r_l)^2 / sum_l r_l^2 using unweighted per-layer transition rates.",
            "causal_limit": "This post-hoc re-encoding tests immediate grid geometry, not how training would adapt to a different forward quantizer.",
        },
    }
    with (output_dir / "counterfactual_grid_phase.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(
            {
                "metadata": metadata,
                "pairs": pair_records,
                "layers": layer_records,
                "layer_participation": participation_records,
                "boundaries": boundary_records,
            },
            handle,
            indent=2,
        )
    write_csv(output_dir / "checkpoint_pairs.csv", pair_records)
    write_csv(output_dir / "checkpoint_layers.csv", layer_records)
    write_csv(output_dir / "checkpoint_layer_participation.csv", participation_records)
    write_csv(output_dir / "checkpoint_boundaries.csv", boundary_records)
    if args.plot:
        write_plot(
            output_dir / "counterfactual_grid_phase.png",
            pair_records,
            participation_records,
        )
    print(f"Wrote exploratory results to {output_dir}")


if __name__ == "__main__":
    main()
