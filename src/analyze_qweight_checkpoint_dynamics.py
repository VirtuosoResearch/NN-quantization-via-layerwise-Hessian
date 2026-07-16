"""Post-hoc W and Q(W) dynamics between existing QAT checkpoints.

This script is intentionally independent of the training loop. It reads one
quantized layer at a time from two ``model.safetensors`` files, so it does not
instantiate the language model and does not require a GPU.

Important limitation: an endpoint comparison cannot count transitions that
reverse between checkpoints. For a gap of K optimizer steps, the reported code
transition rate is the fraction whose endpoint codes differ, and its value / K
is only a lower bound on the average per-step transition rate.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, Optional

import torch
from safetensors import safe_open

from analyze_quantization_bin_distribution import (
    normalized_bin_centers,
    normalized_decision_boundaries,
)
from large_qat.quantization_scheme import (
    STRETCHED_ELASTIC,
    WEIGHT_QUANTIZERS,
    infer_weight_quantizer,
    normalize_weight_quantizer,
)


CHECKPOINT_PATTERN = re.compile(r"^checkpoint-(\d+)$")
BOUNDARY_NEAR_THRESHOLDS = (0.01, 0.05, 0.1)
ZERO_NEAR_QSTEP_THRESHOLDS = (0.01, 0.05, 0.1, 0.5)
LAYER_HETEROGENEITY_METRICS = (
    "code_transition_rate",
    "central_code_sign_flip_rate",
    "central_adjacent_flip_rate",
    "latent_zero_crossing_rate",
    "central_flip_level_jump_energy_per_weight",
    "central_flip_quantized_delta_energy_per_weight",
    "mean_squared_level_jump_all",
    "zero_fraction_within_0p05_qstep_a",
    "zero_fraction_within_0p1_qstep_a",
    "central_flip_rate_given_zero_within_0p05_qstep",
    "central_flip_rate_given_zero_within_0p1_qstep",
    "central_flip_near_zero_enrichment_0p05_qstep",
    "central_flip_near_zero_enrichment_0p1_qstep",
    "zero_bin_fraction_a",
    "zero_bin_fraction_b",
    "zero_bin_retention_rate",
    "zero_bin_exit_rate",
    "boundary_crossing_effective_count",
    "boundary_crossing_max_share",
    "boundary_crossing_nearest_zero_share",
    "fixed_clip_boundary_crossing_effective_count",
    "fixed_clip_boundary_crossing_max_share",
    "fixed_clip_boundary_crossing_nearest_zero_share",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare W, quantization codes, and Q(W) across checkpoints."
    )
    parser.add_argument("--experiment_dir", required=True)
    parser.add_argument(
        "--checkpoint_steps",
        default=None,
        help="Optional comma-separated steps. By default all checkpoint-* dirs are used.",
    )
    parser.add_argument(
        "--min_step", type=int, default=None, help="Ignore checkpoints before this step."
    )
    parser.add_argument(
        "--max_step", type=int, default=None, help="Ignore checkpoints after this step."
    )
    parser.add_argument(
        "--last_n_pairs",
        type=int,
        default=None,
        help="Analyze only the last N adjacent pairs after all other filtering.",
    )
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
        help=(
            "Quantizer family metadata; auto uses the repository's fixed routing "
            "(W0/W2 stretched_elastic, other widths LSQ)."
        ),
    )
    parser.add_argument(
        "--include_regex", default=None, help="Only include matching quantized layer names."
    )
    parser.add_argument(
        "--exclude_regex", default=None, help="Exclude matching quantized layer names."
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Device used one layer at a time (cpu or cuda).",
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Defaults to EXPERIMENT_DIR/qweight_checkpoint_dynamics.",
    )
    parser.add_argument(
        "--plot", action="store_true", help="Also write checkpoint_dynamics.png."
    )
    args = parser.parse_args()
    if args.last_n_pairs is not None and args.last_n_pairs <= 0:
        parser.error("--last_n_pairs must be positive")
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
            set(int(value.strip()) for value in args.checkpoint_steps.split(","))
        )
    else:
        steps = discover_steps(experiment_dir)
    if args.min_step is not None:
        steps = [step for step in steps if step >= args.min_step]
    if args.max_step is not None:
        steps = [step for step in steps if step <= args.max_step]
    for step in steps:
        path = experiment_dir / f"checkpoint-{step}" / "model.safetensors"
        if not path.is_file():
            raise FileNotFoundError(path)
    if len(steps) < 2:
        raise ValueError("At least two checkpoints are required")
    return steps


def resolve_w_bits(args: argparse.Namespace, experiment_dir: Path) -> int:
    if args.w_bits is not None:
        return args.w_bits
    config_path = experiment_dir / "large_run_config.json"
    if not config_path.is_file():
        raise ValueError("--w_bits is required when large_run_config.json is absent")
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    try:
        return int(config["model_args"]["w_bits"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Could not infer w_bits from {config_path}") from exc


def resolve_weight_quantizer(
    args: argparse.Namespace, experiment_dir: Path, w_bits: int
) -> str:
    if args.weight_quantizer != "auto":
        return normalize_weight_quantizer(args.weight_quantizer, w_bits)
    config_path = experiment_dir / "large_run_config.json"
    if not config_path.is_file():
        return infer_weight_quantizer({"w_bits": w_bits})
    with config_path.open("r", encoding="utf-8") as handle:
        model_args = json.load(handle).get("model_args", {})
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
    names = []
    suffix = ".weight_clip_val"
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


def quantize(
    weight: torch.Tensor,
    clip: torch.Tensor,
    w_bits: int,
    weight_quantizer: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mirror large_qat.models.utils_quant without autograd or injected noise."""
    weight_quantizer = _resolve_quantizer_for_bits(weight_quantizer, w_bits)
    alpha = torch.clamp(clip.float(), min=1e-5)
    weight = weight.float()
    if w_bits == 1:
        code = weight.sign().to(torch.int8)
        return code, code.float() * alpha
    if weight_quantizer == STRETCHED_ELASTIC and w_bits in {0, 2}:
        n_levels = 1.5 if w_bits == 0 else float(2 ** (w_bits - 1))
        shift = 0.0 if w_bits == 0 else 0.5
        code = torch.round(
            torch.clamp(weight / alpha, -(1 - 1e-2), 1 - 1e-2) * n_levels
            - shift
        ).to(torch.int8)
        quantized = (code.float() + shift) / n_levels * alpha
        return code, quantized
    if w_bits in {0, 2, 3, 4}:
        qn = -1 if w_bits == 0 else -(2 ** (w_bits - 1))
        qp = 1 if w_bits == 0 else 2 ** (w_bits - 1) - 1
        code = torch.round(weight / alpha).clamp(qn, qp).to(torch.int8)
        return code, code.float() * alpha
    raise ValueError(f"Unsupported w_bits={w_bits}; expected one of 0, 1, 2, 3, 4")


def quantization_step_over_alpha(
    w_bits: int, weight_quantizer: str = "auto"
) -> float:
    weight_quantizer = _resolve_quantizer_for_bits(weight_quantizer, w_bits)
    if w_bits == 1:
        return 2.0
    if weight_quantizer == STRETCHED_ELASTIC and w_bits == 0:
        return 1.0 / 1.5
    if weight_quantizer == STRETCHED_ELASTIC and w_bits == 2:
        return 0.5
    if w_bits in {0, 2, 3, 4}:
        return 1.0
    raise ValueError(f"Unsupported w_bits={w_bits}; expected one of 0, 1, 2, 3, 4")


def quantization_level_index(code: torch.Tensor, w_bits: int) -> torch.Tensor:
    """Map quantizer codes to an ordinal whose adjacent levels differ by one."""
    if w_bits == 1:
        return (code > 0).to(torch.int16)
    return code.to(torch.int16)


def zero_based_level_index(
    code: torch.Tensor, w_bits: int, weight_quantizer: str = "auto"
) -> torch.Tensor:
    """Map every reconstruction level to 0, ..., number_of_levels - 1."""
    weight_quantizer = _resolve_quantizer_for_bits(weight_quantizer, w_bits)
    if w_bits == 1:
        return (code > 0).to(torch.int64)
    if w_bits == 0:
        minimum_code = -1
    elif w_bits == 2 and weight_quantizer == STRETCHED_ELASTIC:
        minimum_code = -2
    elif w_bits in {2, 3, 4}:
        minimum_code = -(2 ** (w_bits - 1))
    else:
        raise ValueError(f"Unsupported w_bits={w_bits}")
    return code.to(torch.int64) - minimum_code


def code_transition_matrix(
    code_a: torch.Tensor,
    code_b: torch.Tensor,
    w_bits: int,
    weight_quantizer: str = "auto",
) -> torch.Tensor:
    """Return endpoint transition counts between every pair of code levels."""
    number_of_levels = len(normalized_bin_centers(w_bits, weight_quantizer))
    index_a = zero_based_level_index(code_a, w_bits, weight_quantizer).reshape(-1)
    index_b = zero_based_level_index(code_b, w_bits, weight_quantizer).reshape(-1)
    pair_index = index_a * number_of_levels + index_b
    return torch.bincount(
        pair_index, minlength=number_of_levels * number_of_levels
    ).reshape(number_of_levels, number_of_levels)


def boundary_crossing_counts(
    code_a: torch.Tensor,
    code_b: torch.Tensor,
    code_b_fixed: torch.Tensor,
    w_bits: int,
    weight_quantizer: str = "auto",
) -> list[Dict[str, object]]:
    """Count endpoint paths crossing each decision boundary.

    A multi-level endpoint jump contributes once to every intervening boundary.
    Repeated or reversed crossings between saved checkpoints remain unobserved.
    """
    weight_quantizer = _resolve_quantizer_for_bits(weight_quantizer, w_bits)
    centers = normalized_bin_centers(w_bits, weight_quantizer)
    boundaries = normalized_decision_boundaries(w_bits, weight_quantizer)
    step = quantization_step_over_alpha(w_bits, weight_quantizer)
    actual = code_transition_matrix(code_a, code_b, w_bits, weight_quantizer).cpu()
    fixed = code_transition_matrix(
        code_a, code_b_fixed, w_bits, weight_quantizer
    ).cpu()
    nearest_distance = min(abs(boundary) for boundary in boundaries)

    records = []
    for boundary_index, boundary in enumerate(boundaries):
        actual_up = int(actual[: boundary_index + 1, boundary_index + 1 :].sum().item())
        actual_down = int(actual[boundary_index + 1 :, : boundary_index + 1].sum().item())
        fixed_up = int(fixed[: boundary_index + 1, boundary_index + 1 :].sum().item())
        fixed_down = int(fixed[boundary_index + 1 :, : boundary_index + 1].sum().item())
        records.append(
            {
                "boundary_index": boundary_index,
                "boundary_over_alpha": boundary,
                "boundary_over_qstep": boundary / step,
                "left_center_over_alpha": centers[boundary_index],
                "right_center_over_alpha": centers[boundary_index + 1],
                "is_zero_boundary": abs(boundary) < 1e-12,
                "is_nearest_to_zero": math.isclose(
                    abs(boundary), nearest_distance, abs_tol=1e-12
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


def summarize_boundary_crossings(
    records: list[Dict[str, object]], numel: int, step_gap: int
) -> Dict[str, float]:
    """Summarize how endpoint transition traffic is distributed over boundaries."""

    def summarize(prefix: str) -> Dict[str, float]:
        count_key = f"{prefix}crossing_count"
        up_key = f"{prefix}upward_crossing_count"
        down_key = f"{prefix}downward_crossing_count"
        counts = [int(record[count_key]) for record in records]
        total = sum(counts)
        sum_squares_count = sum(count * count for count in counts)
        concentration = sum_squares_count / (total * total) if total else 0.0
        effective = 1.0 / concentration if concentration else 0.0
        maximum = max(counts, default=0)
        nearest = sum(
            int(record[count_key])
            for record in records
            if bool(record["is_nearest_to_zero"])
        )
        directional_l1 = sum(
            abs(int(record[up_key]) - int(record[down_key])) for record in records
        )
        name = prefix.rstrip("_")
        metric_prefix = f"{name}_" if name else ""
        return {
            f"{metric_prefix}boundary_crossing_count": total,
            f"{metric_prefix}boundary_crossing_rate": total / max(1, numel),
            f"{metric_prefix}boundary_crossing_rate_per_step_lower_bound": total
            / max(1, numel)
            / step_gap,
            f"{metric_prefix}boundary_crossing_concentration": concentration,
            f"{metric_prefix}boundary_crossing_effective_count": effective,
            f"{metric_prefix}boundary_crossing_max_share": maximum / total
            if total
            else 0.0,
            f"{metric_prefix}boundary_crossing_nearest_zero_share": nearest / total
            if total
            else 0.0,
            f"{metric_prefix}boundary_crossing_directional_imbalance_l1": directional_l1
            / total
            if total
            else 0.0,
        }

    return {**summarize(""), **summarize("fixed_clip_")}


def finalize_boundary_crossing_records(
    records: list[Dict[str, object]], numel: int, step_gap: int
) -> list[Dict[str, object]]:
    totals = {
        "": sum(int(record["crossing_count"]) for record in records),
        "fixed_clip_": sum(
            int(record["fixed_clip_crossing_count"]) for record in records
        ),
    }
    result = []
    for raw in records:
        record = dict(raw)
        for prefix in ("", "fixed_clip_"):
            count = int(record[f"{prefix}crossing_count"])
            upward = int(record[f"{prefix}upward_crossing_count"])
            downward = int(record[f"{prefix}downward_crossing_count"])
            total = totals[prefix]
            record[f"{prefix}crossing_share"] = count / total if total else 0.0
            record[f"{prefix}crossing_rate"] = count / max(1, numel)
            record[f"{prefix}crossing_rate_per_step_lower_bound"] = (
                count / max(1, numel) / step_gap
            )
            record[f"{prefix}signed_net_crossing_count"] = upward - downward
            record[f"{prefix}signed_net_fraction"] = (
                (upward - downward) / count if count else 0.0
            )
        result.append(record)
    return result


def quantized_polarity(
    code: torch.Tensor, w_bits: int, weight_quantizer: str = "auto"
) -> torch.Tensor:
    """Return the sign of the reconstruction represented by each code."""
    weight_quantizer = _resolve_quantizer_for_bits(weight_quantizer, w_bits)
    if w_bits == 1:
        return code.sign().to(torch.int8)
    if w_bits == 0:
        return code.sign().to(torch.int8)
    if w_bits == 2 and weight_quantizer == STRETCHED_ELASTIC:
        # The stretched 2-bit levels are {-0.75, -0.25, +0.25, +0.75}.
        return torch.where(code <= -1, -1, 1).to(torch.int8)
    if w_bits in {0, 2, 3, 4}:
        return code.sign().to(torch.int8)
    raise ValueError(f"Unsupported w_bits={w_bits}; expected one of 0, 1, 2, 3, 4")


def central_transition_counts(
    weight_a: torch.Tensor,
    weight_b: torch.Tensor,
    code_a: torch.Tensor,
    code_b: torch.Tensor,
    code_b_fixed: torch.Tensor,
    w_bits: int,
    weight_quantizer: str = "auto",
) -> Dict[str, float]:
    """Count zero crossings, central code flips, and ordinal jump energy.

    W1 and stretched W2 place a decision boundary at zero. W4 instead has a
    zero reconstruction level, so latent zero crossings can occur while the
    code remains in the central bin. Keeping these events separate is the main
    purpose of this analysis.
    """
    weight_quantizer = _resolve_quantizer_for_bits(weight_quantizer, w_bits)
    latent_zero_cross = ((weight_a < 0) & (weight_b > 0)) | (
        (weight_a > 0) & (weight_b < 0)
    )
    polarity_a = quantized_polarity(code_a, w_bits, weight_quantizer)
    polarity_b = quantized_polarity(code_b, w_bits, weight_quantizer)
    polarity_b_fixed = quantized_polarity(code_b_fixed, w_bits, weight_quantizer)
    central_flip = ((polarity_a < 0) & (polarity_b > 0)) | (
        (polarity_a > 0) & (polarity_b < 0)
    )
    fixed_central_flip = ((polarity_a < 0) & (polarity_b_fixed > 0)) | (
        (polarity_a > 0) & (polarity_b_fixed < 0)
    )

    if w_bits == 1:
        central_adjacent = central_flip
    elif w_bits == 2 and weight_quantizer == STRETCHED_ELASTIC:
        central_adjacent = ((code_a == -1) & (code_b == 0)) | (
            (code_a == 0) & (code_b == -1)
        )
    elif w_bits == 2:
        central_adjacent = (code_a != code_b) & ((code_a == 0) | (code_b == 0))
    else:
        central_adjacent = torch.zeros_like(central_flip)

    level_delta = quantization_level_index(code_b, w_bits) - quantization_level_index(
        code_a, w_bits
    )
    changed = level_delta != 0
    level_delta_sq = level_delta.to(torch.float64).square()

    if w_bits in {2, 3, 4} and weight_quantizer != STRETCHED_ELASTIC:
        zero_a = code_a == 0
        zero_b = code_b == 0
    else:
        zero_a = torch.zeros_like(code_a, dtype=torch.bool)
        zero_b = torch.zeros_like(code_b, dtype=torch.bool)
    zero_retained = zero_a & zero_b
    zero_exited = zero_a & ~zero_b
    zero_entered = ~zero_a & zero_b

    return {
        "latent_zero_crossings": int(torch.count_nonzero(latent_zero_cross).item()),
        "central_code_sign_flips": int(torch.count_nonzero(central_flip).item()),
        "fixed_clip_central_code_sign_flips": int(
            torch.count_nonzero(fixed_central_flip).item()
        ),
        "central_adjacent_flips": int(torch.count_nonzero(central_adjacent).item()),
        "zero_crossings_without_code_change": int(
            torch.count_nonzero(latent_zero_cross & ~changed).item()
        ),
        "level_jump_abs_sum": float(level_delta.abs().to(torch.float64).sum().item()),
        "level_jump_sq_sum": float(level_delta_sq.sum().item()),
        "central_flip_level_jump_sq_sum": float(
            level_delta_sq[central_flip].sum().item()
        ),
        "zero_code_a": int(torch.count_nonzero(zero_a).item()),
        "zero_code_b": int(torch.count_nonzero(zero_b).item()),
        "zero_code_retained": int(torch.count_nonzero(zero_retained).item()),
        "zero_code_exited": int(torch.count_nonzero(zero_exited).item()),
        "zero_code_entered": int(torch.count_nonzero(zero_entered).item()),
    }


def distance_to_nearest_quantization_boundary(
    weight: torch.Tensor,
    clip: torch.Tensor,
    w_bits: int,
    weight_quantizer: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return absolute and alpha-normalized distance to a code-change boundary.

    Boundaries are decision thresholds, not reconstruction levels. For example,
    the 2-bit stretched quantizer has normalized reconstruction
    levels {-0.75, -0.25, 0.25, 0.75} and boundaries {-0.5, 0, 0.5}.
    """
    weight_quantizer = _resolve_quantizer_for_bits(weight_quantizer, w_bits)
    alpha = torch.clamp(clip.float(), min=1e-5)
    normalized_weight = weight.float() / alpha
    if w_bits == 1:
        normalized_distance = normalized_weight.abs()
    elif w_bits == 0 and weight_quantizer == STRETCHED_ELASTIC:
        # round(1.5 * w / alpha) changes at +/- 0.5 in code space.
        normalized_distance = torch.minimum(
            (normalized_weight + 1.0 / 3.0).abs(),
            (normalized_weight - 1.0 / 3.0).abs(),
        )
    elif w_bits == 2 and weight_quantizer == STRETCHED_ELASTIC:
        # round(2 * w / alpha - 0.5) changes at -0.5, 0, and 0.5.
        normalized_distance = torch.minimum(
            normalized_weight.abs(),
            torch.minimum(
                (normalized_weight + 0.5).abs(),
                (normalized_weight - 0.5).abs(),
            ),
        )
    elif w_bits in {0, 2, 3, 4}:
        qn = -1 if w_bits == 0 else -(2 ** (w_bits - 1))
        qp = 1 if w_bits == 0 else 2 ** (w_bits - 1) - 1
        nearest_half_integer = torch.round(normalized_weight - 0.5) + 0.5
        nearest_boundary = nearest_half_integer.clamp(qn + 0.5, qp - 0.5)
        normalized_distance = (normalized_weight - nearest_boundary).abs()
    else:
        raise ValueError(f"Unsupported w_bits={w_bits}; expected one of 0, 1, 2, 3, 4")
    return normalized_distance * alpha, normalized_distance


def sum_squares(tensor: torch.Tensor) -> float:
    return float(torch.sum(tensor.float().square(), dtype=torch.float64).item())


def empty_totals() -> Dict[str, float]:
    totals = {
        "numel": 0,
        "changed_codes": 0,
        "fixed_clip_changed_codes": 0,
        "clip_induced_code_disagreements": 0,
        "absolute_code_steps": 0,
        "fixed_clip_absolute_code_steps": 0,
        "w_a_sq": 0.0,
        "w_b_sq": 0.0,
        "q_a_sq": 0.0,
        "w_delta_sq": 0.0,
        "q_delta_sq": 0.0,
        "fixed_clip_q_delta_sq": 0.0,
        "central_flip_quantized_delta_sq": 0.0,
        "fixed_clip_central_flip_quantized_delta_sq": 0.0,
        "clip_sq": 0.0,
        "clip_delta_sq": 0.0,
        "quantization_error_a_sq": 0.0,
        "quantization_error_b_sq": 0.0,
        "quantization_error_a_abs": 0.0,
        "quantization_error_b_abs": 0.0,
        "boundary_distance_a_sum": 0.0,
        "boundary_distance_b_sum": 0.0,
        "boundary_distance_a_sq": 0.0,
        "boundary_distance_b_sq": 0.0,
        "normalized_boundary_distance_a_sum": 0.0,
        "normalized_boundary_distance_b_sum": 0.0,
        "normalized_boundary_distance_a_sq": 0.0,
        "normalized_boundary_distance_b_sq": 0.0,
        "latent_zero_crossings": 0,
        "central_code_sign_flips": 0,
        "fixed_clip_central_code_sign_flips": 0,
        "central_adjacent_flips": 0,
        "zero_crossings_without_code_change": 0,
        "level_jump_abs_sum": 0.0,
        "level_jump_sq_sum": 0.0,
        "central_flip_level_jump_sq_sum": 0.0,
        "zero_code_a": 0,
        "zero_code_b": 0,
        "zero_code_retained": 0,
        "zero_code_exited": 0,
        "zero_code_entered": 0,
        "zero_distance_qstep_a_sum": 0.0,
        "zero_distance_qstep_b_sum": 0.0,
        "central_flip_prior_zero_distance_qstep_sum": 0.0,
        "weight_update_qstep_a_sum": 0.0,
        "central_flip_weight_update_qstep_a_sum": 0.0,
    }
    for threshold in BOUNDARY_NEAR_THRESHOLDS:
        suffix = _threshold_suffix(threshold)
        totals[f"boundary_within_{suffix}_alpha_a"] = 0
        totals[f"boundary_within_{suffix}_alpha_b"] = 0
    for threshold in ZERO_NEAR_QSTEP_THRESHOLDS:
        suffix = _threshold_suffix(threshold)
        totals[f"zero_within_{suffix}_qstep_a"] = 0
        totals[f"zero_within_{suffix}_qstep_b"] = 0
        totals[f"central_flip_prior_zero_within_{suffix}_qstep"] = 0
    return totals


def add_totals(target: Dict[str, float], source: Dict[str, float]) -> None:
    for key in target:
        target[key] += source[key]


def finalize(raw: Dict[str, float], step_gap: int) -> Dict[str, float]:
    numel = max(1, int(raw["numel"]))
    changed = int(raw["changed_codes"])
    fixed_changed = int(raw["fixed_clip_changed_codes"])
    w_l2 = math.sqrt(raw["w_a_sq"])
    w_b_l2 = math.sqrt(raw["w_b_sq"])
    q_l2 = math.sqrt(raw["q_a_sq"])
    w_delta_l2 = math.sqrt(raw["w_delta_sq"])
    q_delta_l2 = math.sqrt(raw["q_delta_sq"])
    fixed_q_delta_l2 = math.sqrt(raw["fixed_clip_q_delta_sq"])
    clip_l2 = math.sqrt(raw["clip_sq"])
    clip_delta_l2 = math.sqrt(raw["clip_delta_sq"])
    central_flips = int(raw["central_code_sign_flips"])
    latent_crossings = int(raw["latent_zero_crossings"])
    zero_a = int(raw["zero_code_a"])
    nonzero_a = max(0, int(raw["numel"]) - zero_a)
    metrics = {
        "numel": int(raw["numel"]),
        "code_transition_count": changed,
        "code_transition_rate": changed / numel,
        "endpoint_transition_rate_per_step_lower_bound": changed / numel / step_gap,
        "mean_absolute_code_step_on_transition": raw["absolute_code_steps"]
        / max(1, changed),
        "fixed_clip_code_transition_count": fixed_changed,
        "fixed_clip_code_transition_rate": fixed_changed / numel,
        "fixed_clip_transition_rate_per_step_lower_bound": fixed_changed
        / numel
        / step_gap,
        "fixed_clip_mean_absolute_code_step_on_transition": raw[
            "fixed_clip_absolute_code_steps"
        ]
        / max(1, fixed_changed),
        "clip_induced_code_disagreement_rate": raw[
            "clip_induced_code_disagreements"
        ]
        / numel,
        "weight_delta_l2": w_delta_l2,
        "weight_relative_delta": w_delta_l2 / (w_l2 + 1e-12),
        "quantized_delta_l2": q_delta_l2,
        "quantized_relative_delta": q_delta_l2 / (q_l2 + 1e-12),
        "q_to_w_delta_ratio": q_delta_l2 / (w_delta_l2 + 1e-12),
        "fixed_clip_quantized_delta_l2": fixed_q_delta_l2,
        "fixed_clip_q_to_w_delta_ratio": fixed_q_delta_l2
        / (w_delta_l2 + 1e-12),
        "clip_delta_l2": clip_delta_l2,
        "clip_relative_delta": clip_delta_l2 / (clip_l2 + 1e-12),
        "latent_zero_crossing_count": latent_crossings,
        "latent_zero_crossing_rate": latent_crossings / numel,
        "central_code_sign_flip_count": central_flips,
        "central_code_sign_flip_rate": central_flips / numel,
        "central_sign_flip_rate_per_step_lower_bound": central_flips
        / numel
        / step_gap,
        "fixed_clip_central_code_sign_flip_rate": raw[
            "fixed_clip_central_code_sign_flips"
        ]
        / numel,
        "central_adjacent_flip_rate": raw["central_adjacent_flips"] / numel,
        "central_sign_flip_fraction_of_code_transitions": central_flips
        / max(1, changed),
        "central_code_flip_fraction_of_latent_zero_crossings": central_flips
        / max(1, latent_crossings),
        "zero_crossing_without_code_change_rate": raw[
            "zero_crossings_without_code_change"
        ]
        / numel,
        "zero_crossing_without_code_change_fraction": raw[
            "zero_crossings_without_code_change"
        ]
        / max(1, latent_crossings),
        "mean_absolute_level_jump_all": raw["level_jump_abs_sum"] / numel,
        "mean_squared_level_jump_all": raw["level_jump_sq_sum"] / numel,
        "mean_squared_level_jump_on_transition": raw["level_jump_sq_sum"]
        / max(1, changed),
        "central_flip_level_jump_energy_per_weight": raw[
            "central_flip_level_jump_sq_sum"
        ]
        / numel,
        "mean_squared_level_jump_on_central_flip": raw[
            "central_flip_level_jump_sq_sum"
        ]
        / max(1, central_flips),
        "central_flip_quantized_delta_energy_per_weight": raw[
            "central_flip_quantized_delta_sq"
        ]
        / numel,
        "central_flip_quantized_relative_delta": math.sqrt(
            raw["central_flip_quantized_delta_sq"]
        )
        / (q_l2 + 1e-12),
        "central_flip_q_to_w_energy_ratio": raw[
            "central_flip_quantized_delta_sq"
        ]
        / (raw["w_delta_sq"] + 1e-24),
        "fixed_clip_central_flip_quantized_delta_energy_per_weight": raw[
            "fixed_clip_central_flip_quantized_delta_sq"
        ]
        / numel,
        "zero_bin_fraction_a": zero_a / numel,
        "zero_bin_fraction_b": raw["zero_code_b"] / numel,
        "zero_bin_retention_rate": raw["zero_code_retained"] / max(1, zero_a),
        "zero_bin_exit_rate": raw["zero_code_exited"] / max(1, zero_a),
        "zero_bin_entry_rate_from_nonzero": raw["zero_code_entered"]
        / max(1, nonzero_a),
        "zero_distance_mean_qstep_a": raw["zero_distance_qstep_a_sum"] / numel,
        "zero_distance_mean_qstep_b": raw["zero_distance_qstep_b_sum"] / numel,
        "central_flip_prior_zero_distance_mean_qstep": raw[
            "central_flip_prior_zero_distance_qstep_sum"
        ]
        / max(1, central_flips),
        "weight_update_mean_qstep_a": raw["weight_update_qstep_a_sum"] / numel,
        "central_flip_weight_update_mean_qstep_a": raw[
            "central_flip_weight_update_qstep_a_sum"
        ]
        / max(1, central_flips),
        "quantization_error_l2_a": math.sqrt(raw["quantization_error_a_sq"]),
        "quantization_error_l2_b": math.sqrt(raw["quantization_error_b_sq"]),
        "quantization_error_relative_a": math.sqrt(
            raw["quantization_error_a_sq"]
        )
        / (w_l2 + 1e-12),
        "quantization_error_relative_b": math.sqrt(
            raw["quantization_error_b_sq"]
        )
        / (w_b_l2 + 1e-12),
        "quantization_error_rmse_a": math.sqrt(
            raw["quantization_error_a_sq"] / numel
        ),
        "quantization_error_rmse_b": math.sqrt(
            raw["quantization_error_b_sq"] / numel
        ),
        "quantization_error_mean_abs_a": raw["quantization_error_a_abs"] / numel,
        "quantization_error_mean_abs_b": raw["quantization_error_b_abs"] / numel,
        "boundary_distance_mean_a": raw["boundary_distance_a_sum"] / numel,
        "boundary_distance_mean_b": raw["boundary_distance_b_sum"] / numel,
        "boundary_distance_rms_a": math.sqrt(raw["boundary_distance_a_sq"] / numel),
        "boundary_distance_rms_b": math.sqrt(raw["boundary_distance_b_sq"] / numel),
        "normalized_boundary_distance_mean_a": raw[
            "normalized_boundary_distance_a_sum"
        ]
        / numel,
        "normalized_boundary_distance_mean_b": raw[
            "normalized_boundary_distance_b_sum"
        ]
        / numel,
        "normalized_boundary_distance_rms_a": math.sqrt(
            raw["normalized_boundary_distance_a_sq"] / numel
        ),
        "normalized_boundary_distance_rms_b": math.sqrt(
            raw["normalized_boundary_distance_b_sq"] / numel
        ),
    }
    for threshold in BOUNDARY_NEAR_THRESHOLDS:
        suffix = _threshold_suffix(threshold)
        metrics[f"boundary_fraction_within_{suffix}_alpha_a"] = (
            raw[f"boundary_within_{suffix}_alpha_a"] / numel
        )
        metrics[f"boundary_fraction_within_{suffix}_alpha_b"] = (
            raw[f"boundary_within_{suffix}_alpha_b"] / numel
        )
    for threshold in ZERO_NEAR_QSTEP_THRESHOLDS:
        suffix = _threshold_suffix(threshold)
        near_zero_a = raw[f"zero_within_{suffix}_qstep_a"]
        near_zero_central_flips = raw[
            f"central_flip_prior_zero_within_{suffix}_qstep"
        ]
        conditional_flip_rate = near_zero_central_flips / max(1, near_zero_a)
        metrics[f"zero_fraction_within_{suffix}_qstep_a"] = (
            near_zero_a / numel
        )
        metrics[f"zero_fraction_within_{suffix}_qstep_b"] = (
            raw[f"zero_within_{suffix}_qstep_b"] / numel
        )
        metrics[f"central_flip_prior_fraction_within_{suffix}_qstep"] = (
            near_zero_central_flips / max(1, central_flips)
        )
        metrics[f"central_flip_rate_given_zero_within_{suffix}_qstep"] = (
            conditional_flip_rate
        )
        metrics[f"central_flip_near_zero_enrichment_{suffix}_qstep"] = (
            conditional_flip_rate / (central_flips / numel)
            if central_flips > 0
            else 0.0
        )
    return metrics


def _threshold_suffix(threshold: float) -> str:
    return f"{threshold:g}".replace(".", "p")


def compare_layer(
    handle_a,
    handle_b,
    layer_name: str,
    w_bits: int,
    device: str,
    weight_quantizer: str = "auto",
) -> Dict[str, object]:
    weight_quantizer = _resolve_quantizer_for_bits(weight_quantizer, w_bits)
    weight_key = f"{layer_name}.weight"
    clip_key = f"{layer_name}.weight_clip_val"
    weight_a = handle_a.get_tensor(weight_key).to(device)
    weight_b = handle_b.get_tensor(weight_key).to(device)
    clip_a = handle_a.get_tensor(clip_key).to(device)
    clip_b = handle_b.get_tensor(clip_key).to(device)

    code_a, q_a = quantize(weight_a, clip_a, w_bits, weight_quantizer)
    code_b, q_b = quantize(weight_b, clip_b, w_bits, weight_quantizer)
    code_b_fixed, q_b_fixed = quantize(weight_b, clip_a, w_bits, weight_quantizer)
    per_boundary = boundary_crossing_counts(
        code_a, code_b, code_b_fixed, w_bits, weight_quantizer
    )
    boundary_a, normalized_boundary_a = distance_to_nearest_quantization_boundary(
        weight_a, clip_a, w_bits, weight_quantizer
    )
    boundary_b, normalized_boundary_b = distance_to_nearest_quantization_boundary(
        weight_b, clip_b, w_bits, weight_quantizer
    )
    code_delta = code_b.to(torch.int16) - code_a.to(torch.int16)
    fixed_code_delta = code_b_fixed.to(torch.int16) - code_a.to(torch.int16)
    transition_counts = central_transition_counts(
        weight_a, weight_b, code_a, code_b, code_b_fixed, w_bits, weight_quantizer
    )
    polarity_a = quantized_polarity(code_a, w_bits, weight_quantizer)
    polarity_b = quantized_polarity(code_b, w_bits, weight_quantizer)
    polarity_b_fixed = quantized_polarity(code_b_fixed, w_bits, weight_quantizer)
    central_flip = ((polarity_a < 0) & (polarity_b > 0)) | (
        (polarity_a > 0) & (polarity_b < 0)
    )
    fixed_central_flip = ((polarity_a < 0) & (polarity_b_fixed > 0)) | (
        (polarity_a > 0) & (polarity_b_fixed < 0)
    )
    qstep_a = clip_a.float().clamp_min(1e-5) * quantization_step_over_alpha(
        w_bits, weight_quantizer
    )
    qstep_b = clip_b.float().clamp_min(1e-5) * quantization_step_over_alpha(
        w_bits, weight_quantizer
    )
    zero_distance_qstep_a = weight_a.float().abs() / qstep_a
    zero_distance_qstep_b = weight_b.float().abs() / qstep_b
    weight_update_qstep_a = (weight_b.float() - weight_a.float()).abs() / qstep_a

    raw = {
        "numel": weight_a.numel(),
        "changed_codes": int(torch.count_nonzero(code_delta).item()),
        "fixed_clip_changed_codes": int(
            torch.count_nonzero(fixed_code_delta).item()
        ),
        "clip_induced_code_disagreements": int(
            torch.count_nonzero(code_b != code_b_fixed).item()
        ),
        "absolute_code_steps": int(code_delta.abs().sum().item()),
        "fixed_clip_absolute_code_steps": int(fixed_code_delta.abs().sum().item()),
        "w_a_sq": sum_squares(weight_a),
        "w_b_sq": sum_squares(weight_b),
        "q_a_sq": sum_squares(q_a),
        "w_delta_sq": sum_squares(weight_b.float() - weight_a.float()),
        "q_delta_sq": sum_squares(q_b - q_a),
        "fixed_clip_q_delta_sq": sum_squares(q_b_fixed - q_a),
        "central_flip_quantized_delta_sq": sum_squares(
            (q_b - q_a)[central_flip]
        ),
        "fixed_clip_central_flip_quantized_delta_sq": sum_squares(
            (q_b_fixed - q_a)[fixed_central_flip]
        ),
        "clip_sq": sum_squares(clip_a),
        "clip_delta_sq": sum_squares(clip_b.float() - clip_a.float()),
        "quantization_error_a_sq": sum_squares(q_a - weight_a.float()),
        "quantization_error_b_sq": sum_squares(q_b - weight_b.float()),
        "quantization_error_a_abs": float(
            torch.sum((q_a - weight_a.float()).abs(), dtype=torch.float64).item()
        ),
        "quantization_error_b_abs": float(
            torch.sum((q_b - weight_b.float()).abs(), dtype=torch.float64).item()
        ),
        "boundary_distance_a_sum": float(
            torch.sum(boundary_a, dtype=torch.float64).item()
        ),
        "boundary_distance_b_sum": float(
            torch.sum(boundary_b, dtype=torch.float64).item()
        ),
        "boundary_distance_a_sq": sum_squares(boundary_a),
        "boundary_distance_b_sq": sum_squares(boundary_b),
        "normalized_boundary_distance_a_sum": float(
            torch.sum(normalized_boundary_a, dtype=torch.float64).item()
        ),
        "normalized_boundary_distance_b_sum": float(
            torch.sum(normalized_boundary_b, dtype=torch.float64).item()
        ),
        "normalized_boundary_distance_a_sq": sum_squares(normalized_boundary_a),
        "normalized_boundary_distance_b_sq": sum_squares(normalized_boundary_b),
        **transition_counts,
        "zero_distance_qstep_a_sum": float(
            torch.sum(zero_distance_qstep_a, dtype=torch.float64).item()
        ),
        "zero_distance_qstep_b_sum": float(
            torch.sum(zero_distance_qstep_b, dtype=torch.float64).item()
        ),
        "central_flip_prior_zero_distance_qstep_sum": float(
            torch.sum(
                zero_distance_qstep_a[central_flip], dtype=torch.float64
            ).item()
        ),
        "weight_update_qstep_a_sum": float(
            torch.sum(weight_update_qstep_a, dtype=torch.float64).item()
        ),
        "central_flip_weight_update_qstep_a_sum": float(
            torch.sum(weight_update_qstep_a[central_flip], dtype=torch.float64).item()
        ),
    }
    for threshold in BOUNDARY_NEAR_THRESHOLDS:
        suffix = _threshold_suffix(threshold)
        raw[f"boundary_within_{suffix}_alpha_a"] = int(
            torch.count_nonzero(normalized_boundary_a <= threshold).item()
        )
        raw[f"boundary_within_{suffix}_alpha_b"] = int(
            torch.count_nonzero(normalized_boundary_b <= threshold).item()
        )
    for threshold in ZERO_NEAR_QSTEP_THRESHOLDS:
        suffix = _threshold_suffix(threshold)
        near_zero_a = zero_distance_qstep_a <= threshold
        raw[f"zero_within_{suffix}_qstep_a"] = int(
            torch.count_nonzero(near_zero_a).item()
        )
        raw[f"zero_within_{suffix}_qstep_b"] = int(
            torch.count_nonzero(zero_distance_qstep_b <= threshold).item()
        )
        raw[f"central_flip_prior_zero_within_{suffix}_qstep"] = int(
            torch.count_nonzero(central_flip & near_zero_a).item()
        )
    raw["_boundary_crossings"] = per_boundary
    return raw


def compare_pair(
    path_a: Path,
    path_b: Path,
    step_a: int,
    step_b: int,
    layers: Iterable[str],
    w_bits: int,
    weight_quantizer: str,
    device: str,
) -> tuple[Dict, list[Dict], list[Dict], list[Dict]]:
    totals = empty_totals()
    layer_records = []
    layer_boundary_records = []
    global_boundary_totals: Optional[list[Dict[str, object]]] = None
    step_gap = step_b - step_a
    with safe_open(str(path_a), framework="pt", device="cpu") as handle_a, safe_open(
        str(path_b), framework="pt", device="cpu"
    ) as handle_b:
        keys_a, keys_b = set(handle_a.keys()), set(handle_b.keys())
        for layer_name in layers:
            required = {f"{layer_name}.weight", f"{layer_name}.weight_clip_val"}
            missing = required - keys_a | required - keys_b
            if missing:
                raise KeyError(f"Missing tensors for {layer_name}: {sorted(missing)}")
            raw = compare_layer(
                handle_a,
                handle_b,
                layer_name,
                w_bits,
                device,
                weight_quantizer,
            )
            per_boundary = list(raw["_boundary_crossings"])
            if global_boundary_totals is None:
                global_boundary_totals = []
                for record in per_boundary:
                    aggregate = dict(record)
                    for key in (
                        "upward_crossing_count",
                        "downward_crossing_count",
                        "crossing_count",
                        "fixed_clip_upward_crossing_count",
                        "fixed_clip_downward_crossing_count",
                        "fixed_clip_crossing_count",
                    ):
                        aggregate[key] = 0
                    global_boundary_totals.append(aggregate)
            for aggregate, record in zip(global_boundary_totals, per_boundary):
                for key in (
                    "upward_crossing_count",
                    "downward_crossing_count",
                    "crossing_count",
                    "fixed_clip_upward_crossing_count",
                    "fixed_clip_downward_crossing_count",
                    "fixed_clip_crossing_count",
                ):
                    aggregate[key] = int(aggregate[key]) + int(record[key])
            add_totals(totals, raw)
            block_match = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", layer_name)
            layer_crossing_summary = summarize_boundary_crossings(
                per_boundary, int(raw["numel"]), step_gap
            )
            layer_records.append(
                {
                    "step_a": step_a,
                    "step_b": step_b,
                    "step_gap": step_gap,
                    "w_bits": w_bits,
                    "weight_quantizer": weight_quantizer,
                    "layer_name": layer_name,
                    "block_index": (
                        int(block_match.group(1)) if block_match else None
                    ),
                    "projection": layer_name.rsplit(".", maxsplit=1)[-1],
                    **finalize(raw, step_gap),
                    **layer_crossing_summary,
                }
            )
            for record in finalize_boundary_crossing_records(
                per_boundary, int(raw["numel"]), step_gap
            ):
                layer_boundary_records.append(
                    {
                        "step_a": step_a,
                        "step_b": step_b,
                        "step_gap": step_gap,
                        "w_bits": w_bits,
                        "weight_quantizer": weight_quantizer,
                        "scope": "layer",
                        "layer_name": layer_name,
                        "block_index": (
                            int(block_match.group(1)) if block_match else None
                        ),
                        "projection": layer_name.rsplit(".", maxsplit=1)[-1],
                        "numel": int(raw["numel"]),
                        **record,
                    }
                )
    if global_boundary_totals is None:
        raise ValueError("No boundary-crossing records were produced")
    global_crossing_summary = summarize_boundary_crossings(
        global_boundary_totals, int(totals["numel"]), step_gap
    )
    summary = {
        "step_a": step_a,
        "step_b": step_b,
        "step_gap": step_gap,
        "w_bits": w_bits,
        "weight_quantizer": weight_quantizer,
        **finalize(totals, step_gap),
        **global_crossing_summary,
    }
    global_boundary_records = [
        {
            "step_a": step_a,
            "step_b": step_b,
            "step_gap": step_gap,
            "w_bits": w_bits,
            "weight_quantizer": weight_quantizer,
            "scope": "global",
            "layer_name": "__all__",
            "block_index": None,
            "projection": "__all__",
            "numel": int(totals["numel"]),
            **record,
        }
        for record in finalize_boundary_crossing_records(
            global_boundary_totals, int(totals["numel"]), step_gap
        )
    ]
    return summary, layer_records, global_boundary_records, layer_boundary_records


def write_csv(path: Path, rows: list[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _population_summary(values: Iterable[float], prefix: str) -> Dict[str, float]:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        return {
            f"{prefix}_mean": math.nan,
            f"{prefix}_std": math.nan,
            f"{prefix}_cv": math.nan,
            f"{prefix}_min": math.nan,
            f"{prefix}_max": math.nan,
        }
    mean = sum(finite) / len(finite)
    variance = sum((value - mean) ** 2 for value in finite) / len(finite)
    std = math.sqrt(max(variance, 0.0))
    return {
        f"{prefix}_mean": mean,
        f"{prefix}_std": std,
        f"{prefix}_cv": std / abs(mean) if mean != 0 else 0.0,
        f"{prefix}_min": min(finite),
        f"{prefix}_max": max(finite),
    }


def layer_group_summaries(layer_records: list[Dict]) -> list[Dict]:
    grouped: dict[tuple[int, int, str, str], list[Dict]] = defaultdict(list)
    for record in layer_records:
        base = (record["step_a"], record["step_b"])
        grouped[(*base, "all_layers", "__all__")].append(record)
        projection = str(record["projection"])
        grouped[(*base, "projection", projection)].append(record)
        if record["block_index"] is not None:
            grouped[
                (*base, "block", f"block-{record['block_index']}")
            ].append(record)

    rows = []
    for (step_a, step_b, group_type, group_name), records in sorted(
        grouped.items()
    ):
        row: Dict[str, object] = {
            "step_a": step_a,
            "step_b": step_b,
            "step_gap": step_b - step_a,
            "w_bits": records[0]["w_bits"],
            "group_type": group_type,
            "group_name": group_name,
            "num_layers": len(records),
        }
        for metric in LAYER_HETEROGENEITY_METRICS:
            row.update(
                _population_summary(
                    (float(record[metric]) for record in records), metric
                )
            )
        rows.append(row)
    return rows


def write_plot(
    path: Path,
    summaries: list[Dict],
    group_summaries: list[Dict],
    w_bits: int,
    weight_quantizer: str = "auto",
) -> None:
    weight_quantizer = _resolve_quantizer_for_bits(weight_quantizer, w_bits)
    import matplotlib.pyplot as plt

    x = [record["step_b"] for record in summaries]
    figure, axes = plt.subplots(4, 1, figsize=(9, 13), sharex=True)
    axes[0].plot(
        x,
        [r["code_transition_rate"] for r in summaries],
        marker="o",
        label="any code transition",
    )
    axes[0].plot(
        x,
        [r["central_code_sign_flip_rate"] for r in summaries],
        marker="o",
        label="central code sign flip",
    )
    axes[0].plot(
        x,
        [r["latent_zero_crossing_rate"] for r in summaries],
        marker="o",
        label="latent W crosses zero",
    )
    axes[0].set_ylabel("endpoint event rate")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].plot(
        x,
        [r["mean_squared_level_jump_all"] for r in summaries],
        marker="o",
        label="all ordinal code-jump energy",
    )
    axes[1].plot(
        x,
        [r["central_flip_level_jump_energy_per_weight"] for r in summaries],
        marker="o",
        label="central-flip jump energy",
    )
    axes[1].set_ylabel("mean squared level jump")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    all_layer_groups = {
        (record["step_a"], record["step_b"]): record
        for record in group_summaries
        if record["group_type"] == "all_layers"
    }
    axes[2].plot(
        x,
        [
            all_layer_groups[(r["step_a"], r["step_b"])][
                "central_code_sign_flip_rate_cv"
            ]
            for r in summaries
        ],
        marker="o",
        label="layer CV: central flips",
    )
    axes[2].plot(
        x,
        [
            all_layer_groups[(r["step_a"], r["step_b"])][
                "mean_squared_level_jump_all_cv"
            ]
            for r in summaries
        ],
        marker="o",
        label="layer CV: jump energy",
    )
    axes[2].set_ylabel("across-layer CV")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    axes[3].plot(
        x,
        [r["zero_fraction_within_0p05_qstep_b"] for r in summaries],
        marker="o",
        label="|W| <= 0.05 quantization steps from zero",
    )
    if w_bits in {2, 3, 4} and weight_quantizer != STRETCHED_ELASTIC:
        axes[3].plot(
            x,
            [r["zero_bin_fraction_b"] for r in summaries],
            marker="o",
            label="central zero-bin occupancy",
        )
        axes[3].plot(
            x,
            [r["zero_bin_retention_rate"] for r in summaries],
            marker="o",
            label="central zero-bin retention",
        )
    axes[3].set_xlabel("checkpoint step B")
    axes[3].set_ylabel("zero topology statistics")
    axes[3].legend()
    axes[3].grid(alpha=0.3)
    figure.suptitle(f"Checkpoint code dynamics (W{w_bits})")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def write_boundary_crossing_plot(path: Path, summaries: list[Dict]) -> None:
    import matplotlib.pyplot as plt

    x = [record["step_b"] for record in summaries]
    figure, axes = plt.subplots(4, 1, figsize=(9, 12), sharex=True)
    axes[0].plot(
        x,
        [record["boundary_crossing_rate_per_step_lower_bound"] for record in summaries],
        marker="o",
        label="actual learned-scale codes",
    )
    axes[0].plot(
        x,
        [
            record["fixed_clip_boundary_crossing_rate_per_step_lower_bound"]
            for record in summaries
        ],
        marker="o",
        label="fixed checkpoint-A scale",
    )
    axes[0].set_ylabel("crossings / weight / step\n(endpoint lower bound)")
    axes[0].legend()

    axes[1].plot(
        x,
        [record["boundary_crossing_effective_count"] for record in summaries],
        marker="o",
        label="actual",
    )
    axes[1].plot(
        x,
        [
            record["fixed_clip_boundary_crossing_effective_count"]
            for record in summaries
        ],
        marker="o",
        label="fixed scale",
    )
    axes[1].set_ylabel("effective active boundaries")
    axes[1].legend()

    axes[2].plot(
        x,
        [record["boundary_crossing_max_share"] for record in summaries],
        marker="o",
        label="largest-boundary share",
    )
    axes[2].plot(
        x,
        [record["boundary_crossing_nearest_zero_share"] for record in summaries],
        marker="o",
        label="nearest-to-zero share",
    )
    axes[2].set_ylabel("crossing traffic share")
    axes[2].legend()

    axes[3].plot(
        x,
        [
            record["boundary_crossing_directional_imbalance_l1"]
            for record in summaries
        ],
        marker="o",
        label="actual",
    )
    axes[3].plot(
        x,
        [
            record["fixed_clip_boundary_crossing_directional_imbalance_l1"]
            for record in summaries
        ],
        marker="o",
        label="fixed scale",
    )
    axes[3].set_ylabel("directional imbalance")
    axes[3].set_xlabel("checkpoint step B")
    axes[3].legend()
    for axis in axes:
        axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    experiment_dir = Path(args.experiment_dir)
    steps = resolve_steps(args, experiment_dir)
    pairs = list(zip(steps[:-1], steps[1:]))
    if args.last_n_pairs is not None:
        pairs = pairs[-args.last_n_pairs :]
    w_bits = resolve_w_bits(args, experiment_dir)
    weight_quantizer = resolve_weight_quantizer(args, experiment_dir, w_bits)
    first_path = experiment_dir / f"checkpoint-{pairs[0][0]}" / "model.safetensors"
    layers = layer_names(first_path, args.include_regex, args.exclude_regex)
    output_dir = Path(args.output_dir or experiment_dir / "qweight_checkpoint_dynamics")
    output_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Analyzing {len(layers)} quantized layers across {len(pairs)} checkpoint pairs "
        f"with w_bits={w_bits}, weight_quantizer={weight_quantizer} on {args.device}."
    )
    summaries, layer_records = [], []
    global_boundary_records, layer_boundary_records = [], []
    for step_a, step_b in pairs:
        print(f"  checkpoint-{step_a} -> checkpoint-{step_b}")
        path_a = experiment_dir / f"checkpoint-{step_a}" / "model.safetensors"
        path_b = experiment_dir / f"checkpoint-{step_b}" / "model.safetensors"
        summary, records, pair_boundaries, pair_layer_boundaries = compare_pair(
            path_a,
            path_b,
            step_a,
            step_b,
            layers,
            w_bits,
            weight_quantizer,
            args.device,
        )
        summaries.append(summary)
        layer_records.extend(records)
        global_boundary_records.extend(pair_boundaries)
        layer_boundary_records.extend(pair_layer_boundaries)
    group_summaries = layer_group_summaries(layer_records)

    metadata = {
        "analysis_version": 3,
        "experiment_dir": str(experiment_dir),
        "w_bits": w_bits,
        "weight_quantizer": weight_quantizer,
        "checkpoint_pairs": pairs,
        "num_layers": len(layers),
        "include_regex": args.include_regex,
        "exclude_regex": args.exclude_regex,
        "interpretation": {
            "code_transition_rate": "Fraction of coordinates with different endpoint codes, using each checkpoint's learned clip value.",
            "fixed_clip_code_transition_rate": "Endpoint code changes caused by W_A -> W_B while holding checkpoint A clip values fixed.",
            "quantization_error": "Distance between latent W and its deterministic quantized reconstruction Q(W) at each endpoint.",
            "boundary_distance": "Distance to the nearest code-change decision threshold; normalized variants divide by the row-wise alpha.",
            "boundary_fraction": "Fraction of latent weights no farther than the named multiple of row-wise alpha from a decision boundary.",
            "per_step_lower_bound": "Endpoint transition rate divided by checkpoint gap; misses repeated and reversed transitions inside the interval.",
            "latent_zero_crossing_rate": "Fraction whose latent weights have opposite nonzero signs at the two checkpoint endpoints.",
            "central_code_sign_flip_rate": "Fraction whose nonzero quantized reconstructions change sign. W1/W2 have a decision boundary at zero; W4 has an intervening zero code.",
            "central_adjacent_flip_rate": "All W1 sign flips and W2 central -1 <-> 0 flips.",
            "level_jump_energy": "Mean squared change in ordinal reconstruction-level index. Adjacent quantization levels differ by one for every bit width.",
            "central_flip_quantized_delta_energy": "Squared physical Q(W) change restricted to central quantized sign flips. Unlike ordinal level-jump energy, this retains the learned quantization scale.",
            "zero_distance_qstep": "abs(W/alpha) divided by the quantization step over alpha. It is distance to the W1/W2 central boundary, but distance to the W4 zero-bin center.",
            "central_flip_near_zero_enrichment": "P(central code sign flip | checkpoint-A W is within the named zero-distance threshold) divided by the unconditional central flip rate.",
            "zero_bin": "For LSQ W3/W4, code == 0. Retention and exit rates condition on membership in the checkpoint-A zero bin.",
            "layer_cv": "Population standard deviation across layer metrics divided by the absolute layer mean.",
            "layer_groups": "Unweighted distributions of per-matrix metrics across all layers, within projection types, and within transformer blocks. Exact numel-weighted global metrics remain in checkpoint_pairs.csv.",
            "boundary_crossing": "A code jump contributes once to every intervening decision boundary. Counts are endpoint lower bounds and miss reversed crossings between saved checkpoints.",
            "boundary_crossing_effective_count": "Inverse Herfindahl concentration of crossing traffic over decision boundaries: (sum_b F_b)^2 / sum_b F_b^2.",
            "fixed_clip_boundary_crossing": "Boundary crossings from W_A to W_B with checkpoint-A clip/scale held fixed, isolating latent-weight endpoint motion from learned-scale motion.",
        },
    }
    with (output_dir / "checkpoint_dynamics.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "metadata": metadata,
                "pairs": summaries,
                "layers": layer_records,
                "layer_groups": group_summaries,
                "boundaries": global_boundary_records,
                "layer_boundaries": layer_boundary_records,
            },
            handle,
            indent=2,
        )
    write_csv(output_dir / "checkpoint_pairs.csv", summaries)
    write_csv(output_dir / "checkpoint_layers.csv", layer_records)
    write_csv(output_dir / "checkpoint_layer_groups.csv", group_summaries)
    write_csv(output_dir / "checkpoint_boundaries.csv", global_boundary_records)
    write_csv(
        output_dir / "checkpoint_layer_boundaries.csv", layer_boundary_records
    )
    if args.plot:
        write_plot(
            output_dir / "checkpoint_dynamics.png",
            summaries,
            group_summaries,
            w_bits,
            weight_quantizer,
        )
        write_boundary_crossing_plot(
            output_dir / "boundary_crossing_trajectory.png", summaries
        )
    print(f"Wrote results to {output_dir}")


if __name__ == "__main__":
    main()
