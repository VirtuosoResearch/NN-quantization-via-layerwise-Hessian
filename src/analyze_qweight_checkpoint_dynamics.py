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
from pathlib import Path
from typing import Dict, Iterable, Optional

import torch
from safetensors import safe_open


CHECKPOINT_PATTERN = re.compile(r"^checkpoint-(\d+)$")
BOUNDARY_NEAR_THRESHOLDS = (0.01, 0.05, 0.1)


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


def quantize(
    weight: torch.Tensor, clip: torch.Tensor, w_bits: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mirror large_qat.models.utils_quant without autograd or injected noise."""
    alpha = torch.clamp(clip.float(), min=1e-5)
    weight = weight.float()
    if w_bits == 1:
        code = weight.sign().to(torch.int8)
        return code, code.float() * alpha
    if w_bits in {0, 2}:
        n_levels = 1.5 if w_bits == 0 else float(2 ** (w_bits - 1))
        shift = 0.0 if w_bits == 0 else 0.5
        code = torch.round(
            torch.clamp(weight / alpha, -(1 - 1e-2), 1 - 1e-2) * n_levels
            - shift
        ).to(torch.int8)
        quantized = (code.float() + shift) / n_levels * alpha
        return code, quantized
    if w_bits in {3, 4}:
        qn = -(2 ** (w_bits - 1))
        qp = 2 ** (w_bits - 1) - 1
        code = torch.round(weight / alpha).clamp(qn, qp).to(torch.int8)
        return code, code.float() * alpha
    raise ValueError(f"Unsupported w_bits={w_bits}; expected one of 0, 1, 2, 3, 4")


def distance_to_nearest_quantization_boundary(
    weight: torch.Tensor, clip: torch.Tensor, w_bits: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return absolute and alpha-normalized distance to a code-change boundary.

    Boundaries are decision thresholds, not reconstruction levels. For example,
    the repository's 2-bit stretched quantizer has normalized reconstruction
    levels {-0.75, -0.25, 0.25, 0.75} and boundaries {-0.5, 0, 0.5}.
    """
    alpha = torch.clamp(clip.float(), min=1e-5)
    normalized_weight = weight.float() / alpha
    if w_bits == 1:
        normalized_distance = normalized_weight.abs()
    elif w_bits == 0:
        # round(1.5 * w / alpha) changes at +/- 0.5 in code space.
        normalized_distance = torch.minimum(
            (normalized_weight + 1.0 / 3.0).abs(),
            (normalized_weight - 1.0 / 3.0).abs(),
        )
    elif w_bits == 2:
        # round(2 * w / alpha - 0.5) changes at -0.5, 0, and 0.5.
        normalized_distance = torch.minimum(
            normalized_weight.abs(),
            torch.minimum(
                (normalized_weight + 0.5).abs(),
                (normalized_weight - 0.5).abs(),
            ),
        )
    elif w_bits in {3, 4}:
        qn = -(2 ** (w_bits - 1))
        qp = 2 ** (w_bits - 1) - 1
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
    }
    for threshold in BOUNDARY_NEAR_THRESHOLDS:
        suffix = _threshold_suffix(threshold)
        totals[f"boundary_within_{suffix}_alpha_a"] = 0
        totals[f"boundary_within_{suffix}_alpha_b"] = 0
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
    return metrics


def _threshold_suffix(threshold: float) -> str:
    return f"{threshold:g}".replace(".", "p")


def compare_layer(
    handle_a,
    handle_b,
    layer_name: str,
    w_bits: int,
    device: str,
) -> Dict[str, float]:
    weight_key = f"{layer_name}.weight"
    clip_key = f"{layer_name}.weight_clip_val"
    weight_a = handle_a.get_tensor(weight_key).to(device)
    weight_b = handle_b.get_tensor(weight_key).to(device)
    clip_a = handle_a.get_tensor(clip_key).to(device)
    clip_b = handle_b.get_tensor(clip_key).to(device)

    code_a, q_a = quantize(weight_a, clip_a, w_bits)
    code_b, q_b = quantize(weight_b, clip_b, w_bits)
    code_b_fixed, q_b_fixed = quantize(weight_b, clip_a, w_bits)
    boundary_a, normalized_boundary_a = distance_to_nearest_quantization_boundary(
        weight_a, clip_a, w_bits
    )
    boundary_b, normalized_boundary_b = distance_to_nearest_quantization_boundary(
        weight_b, clip_b, w_bits
    )
    code_delta = code_b.to(torch.int16) - code_a.to(torch.int16)
    fixed_code_delta = code_b_fixed.to(torch.int16) - code_a.to(torch.int16)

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
    }
    for threshold in BOUNDARY_NEAR_THRESHOLDS:
        suffix = _threshold_suffix(threshold)
        raw[f"boundary_within_{suffix}_alpha_a"] = int(
            torch.count_nonzero(normalized_boundary_a <= threshold).item()
        )
        raw[f"boundary_within_{suffix}_alpha_b"] = int(
            torch.count_nonzero(normalized_boundary_b <= threshold).item()
        )
    return raw


def compare_pair(
    path_a: Path,
    path_b: Path,
    step_a: int,
    step_b: int,
    layers: Iterable[str],
    w_bits: int,
    device: str,
) -> tuple[Dict, list[Dict]]:
    totals = empty_totals()
    layer_records = []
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
            raw = compare_layer(handle_a, handle_b, layer_name, w_bits, device)
            add_totals(totals, raw)
            layer_records.append(
                {
                    "step_a": step_a,
                    "step_b": step_b,
                    "step_gap": step_gap,
                    "layer_name": layer_name,
                    **finalize(raw, step_gap),
                }
            )
    summary = {
        "step_a": step_a,
        "step_b": step_b,
        "step_gap": step_gap,
        **finalize(totals, step_gap),
    }
    return summary, layer_records


def write_csv(path: Path, rows: list[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_plot(path: Path, summaries: list[Dict]) -> None:
    import matplotlib.pyplot as plt

    x = [record["step_b"] for record in summaries]
    figure, axes = plt.subplots(3, 1, figsize=(8, 10), sharex=True)
    axes[0].plot(
        x,
        [r["code_transition_rate"] for r in summaries],
        marker="o",
        label="actual clip",
    )
    axes[0].plot(
        x,
        [r["fixed_clip_code_transition_rate"] for r in summaries],
        marker="o",
        label="fixed clip(A)",
    )
    axes[0].set_ylabel("endpoint code transition rate")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].plot(
        x,
        [r["weight_relative_delta"] for r in summaries],
        marker="o",
        label="W",
    )
    axes[1].plot(
        x,
        [r["quantized_relative_delta"] for r in summaries],
        marker="o",
        label="Q(W)",
    )
    axes[1].set_ylabel("relative L2 endpoint change")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    axes[2].plot(
        x,
        [r["quantization_error_relative_b"] for r in summaries],
        marker="o",
        label="||Q(W)-W|| / ||W||",
    )
    axes[2].plot(
        x,
        [r["boundary_fraction_within_0p01_alpha_b"] for r in summaries],
        marker="o",
        label="distance to boundary <= 0.01 alpha",
    )
    axes[2].set_xlabel("checkpoint step B")
    axes[2].set_ylabel("quantization error / near-boundary fraction")
    axes[2].legend()
    axes[2].grid(alpha=0.3)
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
    first_path = experiment_dir / f"checkpoint-{pairs[0][0]}" / "model.safetensors"
    layers = layer_names(first_path, args.include_regex, args.exclude_regex)
    output_dir = Path(args.output_dir or experiment_dir / "qweight_checkpoint_dynamics")
    output_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Analyzing {len(layers)} quantized layers across {len(pairs)} checkpoint pairs "
        f"with w_bits={w_bits} on {args.device}."
    )
    summaries, layer_records = [], []
    for step_a, step_b in pairs:
        print(f"  checkpoint-{step_a} -> checkpoint-{step_b}")
        path_a = experiment_dir / f"checkpoint-{step_a}" / "model.safetensors"
        path_b = experiment_dir / f"checkpoint-{step_b}" / "model.safetensors"
        summary, records = compare_pair(
            path_a, path_b, step_a, step_b, layers, w_bits, args.device
        )
        summaries.append(summary)
        layer_records.extend(records)

    metadata = {
        "experiment_dir": str(experiment_dir),
        "w_bits": w_bits,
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
        },
    }
    with (output_dir / "checkpoint_dynamics.json").open("w", encoding="utf-8") as handle:
        json.dump({"metadata": metadata, "pairs": summaries, "layers": layer_records}, handle, indent=2)
    write_csv(output_dir / "checkpoint_pairs.csv", summaries)
    write_csv(output_dir / "checkpoint_layers.csv", layer_records)
    if args.plot:
        write_plot(output_dir / "checkpoint_dynamics.png", summaries)
    print(f"Wrote results to {output_dir}")


if __name__ == "__main__":
    main()
