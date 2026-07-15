"""Measure how WinQ interpolation changes the clipped-STE active set.

This is a post-hoc checkpoint analysis: it does not instantiate the model,
load data, run a forward/backward pass, or modify the checkpoint.  For every
quantized weight tensor it computes deterministic Q(W), applies the WinQ
interpolation virtually, and compares the STE masks before and after:

    W_after = reinit_alpha * W + (1 - reinit_alpha) * Q(W)

The implementation mirrors ``large_qat.models.utils_quant`` and disables the
training-time WinQ noise, as the real reinitialization callback does.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Optional

import torch
from safetensors import safe_open

from large_qat.models.utils_quant import (
    LsqBinaryTernaryExtension,
    StretchedElasticQuant,
)


CHECKPOINT_PATTERN = re.compile(r"^checkpoint-(\d+)$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze clipped-to-active weights after one virtual WinQ interpolation."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--checkpoint",
        default=None,
        help="Checkpoint directory or its model.safetensors file.",
    )
    source.add_argument(
        "--experiment_dir",
        default=None,
        help="Discover and analyze all checkpoint-* directories in an experiment.",
    )
    parser.add_argument(
        "--checkpoint_steps",
        default=None,
        help="Optional comma-separated subset when --experiment_dir is used.",
    )
    parser.add_argument("--min_step", type=int, default=None)
    parser.add_argument("--max_step", type=int, default=None)
    parser.add_argument(
        "--last_n_checkpoints",
        type=int,
        default=None,
        help="Analyze only the last N checkpoints after other filters.",
    )
    parser.add_argument(
        "--w_bits",
        type=int,
        default=None,
        help="Defaults to model_args.w_bits in the nearest large_run_config.json.",
    )
    parser.add_argument(
        "--reinit_alpha",
        type=float,
        default=0.2,
        help="Coefficient on the old W in W' = alpha W + (1-alpha) Q(W).",
    )
    parser.add_argument(
        "--include_regex", default=None, help="Only include matching layer names."
    )
    parser.add_argument(
        "--exclude_regex", default=None, help="Exclude matching layer names."
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Defaults under the checkpoint or experiment directory.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Compute device used one layer at a time, e.g. cpu or cuda.",
    )
    parser.add_argument("--plot", action="store_true", help="Write a trend PNG.")
    args = parser.parse_args()
    if not 0.0 <= args.reinit_alpha <= 1.0:
        parser.error("--reinit_alpha must be in [0, 1]")
    if args.last_n_checkpoints is not None and args.last_n_checkpoints <= 0:
        parser.error("--last_n_checkpoints must be positive")
    if args.checkpoint and any(
        value is not None
        for value in (
            args.checkpoint_steps,
            args.min_step,
            args.max_step,
            args.last_n_checkpoints,
        )
    ):
        parser.error("checkpoint step filters require --experiment_dir")
    return args


def resolve_model_path(checkpoint: str) -> tuple[Path, Path]:
    path = Path(checkpoint).expanduser().resolve()
    if path.is_dir():
        model_path = path / "model.safetensors"
        checkpoint_dir = path
    else:
        model_path = path
        checkpoint_dir = path.parent
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    return model_path, checkpoint_dir


def discover_checkpoints(
    args: argparse.Namespace,
) -> tuple[Path, list[tuple[Optional[int], Path]]]:
    """Return the config-search root and ordered checkpoint directories."""
    if args.checkpoint:
        _, checkpoint_dir = resolve_model_path(args.checkpoint)
        match = CHECKPOINT_PATTERN.match(checkpoint_dir.name)
        step = int(match.group(1)) if match else None
        return checkpoint_dir, [(step, checkpoint_dir)]

    experiment_dir = Path(args.experiment_dir).expanduser().resolve()
    if not experiment_dir.is_dir():
        raise FileNotFoundError(experiment_dir)
    if args.checkpoint_steps:
        requested_steps = sorted(
            set(int(value.strip()) for value in args.checkpoint_steps.split(","))
        )
    else:
        requested_steps = []
        for path in experiment_dir.iterdir():
            match = CHECKPOINT_PATTERN.match(path.name)
            if match and (path / "model.safetensors").is_file():
                requested_steps.append(int(match.group(1)))
        requested_steps = sorted(set(requested_steps))

    if args.min_step is not None:
        requested_steps = [step for step in requested_steps if step >= args.min_step]
    if args.max_step is not None:
        requested_steps = [step for step in requested_steps if step <= args.max_step]
    if args.last_n_checkpoints is not None:
        requested_steps = requested_steps[-args.last_n_checkpoints :]
    if not requested_steps:
        raise ValueError("No checkpoints matched the requested filters")

    checkpoints = []
    for step in requested_steps:
        checkpoint_dir = experiment_dir / f"checkpoint-{step}"
        model_path = checkpoint_dir / "model.safetensors"
        if not model_path.is_file():
            raise FileNotFoundError(model_path)
        checkpoints.append((step, checkpoint_dir))
    return experiment_dir, checkpoints


def resolve_w_bits(explicit_w_bits: Optional[int], checkpoint_dir: Path) -> int:
    if explicit_w_bits is not None:
        w_bits = explicit_w_bits
    else:
        config_path = None
        for directory in (checkpoint_dir, *checkpoint_dir.parents):
            candidate = directory / "large_run_config.json"
            if candidate.is_file():
                config_path = candidate
                break
        if config_path is None:
            raise ValueError(
                "Could not find large_run_config.json above the checkpoint; pass --w_bits."
            )
        with config_path.open("r", encoding="utf-8") as handle:
            config = json.load(handle)
        try:
            w_bits = int(config["model_args"]["w_bits"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Could not infer w_bits from {config_path}") from exc

    if w_bits not in {0, 1, 2, 3, 4}:
        raise ValueError(f"Unsupported w_bits={w_bits}; expected one of 0, 1, 2, 3, 4")
    return w_bits


def matched_layer_names(
    keys: set[str], include_regex: Optional[str], exclude_regex: Optional[str]
) -> list[str]:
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


def effective_clip(clip: torch.Tensor) -> torch.Tensor:
    """Mirror the exact epsilon expression used by the custom autograd functions."""
    eps = torch.tensor(0.00001, device=clip.device).float()
    return torch.where(clip > eps, clip, eps)


def ste_active_mask(weight: torch.Tensor, clip: torch.Tensor, w_bits: int) -> torch.Tensor:
    """Mirror the weight-gradient mask, preserving the training tensor dtypes."""
    normalized = weight / effective_clip(clip)
    if w_bits in {0, 2}:
        return normalized.abs() <= (1.0 - 1e-2)

    # LsqBinaryTernaryExtension is used for 1-, 3-, and 4-bit weights.
    if w_bits == 1:
        qn, qp = -1, 1
    else:
        qn = -(2 ** (w_bits - 1))
        qp = 2 ** (w_bits - 1) - 1
    return (normalized >= qn) & (normalized <= qp)


def quantize_native(
    weight: torch.Tensor, clip: torch.Tensor, w_bits: int
) -> torch.Tensor:
    """Run the production quantizer in the checkpoint tensor dtype, without noise."""
    if w_bits in {0, 2}:
        quantized = StretchedElasticQuant.apply(weight, clip, w_bits, False)
    elif w_bits in {1, 3, 4}:
        quantized = LsqBinaryTernaryExtension.apply(weight, clip, w_bits, False)
    else:
        raise ValueError(f"Unsupported w_bits={w_bits}")
    # QuantizeLinear.quantized_weight returns the requested weight dtype.
    return quantized.to(weight.dtype)


def safe_fraction(numerator: int, denominator: int) -> Optional[float]:
    return numerator / denominator if denominator else None


@torch.no_grad()
def analyze_layer(
    name: str,
    weight: torch.Tensor,
    clip: torch.Tensor,
    w_bits: int,
    reinit_alpha: float,
    device: str,
) -> tuple[dict[str, object], torch.Tensor]:
    weight = weight.to(device)
    clip = clip.to(device)
    quantized = quantize_native(weight, clip, w_bits)

    # Match the callback's in-place interpolation in the latent-weight dtype.
    weight_after = weight.clone()
    weight_after.mul_(reinit_alpha).add_(quantized, alpha=1.0 - reinit_alpha)

    active_before = ste_active_mask(weight, clip, w_bits)
    active_after = ste_active_mask(weight_after, clip, w_bits)
    clipped_before = ~active_before
    clipped_after = ~active_after

    clipped_to_active = clipped_before & active_after
    active_to_clipped = active_before & clipped_after
    remained_clipped = clipped_before & clipped_after
    remained_active = active_before & active_after

    quantized_after = quantize_native(weight_after, clip, w_bits)
    # The clip tensor is unchanged, so unequal reconstructions are equivalent
    # to unequal quantization codes for this deterministic symmetric quantizer.
    code_changed = quantized != quantized_after

    numel = weight.numel()
    n_active_before = int(active_before.sum().item())
    n_active_after = int(active_after.sum().item())
    n_clipped_before = numel - n_active_before
    n_clipped_after = numel - n_active_after
    n_clipped_to_active = int(clipped_to_active.sum().item())
    n_active_to_clipped = int(active_to_clipped.sum().item())
    n_remained_clipped = int(remained_clipped.sum().item())
    n_remained_active = int(remained_active.sum().item())
    n_code_changed = int(code_changed.sum().item())

    row = {
        "layer": name,
        "numel": numel,
        "active_before": n_active_before,
        "active_after": n_active_after,
        "clipped_before": n_clipped_before,
        "clipped_after": n_clipped_after,
        "clipped_to_active": n_clipped_to_active,
        "active_to_clipped": n_active_to_clipped,
        "remained_clipped": n_remained_clipped,
        "remained_active": n_remained_active,
        "code_changed": n_code_changed,
        "active_fraction_before": safe_fraction(n_active_before, numel),
        "active_fraction_after": safe_fraction(n_active_after, numel),
        "clipped_fraction_before": safe_fraction(n_clipped_before, numel),
        "clipped_fraction_after": safe_fraction(n_clipped_after, numel),
        "clipped_to_active_fraction_all": safe_fraction(n_clipped_to_active, numel),
        "rescued_fraction_of_clipped": safe_fraction(
            n_clipped_to_active, n_clipped_before
        ),
        "active_to_clipped_fraction_all": safe_fraction(n_active_to_clipped, numel),
        "code_changed_fraction": safe_fraction(n_code_changed, numel),
    }
    # The clipped set is very sparse (~0.04%), so storing flat indices is much
    # cheaper than retaining a full boolean mask between checkpoints.
    clipped_indices = torch.nonzero(
        clipped_before.reshape(-1), as_tuple=False
    ).reshape(-1).cpu()
    return row, clipped_indices


def summarize(rows: list[dict[str, object]]) -> dict[str, object]:
    count_keys = (
        "numel",
        "active_before",
        "active_after",
        "clipped_before",
        "clipped_after",
        "clipped_to_active",
        "active_to_clipped",
        "remained_clipped",
        "remained_active",
        "code_changed",
    )
    totals = {key: sum(int(row[key]) for row in rows) for key in count_keys}
    numel = totals["numel"]
    totals.update(
        {
            "num_layers": len(rows),
            "active_fraction_before": safe_fraction(totals["active_before"], numel),
            "active_fraction_after": safe_fraction(totals["active_after"], numel),
            "clipped_fraction_before": safe_fraction(totals["clipped_before"], numel),
            "clipped_fraction_after": safe_fraction(totals["clipped_after"], numel),
            "clipped_to_active_fraction_all": safe_fraction(
                totals["clipped_to_active"], numel
            ),
            "rescued_fraction_of_clipped": safe_fraction(
                totals["clipped_to_active"], totals["clipped_before"]
            ),
            "active_to_clipped_fraction_all": safe_fraction(
                totals["active_to_clipped"], numel
            ),
            "code_changed_fraction": safe_fraction(totals["code_changed"], numel),
        }
    )
    return totals


def analyze_checkpoint(
    checkpoint_dir: Path,
    step: Optional[int],
    w_bits: int,
    reinit_alpha: float,
    device: str,
    include_regex: Optional[str],
    exclude_regex: Optional[str],
) -> tuple[
    dict[str, object],
    list[dict[str, object]],
    dict[str, torch.Tensor],
]:
    model_path = checkpoint_dir / "model.safetensors"
    with safe_open(str(model_path), framework="pt", device="cpu") as handle:
        names = matched_layer_names(
            set(handle.keys()), include_regex, exclude_regex
        )
        layer_rows = []
        clipped_indices = {}
        for name in names:
            row, layer_clipped_indices = analyze_layer(
                name=name,
                weight=handle.get_tensor(f"{name}.weight"),
                clip=handle.get_tensor(f"{name}.weight_clip_val"),
                w_bits=w_bits,
                reinit_alpha=reinit_alpha,
                device=device,
            )
            layer_rows.append(
                {"step": step, "checkpoint": str(checkpoint_dir), **row}
            )
            clipped_indices[name] = layer_clipped_indices
    summary = {
        "step": step,
        "checkpoint": str(checkpoint_dir),
        **summarize(layer_rows),
    }
    return summary, layer_rows, clipped_indices


def sparse_intersection_size(a: torch.Tensor, b: torch.Tensor) -> int:
    """Count the intersection of two sorted, unique flat-index tensors."""
    if a.numel() == 0 or b.numel() == 0:
        return 0
    positions = torch.searchsorted(a, b)
    valid = positions < a.numel()
    if not bool(valid.any()):
        return 0
    return int((a[positions[valid]] == b[valid]).sum().item())


def add_mask_overlap(
    summary: dict[str, object],
    layer_rows: list[dict[str, object]],
    current_indices: dict[str, torch.Tensor],
    previous_indices: Optional[dict[str, torch.Tensor]],
    previous_step: Optional[int],
) -> None:
    """Attach checkpoint-to-checkpoint clipped-set turnover metrics in-place."""
    if previous_indices is None:
        overlap_totals = {
            "previous_step": None,
            "clipped_mask_intersection": None,
            "clipped_mask_union": None,
            "clipped_mask_jaccard": None,
            "training_clipped_to_active": None,
            "training_active_to_clipped": None,
            "training_clipped_to_active_fraction_all": None,
            "training_active_to_clipped_fraction_all": None,
        }
        summary.update(overlap_totals)
        for row in layer_rows:
            row.update(overlap_totals)
        return

    total_intersection = 0
    total_union = 0
    total_clipped_to_active = 0
    total_active_to_clipped = 0
    rows_by_name = {str(row["layer"]): row for row in layer_rows}
    if set(current_indices) != set(previous_indices):
        raise ValueError("Quantized layer set changed between checkpoints")

    for name, current in current_indices.items():
        previous = previous_indices[name]
        intersection = sparse_intersection_size(previous, current)
        union = previous.numel() + current.numel() - intersection
        clipped_to_active = previous.numel() - intersection
        active_to_clipped = current.numel() - intersection
        row = rows_by_name[name]
        row.update(
            {
                "previous_step": previous_step,
                "clipped_mask_intersection": intersection,
                "clipped_mask_union": union,
                "clipped_mask_jaccard": safe_fraction(intersection, union),
                "training_clipped_to_active": clipped_to_active,
                "training_active_to_clipped": active_to_clipped,
                "training_clipped_to_active_fraction_all": safe_fraction(
                    clipped_to_active, int(row["numel"])
                ),
                "training_active_to_clipped_fraction_all": safe_fraction(
                    active_to_clipped, int(row["numel"])
                ),
            }
        )
        total_intersection += intersection
        total_union += union
        total_clipped_to_active += clipped_to_active
        total_active_to_clipped += active_to_clipped

    summary.update(
        {
            "previous_step": previous_step,
            "clipped_mask_intersection": total_intersection,
            "clipped_mask_union": total_union,
            "clipped_mask_jaccard": safe_fraction(total_intersection, total_union),
            "training_clipped_to_active": total_clipped_to_active,
            "training_active_to_clipped": total_active_to_clipped,
            "training_clipped_to_active_fraction_all": safe_fraction(
                total_clipped_to_active, int(summary["numel"])
            ),
            "training_active_to_clipped_fraction_all": safe_fraction(
                total_active_to_clipped, int(summary["numel"])
            ),
        }
    )


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_plot(path: Path, summaries: list[dict[str, object]]) -> None:
    if len(summaries) < 2 or any(row["step"] is None for row in summaries):
        return
    import matplotlib.pyplot as plt

    steps = [int(row["step"]) for row in summaries]
    figure, axes = plt.subplots(4, 1, figsize=(9, 13), sharex=True)
    axes[0].plot(
        steps,
        [row["clipped_fraction_before"] for row in summaries],
        marker="o",
        label="before WinQ",
    )
    axes[0].plot(
        steps,
        [row["clipped_fraction_after"] for row in summaries],
        marker="o",
        label="after WinQ",
    )
    axes[0].set_ylabel("clipped fraction")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(
        steps,
        [row["clipped_to_active_fraction_all"] for row in summaries],
        marker="o",
        label="clipped -> active / all W",
    )
    axes[1].set_ylabel("reactivated fraction")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(
        steps,
        [
            float("nan")
            if row["rescued_fraction_of_clipped"] is None
            else row["rescued_fraction_of_clipped"]
            for row in summaries
        ],
        marker="o",
        label="clipped -> active / clipped before",
    )
    axes[2].plot(
        steps,
        [row["code_changed_fraction"] for row in summaries],
        marker="o",
        label="quantization code changed / all W",
    )
    axes[2].set_xlabel("checkpoint step")
    axes[2].set_ylabel("conditional fraction")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    axes[3].plot(
        steps,
        [
            float("nan")
            if row["clipped_mask_jaccard"] is None
            else row["clipped_mask_jaccard"]
            for row in summaries
        ],
        marker="o",
        label="clipped-mask Jaccard vs previous checkpoint",
    )
    axes[3].set_xlabel("checkpoint step")
    axes[3].set_ylabel("mask overlap")
    axes[3].legend()
    axes[3].grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    source_root, checkpoints = discover_checkpoints(args)
    w_bits = resolve_w_bits(args.w_bits, source_root)
    alpha_label = format(args.reinit_alpha, "g").replace(".", "p")
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else source_root / f"winq_clip_activation_alpha_{alpha_label}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Analyzing {len(checkpoints)} checkpoints with w_bits={w_bits}, "
        f"reinit_alpha={args.reinit_alpha}, device={args.device}."
    )
    summaries = []
    layer_rows = []
    previous_indices = None
    previous_step = None
    for step, checkpoint_dir in checkpoints:
        print(f"  {checkpoint_dir.name}")
        summary, rows, current_indices = analyze_checkpoint(
            checkpoint_dir=checkpoint_dir,
            step=step,
            w_bits=w_bits,
            reinit_alpha=args.reinit_alpha,
            device=args.device,
            include_regex=args.include_regex,
            exclude_regex=args.exclude_regex,
        )
        add_mask_overlap(
            summary=summary,
            layer_rows=rows,
            current_indices=current_indices,
            previous_indices=previous_indices,
            previous_step=previous_step,
        )
        summaries.append(summary)
        layer_rows.extend(rows)
        previous_indices = current_indices
        previous_step = step

    result = {
        "analysis_version": 2,
        "source_root": str(source_root),
        "w_bits": w_bits,
        "reinit_alpha": args.reinit_alpha,
        "device": args.device,
        "native_dtype_quantization": True,
        "checkpoint_steps": [step for step, _ in checkpoints],
        "ste_mask_definition": (
            "abs(W/clip)<=0.99" if w_bits in {0, 2} else "LSQ quantizer bounds"
        ),
        "checkpoints": summaries,
        "layers": layer_rows,
    }

    json_path = output_dir / "winq_clip_activation.json"
    trend_csv_path = output_dir / "winq_clip_activation_trend.csv"
    layer_csv_path = output_dir / "winq_clip_activation_layers.csv"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    write_csv(trend_csv_path, summaries)
    write_csv(layer_csv_path, layer_rows)
    if args.plot:
        write_plot(output_dir / "winq_clip_activation_trend.png", summaries)

    print(json.dumps(summaries[-1], indent=2))
    print(f"Wrote {json_path}")
    print(f"Wrote {trend_csv_path}")
    print(f"Wrote {layer_csv_path}")


if __name__ == "__main__":
    main()
