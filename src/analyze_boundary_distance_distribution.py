"""Measure the static nearest-boundary-distance distribution in a checkpoint.

The analysis reads quantized weights and learned row-wise scales directly from
``model.safetensors``. It never constructs or executes the language model.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict

import torch
from safetensors import safe_open

from analyze_quantization_bin_distribution import (
    SUPPORTED_BITS,
    load_bits_by_layer,
    matched_layer_names,
    quantization_coordinates,
    resolve_default_w_bits,
    resolve_model_path,
    resolve_weight_quantizer,
    step_over_alpha,
)
from large_qat.quantization_scheme import WEIGHT_QUANTIZERS


DEFAULT_DISTANCE_EDGES = ",".join(
    [f"{index * 0.1:.1f}" for index in range(11)] + ["inf"]
)
FORMAT_VERSION = 1


def parse_distance_edges(value: str) -> tuple[float, ...]:
    pieces = [piece.strip().lower() for piece in value.split(",")]
    if any(not piece for piece in pieces):
        raise ValueError("distance bin edges must be comma separated")
    edges = tuple(
        math.inf if piece in {"inf", "+inf", "infinity"} else float(piece)
        for piece in pieces
    )
    if len(edges) < 2 or edges[0] != 0.0:
        raise ValueError("distance bin edges must start at zero")
    if not math.isinf(edges[-1]) or edges[-1] < 0:
        raise ValueError("the final distance bin edge must be +inf")
    if any(not math.isfinite(edge) for edge in edges[:-1]):
        raise ValueError("only the final distance bin edge may be infinite")
    if any(right <= left for left, right in zip(edges[:-1], edges[1:])):
        raise ValueError("distance bin edges must be strictly increasing")
    return edges


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--w_bits", type=int, default=None)
    parser.add_argument(
        "--weight_quantizer",
        choices=("auto", *WEIGHT_QUANTIZERS),
        default="auto",
    )
    parser.add_argument("--layerwise_bit_config", default=None)
    parser.add_argument("--include_regex", default=None)
    parser.add_argument("--exclude_regex", default=None)
    parser.add_argument("--distance_edges", default=DEFAULT_DISTANCE_EDGES)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--no_plot", action="store_true")
    args = parser.parse_args()
    if args.w_bits is not None and args.w_bits not in SUPPORTED_BITS:
        parser.error("--w_bits must be one of 0, 1, 2, 3, 4")
    try:
        args.parsed_distance_edges = parse_distance_edges(args.distance_edges)
    except ValueError as error:
        parser.error(str(error))
    return args


def empty_bin_raw() -> Dict[str, float]:
    return {
        "coordinate_count": 0,
        "distance_sum": 0.0,
        "distance_squared_sum": 0.0,
    }


def add_raw(target: Dict[str, float], source: Dict[str, float]) -> None:
    for key in target:
        target[key] += source[key]


def bin_distances(
    distance: torch.Tensor, edges: tuple[float, ...]
) -> tuple[list[Dict[str, float]], int]:
    flat = distance.reshape(-1)
    finite = flat[torch.isfinite(flat)]
    bins = [empty_bin_raw() for _ in range(len(edges) - 1)]
    for index, (lower, upper) in enumerate(zip(edges[:-1], edges[1:])):
        selected = finite >= lower
        if not math.isinf(upper):
            selected &= finite < upper
        values = finite[selected]
        bins[index]["coordinate_count"] = int(values.numel())
        if values.numel():
            bins[index]["distance_sum"] = float(
                values.sum(dtype=torch.float64).item()
            )
            bins[index]["distance_squared_sum"] = float(
                values.square().sum(dtype=torch.float64).item()
            )
    return bins, int(flat.numel() - finite.numel())


def bin_label(lower: float, upper: float) -> str:
    upper_text = "inf" if math.isinf(upper) else f"{upper:g}"
    return f"[{lower:g},{upper_text})"


def finalize_bins(
    bins: list[Dict[str, float]], edges: tuple[float, ...]
) -> list[Dict[str, object]]:
    total = sum(int(row["coordinate_count"]) for row in bins)
    cumulative = 0
    rows = []
    for index, raw in enumerate(bins):
        count = int(raw["coordinate_count"])
        cumulative += count
        rows.append(
            {
                "bin_index": index,
                "bin": bin_label(edges[index], edges[index + 1]),
                "distance_lower": edges[index],
                "distance_upper": (
                    None if math.isinf(edges[index + 1]) else edges[index + 1]
                ),
                **raw,
                "coordinate_fraction": count / total if total else 0.0,
                "cumulative_coordinate_fraction": (
                    cumulative / total if total else 0.0
                ),
                "mean_distance": (
                    raw["distance_sum"] / count if count else None
                ),
                "rms_distance": (
                    math.sqrt(raw["distance_squared_sum"] / count)
                    if count
                    else None
                ),
            }
        )
    return rows


def write_csv(path: Path, rows: list[Dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_distribution(path: Path, rows: list[Dict[str, object]], title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(13.0, 5.2))
    axis.bar(
        range(len(rows)),
        [float(row["coordinate_fraction"]) for row in rows],
        width=0.8,
    )
    axis.set_xticks(
        range(len(rows)), [str(row["bin"]) for row in rows], rotation=30, ha="right"
    )
    axis.set_xlabel(r"Boundary distance $d=\min_j|W/\alpha-m_j|$")
    axis.set_ylabel("Coordinate fraction")
    axis.set_title(title)
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    edges = args.parsed_distance_edges
    model_path, checkpoint_dir = resolve_model_path(args.checkpoint)
    default_w_bits = resolve_default_w_bits(args.w_bits, checkpoint_dir)
    quantizer = resolve_weight_quantizer(
        args.weight_quantizer, checkpoint_dir, default_w_bits
    )
    configured_bits = load_bits_by_layer(args.layerwise_bit_config)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    with safe_open(str(model_path), framework="pt", device="cpu") as handle:
        layers = matched_layer_names(
            handle.keys(), args.include_regex, args.exclude_regex
        )
    bits_by_layer = {
        name: configured_bits.get(name, default_w_bits) for name in layers
    }
    global_raw = [empty_bin_raw() for _ in range(len(edges) - 1)]
    layer_rows: list[Dict[str, object]] = []
    nonfinite_count = 0

    print(
        f"Static boundary-distance analysis: checkpoint={checkpoint_dir}, "
        f"layers={len(layers)}, device={args.device}"
    )
    with safe_open(str(model_path), framework="pt", device="cpu") as handle:
        for index, layer in enumerate(layers, start=1):
            w_bits = bits_by_layer[layer]
            print(f"  [{index}/{len(layers)}] {layer} (W{w_bits})")
            weight = handle.get_tensor(f"{layer}.weight").to(args.device)
            alpha = handle.get_tensor(f"{layer}.weight_clip_val").to(args.device)
            _, _, distance_over_qstep = quantization_coordinates(
                weight, alpha, w_bits, quantizer
            )
            distance = distance_over_qstep * step_over_alpha(w_bits, quantizer)
            layer_raw, layer_nonfinite = bin_distances(distance, edges)
            nonfinite_count += layer_nonfinite
            for target, source in zip(global_raw, layer_raw):
                add_raw(target, source)
            for row in finalize_bins(layer_raw, edges):
                layer_rows.append(
                    {
                        "scope": "layer",
                        "layer": layer,
                        "w_bits": w_bits,
                        "weight_quantizer": quantizer,
                        **row,
                    }
                )

    global_bins = finalize_bins(global_raw, edges)
    global_rows = [
        {
            "scope": "global",
            "layer": "__all__",
            "w_bits": default_w_bits,
            "weight_quantizer": quantizer,
            **row,
        }
        for row in global_bins
    ]
    write_csv(output_dir / "boundary_distance_bins.csv", global_rows + layer_rows)
    result = {
        "format_version": FORMAT_VERSION,
        "checkpoint": str(checkpoint_dir),
        "model_path": str(model_path),
        "definition": "u=W/alpha; d=min_j|u-m_j|",
        "distance_unit": "normalized latent-weight coordinate W/alpha",
        "default_w_bits": default_w_bits,
        "weight_quantizer": quantizer,
        "num_layers": len(layers),
        "num_coordinates": sum(
            int(row["coordinate_count"]) for row in global_bins
        ),
        "nonfinite_coordinate_count": nonfinite_count,
        "distance_edges": list(edges[:-1]) + ["inf"],
        "global_bins": global_bins,
        "artifacts": {
            "bins_csv": str(output_dir / "boundary_distance_bins.csv"),
            "plot_png": (
                None
                if args.no_plot
                else str(output_dir / "boundary_distance_distribution.png")
            ),
        },
    }
    result_path = output_dir / "boundary_distance_distribution.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if not args.no_plot:
        plot_distribution(
            output_dir / "boundary_distance_distribution.png",
            global_bins,
            checkpoint_dir.name,
        )
    print(f"Wrote {result_path}")


if __name__ == "__main__":
    main()
