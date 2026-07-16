"""Compare latent-weight/decision-boundary alignment across quantizers.

Inputs are result directories produced by
``analyze_quantization_bin_distribution.py``.  The comparison intentionally
uses static checkpoint geometry only: it does not interpret latent zero
crossings as code transitions and does not load or execute a language model.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path
from typing import Dict, Iterable


SUMMARY_NAME = "quantization_bin_distribution.json"
BOUNDARY_NAME = "decision_boundary_density.csv"
LATENT_NAME = "latent_weight_histogram.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare W1/W1.58/W2/W4 latent-weight boundary alignment."
    )
    parser.add_argument(
        "--input",
        action="append",
        required=True,
        metavar="LABEL=RESULT_DIR",
        help=(
            "Repeat once per quantizer. RESULT_DIR may be an experiment result "
            "root containing checkpoint-* directories or one checkpoint result."
        ),
    )
    parser.add_argument("--threshold", type=float, choices=(0.01, 0.05, 0.1), default=0.05)
    parser.add_argument(
        "--output_dir", default="./results/latent_boundary_alignment_comparison"
    )
    parser.add_argument("--no_plot", action="store_true")
    args = parser.parse_args()
    return args


def parse_input(value: str) -> tuple[str, Path]:
    try:
        label, path_text = value.split("=", maxsplit=1)
    except ValueError as exc:
        raise ValueError(f"--input must have LABEL=RESULT_DIR form: {value!r}") from exc
    if not label or not path_text:
        raise ValueError(f"--input must have LABEL=RESULT_DIR form: {value!r}")
    path = Path(path_text).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(path)
    return label, path


def checkpoint_step(path: Path) -> int:
    match = re.search(r"checkpoint-(\d+)", path.name)
    if not match:
        raise ValueError(f"Could not infer checkpoint step from {path}")
    return int(match.group(1))


def discover_checkpoints(root: Path) -> list[Path]:
    if (root / SUMMARY_NAME).is_file():
        return [root]
    checkpoints = [
        path
        for path in root.glob("checkpoint-*")
        if path.is_dir() and (path / SUMMARY_NAME).is_file()
    ]
    if not checkpoints:
        raise FileNotFoundError(
            f"No {SUMMARY_NAME} found in {root} or its checkpoint-* children"
        )
    return sorted(checkpoints, key=checkpoint_step)


def suffix(value: float) -> str:
    return f"{value:g}".replace(".", "p")


def projection_name(layer_name: str) -> str:
    return layer_name.rsplit(".", maxsplit=1)[-1]


def block_index(layer_name: str) -> int | None:
    match = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", layer_name)
    return int(match.group(1)) if match else None


def coefficient_of_variation(values: Iterable[float]) -> float:
    values = list(values)
    mean = statistics.fmean(values) if values else math.nan
    if not values or mean == 0.0:
        return math.nan
    return statistics.pstdev(values) / mean


def read_csv(path: Path) -> list[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[Dict[str, object]]) -> None:
    if not rows:
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_one(
    label: str, checkpoint_dir: Path, threshold: float
) -> tuple[Dict[str, object], list[Dict[str, object]], list[Dict[str, object]]]:
    with (checkpoint_dir / SUMMARY_NAME).open(encoding="utf-8") as handle:
        summary = json.load(handle)
    metadata = summary["metadata"]
    global_summary = summary["global"]
    step = checkpoint_step(checkpoint_dir)
    key = suffix(threshold)
    near_key = f"fraction_within_{key}_qstep_of_any_boundary"
    peak_ratio_key = f"peak_boundary_to_zero_density_ratio_{key}_qstep"
    density_sum_key = f"boundary_density_sum_{key}_qstep"
    central_share_key = f"central_boundary_share_{key}_qstep"

    missing = [
        name
        for name in (near_key, peak_ratio_key, density_sum_key, central_share_key)
        if name not in global_summary
    ]
    if missing:
        raise ValueError(
            f"{checkpoint_dir / SUMMARY_NAME} predates boundary-alignment output; "
            f"rerun the checkpoint analysis (missing {missing})"
        )

    layer_rows: list[Dict[str, object]] = []
    layer_near = []
    for layer in summary["layers"]:
        value = float(layer[near_key])
        layer_near.append(value)
        layer_rows.append(
            {
                "label": label,
                "checkpoint_step": step,
                "layer_name": layer["layer_name"],
                "block_index": block_index(layer["layer_name"]),
                "projection": projection_name(layer["layer_name"]),
                "w_bits_internal": layer["w_bits"],
                "zero_is_decision_boundary": layer["zero_is_decision_boundary"],
                "zero_is_bin_center": layer["zero_is_bin_center"],
                "fraction_in_zero_cell": layer["fraction_in_zero_cell"],
                "zero_to_nearest_boundary_qstep": layer[
                    "zero_to_nearest_boundary_qstep"
                ],
                "near_boundary_fraction": value,
                "boundary_density_sum_qstep": layer[density_sum_key],
                "peak_boundary_to_zero_density_ratio": layer[peak_ratio_key],
                "central_boundary_share": layer[central_share_key],
            }
        )

    global_row: Dict[str, object] = {
        "label": label,
        "checkpoint_step": step,
        "checkpoint": metadata["checkpoint"],
        "w_bits_internal": metadata["default_w_bits"],
        "weight_quantizer": metadata["weight_quantizer"],
        "threshold_qstep": threshold,
        "zero_is_decision_boundary": global_summary["zero_is_decision_boundary"],
        "zero_is_bin_center": global_summary["zero_is_bin_center"],
        "fraction_in_zero_cell": global_summary["fraction_in_zero_cell"],
        "zero_to_nearest_boundary_qstep": global_summary[
            "zero_to_nearest_boundary_qstep"
        ],
        "num_decision_boundaries": global_summary["num_decision_boundaries"],
        "near_boundary_fraction": global_summary[near_key],
        "boundary_density_sum_qstep": global_summary[density_sum_key],
        "peak_boundary_to_zero_density_ratio": global_summary[peak_ratio_key],
        "central_boundary_share": global_summary[central_share_key],
        "layer_near_boundary_mean": statistics.fmean(layer_near),
        "layer_near_boundary_std": statistics.pstdev(layer_near),
        "layer_near_boundary_cv": coefficient_of_variation(layer_near),
        "layer_near_boundary_min": min(layer_near),
        "layer_near_boundary_max": max(layer_near),
    }

    boundary_rows = []
    for row in read_csv(checkpoint_dir / BOUNDARY_NAME):
        if row["scope"] != "global":
            continue
        if not math.isclose(float(row["threshold_qstep"]), threshold):
            continue
        boundary_rows.append(
            {
                "label": label,
                "checkpoint_step": step,
                "w_bits_internal": int(row["w_bits"]),
                "boundary_index": int(row["boundary_index"]),
                "boundary_over_alpha": float(row["boundary_over_alpha"]),
                "boundary_over_qstep": float(row["boundary_over_qstep"]),
                "left_center_over_alpha": float(row["left_center_over_alpha"]),
                "right_center_over_alpha": float(row["right_center_over_alpha"]),
                "is_zero_boundary": row["is_zero_boundary"] == "True",
                "density_qstep": float(row["density_qstep"]),
                "boundary_to_zero_density_ratio": float(
                    row["boundary_to_zero_density_ratio"]
                ),
            }
        )
    return global_row, layer_rows, boundary_rows


def plot_metric_summary(path: Path, rows: list[Dict[str, object]]) -> None:
    import matplotlib.pyplot as plt

    metrics = (
        ("near_boundary_fraction", "Fraction close to any boundary"),
        ("peak_boundary_to_zero_density_ratio", "Peak boundary density / zero density"),
        ("fraction_in_zero_cell", "Fraction protected by zero cell"),
        ("layer_near_boundary_cv", "Layer CV of boundary exposure"),
    )
    labels = list(dict.fromkeys(str(row["label"]) for row in rows))
    figure, axes = plt.subplots(2, 2, figsize=(11, 8.0))
    axes = axes.reshape(-1)
    for axis, (metric, title) in zip(axes, metrics):
        for label in labels:
            selected = sorted(
                (row for row in rows if row["label"] == label),
                key=lambda row: int(row["checkpoint_step"]),
            )
            axis.plot(
                [int(row["checkpoint_step"]) for row in selected],
                [float(row[metric]) for row in selected],
                marker="o",
                label=label,
            )
        axis.set_title(title)
        axis.set_xlabel("checkpoint step")
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("fraction")
    axes[0].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_latent_profiles(
    output_dir: Path,
    inputs: list[tuple[str, Path]],
    global_rows: list[Dict[str, object]],
    boundary_rows: list[Dict[str, object]],
) -> None:
    import matplotlib.pyplot as plt

    result_dirs: Dict[tuple[str, int], Path] = {}
    for label, root in inputs:
        for checkpoint_dir in discover_checkpoints(root):
            result_dirs[(label, checkpoint_step(checkpoint_dir))] = checkpoint_dir
    labels = list(dict.fromkeys(label for label, _ in inputs))
    steps = sorted(set(int(row["checkpoint_step"]) for row in global_rows))
    for step in steps:
        available = [label for label in labels if (label, step) in result_dirs]
        if not available:
            continue
        columns = 2
        rows_count = math.ceil(len(available) / columns)
        figure, axes = plt.subplots(
            rows_count, columns, figsize=(12, 3.8 * rows_count), squeeze=False
        )
        for axis, label in zip(axes.flat, available):
            histogram_rows = [
                row
                for row in read_csv(result_dirs[(label, step)] / LATENT_NAME)
                if row["scope"] == "global"
            ]
            x = [
                0.5 * (float(row["bin_left"]) + float(row["bin_right"]))
                for row in histogram_rows
            ]
            y = [
                float(row["probability_within_plot_range"])
                / (float(row["bin_right"]) - float(row["bin_left"]))
                for row in histogram_rows
            ]
            axis.plot(x, y, linewidth=1.0, color="tab:blue")
            selected_boundaries = [
                row
                for row in boundary_rows
                if row["label"] == label and int(row["checkpoint_step"]) == step
            ]
            centers = sorted(
                {
                    float(row["left_center_over_alpha"])
                    for row in selected_boundaries
                }
                | {
                    float(row["right_center_over_alpha"])
                    for row in selected_boundaries
                }
            )
            for index, center in enumerate(centers):
                axis.axvline(
                    center,
                    color="red",
                    linestyle="--",
                    linewidth=0.65,
                    alpha=0.55,
                    label="code centers" if index == 0 else None,
                )
            for index, boundary in enumerate(selected_boundaries):
                axis.axvline(
                    float(boundary["boundary_over_alpha"]),
                    color="black",
                    linestyle=":",
                    linewidth=0.8,
                    alpha=0.75,
                    label="decision boundaries" if index == 0 else None,
                )
            metric = next(
                row
                for row in global_rows
                if row["label"] == label and int(row["checkpoint_step"]) == step
            )
            axis.set_title(
                f"{label}, step {step}\n"
                f"near-boundary={100*float(metric['near_boundary_fraction']):.2f}%"
            )
            axis.set_xlabel(r"latent coordinate $W/\alpha$")
            axis.set_ylabel("density")
            axis.legend(fontsize=7)
        for axis in axes.flat[len(available) :]:
            axis.axis("off")
        figure.tight_layout()
        figure.savefig(
            output_dir / f"latent_boundary_profiles_checkpoint-{step}.png", dpi=180
        )
        plt.close(figure)


def main() -> None:
    args = parse_args()
    inputs = [parse_input(value) for value in args.input]
    labels = [label for label, _ in inputs]
    if len(labels) != len(set(labels)):
        raise ValueError("Every --input label must be unique")
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    global_rows: list[Dict[str, object]] = []
    layer_rows: list[Dict[str, object]] = []
    boundary_rows: list[Dict[str, object]] = []
    for label, root in inputs:
        for checkpoint_dir in discover_checkpoints(root):
            global_row, checkpoint_layers, checkpoint_boundaries = load_one(
                label, checkpoint_dir, args.threshold
            )
            global_rows.append(global_row)
            layer_rows.extend(checkpoint_layers)
            boundary_rows.extend(checkpoint_boundaries)

    global_rows.sort(
        key=lambda row: (
            int(row["checkpoint_step"]),
            labels.index(str(row["label"])),
        )
    )
    layer_rows.sort(
        key=lambda row: (
            int(row["checkpoint_step"]),
            labels.index(str(row["label"])),
            str(row["layer_name"]),
        )
    )
    boundary_rows.sort(
        key=lambda row: (
            int(row["checkpoint_step"]),
            labels.index(str(row["label"])),
            int(row["boundary_index"]),
        )
    )
    write_csv(output_dir / "global_alignment_comparison.csv", global_rows)
    write_csv(output_dir / "layer_alignment_comparison.csv", layer_rows)
    write_csv(output_dir / "boundary_density_comparison.csv", boundary_rows)

    with (output_dir / "comparison_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "threshold_qstep": args.threshold,
                "inputs": {label: str(root) for label, root in inputs},
                "interpretation": {
                    "near_boundary_fraction": (
                        "Fraction of latent weights within threshold*qstep of any "
                        "actual code-change boundary"
                    ),
                    "peak_boundary_to_zero_density_ratio": (
                        "Maximum density at a decision boundary divided by latent "
                        "density at zero at the same qstep-scaled bandwidth"
                    ),
                    "layer_near_boundary_cv": (
                        "Unweighted coefficient of variation across quantized matrices"
                    ),
                    "fraction_in_zero_cell": (
                        "Fraction of latent weights whose reconstruction level is zero; "
                        "zero when the codebook has no zero level"
                    ),
                },
            },
            handle,
            indent=2,
        )

    if not args.no_plot:
        plot_metric_summary(output_dir / "alignment_metrics.png", global_rows)
        plot_latent_profiles(output_dir, inputs, global_rows, boundary_rows)
    print(f"Wrote comparison to {output_dir}")


if __name__ == "__main__":
    main()
