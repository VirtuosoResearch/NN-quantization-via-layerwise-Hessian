"""Relate quantization-boundary heterogeneity to surrogate-Hessian curvature.

This script only post-processes existing JSON artifacts.  It joins

* ``results/quantization_bin_distribution/<experiment>/checkpoint-*/`` and
* ``results/surrogate_hessian_slq/<experiment>/checkpoint-*/``

and optionally consumes principal-block Hessian runs below
``results/surrogate_hessian_slq_layerwise``.  No checkpoint or model is loaded.

The global table tests a coarse bit/checkpoint-level association.  Principal-
block runs are needed for the stronger within-model claim that blocks with
different boundary occupancy also have different negative curvature.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Optional

import numpy as np


BOUNDARY_METRICS = {
    "boundary_distance_mean": "boundary_distance_mean_qstep",
    "boundary_fraction_0p01": "fraction_boundary_within_0p01_qstep",
    "boundary_fraction_0p05": "fraction_boundary_within_0p05_qstep",
    "boundary_fraction_0p1": "fraction_boundary_within_0p1_qstep",
    "center_distance_mean": "absolute_center_distance_mean_qstep",
    "center_fraction_0p01": "fraction_center_within_0p01_qstep",
    "center_fraction_0p05": "fraction_center_within_0p05_qstep",
    "center_fraction_0p1": "fraction_center_within_0p1_qstep",
}

GLOBAL_X_METRICS = (
    "boundary_fraction_0p01_layer_std",
    "boundary_fraction_0p01_layer_cv",
    "boundary_fraction_0p05_layer_std",
    "boundary_fraction_0p05_layer_cv",
    "boundary_fraction_0p1_layer_std",
    "boundary_fraction_0p1_layer_cv",
    "boundary_distance_mean_layer_std",
    "boundary_distance_mean_layer_cv",
)

SCOPE_X_METRICS = (
    "boundary_fraction_0p01_layer_mean",
    "boundary_fraction_0p05_layer_mean",
    "boundary_fraction_0p1_layer_mean",
    "boundary_fraction_0p05_layer_std",
    "boundary_distance_mean_layer_mean",
)

CURVATURE_Y_METRICS = (
    "edge_asymmetry",
    "negative_edge_fraction_of_radius",
    "curvature_moment_asymmetry",
    "negative_curvature_fraction",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Join quantization-boundary summaries with global and principal-block "
            "surrogate-Hessian spectra."
        )
    )
    parser.add_argument(
        "--quantization_root",
        type=Path,
        default=Path("results/quantization_bin_distribution"),
    )
    parser.add_argument(
        "--hessian_root",
        type=Path,
        default=Path("results/surrogate_hessian_slq"),
    )
    parser.add_argument(
        "--layerwise_hessian_root",
        type=Path,
        default=Path("results/surrogate_hessian_slq_layerwise"),
        help="Optional root containing block-*/projection-* Hessian result dirs.",
    )
    parser.add_argument(
        "--experiment_regex",
        default=r"large-llama-3-1b-ste-w[124]a16$",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("results/quantization_hessian_relation"),
    )
    parser.add_argument(
        "--strict_pairs",
        action="store_true",
        help="Fail instead of skipping a quantization result without global Hessian JSON.",
    )
    parser.add_argument("--no_plot", action="store_true")
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def checkpoint_step(name: str) -> int:
    match = re.fullmatch(r"checkpoint-(\d+)", name)
    if match is None:
        raise ValueError(f"Expected checkpoint-<step>, got {name!r}")
    return int(match.group(1))


def discover_quantization_results(
    root: Path, experiment_pattern: re.Pattern[str]
) -> dict[tuple[str, int], tuple[Path, dict]]:
    results = {}
    if not root.is_dir():
        raise FileNotFoundError(root)
    for path in sorted(root.glob("*/checkpoint-*/quantization_bin_distribution.json")):
        experiment = path.parent.parent.name
        if experiment_pattern.search(experiment) is None:
            continue
        key = (experiment, checkpoint_step(path.parent.name))
        if key in results:
            raise ValueError(f"Duplicate quantization result for {key}: {path}")
        results[key] = (path, load_json(path))
    if not results:
        raise ValueError(f"No matching quantization results below {root}")
    return results


def infer_w_bits(quantization: dict) -> str | int:
    metadata = quantization["metadata"]
    bits = metadata.get("bits_present", [])
    if len(bits) == 1:
        return int(bits[0])
    default = metadata.get("default_w_bits")
    return int(default) if default is not None else ",".join(map(str, bits))


def population_stats(values: Iterable[float], prefix: str) -> dict[str, float]:
    array = np.asarray(list(values), dtype=np.float64)
    array = array[np.isfinite(array)]
    if not array.size:
        return {
            f"{prefix}_mean": math.nan,
            f"{prefix}_std": math.nan,
            f"{prefix}_cv": math.nan,
            f"{prefix}_min": math.nan,
            f"{prefix}_max": math.nan,
        }
    mean = float(array.mean())
    std = float(array.std(ddof=0))
    return {
        f"{prefix}_mean": mean,
        f"{prefix}_std": std,
        f"{prefix}_cv": std / abs(mean) if mean != 0 else math.inf,
        f"{prefix}_min": float(array.min()),
        f"{prefix}_max": float(array.max()),
    }


def summarize_boundary_layers(layers: list[dict]) -> dict[str, float | int]:
    if not layers:
        raise ValueError("Cannot summarize an empty layer collection")
    result: dict[str, float | int] = {"num_layers": len(layers)}
    for output_name, source_name in BOUNDARY_METRICS.items():
        result.update(
            population_stats(
                (float(layer[source_name]) for layer in layers),
                f"{output_name}_layer",
            )
        )
    return result


def layer_identity(layer_name: str) -> tuple[Optional[int], str]:
    match = re.search(r"(?:^|\.)layers\.(\d+)\.", layer_name)
    block = int(match.group(1)) if match else None
    projection = layer_name.rsplit(".", maxsplit=1)[-1]
    return block, projection


def spectrum_metrics(spectrum: dict) -> dict[str, float]:
    """Return comparable edge and integrated-curvature quantities.

    New analysis JSONs store these quantities directly.  The algebraic
    fallback keeps all previously generated SLQ results usable:

      M+ = (E|lambda| + E lambda) / 2
      M- = (E|lambda| - E lambda) / 2.
    """
    minimum = float(spectrum["estimated_minimum_eigenvalue"])
    maximum = float(spectrum["estimated_maximum_eigenvalue"])
    positive_edge = max(maximum, 0.0)
    negative_edge = max(-minimum, 0.0)
    edge_total = positive_edge + negative_edge

    mean = float(spectrum["mean_eigenvalue"])
    mean_abs = float(spectrum["mean_absolute_eigenvalue"])
    positive_moment = float(
        spectrum.get("positive_curvature_moment", (mean_abs + mean) / 2)
    )
    negative_moment = float(
        spectrum.get("negative_curvature_moment_abs", (mean_abs - mean) / 2)
    )
    moment_total = positive_moment + negative_moment
    radius = max(positive_edge, negative_edge)
    return {
        "estimated_minimum_eigenvalue": minimum,
        "estimated_maximum_eigenvalue": maximum,
        "estimated_spectral_radius": radius,
        "positive_edge_magnitude": positive_edge,
        "negative_edge_magnitude_abs": negative_edge,
        "positive_to_negative_edge_ratio": (
            positive_edge / negative_edge if negative_edge > 0 else math.inf
        ),
        "edge_asymmetry": (
            (positive_edge - negative_edge) / edge_total if edge_total > 0 else 0.0
        ),
        "negative_edge_fraction_of_radius": (
            negative_edge / radius if radius > 0 else 0.0
        ),
        "mean_eigenvalue": mean,
        "mean_absolute_eigenvalue": mean_abs,
        "positive_curvature_moment": positive_moment,
        "negative_curvature_moment_abs": negative_moment,
        "positive_to_negative_curvature_moment_ratio": (
            positive_moment / negative_moment if negative_moment > 0 else math.inf
        ),
        "curvature_moment_asymmetry": (
            (positive_moment - negative_moment) / moment_total
            if moment_total > 0
            else 0.0
        ),
        "negative_curvature_fraction": (
            negative_moment / moment_total if moment_total > 0 else 0.0
        ),
        "negative_spectral_mass": float(spectrum["negative_spectral_mass"]),
        "near_zero_spectral_mass": float(spectrum["near_zero_spectral_mass"]),
        "positive_spectral_mass": float(spectrum["positive_spectral_mass"]),
        "trace_estimate": float(spectrum["trace_estimate"]),
        "hessian_frobenius_norm_estimate": float(
            spectrum["hessian_frobenius_norm_estimate"]
        ),
    }


def gradient_metrics(hessian: dict) -> dict[str, float]:
    control = hessian.get("gradient_control")
    if not control:
        return {
            "mean_batch_gradient_l2": math.nan,
            "mean_batch_gradient_rms": math.nan,
            "mean_batch_gradient_max_abs": math.nan,
        }
    return {
        key: float(control[key])
        for key in (
            "mean_batch_gradient_l2",
            "mean_batch_gradient_rms",
            "mean_batch_gradient_max_abs",
        )
    }


def projection_rows(
    experiment: str,
    step: int,
    w_bits: str | int,
    layers: list[dict],
) -> list[dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for layer in layers:
        _, projection = layer_identity(layer["layer_name"])
        groups[projection].append(layer)
    rows = []
    for projection, selected in sorted(groups.items()):
        rows.append(
            {
                "experiment": experiment,
                "checkpoint_step": step,
                "w_bits": w_bits,
                "projection": projection,
                **summarize_boundary_layers(selected),
            }
        )
    return rows


def flat_layer_rows(
    experiment: str,
    step: int,
    w_bits: str | int,
    layers: list[dict],
) -> list[dict]:
    rows = []
    for layer in layers:
        block, projection = layer_identity(layer["layer_name"])
        row = {
            "experiment": experiment,
            "checkpoint_step": step,
            "w_bits": w_bits,
            "block_index": block,
            "projection": projection,
            "layer_name": layer["layer_name"],
            "numel": layer["numel"],
        }
        for output_name, source_name in BOUNDARY_METRICS.items():
            row[output_name] = float(layer[source_name])
        rows.append(row)
    return rows


def rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2.0
        start = end
    return ranks


def paired_correlation(rows: list[dict], x_name: str, y_name: str) -> dict:
    pairs = []
    for row in rows:
        try:
            x_value = float(row[x_name])
            y_value = float(row[y_name])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(x_value) and math.isfinite(y_value):
            pairs.append((x_value, y_value))
    if len(pairs) < 3:
        return {"n": len(pairs), "pearson_r": math.nan, "spearman_r": math.nan}
    values = np.asarray(pairs, dtype=np.float64)
    x_values, y_values = values[:, 0], values[:, 1]
    if np.std(x_values) == 0 or np.std(y_values) == 0:
        return {"n": len(pairs), "pearson_r": math.nan, "spearman_r": math.nan}
    pearson = float(np.corrcoef(x_values, y_values)[0, 1])
    spearman = float(np.corrcoef(rankdata(x_values), rankdata(y_values))[0, 1])
    return {"n": len(pairs), "pearson_r": pearson, "spearman_r": spearman}


def correlation_table(
    rows: list[dict],
    x_metrics: Iterable[str],
    groupings: list[tuple[str, tuple[str, ...]]],
) -> list[dict]:
    output = []
    for group_name, fields in groupings:
        grouped: dict[tuple[object, ...], list[dict]] = defaultdict(list)
        for row in rows:
            grouped[tuple(row[field] for field in fields)].append(row)
        for key, selected in sorted(grouped.items(), key=lambda item: str(item[0])):
            group_values = {field: value for field, value in zip(fields, key)}
            for x_name in x_metrics:
                for y_name in CURVATURE_Y_METRICS:
                    output.append(
                        {
                            "grouping": group_name,
                            **group_values,
                            "x_metric": x_name,
                            "y_metric": y_name,
                            **paired_correlation(selected, x_name, y_name),
                        }
                    )
    return output


def write_csv(path: Path, rows: list[dict]) -> Optional[Path]:
    if not rows:
        return None
    fieldnames = []
    seen = set()
    for row in rows:
        for field in row:
            if field not in seen:
                fieldnames.append(field)
                seen.add(field)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def build_global_tables(
    quantization_results: dict[tuple[str, int], tuple[Path, dict]],
    hessian_root: Path,
    strict_pairs: bool,
) -> tuple[list[dict], list[dict], list[dict], list[str]]:
    summary_rows = []
    projections = []
    layers_flat = []
    warnings = []
    for (experiment, step), (quant_path, quantization) in sorted(
        quantization_results.items()
    ):
        hessian_path = (
            hessian_root
            / experiment
            / f"checkpoint-{step}"
            / "surrogate_hessian_slq.json"
        )
        if not hessian_path.is_file():
            message = f"Missing global Hessian pair for {quant_path}: {hessian_path}"
            if strict_pairs:
                raise FileNotFoundError(message)
            warnings.append(message)
            continue
        hessian = load_json(hessian_path)
        layers = quantization["layers"]
        w_bits = infer_w_bits(quantization)
        summary_rows.append(
            {
                "experiment": experiment,
                "checkpoint_step": step,
                "w_bits": w_bits,
                "quantization_json": str(quant_path.resolve()),
                "hessian_json": str(hessian_path.resolve()),
                "mean_loss": float(hessian["mean_loss"]),
                "selected_parameter_numel": int(hessian["selected_parameter_numel"]),
                **summarize_boundary_layers(layers),
                **spectrum_metrics(hessian["spectrum"]),
                **gradient_metrics(hessian),
            }
        )
        projections.extend(projection_rows(experiment, step, w_bits, layers))
        layers_flat.extend(flat_layer_rows(experiment, step, w_bits, layers))
    if not summary_rows:
        raise ValueError("No paired quantization/global-Hessian results were found")
    return summary_rows, projections, layers_flat, warnings


def identify_scope(selected_names: list[str], directory_name: str) -> tuple[str, str]:
    blocks = {layer_identity(name)[0] for name in selected_names}
    projections = {layer_identity(name)[1] for name in selected_names}
    if len(blocks) == 1 and None not in blocks:
        block = next(iter(blocks))
        return "block", f"block-{block:02d}"
    if len(projections) == 1:
        return "projection", f"projection-{next(iter(projections))}"
    return "custom", directory_name


def build_scope_tables(
    root: Path,
    quantization_results: dict[tuple[str, int], tuple[Path, dict]],
    experiment_pattern: re.Pattern[str],
) -> tuple[list[dict], list[str]]:
    if not root.is_dir():
        return [], [f"No layerwise Hessian root yet: {root}"]
    rows = []
    warnings = []
    pattern = "*/checkpoint-*/*/surrogate_hessian_slq.json"
    for path in sorted(root.glob(pattern)):
        experiment = path.parents[2].name
        if experiment_pattern.search(experiment) is None:
            continue
        step = checkpoint_step(path.parents[1].name)
        key = (experiment, step)
        if key not in quantization_results:
            warnings.append(f"No quantization result matching scope Hessian {path}")
            continue
        hessian = load_json(path)
        quantization = quantization_results[key][1]
        layers_by_name = {
            layer["layer_name"]: layer for layer in quantization["layers"]
        }
        selected_names = list(hessian["selected_layer_names"])
        missing = sorted(set(selected_names) - set(layers_by_name))
        if missing:
            warnings.append(
                f"Scope {path} has {len(missing)} names absent from boundary JSON"
            )
            continue
        selected_layers = [layers_by_name[name] for name in selected_names]
        scope_type, scope_name = identify_scope(selected_names, path.parent.name)
        all_blocks = {
            layer_identity(name)[0]
            for name in layers_by_name
            if layer_identity(name)[0] is not None
        }
        all_projections = {layer_identity(name)[1] for name in layers_by_name}
        expected_scope_count = {
            "block": len(all_blocks),
            "projection": len(all_projections),
        }.get(scope_type, 0)
        rows.append(
            {
                "experiment": experiment,
                "checkpoint_step": step,
                "w_bits": infer_w_bits(quantization),
                "scope_type": scope_type,
                "scope_name": scope_name,
                "expected_scope_count": expected_scope_count,
                "scope_hessian_json": str(path.resolve()),
                "mean_loss": float(hessian["mean_loss"]),
                "selected_parameter_numel": int(hessian["selected_parameter_numel"]),
                **summarize_boundary_layers(selected_layers),
                **spectrum_metrics(hessian["spectrum"]),
                **gradient_metrics(hessian),
            }
        )
    return rows, warnings


def build_coupling_table(
    global_rows: list[dict], scope_rows: list[dict]
) -> list[dict]:
    """Compare full-Hessian edges with the block-diagonal edge envelope.

    For a complete disjoint partition, the spectrum of the block-diagonal
    approximation spans from the smallest principal-block lambda_min to the
    largest principal-block lambda_max.  Extra full-Hessian edge magnitude is
    therefore a direct diagnostic for off-diagonal cross-scope coupling.
    """
    globals_by_key = {
        (row["experiment"], row["checkpoint_step"]): row for row in global_rows
    }
    groups: dict[tuple[str, int, str], list[dict]] = defaultdict(list)
    for row in scope_rows:
        groups[
            (row["experiment"], row["checkpoint_step"], row["scope_type"])
        ].append(row)

    output = []
    for (experiment, step, scope_type), selected in sorted(groups.items()):
        global_row = globals_by_key.get((experiment, step))
        if global_row is None:
            continue
        expected_counts = {int(row["expected_scope_count"]) for row in selected}
        expected_count = next(iter(expected_counts)) if len(expected_counts) == 1 else 0
        distinct_scopes = {row["scope_name"] for row in selected}
        complete = expected_count > 0 and len(distinct_scopes) == expected_count
        block_diagonal_min = min(
            float(row["estimated_minimum_eigenvalue"]) for row in selected
        )
        block_diagonal_max = max(
            float(row["estimated_maximum_eigenvalue"]) for row in selected
        )
        global_min = float(global_row["estimated_minimum_eigenvalue"])
        global_max = float(global_row["estimated_maximum_eigenvalue"])
        global_radius = max(abs(global_min), abs(global_max))
        negative_excess = block_diagonal_min - global_min
        positive_excess = global_max - block_diagonal_max
        output.append(
            {
                "experiment": experiment,
                "checkpoint_step": step,
                "w_bits": global_row["w_bits"],
                "scope_type": scope_type,
                "num_scopes_found": len(distinct_scopes),
                "expected_scope_count": expected_count,
                "complete_partition": complete,
                "global_lambda_min": global_min,
                "block_diagonal_lambda_min": block_diagonal_min,
                "negative_edge_coupling_excess": negative_excess,
                "negative_edge_coupling_excess_over_global_radius": (
                    negative_excess / global_radius if global_radius > 0 else 0.0
                ),
                "global_lambda_max": global_max,
                "block_diagonal_lambda_max": block_diagonal_max,
                "positive_edge_coupling_excess": positive_excess,
                "positive_edge_coupling_excess_over_global_radius": (
                    positive_excess / global_radius if global_radius > 0 else 0.0
                ),
            }
        )
    return output


def plot_global_summary(path: Path, rows: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    colors = {1: "#2166ac", 2: "#7b3294", 4: "#b2182b"}
    markers = {1: "o", 2: "s", 4: "^"}
    by_bit: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        if isinstance(row["w_bits"], int):
            by_bit[int(row["w_bits"])].append(row)

    for bit, selected in sorted(by_bit.items()):
        selected = sorted(selected, key=lambda row: row["checkpoint_step"])
        steps = [row["checkpoint_step"] for row in selected]
        color = colors.get(bit)
        marker = markers.get(bit, "o")
        axes[0, 0].plot(
            steps,
            [row["positive_to_negative_edge_ratio"] for row in selected],
            marker=marker,
            color=color,
            label=f"W{bit}",
        )
        axes[0, 1].plot(
            steps,
            [row["positive_to_negative_curvature_moment_ratio"] for row in selected],
            marker=marker,
            color=color,
            label=f"W{bit}",
        )
        axes[1, 0].plot(
            steps,
            [row["boundary_fraction_0p05_layer_cv"] for row in selected],
            marker=marker,
            color=color,
            label=f"W{bit}",
        )
        for row in selected:
            x_value = row["boundary_fraction_0p05_layer_cv"]
            y_value = row["edge_asymmetry"]
            axes[1, 1].scatter(x_value, y_value, color=color, marker=marker, s=55)
            axes[1, 1].annotate(
                f"W{bit}/{row['checkpoint_step']}",
                (x_value, y_value),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=7,
            )

    axes[0, 0].axhline(1.0, color="black", linewidth=0.8, linestyle="--")
    axes[0, 0].set_title("Spectral-edge ratio")
    axes[0, 0].set_ylabel(r"$\lambda_{max}/|\lambda_{min}|$")
    axes[0, 1].axhline(1.0, color="black", linewidth=0.8, linestyle="--")
    axes[0, 1].set_title("Integrated positive/negative curvature")
    axes[0, 1].set_ylabel(r"$M_+/M_-$")
    axes[1, 0].set_title("Across-layer boundary heterogeneity")
    axes[1, 0].set_ylabel("CV of fraction within 0.05 qstep")
    axes[1, 1].axhline(0.0, color="black", linewidth=0.8, linestyle="--")
    axes[1, 1].set_title("Boundary heterogeneity vs edge asymmetry")
    axes[1, 1].set_xlabel("Boundary-fraction CV")
    axes[1, 1].set_ylabel("Edge asymmetry")
    for axis in axes.flat[:3]:
        axis.set_xlabel("Checkpoint step")
        axis.legend()
    for axis in axes.flat:
        axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_scope_summary(path: Path, rows: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    colors = {1: "#2166ac", 2: "#7b3294", 4: "#b2182b"}
    for row in rows:
        bit = row["w_bits"]
        color = colors.get(bit, "#555555")
        axes[0].scatter(
            row["boundary_fraction_0p05_layer_mean"],
            row["edge_asymmetry"],
            color=color,
            alpha=0.75,
        )
        axes[1].scatter(
            row["boundary_fraction_0p05_layer_mean"],
            row["negative_curvature_fraction"],
            color=color,
            alpha=0.75,
        )
    axes[0].set_ylabel("Edge asymmetry")
    axes[1].set_ylabel("Negative integrated-curvature fraction")
    for axis in axes:
        axis.set_xlabel("Mean fraction within 0.05 qstep")
        axis.grid(alpha=0.25)
    figure.suptitle("Principal Hessian scopes: boundary occupancy and curvature")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    experiment_pattern = re.compile(args.experiment_regex)
    quantization_root = args.quantization_root.expanduser().resolve()
    hessian_root = args.hessian_root.expanduser().resolve()
    layerwise_root = args.layerwise_hessian_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    quantization_results = discover_quantization_results(
        quantization_root, experiment_pattern
    )
    global_rows, projection_table, layer_table, warnings = build_global_tables(
        quantization_results, hessian_root, args.strict_pairs
    )
    global_correlations = correlation_table(
        global_rows,
        GLOBAL_X_METRICS,
        [
            ("all", ()),
            ("within_checkpoint_across_bits", ("checkpoint_step",)),
            ("within_bit_across_checkpoints", ("w_bits",)),
        ],
    )

    scope_rows, scope_warnings = build_scope_tables(
        layerwise_root, quantization_results, experiment_pattern
    )
    warnings.extend(scope_warnings)
    scope_correlations = correlation_table(
        scope_rows,
        SCOPE_X_METRICS,
        [
            ("all_scopes", ()),
            (
                "within_model_checkpoint",
                ("experiment", "checkpoint_step", "scope_type"),
            ),
        ],
    )
    coupling_rows = build_coupling_table(global_rows, scope_rows)

    artifacts = {
        "global_summary_csv": write_csv(
            output_dir / "global_boundary_hessian_summary.csv", global_rows
        ),
        "global_correlations_csv": write_csv(
            output_dir / "global_boundary_hessian_correlations.csv",
            global_correlations,
        ),
        "projection_boundary_csv": write_csv(
            output_dir / "projection_boundary_summary.csv", projection_table
        ),
        "layer_boundary_csv": write_csv(
            output_dir / "layer_boundary_metrics.csv", layer_table
        ),
        "scope_summary_csv": write_csv(
            output_dir / "scope_boundary_hessian_summary.csv", scope_rows
        ),
        "scope_correlations_csv": write_csv(
            output_dir / "scope_boundary_hessian_correlations.csv",
            scope_correlations,
        ),
        "coupling_summary_csv": write_csv(
            output_dir / "cross_scope_coupling_summary.csv", coupling_rows
        ),
    }
    if not args.no_plot:
        global_plot = output_dir / "global_boundary_hessian_relation.png"
        plot_global_summary(global_plot, global_rows)
        artifacts["global_plot_png"] = global_plot
        if scope_rows:
            scope_plot = output_dir / "scope_boundary_hessian_relation.png"
            plot_scope_summary(scope_plot, scope_rows)
            artifacts["scope_plot_png"] = scope_plot

    result = {
        "analysis_version": 1,
        "definitions": {
            "edge_asymmetry": (
                "(lambda_max - abs(lambda_min)) / "
                "(lambda_max + abs(lambda_min))"
            ),
            "positive_curvature_moment": "sum_j normalized_SLQ_weight_j * max(lambda_j, 0)",
            "negative_curvature_moment_abs": "sum_j normalized_SLQ_weight_j * max(-lambda_j, 0)",
            "curvature_moment_asymmetry": "(M_positive - M_negative) / (M_positive + M_negative)",
            "layer_cv": "population standard deviation across layers divided by absolute layer mean",
            "scope_hessian": (
                "principal Hessian block for the selected latent-weight tensors; "
                "it excludes off-diagonal coupling to unselected tensors"
            ),
            "negative_edge_coupling_excess": (
                "min_scope(lambda_min) - global(lambda_min); interpret only when "
                "complete_partition is true"
            ),
            "positive_edge_coupling_excess": (
                "global(lambda_max) - max_scope(lambda_max); interpret only when "
                "complete_partition is true"
            ),
        },
        "interpretation": {
            "global_rows": len(global_rows),
            "scope_rows": len(scope_rows),
            "warning": (
                "Global correlations have very small n and are descriptive. "
                "Within-model scope correlations test layer association more directly, "
                "but comparison with the global Hessian is still needed to isolate "
                "off-diagonal cross-layer coupling."
            ),
        },
        "inputs": {
            "quantization_root": str(quantization_root),
            "hessian_root": str(hessian_root),
            "layerwise_hessian_root": str(layerwise_root),
            "experiment_regex": args.experiment_regex,
        },
        "warnings": warnings,
        "artifacts": {
            name: None if path is None else str(path.resolve())
            for name, path in artifacts.items()
        },
    }
    json_path = output_dir / "quantization_hessian_relation.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")

    for warning in warnings:
        print(f"WARNING: {warning}")
    print(json.dumps(result["interpretation"], indent=2))
    print(f"Wrote {json_path}")


if __name__ == "__main__":
    main()
