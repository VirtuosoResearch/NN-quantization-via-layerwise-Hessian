"""Collect weight-filtered SLQ Hessian endpoints across one experiment."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize lambda_min and lambda_max across checkpoints."
    )
    parser.add_argument("--experiment_name", required=True)
    parser.add_argument("--results_dir", required=True, type=Path)
    parser.add_argument("--checkpoint_steps", required=True)
    parser.add_argument("--weight_threshold", required=True, type=float)
    parser.add_argument("--num_probes", required=True, type=int)
    parser.add_argument("--num_lanczos", required=True, type=int)
    return parser.parse_args()


def write_extrema_plot(
    path: Path,
    experiment_name: str,
    rows: list[dict],
    weight_threshold: float,
    num_probes: int,
    num_lanczos: int,
) -> float:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = [row["checkpoint_step"] for row in rows]
    lambda_min = [row["lambda_min"] for row in rows]
    lambda_max = [row["lambda_max"] for row in rows]
    nonzero_magnitudes = sorted(
        abs(value)
        for value in (*lambda_min, *lambda_max)
        if value != 0.0
    )
    linthresh = max(
        nonzero_magnitudes[0] if nonzero_magnitudes else 1e-8,
        1e-8,
    )

    figure, axis = plt.subplots(figsize=(9, 5), dpi=160)
    axis.plot(
        steps,
        lambda_min,
        marker="o",
        markersize=3,
        linewidth=1.3,
        color="#b42318",
        label=r"$\lambda_{\min}$",
    )
    axis.plot(
        steps,
        lambda_max,
        marker="o",
        markersize=3,
        linewidth=1.3,
        color="#245c9a",
        label=r"$\lambda_{\max}$",
    )
    axis.axhline(0.0, color="black", linewidth=0.8, alpha=0.65)
    axis.set_yscale("symlog", linthresh=linthresh)
    axis.set_xlabel("Checkpoint step")
    axis.set_ylabel("Estimated Hessian eigenvalue")
    axis.set_title(
        f"{experiment_name}\n"
        f"SLQ Hessian extrema: {num_probes} probes × {num_lanczos} steps, "
        f"quadrature weight > {weight_threshold:g}"
    )
    axis.grid(True, which="both", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)
    return linthresh


def read_slq_quadrature(path: Path) -> tuple[list[float], list[float]]:
    nodes = []
    weights = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            nodes.append(float(row["estimated_eigenvalue"]))
            weights.append(float(row["weight"]))
    if not nodes:
        raise ValueError(f"No SLQ quadrature nodes in {path}")
    return nodes, weights


def weighted_spectral_quantile(
    nodes: list[float],
    weights: list[float],
    probability: float,
) -> float:
    """Return the inverse weighted empirical CDF at ``probability``."""
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"Quantile probability must be in [0, 1]: {probability}")
    if len(nodes) != len(weights):
        raise ValueError("SLQ nodes and weights must have the same length")
    if any(weight < -1e-12 for weight in weights):
        raise ValueError("SLQ quadrature weights must be non-negative")

    ordered = sorted(
        (node, max(weight, 0.0)) for node, weight in zip(nodes, weights)
    )
    total_weight = sum(weight for _, weight in ordered)
    if total_weight <= 0.0:
        raise ValueError("SLQ quadrature weight sum must be positive")
    target = probability * total_weight
    cumulative = 0.0
    for node, weight in ordered:
        cumulative += weight
        if cumulative >= target:
            return node
    return ordered[-1][0]


def write_quantile_plot(
    path: Path,
    experiment_name: str,
    rows: list[dict],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = [row["checkpoint_step"] for row in rows]
    negative_scale = [abs(row["spectral_q05"]) for row in rows]
    positive_scale = [abs(row["spectral_q95"]) for row in rows]
    interquantile_range = [row["spectral_q95_q05_range"] for row in rows]

    figure, axes = plt.subplots(3, 1, figsize=(9, 9), dpi=160, sharex=True)
    panels = (
        (axes[0], negative_scale, r"$|Q_{0.05}(\rho)|$", "#b42318"),
        (axes[1], positive_scale, r"$|Q_{0.95}(\rho)|$", "#245c9a"),
        (
            axes[2],
            interquantile_range,
            r"$Q_{0.95}(\rho)-Q_{0.05}(\rho)$",
            "#5b3a9e",
        ),
    )
    for axis, values, label, color in panels:
        axis.plot(
            steps,
            values,
            marker="o",
            markersize=3,
            linewidth=1.3,
            color=color,
            label=label,
        )
        if all(value > 0.0 for value in values):
            axis.set_yscale("log")
        axis.set_ylabel(label)
        axis.grid(True, which="both", alpha=0.25)
        axis.legend()
    axes[2].set_xlabel("Checkpoint step")
    figure.suptitle(
        f"{experiment_name}\nWeighted SLQ Hessian spectral quantiles"
    )
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    steps = sorted(
        {int(value) for value in args.checkpoint_steps.split() if value.strip()}
    )
    if not steps:
        raise ValueError("checkpoint_steps must contain at least one step")

    rows = []
    for step in steps:
        result_path = (
            args.results_dir
            / f"checkpoint-{step}"
            / "surrogate_hessian_slq.json"
        )
        if not result_path.is_file():
            raise FileNotFoundError(result_path)
        with result_path.open(encoding="utf-8") as handle:
            result = json.load(handle)

        if int(result["num_probes"]) != args.num_probes:
            raise ValueError(
                f"Unexpected num_probes in {result_path}: {result['num_probes']}"
            )
        if int(result["num_lanczos"]) != args.num_lanczos:
            raise ValueError(
                f"Unexpected num_lanczos in {result_path}: {result['num_lanczos']}"
            )
        spectrum = result["spectrum"]
        actual_threshold = float(spectrum["eigenvalue_weight_threshold"])
        if not math.isclose(
            actual_threshold,
            args.weight_threshold,
            rel_tol=0.0,
            abs_tol=max(1e-30, abs(args.weight_threshold) * 1e-12),
        ):
            raise ValueError(
                f"Unexpected eigenvalue weight threshold in {result_path}: "
                f"{actual_threshold}"
            )

        nodes_csv = Path(result.get("artifacts", {}).get("nodes_csv", ""))
        if not nodes_csv.is_file():
            nodes_csv = result_path.parent / "surrogate_hessian_slq_nodes.csv"
        if not nodes_csv.is_file():
            raise FileNotFoundError(nodes_csv)
        nodes, weights = read_slq_quadrature(nodes_csv)
        spectral_q05 = weighted_spectral_quantile(nodes, weights, 0.05)
        spectral_q50 = weighted_spectral_quantile(nodes, weights, 0.50)
        spectral_q95 = weighted_spectral_quantile(nodes, weights, 0.95)

        rows.append(
            {
                "checkpoint_step": step,
                "lambda_min": float(
                    spectrum["weight_filtered_minimum_eigenvalue"]
                ),
                "lambda_max": float(
                    spectrum["weight_filtered_maximum_eigenvalue"]
                ),
                "quadrature_weight_threshold": actual_threshold,
                "num_nodes_above_weight_threshold": int(
                    spectrum["num_nodes_above_weight_threshold"]
                ),
                "spectral_mass_above_weight_threshold": float(
                    spectrum["spectral_mass_above_weight_threshold"]
                ),
                "unfiltered_lambda_min": float(
                    spectrum["estimated_minimum_eigenvalue"]
                ),
                "unfiltered_lambda_max": float(
                    spectrum["estimated_maximum_eigenvalue"]
                ),
                "spectral_q05": spectral_q05,
                "spectral_q50": spectral_q50,
                "spectral_q95": spectral_q95,
                "spectral_q95_q05_range": spectral_q95 - spectral_q05,
                "mean_loss": float(result["mean_loss"]),
                "result_json": str(result_path.resolve()),
            }
        )

    args.results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.results_dir / "hessian_extrema.csv"
    json_path = args.results_dir / "hessian_extrema.json"
    plot_path = args.results_dir / "hessian_extrema.png"
    quantile_plot_path = args.results_dir / "hessian_spectral_quantiles.png"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot_linthresh = write_extrema_plot(
        plot_path,
        args.experiment_name,
        rows,
        args.weight_threshold,
        args.num_probes,
        args.num_lanczos,
    )
    write_quantile_plot(quantile_plot_path, args.experiment_name, rows)
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "experiment_name": args.experiment_name,
                "quadrature_weight_filter": f"weight > {args.weight_threshold}",
                "quadrature_weight_threshold": args.weight_threshold,
                "num_probes": args.num_probes,
                "num_lanczos": args.num_lanczos,
                "checkpoint_steps": steps,
                "checkpoints": rows,
                "spectral_quantiles": {
                    "probabilities": [0.05, 0.5, 0.95],
                    "definition": "inverse normalized weighted empirical CDF",
                    "weight_scope": "all non-negative SLQ quadrature weights",
                    "q95_q05_range": "Q_0.95(rho) - Q_0.05(rho)",
                },
                "plot": {
                    "path": str(plot_path.resolve()),
                    "extrema_path": str(plot_path.resolve()),
                    "extrema_y_scale": "symlog",
                    "extrema_symlog_linthresh": plot_linthresh,
                    "spectral_quantiles_path": str(quantile_plot_path.resolve()),
                },
            },
            handle,
            indent=2,
        )
        handle.write("\n")

    print(f"Wrote {csv_path}")
    print(f"Wrote {json_path}")
    print(f"Wrote {plot_path}")
    print(f"Wrote {quantile_plot_path}")


if __name__ == "__main__":
    main()
