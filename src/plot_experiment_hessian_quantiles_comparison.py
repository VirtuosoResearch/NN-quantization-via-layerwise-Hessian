"""Plot weighted Hessian spectral quantiles for multiple experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare weighted Hessian spectral quantiles across experiments."
    )
    parser.add_argument("--results_root", required=True, type=Path)
    parser.add_argument("--experiment_names", required=True)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    experiment_names = args.experiment_names.split()
    if not experiment_names:
        raise ValueError("experiment_names must contain at least one experiment")

    series = []
    for experiment_name in experiment_names:
        summary_path = args.results_root / experiment_name / "hessian_extrema.json"
        if not summary_path.is_file():
            raise FileNotFoundError(summary_path)
        with summary_path.open(encoding="utf-8") as handle:
            summary = json.load(handle)
        rows = [
            row for row in summary["checkpoints"] if int(row["checkpoint_step"]) > 0
        ]
        if not rows:
            raise ValueError(f"No nonzero checkpoints in {summary_path}")
        required = {
            "spectral_q05",
            "spectral_q95",
            "spectral_q95_q05_range",
        }
        missing = required.difference(rows[0])
        if missing:
            raise ValueError(
                f"Summary has no spectral quantiles ({sorted(missing)}): "
                f"rerun the interactive plotting script first"
            )
        series.append((experiment_name, rows))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(3, 1, figsize=(10, 10), dpi=160, sharex=True)
    all_panel_values = [[], [], []]
    for experiment_name, rows in series:
        steps = [int(row["checkpoint_step"]) for row in rows]
        values_by_panel = (
            [abs(float(row["spectral_q05"])) for row in rows],
            [abs(float(row["spectral_q95"])) for row in rows],
            [float(row["spectral_q95_q05_range"]) for row in rows],
        )
        label = experiment_name.removeprefix("large-llama-3-1b-")
        for panel_index, values in enumerate(values_by_panel):
            axes[panel_index].plot(
                steps,
                values,
                marker="o",
                markersize=2.5,
                linewidth=1.2,
                label=label,
            )
            all_panel_values[panel_index].extend(values)

    y_labels = (
        r"Negative-side scale $|Q_{0.05}(\rho)|$",
        r"Positive-side scale $|Q_{0.95}(\rho)|$",
        r"90% interquantile range $Q_{0.95}(\rho)-Q_{0.05}(\rho)$",
    )
    for axis, values, label in zip(axes, all_panel_values, y_labels):
        if values and all(value > 0.0 for value in values):
            axis.set_yscale("log")
        axis.set_ylabel(label)
        axis.grid(True, which="both", alpha=0.25)
        axis.legend()
    axes[2].set_xlabel("Checkpoint step")
    figure.suptitle("Weighted SLQ Hessian spectral quantiles")
    figure.tight_layout()

    output_path = args.output or (
        args.results_root / "hessian_spectral_quantiles_comparison.png"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path)
    plt.close(figure)
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
