"""Compare static boundary-distance distributions from multiple checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict


RESULT_NAME = "boundary_distance_distribution.json"


def parse_input(value: str) -> tuple[str, Path]:
    try:
        label, path_text = value.split("=", 1)
    except ValueError as error:
        raise argparse.ArgumentTypeError("--input must be LABEL=PATH") from error
    path = Path(path_text).expanduser().resolve()
    if path.is_dir():
        path = path / RESULT_NAME
    if not label or not path.is_file():
        raise argparse.ArgumentTypeError(f"Invalid input {value!r}")
    return label, path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", type=parse_input, required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--no_plot", action="store_true")
    return parser.parse_args()


def checkpoint_step(path: str) -> int | None:
    match = re.search(r"checkpoint-(\d+)", path)
    return int(match.group(1)) if match else None


def write_csv(path: Path, rows: list[Dict[str, object]]) -> None:
    if not rows:
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_comparison(path: Path, rows: list[Dict[str, object]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = list(dict.fromkeys(str(row["label"]) for row in rows))
    bin_labels = list(dict.fromkeys(str(row["bin"]) for row in rows))
    figure, axes = plt.subplots(1, 2, figsize=(17, 5.2), sharex=True)
    for axis, metric, title in (
        (axes[0], "coordinate_fraction", "Boundary-distance distribution"),
        (axes[1], "cumulative_coordinate_fraction", "Boundary-distance CDF"),
    ):
        for label in labels:
            selected = sorted(
                (row for row in rows if row["label"] == label),
                key=lambda row: int(row["bin_index"]),
            )
            axis.plot(
                range(len(selected)),
                [float(row[metric]) for row in selected],
                marker="o",
                linewidth=1.5,
                label=label,
            )
        axis.set_xticks(
            range(len(bin_labels)), bin_labels, rotation=30, ha="right"
        )
        axis.set_title(title)
        axis.set_ylabel("Coordinate fraction")
        axis.grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8)
    figure.supxlabel(r"Boundary distance $d=\min_j|W/\alpha-m_j|$")
    figure.tight_layout()
    figure.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[Dict[str, object]] = []
    expected_edges = None
    sources = []

    for label, path in args.input:
        result = json.loads(path.read_text(encoding="utf-8"))
        if result.get("format_version") != 1:
            raise ValueError(f"Unsupported format in {path}")
        edges = tuple(result["distance_edges"])
        if expected_edges is None:
            expected_edges = edges
        elif edges != expected_edges:
            raise ValueError(
                f"Distance edges differ: {path} has {edges}, expected {expected_edges}"
            )
        step = checkpoint_step(result["checkpoint"])
        for row in result["global_bins"]:
            rows.append(
                {
                    "label": label,
                    "checkpoint_step": step,
                    "checkpoint": result["checkpoint"],
                    "w_bits": result["default_w_bits"],
                    "weight_quantizer": result["weight_quantizer"],
                    **row,
                    "source_json": str(path),
                }
            )
        sources.append({"label": label, "path": str(path)})

    csv_path = output_dir / "boundary_distance_distribution_comparison.csv"
    plot_path = output_dir / "boundary_distance_distribution_comparison.png"
    write_csv(csv_path, rows)
    if not args.no_plot:
        plot_comparison(plot_path, rows)
    report = {
        "definition": "u=W/alpha; d=min_j|u-m_j|",
        "measurement": "static checkpoint coordinate distribution",
        "forward_or_backward_executed": False,
        "distance_edges": list(expected_edges),
        "sources": sources,
        "artifacts": {
            "comparison_csv": str(csv_path),
            "comparison_plot": None if args.no_plot else str(plot_path),
        },
    }
    report_path = output_dir / "boundary_distance_distribution_comparison.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
