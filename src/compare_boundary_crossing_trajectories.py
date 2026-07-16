"""Combine full adjacent-checkpoint boundary-crossing trajectories."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict


PAIR_FILE = "checkpoint_pairs.csv"
BOUNDARY_FILE = "checkpoint_boundaries.csv"
GROUP_FILE = "checkpoint_layer_groups.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare boundary crossing flux across quantization experiments."
    )
    parser.add_argument(
        "--input",
        action="append",
        required=True,
        metavar="LABEL=RESULT_DIR",
    )
    parser.add_argument(
        "--output_dir", default="./results/boundary_crossing_trajectory_comparison"
    )
    parser.add_argument("--no_plot", action="store_true")
    return parser.parse_args()


def parse_input(value: str) -> tuple[str, Path]:
    try:
        label, path_text = value.split("=", maxsplit=1)
    except ValueError as exc:
        raise ValueError(f"Expected LABEL=RESULT_DIR, got {value!r}") from exc
    path = Path(path_text).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(path)
    for filename in (PAIR_FILE, BOUNDARY_FILE, GROUP_FILE):
        if not (path / filename).is_file():
            raise FileNotFoundError(path / filename)
    return label, path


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


def with_label(label: str, rows: list[Dict[str, str]]) -> list[Dict[str, object]]:
    return [{"label": label, **row} for row in rows]


def plot_comparison(path: Path, rows: list[Dict[str, object]]) -> None:
    import matplotlib.pyplot as plt

    labels = list(dict.fromkeys(str(row["label"]) for row in rows))
    metrics = (
        (
            "boundary_crossing_rate_per_step_lower_bound",
            "Endpoint boundary-crossing rate / step",
        ),
        ("boundary_crossing_effective_count", "Effective active boundaries"),
        ("boundary_crossing_max_share", "Largest-boundary traffic share"),
        (
            "boundary_crossing_nearest_zero_share",
            "Nearest-to-zero boundary traffic share",
        ),
        (
            "fixed_clip_boundary_crossing_effective_count",
            "Effective boundaries with scale fixed",
        ),
        (
            "boundary_crossing_directional_imbalance_l1",
            "Directional crossing imbalance",
        ),
    )
    figure, axes = plt.subplots(3, 2, figsize=(13, 12), sharex=True)
    for axis, (metric, title) in zip(axes.flat, metrics):
        for label in labels:
            selected = sorted(
                (row for row in rows if row["label"] == label),
                key=lambda row: int(row["step_b"]),
            )
            axis.plot(
                [int(row["step_b"]) for row in selected],
                [float(row[metric]) for row in selected],
                marker="o",
                markersize=3,
                label=label,
            )
        axis.set_title(title)
        axis.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    axes[-1, 0].set_xlabel("checkpoint step B")
    axes[-1, 1].set_xlabel("checkpoint step B")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    inputs = [parse_input(value) for value in args.input]
    labels = [label for label, _ in inputs]
    if len(labels) != len(set(labels)):
        raise ValueError("Every input label must be unique")
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    pairs: list[Dict[str, object]] = []
    boundaries: list[Dict[str, object]] = []
    groups: list[Dict[str, object]] = []
    for label, result_dir in inputs:
        pairs.extend(with_label(label, read_csv(result_dir / PAIR_FILE)))
        boundaries.extend(with_label(label, read_csv(result_dir / BOUNDARY_FILE)))
        groups.extend(with_label(label, read_csv(result_dir / GROUP_FILE)))

    label_order = {label: index for index, label in enumerate(labels)}
    pairs.sort(key=lambda row: (int(row["step_b"]), label_order[str(row["label"])]))
    boundaries.sort(
        key=lambda row: (
            int(row["step_b"]),
            label_order[str(row["label"])],
            int(row["boundary_index"]),
        )
    )
    groups.sort(
        key=lambda row: (
            int(row["step_b"]),
            label_order[str(row["label"])],
            str(row["group_type"]),
            str(row["group_name"]),
        )
    )
    write_csv(output_dir / "boundary_crossing_trajectory.csv", pairs)
    write_csv(output_dir / "boundary_crossing_profiles.csv", boundaries)
    write_csv(output_dir / "boundary_crossing_layer_groups.csv", groups)
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "inputs": {label: str(path) for label, path in inputs},
                "limitation": (
                    "Every value is an endpoint lower bound between adjacent retained "
                    "checkpoints; repeated and reversed transitions remain unobserved."
                ),
            },
            handle,
            indent=2,
        )
    if not args.no_plot:
        plot_comparison(output_dir / "boundary_crossing_trajectory.png", pairs)
    print(f"Wrote comparison to {output_dir}")


if __name__ == "__main__":
    main()
