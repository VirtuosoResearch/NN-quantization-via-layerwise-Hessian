"""Pool and plot boundary-conditioned latent updates from short QAT rollouts."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from large_qat.boundary_update_distribution import (
    _add_bin_raw,
    _empty_bin_raw,
    _finalize_bins,
)


RAW_FIELDS = tuple(_empty_bin_raw())


def parse_input(value: str) -> tuple[str, Path]:
    try:
        label, path_text = value.split("=", 1)
    except ValueError as error:
        raise argparse.ArgumentTypeError("--input must be LABEL=JSONL") from error
    path = Path(path_text).expanduser().resolve()
    if not label or not path.is_file():
        raise argparse.ArgumentTypeError(f"Invalid input {value!r}")
    return label, path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        action="append",
        type=parse_input,
        required=True,
        metavar="LABEL=JSONL",
    )
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--no_plot", action="store_true")
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_records(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("format_version") != 1:
                raise ValueError(
                    f"Unsupported format in {path}:{line_number}: "
                    f"{record.get('format_version')}"
                )
            records.append(record)
    if not records or not records[0].get("baseline"):
        raise ValueError(f"{path} has no baseline record")
    return records


def finite_edges(record: dict) -> tuple[float, ...]:
    raw = record["distance_edges"]
    return tuple(
        math.inf if str(value).lower() == "inf" else float(value)
        for value in raw
    )


def plot_summary(path: Path, rows: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = (
        ("coordinate_fraction", "Coordinate fraction"),
        ("mean_abs_delta_w_over_qstep", r"Mean $|\Delta W|$/qstep"),
        ("update_energy_fraction", "Update-energy fraction"),
        ("boundary_crossing_rate", "Boundary-crossing rate"),
    )
    labels = list(dict.fromkeys(str(row["label"]) for row in rows))
    bins = list(dict.fromkeys(str(row["bin"]) for row in rows))
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for axis, (metric, title) in zip(axes.reshape(-1), metrics):
        for label in labels:
            selected = sorted(
                (row for row in rows if row["label"] == label),
                key=lambda row: int(row["bin_index"]),
            )
            axis.plot(
                range(len(selected)),
                [
                    math.nan if row[metric] in {None, ""} else float(row[metric])
                    for row in selected
                ],
                marker="o",
                linewidth=1.5,
                label=label,
            )
        axis.set_title(title)
        axis.grid(alpha=0.25)
        axis.set_xticks(range(len(bins)), bins, rotation=30, ha="right")
    axes[0, 0].legend(frameon=False, fontsize=8)
    figure.supxlabel(r"Pre-update boundary distance $d=\min_j|W/\alpha-m_j|$")
    figure.tight_layout()
    figure.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    step_rows = []
    layer_rows = []
    summary_rows = []
    expected_edges = None

    for label, path in args.input:
        records = read_records(path)
        edges = finite_edges(records[0])
        if expected_edges is None:
            expected_edges = edges
        elif edges != expected_edges:
            raise ValueError(
                f"All inputs must use identical distance bins: {path} has {edges}, "
                f"expected {expected_edges}"
            )
        pooled = [_empty_bin_raw() for _ in range(len(edges) - 1)]
        transition_records = [record for record in records if not record["baseline"]]
        if not transition_records:
            raise ValueError(f"{path} contains no optimizer-step transitions")
        for record in transition_records:
            for row in record["global_bins"]:
                index = int(row["bin_index"])
                raw = {field: float(row[field]) for field in RAW_FIELDS}
                _add_bin_raw(pooled[index], raw)
                step_rows.append(
                    {
                        "label": label,
                        "scope": "global",
                        "layer": "",
                        "step": record["step"],
                        "previous_step": record["previous_step"],
                        **row,
                        "source_jsonl": str(path),
                    }
                )
            for layer, bins in record.get("layers", {}).items():
                for row in bins:
                    layer_rows.append(
                        {
                            "label": label,
                            "scope": "layer",
                            "layer": layer,
                            "step": record["step"],
                            "previous_step": record["previous_step"],
                            **row,
                            "source_jsonl": str(path),
                        }
                    )
        for row in _finalize_bins(pooled, edges):
            summary_rows.append(
                {
                    "label": label,
                    "num_optimizer_steps": len(transition_records),
                    **row,
                    "source_jsonl": str(path),
                }
            )

    write_csv(output_dir / "boundary_update_steps.csv", step_rows)
    write_csv(output_dir / "boundary_update_layers.csv", layer_rows)
    write_csv(output_dir / "boundary_update_summary.csv", summary_rows)
    if not args.no_plot:
        plot_summary(output_dir / "boundary_update_summary.png", summary_rows)
    report = {
        "distance_definition": "d=min_j|W/alpha-m_j| at the pre-update state",
        "update_definition": "real optimizer update DeltaW=W[t+1]-W[t]",
        "pooling": (
            "Raw coordinate-weighted sums are pooled over optimizer steps and "
            "layers; deterministic per-layer samples are expanded by "
            "layer_numel/sample_count."
        ),
        "labels": [label for label, _ in args.input],
        "distance_edges": list(expected_edges[:-1]) + ["inf"],
        "artifacts": {
            "step_csv": str(output_dir / "boundary_update_steps.csv"),
            "layer_csv": (
                str(output_dir / "boundary_update_layers.csv")
                if layer_rows
                else None
            ),
            "summary_csv": str(output_dir / "boundary_update_summary.csv"),
            "plot_png": (
                None
                if args.no_plot
                else str(output_dir / "boundary_update_summary.png")
            ),
        },
    }
    (output_dir / "boundary_update_summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
