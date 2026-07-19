"""Summarize directional quantization-boundary hazards across checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


RESULT_NAME = "minibatch_quantized_jump_coherence.json"
BOUNDARY_FIELD_PREFIXES = (
    "directional_boundary_",
    "points_to_nearest_",
    "geometry_",
    "mean_nearest_",
    "mean_directional_",
    "mean_abs_effective_",
    "nearest_boundary_le_",
    "abs_update_ge_",
    "reach_ratio_le_",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_root", required=True)
    parser.add_argument("--output_dir", default=None)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def numeric(value):
    if value is None or value == "":
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def average(values):
    valid = [numeric(value) for value in values]
    valid = [value for value in valid if value is not None]
    return sum(valid) / len(valid) if valid else None


def is_boundary_field(name: str) -> bool:
    return any(name.startswith(prefix) for prefix in BOUNDARY_FIELD_PREFIXES)


def select_primary_row(rows: list[dict[str, str]]) -> dict[str, str]:
    matches = [
        row
        for row in rows
        if row["numeric_path"] == "training_dtype"
        and row["alpha_mode"] == "fixed"
        and abs(float(row["step_scale"]) - 1.0) <= 1e-12
    ]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one primary c=1 row, found {len(matches)}")
    return matches[0]


def metric_projection(row: dict[str, str]) -> dict:
    result = {
        "effective_latent_change_rate": numeric(
            row["effective_latent_change_rate"]
        ),
        "quantized_transition_rate": numeric(row["transition_rate"]),
        "transition_rate_given_effective_latent_change": numeric(
            row["transition_rate_given_effective_latent_change"]
        ),
        "latent_update_energy": numeric(row["latent_update_energy"]),
        "quantized_jump_energy": numeric(row["jump_energy"]),
    }
    for key, value in row.items():
        if is_boundary_field(key):
            result[key] = numeric(value)
    survival = result["effective_latent_change_rate"]
    conditional = result["transition_rate_given_effective_latent_change"]
    transition = result["quantized_transition_rate"]
    factorized = (
        survival * conditional
        if survival is not None and conditional is not None
        else None
    )
    result["factorized_transition_rate"] = factorized
    result["factorization_absolute_error"] = (
        abs(factorized - transition)
        if factorized is not None and transition is not None
        else None
    )
    return result


def main() -> None:
    args = parse_args()
    root = Path(args.results_root).expanduser().resolve()
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else root
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(root.rglob(RESULT_NAME))
    if not paths:
        raise FileNotFoundError(f"No {RESULT_NAME} below {root}")

    trajectory_rows = []
    layer_rows = []
    skipped = []
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            result = json.load(handle)
        if int(result.get("analysis_version", 0)) < 3:
            skipped.append(str(path))
            continue
        metadata = {
            "experiment": result["experiment"],
            "checkpoint_step": int(result["checkpoint_step"]),
            "w_bits": int(result["w_bits"]),
            "weight_quantizer": result["weight_quantizer"],
        }
        artifacts = result["artifacts"]
        aggregate_row = select_primary_row(
            read_csv(Path(artifacts["aggregate_scale_metrics_csv"]))
        )
        trajectory_rows.append({**metadata, **metric_projection(aggregate_row)})

        raw_layer_rows = [
            row
            for row in read_csv(Path(artifacts["layer_scale_metrics_csv"]))
            if row["numeric_path"] == "training_dtype"
            and row["alpha_mode"] == "fixed"
            and abs(float(row["step_scale"]) - 1.0) <= 1e-12
        ]
        grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in raw_layer_rows:
            grouped[row["layer_name"]].append(row)
        for layer_name, records in sorted(grouped.items()):
            averaged = {
                key: average([record.get(key) for record in records])
                for key in records[0]
                if key in {
                    "effective_latent_change_rate",
                    "transition_rate",
                    "transition_rate_given_effective_latent_change",
                    "latent_update_energy",
                    "jump_energy",
                }
                or is_boundary_field(key)
            }
            projected = metric_projection(
                {
                    "effective_latent_change_rate": averaged[
                        "effective_latent_change_rate"
                    ],
                    "transition_rate": averaged["transition_rate"],
                    "transition_rate_given_effective_latent_change": averaged[
                        "transition_rate_given_effective_latent_change"
                    ],
                    "latent_update_energy": averaged["latent_update_energy"],
                    "jump_energy": averaged["jump_energy"],
                    **{
                        key: value
                        for key, value in averaged.items()
                        if is_boundary_field(key)
                    },
                }
            )
            layer_rows.append(
                {
                    **metadata,
                    "layer_name": layer_name,
                    "num_minibatches": len(records),
                    **projected,
                }
            )

    if not trajectory_rows:
        raise RuntimeError(
            "No analysis_version >= 3 results found; rerun the boundary hazard "
            "experiment to generate directional-boundary fields."
        )
    trajectory_rows.sort(
        key=lambda row: (row["checkpoint_step"], row["experiment"])
    )
    layer_rows.sort(
        key=lambda row: (
            row["checkpoint_step"],
            row["experiment"],
            row["layer_name"],
        )
    )
    trajectory_path = output_dir / "boundary_crossing_hazard_trajectory.csv"
    layer_path = output_dir / "boundary_crossing_hazard_layers.csv"
    write_csv(trajectory_path, trajectory_rows)
    write_csv(layer_path, layer_rows)
    manifest_path = output_dir / "boundary_crossing_hazard_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "results_root": str(root),
                "checkpoint_results": len(trajectory_rows),
                "skipped_analysis_version_below_3": skipped,
                "definition": (
                    "For each nonzero BF16 latent update, decompose fixed-alpha "
                    "code crossing into boundary proximity, update/qstep, update "
                    "direction, and directional reach ratio d_to/|delta|."
                ),
                "artifacts": {
                    "trajectory": str(trajectory_path),
                    "layers": str(layer_path),
                },
            },
            handle,
            indent=2,
        )
        handle.write("\n")

    print(
        "experiment | step | survival | crossing|survival | toward-nearest | "
        "near<=0.1q | |dw|>=0.001q | reach<=1 | geometry error"
    )
    for row in trajectory_rows:
        def shown(key):
            value = row.get(key)
            return "NA" if value is None else f"{float(value):.6g}"

        print(
            f"{row['experiment']} | {row['checkpoint_step']} | "
            f"{shown('effective_latent_change_rate')} | "
            f"{shown('transition_rate_given_effective_latent_change')} | "
            f"{shown('points_to_nearest_boundary_given_effective_change')} | "
            f"{shown('nearest_boundary_le_0p1_qstep_given_effective_change')} | "
            f"{shown('abs_update_ge_0p001_qstep_given_effective_change')} | "
            f"{shown('reach_ratio_le_1_given_directional_boundary')} | "
            f"{shown('geometry_crossing_disagreement_given_effective_change')}"
        )
    print(f"Wrote {trajectory_path}")


if __name__ == "__main__":
    main()
