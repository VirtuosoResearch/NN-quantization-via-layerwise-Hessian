"""Summarize actual latent-to-quantized update amplification over checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Optional


RESULT_NAME = "actual_quantized_update_amplification.json"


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


def number(value: str | float | int | None) -> Optional[float]:
    if value is None or value == "":
        return None
    parsed = float(value)
    return parsed if math.isfinite(parsed) else None


def ratio(numerator: Optional[float], denominator: Optional[float]):
    if numerator is None or denominator is None or denominator == 0:
        return None
    return numerator / denominator


def mean(values: list[Optional[float]]):
    valid = [value for value in values if value is not None]
    return sum(valid) / len(valid) if valid else None


def log_slope(rows: list[dict], field: str):
    points = []
    for row in rows:
        scale = number(row.get("step_scale"))
        value = number(row.get(field))
        if scale is not None and value is not None and scale > 0 and value > 0:
            points.append((math.log(scale), math.log(value)))
    if len(points) < 2:
        return None
    mean_x = sum(x for x, _ in points) / len(points)
    mean_y = sum(y for _, y in points) / len(points)
    denominator = sum((x - mean_x) ** 2 for x, _ in points)
    if denominator <= 0:
        return None
    return sum((x - mean_x) * (y - mean_y) for x, y in points) / denominator


def endpoint_ratio(rows: list[dict], field: str):
    first = number(rows[0].get(field))
    last = number(rows[-1].get(field))
    return ratio(last, first)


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
        raise FileNotFoundError(f"No {RESULT_NAME} found below {root}")

    scale_rows: list[dict] = []
    trajectory_rows: list[dict] = []
    minibatch_rows: list[dict] = []
    layer_rows: list[dict] = []

    for path in paths:
        with path.open(encoding="utf-8") as handle:
            result = json.load(handle)
        metadata = {
            "experiment": result["experiment"],
            "checkpoint_step": int(result["checkpoint_step"]),
            "w_bits": int(result["w_bits"]),
            "weight_quantizer": result["weight_quantizer"],
            "result_json": str(path),
        }
        artifacts = result["artifacts"]
        checkpoint_scales = read_csv(
            Path(artifacts["aggregate_scale_metrics_csv"])
        )
        checkpoint_scales.sort(key=lambda row: float(row["step_scale"]))
        for row in checkpoint_scales:
            scale_rows.append({**metadata, **row})
        full = next(
            row
            for row in checkpoint_scales
            if abs(float(row["step_scale"]) - 1.0) <= 1e-12
        )
        trajectory_rows.append(
            {
                **metadata,
                "num_step_scales": len(checkpoint_scales),
                "effective_weight_update_energy_gamma": log_slope(
                    checkpoint_scales, "effective_weight_update_energy"
                ),
                "actual_quantized_update_energy_gamma": log_slope(
                    checkpoint_scales, "actual_quantized_update_energy"
                ),
                "actual_code_transition_rate_gamma": log_slope(
                    checkpoint_scales, "actual_code_transition_rate"
                ),
                "actual_to_effective_weight_energy_gain_gamma": log_slope(
                    checkpoint_scales,
                    "actual_to_effective_weight_energy_gain",
                ),
                "code_component_energy_gamma": log_slope(
                    checkpoint_scales, "code_component_energy"
                ),
                "scale_component_energy_gamma": log_slope(
                    checkpoint_scales, "scale_component_energy"
                ),
                **{
                    f"full_step_{key}": value
                    for key, value in full.items()
                    if key != "step_scale"
                },
            }
        )

        for row in read_csv(Path(artifacts["batch_scale_metrics_csv"])):
            minibatch_rows.append({**metadata, **row})
        for row in read_csv(Path(artifacts["layer_aggregate_metrics_csv"])):
            if abs(float(row["step_scale"]) - 1.0) <= 1e-12:
                layer_rows.append({**metadata, **row})

    trajectory_rows.sort(
        key=lambda row: (row["experiment"], row["checkpoint_step"])
    )
    scale_rows.sort(
        key=lambda row: (
            row["experiment"],
            row["checkpoint_step"],
            float(row["step_scale"]),
        )
    )
    minibatch_rows.sort(
        key=lambda row: (
            row["experiment"],
            row["checkpoint_step"],
            int(row["minibatch"]),
            float(row["step_scale"]),
        )
    )
    layer_rows.sort(
        key=lambda row: (
            row["experiment"],
            row["checkpoint_step"],
            row["layer_name"],
        )
    )

    experiment_rows = []
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in trajectory_rows:
        grouped[row["experiment"]].append(row)
    for experiment, rows in sorted(grouped.items()):
        rows.sort(key=lambda row: row["checkpoint_step"])
        experiment_rows.append(
            {
                "experiment": experiment,
                "w_bits": rows[0]["w_bits"],
                "weight_quantizer": rows[0]["weight_quantizer"],
                "num_checkpoints": len(rows),
                "first_checkpoint_step": rows[0]["checkpoint_step"],
                "last_checkpoint_step": rows[-1]["checkpoint_step"],
                "effective_weight_update_energy_endpoint_ratio": endpoint_ratio(
                    rows, "full_step_effective_weight_update_energy"
                ),
                "actual_quantized_update_energy_endpoint_ratio": endpoint_ratio(
                    rows, "full_step_actual_quantized_update_energy"
                ),
                "actual_code_transition_rate_endpoint_ratio": endpoint_ratio(
                    rows, "full_step_actual_code_transition_rate"
                ),
                "actual_to_effective_weight_energy_gain_endpoint_ratio": endpoint_ratio(
                    rows, "full_step_actual_to_effective_weight_energy_gain"
                ),
                "first_actual_to_effective_weight_rms_gain": number(
                    rows[0].get("full_step_actual_to_effective_weight_rms_gain")
                ),
                "last_actual_to_effective_weight_rms_gain": number(
                    rows[-1].get("full_step_actual_to_effective_weight_rms_gain")
                ),
                "mean_actual_quantized_update_energy_gamma": mean(
                    [
                        number(row.get("actual_quantized_update_energy_gamma"))
                        for row in rows
                    ]
                ),
                "mean_actual_code_transition_rate_gamma": mean(
                    [
                        number(row.get("actual_code_transition_rate_gamma"))
                        for row in rows
                    ]
                ),
            }
        )

    trajectory_path = output_dir / "actual_quantized_update_trajectory.csv"
    experiment_path = output_dir / "actual_quantized_update_experiment_summary.csv"
    scale_path = output_dir / "actual_quantized_update_scale_curves.csv"
    minibatch_path = output_dir / "actual_quantized_update_minibatches.csv"
    layer_path = output_dir / "actual_quantized_update_layerwise.csv"
    write_csv(trajectory_path, trajectory_rows)
    write_csv(experiment_path, experiment_rows)
    write_csv(scale_path, scale_rows)
    write_csv(minibatch_path, minibatch_rows)
    write_csv(layer_path, layer_rows)

    manifest = {
        "results_root": str(root),
        "checkpoint_results": len(trajectory_rows),
        "primary_definition": (
            "actual/raw quantized update = "
            "Q_alpha_next(W_next)-Q_alpha_old(W_old)"
        ),
        "primary_metrics": [
            "effective_weight_update_energy",
            "actual_quantized_update_energy",
            "actual_to_effective_weight_rms_gain",
            "actual_code_transition_rate",
            "actual_quantized_update_energy_gamma",
        ],
        "artifacts": {
            "trajectory": str(trajectory_path),
            "experiment_summary": str(experiment_path),
            "scale_curves": str(scale_path),
            "minibatches": str(minibatch_path),
            "layerwise": str(layer_path),
        },
    }
    with (output_dir / "actual_quantized_update_manifest.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")

    print(
        "experiment | step | E[dW_eff] | E[dQ_actual] | RMS gain | "
        "raw code transition | gamma_Q"
    )
    for row in trajectory_rows:
        def shown(key: str) -> str:
            value = number(row.get(key))
            return "NA" if value is None else f"{value:.6g}"

        print(
            f"{row['experiment']} | {row['checkpoint_step']} | "
            f"{shown('full_step_effective_weight_update_energy')} | "
            f"{shown('full_step_actual_quantized_update_energy')} | "
            f"{shown('full_step_actual_to_effective_weight_rms_gain')} | "
            f"{shown('full_step_actual_code_transition_rate')} | "
            f"{shown('actual_quantized_update_energy_gamma')}"
        )
    print(f"Wrote {trajectory_path}")


if __name__ == "__main__":
    main()
