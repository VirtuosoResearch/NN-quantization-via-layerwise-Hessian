"""Summarize latent-to-quantized update annealing along QAT trajectories.

The primary comparison deliberately ignores minibatch coherence.  For every
checkpoint and artificial optimizer-step multiplier c it combines:

* the proposed FP32 latent update energy (which should scale as c^2),
* the effective training-dtype latent update after BF16 write-back,
* the fixed-alpha quantized jump energy and transition rate.

This separates optimizer-step annealing, finite-precision update survival, and
quantization-boundary crossing.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Optional


RESULT_NAME = "minibatch_quantized_jump_coherence.json"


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
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return numerator / denominator


def root_ratio(numerator: Optional[float], denominator: Optional[float]):
    value = ratio(numerator, denominator)
    return math.sqrt(value) if value is not None and value >= 0 else None


def log_slope(points: list[tuple[float, Optional[float]]]):
    valid = [(x, y) for x, y in points if y is not None and x > 0 and y > 0]
    if len(valid) < 2:
        return None
    xs = [math.log(x) for x, _ in valid]
    ys = [math.log(y) for _, y in valid]
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    denominator = sum((x - mean_x) ** 2 for x in xs)
    if denominator <= 0:
        return None
    return sum(
        (x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True)
    ) / denominator


def mean(values: list[Optional[float]]):
    valid = [value for value in values if value is not None]
    return sum(valid) / len(valid) if valid else None


def indexed_fixed_rows(rows: list[dict[str, str]], extra_key: str | None = None):
    result = {}
    for row in rows:
        if row["alpha_mode"] != "fixed":
            continue
        key = []
        if extra_key is not None:
            key.append(row[extra_key])
        key.extend((row["numeric_path"], float(row["step_scale"])))
        result[tuple(key)] = row
    return result


def combined_scale_row(
    training: dict[str, str],
    fp32: dict[str, str],
    metadata: dict,
) -> dict:
    scale = float(training["step_scale"])
    proposed_energy = number(fp32["latent_update_energy"])
    effective_energy = number(training["latent_update_energy"])
    jump_energy = number(training["jump_energy"])
    transition_rate = number(training["transition_rate"])
    survival_rate = number(training["effective_latent_change_rate"])
    conditional_crossing = number(
        training["transition_rate_given_effective_latent_change"]
    )
    return {
        **metadata,
        "step_scale": scale,
        "proposed_fp32_latent_energy": proposed_energy,
        "effective_training_dtype_latent_energy": effective_energy,
        "quantized_jump_energy": jump_energy,
        "quantized_to_proposed_energy_gain": ratio(
            jump_energy, proposed_energy
        ),
        "quantized_to_proposed_rms_gain": root_ratio(
            jump_energy, proposed_energy
        ),
        "quantized_to_effective_energy_gain": ratio(
            jump_energy, effective_energy
        ),
        "quantized_to_effective_rms_gain": root_ratio(
            jump_energy, effective_energy
        ),
        "effective_latent_change_rate": survival_rate,
        "quantized_transition_rate": transition_rate,
        "transition_rate_given_effective_latent_change": conditional_crossing,
        "fp32_control_transition_rate": number(fp32["transition_rate"]),
    }


def trajectory_summary(scale_rows: list[dict], metadata: dict) -> dict:
    ordered = sorted(scale_rows, key=lambda row: row["step_scale"])
    smallest = ordered[0]
    full = next(
        (row for row in ordered if abs(row["step_scale"] - 1.0) <= 1e-12),
        ordered[-1],
    )
    active_scales = [
        row["step_scale"]
        for row in ordered
        if (row["quantized_jump_energy"] or 0.0) > 0
    ]
    return {
        **metadata,
        "num_step_scales": len(ordered),
        "num_active_jump_scales": len(active_scales),
        "smallest_tested_scale": smallest["step_scale"],
        "smallest_active_jump_scale": min(active_scales) if active_scales else None,
        "jump_active_at_smallest_scale": smallest["quantized_jump_energy"] > 0,
        "proposed_latent_energy_gamma": log_slope(
            [
                (row["step_scale"], row["proposed_fp32_latent_energy"])
                for row in ordered
            ]
        ),
        "effective_latent_energy_gamma": log_slope(
            [
                (
                    row["step_scale"],
                    row["effective_training_dtype_latent_energy"],
                )
                for row in ordered
            ]
        ),
        "quantized_jump_energy_gamma": log_slope(
            [
                (row["step_scale"], row["quantized_jump_energy"])
                for row in ordered
            ]
        ),
        "transition_rate_gamma": log_slope(
            [
                (row["step_scale"], row["quantized_transition_rate"])
                for row in ordered
            ]
        ),
        "quantized_to_proposed_gain_gamma": log_slope(
            [
                (
                    row["step_scale"],
                    row["quantized_to_proposed_energy_gain"],
                )
                for row in ordered
            ]
        ),
        "full_step_proposed_fp32_latent_energy": full[
            "proposed_fp32_latent_energy"
        ],
        "full_step_effective_latent_energy": full[
            "effective_training_dtype_latent_energy"
        ],
        "full_step_quantized_jump_energy": full["quantized_jump_energy"],
        "full_step_quantized_to_proposed_rms_gain": full[
            "quantized_to_proposed_rms_gain"
        ],
        "full_step_quantized_to_effective_rms_gain": full[
            "quantized_to_effective_rms_gain"
        ],
        "full_step_effective_latent_change_rate": full[
            "effective_latent_change_rate"
        ],
        "full_step_quantized_transition_rate": full[
            "quantized_transition_rate"
        ],
        "full_step_transition_given_effective_change": full[
            "transition_rate_given_effective_latent_change"
        ],
        "smallest_step_quantized_jump_energy": smallest[
            "quantized_jump_energy"
        ],
        "smallest_step_effective_latent_change_rate": smallest[
            "effective_latent_change_rate"
        ],
        "smallest_step_quantized_transition_rate": smallest[
            "quantized_transition_rate"
        ],
        "smallest_step_transition_given_effective_change": smallest[
            "transition_rate_given_effective_latent_change"
        ],
    }


def average_layer_rows(rows: list[dict[str, str]]):
    grouped: dict[tuple[str, str, float], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row["alpha_mode"] != "fixed":
            continue
        grouped[
            (row["layer_name"], row["numeric_path"], float(row["step_scale"]))
        ].append(row)
    averaged = {}
    fields = (
        "latent_update_energy",
        "jump_energy",
        "transition_rate",
        "effective_latent_change_rate",
        "transition_rate_given_effective_latent_change",
    )
    for key, records in grouped.items():
        averaged[key] = {
            "layer_name": key[0],
            "numeric_path": key[1],
            "alpha_mode": "fixed",
            "step_scale": key[2],
            **{
                field: mean([number(record.get(field)) for record in records])
                for field in fields
            },
        }
    return averaged


def main() -> None:
    args = parse_args()
    root = Path(args.results_root).expanduser().resolve()
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else root
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    result_paths = sorted(root.rglob(RESULT_NAME))
    if not result_paths:
        raise FileNotFoundError(f"No {RESULT_NAME} found below {root}")

    scale_curve_rows: list[dict] = []
    trajectory_rows: list[dict] = []
    minibatch_slope_rows: list[dict] = []
    layer_trajectory_rows: list[dict] = []
    skipped_old_results = []

    for result_path in result_paths:
        with result_path.open(encoding="utf-8") as handle:
            result = json.load(handle)
        if int(result.get("analysis_version", 0)) < 2:
            skipped_old_results.append(str(result_path))
            continue
        metadata = {
            "experiment": result["experiment"],
            "checkpoint_step": int(result["checkpoint_step"]),
            "w_bits": int(result["w_bits"]),
            "weight_quantizer": result["weight_quantizer"],
        }
        artifacts = result["artifacts"]

        aggregate = indexed_fixed_rows(
            read_csv(Path(artifacts["aggregate_scale_metrics_csv"]))
        )
        scales = sorted(
            scale
            for path, scale in aggregate
            if path == "training_dtype"
        )
        checkpoint_curve = []
        for scale in scales:
            row = combined_scale_row(
                aggregate[("training_dtype", scale)],
                aggregate[("fp32_latent", scale)],
                metadata,
            )
            checkpoint_curve.append(row)
            scale_curve_rows.append(row)
        trajectory_rows.append(trajectory_summary(checkpoint_curve, metadata))

        batch_rows = indexed_fixed_rows(
            read_csv(Path(artifacts["batch_scale_metrics_csv"])),
            extra_key="minibatch",
        )
        minibatches = sorted(
            {int(key[0]) for key in batch_rows if key[1] == "training_dtype"}
        )
        for minibatch in minibatches:
            curve = []
            for scale in scales:
                curve.append(
                    combined_scale_row(
                        batch_rows[(str(minibatch), "training_dtype", scale)],
                        batch_rows[(str(minibatch), "fp32_latent", scale)],
                        {**metadata, "minibatch": minibatch},
                    )
                )
            minibatch_slope_rows.append(
                trajectory_summary(
                    curve, {**metadata, "minibatch": minibatch}
                )
            )

        layer_average = average_layer_rows(
            read_csv(Path(artifacts["layer_scale_metrics_csv"]))
        )
        layer_names = sorted({key[0] for key in layer_average})
        for layer_name in layer_names:
            curve = []
            for scale in scales:
                training = layer_average[
                    (layer_name, "training_dtype", scale)
                ]
                fp32 = layer_average[(layer_name, "fp32_latent", scale)]
                curve.append(
                    combined_scale_row(
                        training,
                        fp32,
                        {**metadata, "layer_name": layer_name},
                    )
                )
            layer_trajectory_rows.append(
                trajectory_summary(
                    curve, {**metadata, "layer_name": layer_name}
                )
            )

    if not trajectory_rows:
        raise RuntimeError(
            "No analysis_version >= 2 results were found. Rerun the trajectory "
            "analysis so effective-latent-change metrics are available."
        )
    trajectory_rows.sort(
        key=lambda row: (row["checkpoint_step"], row["experiment"])
    )
    scale_curve_rows.sort(
        key=lambda row: (
            row["checkpoint_step"],
            row["experiment"],
            row["step_scale"],
        )
    )
    layer_trajectory_rows.sort(
        key=lambda row: (
            row["checkpoint_step"],
            row["experiment"],
            row["layer_name"],
        )
    )

    overview_path = output_dir / "quantized_update_annealing_trajectory.csv"
    write_csv(overview_path, trajectory_rows)
    write_csv(output_dir / "quantized_update_scale_curves.csv", scale_curve_rows)
    write_csv(
        output_dir / "quantized_update_minibatch_slopes.csv",
        minibatch_slope_rows,
    )
    write_csv(
        output_dir / "quantized_update_layer_trajectory.csv",
        layer_trajectory_rows,
    )
    with (output_dir / "quantized_update_annealing_manifest.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(
            {
                "results_root": str(root),
                "checkpoint_results": len(trajectory_rows),
                "skipped_analysis_version_below_2": skipped_old_results,
                "primary_definition": (
                    "Fixed-alpha training-dtype Q(W) jump compared with both "
                    "the proposed FP32 AdamW delta and its effective BF16 write-back."
                ),
                "artifacts": {
                    "trajectory": str(overview_path),
                    "scale_curves": str(
                        output_dir / "quantized_update_scale_curves.csv"
                    ),
                    "minibatch_slopes": str(
                        output_dir / "quantized_update_minibatch_slopes.csv"
                    ),
                    "layer_trajectory": str(
                        output_dir / "quantized_update_layer_trajectory.csv"
                    ),
                },
            },
            handle,
            indent=2,
        )
        handle.write("\n")

    print(
        "experiment | step | gamma_Q | gain gamma | RMS gain | "
        "BF16 survival | crossing|survival | active scales"
    )
    for row in trajectory_rows:
        def shown(key):
            value = row[key]
            return "NA" if value is None else f"{float(value):.6g}"

        print(
            f"{row['experiment']} | {row['checkpoint_step']} | "
            f"{shown('quantized_jump_energy_gamma')} | "
            f"{shown('quantized_to_proposed_gain_gamma')} | "
            f"{shown('full_step_quantized_to_proposed_rms_gain')} | "
            f"{shown('full_step_effective_latent_change_rate')} | "
            f"{shown('full_step_transition_given_effective_change')} | "
            f"{row['num_active_jump_scales']}/{row['num_step_scales']}"
        )
    if skipped_old_results:
        print(
            f"Skipped {len(skipped_old_results)} old result(s) without "
            "effective-latent-change metrics."
        )
    print(f"Wrote {overview_path}")


if __name__ == "__main__":
    main()
