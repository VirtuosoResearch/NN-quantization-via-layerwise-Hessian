"""Summarize actual and fixed-alpha quantized updates along QAT trajectories.

The primary endpoint is the actual quantized-weight displacement reconstructed
from one AdamW step,

    Q_{alpha_next}(W_next) - Q_{alpha_old}(W_old).

The fixed-alpha displacement

    Q_{alpha_old}(W_next) - Q_{alpha_old}(W_old)

is reported only as a paired counterfactual control.  A difference between the
two aggregate metrics must not be interpreted as an additive alpha-only effect,
because code changes and squared update energy can contain interactions.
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


def difference(left: Optional[float], right: Optional[float]):
    if left is None or right is None:
        return None
    return left - right


def mean(values: list[Optional[float]]):
    valid = [value for value in values if value is not None]
    return sum(valid) / len(valid) if valid else None


def log_slope(points: list[tuple[float, Optional[float]]]):
    valid = [(x, y) for x, y in points if x > 0 and y is not None and y > 0]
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
        (x - mean_x) * (y - mean_y)
        for x, y in zip(xs, ys, strict=True)
    ) / denominator


def index_rows(rows: list[dict[str, str]], extra_key: str | None = None):
    indexed = {}
    for row in rows:
        key = []
        if extra_key is not None:
            key.append(row[extra_key])
        key.extend(
            (
                row["alpha_mode"],
                row["numeric_path"],
                float(row["step_scale"]),
            )
        )
        indexed[tuple(key)] = row
    return indexed


def paired_row(raw: dict[str, str], fixed: dict[str, str], fp32: dict[str, str], metadata: dict):
    raw_transition = number(raw.get("transition_rate"))
    fixed_transition = number(fixed.get("transition_rate"))
    raw_energy = number(raw.get("jump_energy"))
    fixed_energy = number(fixed.get("jump_energy"))
    proposed_energy = number(fp32.get("latent_update_energy"))
    effective_energy = number(raw.get("latent_update_energy"))
    return {
        **metadata,
        "step_scale": float(raw["step_scale"]),
        "proposed_fp32_latent_update_energy": proposed_energy,
        "effective_training_dtype_latent_update_energy": effective_energy,
        "raw_code_transition_rate": raw_transition,
        "fixed_alpha_code_transition_rate": fixed_transition,
        "raw_minus_fixed_code_transition_rate": difference(
            raw_transition, fixed_transition
        ),
        "fixed_over_raw_code_transition_rate": ratio(
            fixed_transition, raw_transition
        ),
        "raw_quantized_update_energy": raw_energy,
        "fixed_alpha_quantized_update_energy": fixed_energy,
        "raw_minus_fixed_quantized_update_energy": difference(
            raw_energy, fixed_energy
        ),
        "fixed_over_raw_quantized_update_energy": ratio(
            fixed_energy, raw_energy
        ),
        "raw_quantized_update_rms": (
            math.sqrt(raw_energy) if raw_energy is not None and raw_energy >= 0 else None
        ),
        "fixed_alpha_quantized_update_rms": (
            math.sqrt(fixed_energy)
            if fixed_energy is not None and fixed_energy >= 0
            else None
        ),
        "raw_to_proposed_energy_ratio": ratio(raw_energy, proposed_energy),
        "raw_to_effective_energy_ratio": ratio(raw_energy, effective_energy),
    }


def checkpoint_summary(rows: list[dict], metadata: dict) -> dict:
    ordered = sorted(rows, key=lambda row: row["step_scale"])
    full = next(
        row for row in ordered if abs(float(row["step_scale"]) - 1.0) <= 1e-12
    )
    return {
        **metadata,
        "num_step_scales": len(ordered),
        "raw_quantized_update_energy_gamma": log_slope(
            [
                (row["step_scale"], row["raw_quantized_update_energy"])
                for row in ordered
            ]
        ),
        "fixed_alpha_quantized_update_energy_gamma": log_slope(
            [
                (row["step_scale"], row["fixed_alpha_quantized_update_energy"])
                for row in ordered
            ]
        ),
        "raw_code_transition_rate_gamma": log_slope(
            [
                (row["step_scale"], row["raw_code_transition_rate"])
                for row in ordered
            ]
        ),
        "fixed_alpha_code_transition_rate_gamma": log_slope(
            [
                (row["step_scale"], row["fixed_alpha_code_transition_rate"])
                for row in ordered
            ]
        ),
        **{
            f"full_step_{key}": value
            for key, value in full.items()
            if key not in metadata and key != "step_scale"
        },
    }


def averaged_layer_rows(rows: list[dict[str, str]]):
    grouped: dict[tuple[str, str, str, float], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[
            (
                row["layer_name"],
                row["alpha_mode"],
                row["numeric_path"],
                float(row["step_scale"]),
            )
        ].append(row)
    averaged = {}
    for key, records in grouped.items():
        averaged[key] = {
            "layer_name": key[0],
            "alpha_mode": key[1],
            "numeric_path": key[2],
            "step_scale": key[3],
            "transition_rate": mean(
                [number(record.get("transition_rate")) for record in records]
            ),
            "jump_energy": mean(
                [number(record.get("jump_energy")) for record in records]
            ),
            "latent_update_energy": mean(
                [number(record.get("latent_update_energy")) for record in records]
            ),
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

    scale_rows: list[dict] = []
    trajectory_rows: list[dict] = []
    minibatch_rows: list[dict] = []
    layer_rows: list[dict] = []
    skipped: list[str] = []

    for result_path in result_paths:
        with result_path.open(encoding="utf-8") as handle:
            result = json.load(handle)
        modes = set(result.get("alpha_modes", []))
        if not {"fixed", "updated"}.issubset(modes):
            skipped.append(str(result_path))
            continue
        metadata = {
            "experiment": result["experiment"],
            "checkpoint_step": int(result["checkpoint_step"]),
            "w_bits": int(result["w_bits"]),
            "weight_quantizer": result["weight_quantizer"],
        }
        artifacts = result["artifacts"]
        aggregate = index_rows(
            read_csv(Path(artifacts["aggregate_scale_metrics_csv"]))
        )
        scales = sorted(
            key[2]
            for key in aggregate
            if key[0] == "updated" and key[1] == "training_dtype"
        )
        checkpoint_rows = []
        for scale in scales:
            required = (
                ("updated", "training_dtype", scale),
                ("fixed", "training_dtype", scale),
                ("fixed", "fp32_latent", scale),
            )
            if any(key not in aggregate for key in required):
                raise KeyError(
                    f"Missing paired raw/fixed row at scale={scale} in {result_path}"
                )
            row = paired_row(
                aggregate[("updated", "training_dtype", scale)],
                aggregate[("fixed", "training_dtype", scale)],
                aggregate[("fixed", "fp32_latent", scale)],
                metadata,
            )
            checkpoint_rows.append(row)
            scale_rows.append(row)
        trajectory_rows.append(checkpoint_summary(checkpoint_rows, metadata))

        batch_index = index_rows(
            read_csv(Path(artifacts["batch_scale_metrics_csv"])),
            extra_key="minibatch",
        )
        minibatches = sorted(
            {
                int(key[0])
                for key in batch_index
                if key[1] == "updated" and key[2] == "training_dtype"
            }
        )
        for minibatch in minibatches:
            for scale in scales:
                prefix = str(minibatch)
                raw_key = (prefix, "updated", "training_dtype", scale)
                fixed_key = (prefix, "fixed", "training_dtype", scale)
                fp32_key = (prefix, "fixed", "fp32_latent", scale)
                if any(
                    key not in batch_index
                    for key in (raw_key, fixed_key, fp32_key)
                ):
                    raise KeyError(
                        f"Missing minibatch raw/fixed row at minibatch={minibatch}, "
                        f"scale={scale} in {result_path}"
                    )
                minibatch_rows.append(
                    paired_row(
                        batch_index[raw_key],
                        batch_index[fixed_key],
                        batch_index[fp32_key],
                        {**metadata, "minibatch": minibatch},
                    )
                )

        layer_average = averaged_layer_rows(
            read_csv(Path(artifacts["layer_scale_metrics_csv"]))
        )
        layer_names = sorted({key[0] for key in layer_average})
        for layer_name in layer_names:
            raw_key = (layer_name, "updated", "training_dtype", 1.0)
            fixed_key = (layer_name, "fixed", "training_dtype", 1.0)
            if raw_key not in layer_average or fixed_key not in layer_average:
                continue
            raw = layer_average[raw_key]
            fixed = layer_average[fixed_key]
            raw_transition = number(raw["transition_rate"])
            fixed_transition = number(fixed["transition_rate"])
            raw_energy = number(raw["jump_energy"])
            fixed_energy = number(fixed["jump_energy"])
            layer_rows.append(
                {
                    **metadata,
                    "layer_name": layer_name,
                    "raw_code_transition_rate": raw_transition,
                    "fixed_alpha_code_transition_rate": fixed_transition,
                    "raw_minus_fixed_code_transition_rate": difference(
                        raw_transition, fixed_transition
                    ),
                    "fixed_over_raw_code_transition_rate": ratio(
                        fixed_transition, raw_transition
                    ),
                    "raw_quantized_update_energy": raw_energy,
                    "fixed_alpha_quantized_update_energy": fixed_energy,
                    "raw_minus_fixed_quantized_update_energy": difference(
                        raw_energy, fixed_energy
                    ),
                    "fixed_over_raw_quantized_update_energy": ratio(
                        fixed_energy, raw_energy
                    ),
                }
            )

    if not trajectory_rows:
        raise RuntimeError(
            "No result contains both updated-alpha and fixed-alpha measurements"
        )
    sort_key = lambda row: (row["checkpoint_step"], row["experiment"])
    trajectory_rows.sort(key=sort_key)
    scale_rows.sort(
        key=lambda row: (
            row["checkpoint_step"],
            row["experiment"],
            row["step_scale"],
        )
    )
    layer_rows.sort(
        key=lambda row: (
            row["checkpoint_step"],
            row["experiment"],
            row["layer_name"],
        )
    )
    minibatch_rows.sort(
        key=lambda row: (
            row["checkpoint_step"],
            row["experiment"],
            row["minibatch"],
            row["step_scale"],
        )
    )

    trajectory_path = output_dir / "raw_quantized_update_trajectory.csv"
    scale_path = output_dir / "raw_vs_fixed_scale_curves.csv"
    minibatch_path = output_dir / "raw_vs_fixed_minibatches.csv"
    layer_path = output_dir / "raw_vs_fixed_layerwise.csv"
    write_csv(trajectory_path, trajectory_rows)
    write_csv(scale_path, scale_rows)
    write_csv(minibatch_path, minibatch_rows)
    write_csv(layer_path, layer_rows)
    manifest = {
        "results_root": str(root),
        "checkpoint_results": len(trajectory_rows),
        "skipped_without_paired_modes": skipped,
        "primary_definition": (
            "raw/actual = Q_alpha_next(W_next)-Q_alpha_old(W_old); "
            "fixed-alpha is a counterfactual control"
        ),
        "difference_warning": (
            "raw-minus-fixed is descriptive, not an additive alpha-only "
            "attribution, because W and alpha can interact"
        ),
        "artifacts": {
            "trajectory": str(trajectory_path),
            "scale_curves": str(scale_path),
            "minibatches": str(minibatch_path),
            "layerwise": str(layer_path),
        },
    }
    with (output_dir / "raw_quantized_update_manifest.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")

    print(
        "experiment | step | raw transition | fixed transition | "
        "fixed/raw transition | raw energy | fixed/raw energy"
    )
    for row in trajectory_rows:
        def shown(key: str) -> str:
            value = row.get(key)
            return "NA" if value is None else f"{float(value):.6g}"

        print(
            f"{row['experiment']} | {row['checkpoint_step']} | "
            f"{shown('full_step_raw_code_transition_rate')} | "
            f"{shown('full_step_fixed_alpha_code_transition_rate')} | "
            f"{shown('full_step_fixed_over_raw_code_transition_rate')} | "
            f"{shown('full_step_raw_quantized_update_energy')} | "
            f"{shown('full_step_fixed_over_raw_quantized_update_energy')}"
        )
    print(f"Wrote {trajectory_path}")


if __name__ == "__main__":
    main()
