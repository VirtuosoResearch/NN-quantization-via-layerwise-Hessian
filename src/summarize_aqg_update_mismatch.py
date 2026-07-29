"""Paired AQG-versus-STE summary for latent/quantized update mismatch.

The primary mismatch statistic is the already-defined RMS gain

    sqrt(E[Delta Q_actual^2] / E[Delta W_effective^2]).

Three comparisons are reported at every matched checkpoint:

1. native_trajectory: AQG state/AQG backward versus STE state/STE backward;
2. same_aqg_state: AQG versus STE backward on the AQG checkpoint state; and
3. same_ste_state: AQG versus STE backward on the STE checkpoint state.

The native comparison measures the state reached by training.  The two
same-state comparisons isolate the immediate effect of the backward rule while
holding weights, learned scales, AdamW state, and diagnostic tokens fixed.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Optional


RESULT_NAME = "actual_quantized_update_amplification.json"
METRICS = (
    "proposed_weight_update_energy",
    "effective_weight_update_energy",
    "actual_quantized_update_energy",
    "actual_to_proposed_weight_energy_gain",
    "actual_to_proposed_weight_rms_gain",
    "actual_to_effective_weight_energy_gain",
    "actual_to_effective_weight_rms_gain",
    "effective_alpha_update_energy_per_parameter",
    "actual_code_transition_rate",
    "actual_quantized_nonzero_update_rate",
    "fixed_alpha_quantized_update_energy",
    "alpha_only_quantized_update_energy",
    "q_before_energy",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_root", required=True)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument(
        "--pair",
        action="append",
        required=True,
        metavar="LABEL=AQG_EXPERIMENT,STE_EXPERIMENT",
        help="May be specified once for each bit-width comparison.",
    )
    parser.add_argument(
        "--allow_data_mismatch",
        action="store_true",
        help="Allow comparisons whose diagnostic-token SHA256 values differ.",
    )
    args = parser.parse_args()
    args.pair = [parse_pair(value, parser) for value in args.pair]
    return args


def parse_pair(value: str, parser: argparse.ArgumentParser):
    try:
        label, experiments = value.split("=", 1)
        aqg_experiment, ste_experiment = experiments.split(",", 1)
    except ValueError:
        parser.error(
            f"Invalid --pair {value!r}; expected LABEL=AQG_EXPERIMENT,STE_EXPERIMENT"
        )
    if not label or not aqg_experiment or not ste_experiment:
        parser.error(f"Invalid empty component in --pair {value!r}")
    return label, aqg_experiment, ste_experiment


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


def number(value) -> Optional[float]:
    if value is None or value == "":
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def ratio(numerator, denominator) -> Optional[float]:
    numerator = number(numerator)
    denominator = number(denominator)
    if numerator is None or denominator is None or denominator == 0:
        return None
    return numerator / denominator


def geometric_mean(values) -> Optional[float]:
    valid = [number(value) for value in values]
    valid = [value for value in valid if value is not None and value > 0]
    if not valid:
        return None
    return math.exp(sum(math.log(value) for value in valid) / len(valid))


def median(values) -> Optional[float]:
    valid = [number(value) for value in values]
    valid = [value for value in valid if value is not None]
    return statistics.median(valid) if valid else None


def load_results(root: Path):
    indexed = {}
    for path in sorted(root.rglob(RESULT_NAME)):
        with path.open(encoding="utf-8") as handle:
            result = json.load(handle)
        key = (
            result["experiment"],
            int(result["checkpoint_step"]),
            result.get(
                "effective_qat_baseline",
                result.get("native_qat_baseline", "native"),
            ),
        )
        if key in indexed:
            raise ValueError(
                f"Duplicate result for experiment/step/backward {key}: "
                f"{indexed[key]['_result_path']} and {path}"
            )
        result["_result_path"] = str(path)
        indexed[key] = result
    if not indexed:
        raise FileNotFoundError(f"No {RESULT_NAME} found below {root}")
    return indexed


def validate_pair(left: dict, right: dict, allow_data_mismatch: bool) -> None:
    fields = (
        "w_bits",
        "weight_quantizer",
        "num_minibatches",
        "sequences_per_minibatch",
        "micro_batch_size",
        "block_size",
        "samples_per_layer",
    )
    differences = [
        field for field in fields if left.get(field) != right.get(field)
    ]
    if differences:
        raise ValueError(
            "Cannot compare analyses with different settings "
            f"{differences}: {left['_result_path']} vs {right['_result_path']}"
        )
    left_hash = left.get("diagnostic_data_sha256")
    right_hash = right.get("diagnostic_data_sha256")
    if not left_hash or not right_hash:
        raise ValueError(
            "Paired AQG analysis requires analysis_version>=2 with "
            "diagnostic_data_sha256"
        )
    if left_hash != right_hash and not allow_data_mismatch:
        raise ValueError(
            "Diagnostic token batches differ; refusing an unmatched comparison: "
            f"{left['_result_path']} vs {right['_result_path']}"
        )


def full_metrics(result: dict) -> dict:
    metrics = dict(result["full_step_metrics"])
    metrics["quantized_update_relative_energy"] = ratio(
        metrics.get("actual_quantized_update_energy"),
        metrics.get("q_before_energy"),
    )
    return metrics


def paired_row(
    label: str,
    step: int,
    comparison_type: str,
    aqg_result: dict,
    ste_result: dict,
    allow_data_mismatch: bool,
) -> dict:
    validate_pair(aqg_result, ste_result, allow_data_mismatch)
    aqg = full_metrics(aqg_result)
    ste = full_metrics(ste_result)
    row = {
        "label": label,
        "checkpoint_step": step,
        "comparison_type": comparison_type,
        "aqg_state_experiment": aqg_result["experiment"],
        "ste_state_experiment": ste_result["experiment"],
        "aqg_effective_backward": aqg_result["effective_qat_baseline"],
        "ste_effective_backward": ste_result["effective_qat_baseline"],
        "diagnostic_data_match": int(
            aqg_result["diagnostic_data_sha256"]
            == ste_result["diagnostic_data_sha256"]
        ),
        "diagnostic_data_sha256": aqg_result["diagnostic_data_sha256"],
        "aqg_result_json": aqg_result["_result_path"],
        "ste_result_json": ste_result["_result_path"],
    }
    for metric in (*METRICS, "quantized_update_relative_energy"):
        row[f"aqg_{metric}"] = number(aqg.get(metric))
        row[f"ste_{metric}"] = number(ste.get(metric))
        row[f"aqg_over_ste_{metric}"] = ratio(aqg.get(metric), ste.get(metric))
    return row


def layer_metrics(result: dict) -> dict[str, dict[str, str]]:
    path = Path(result["artifacts"]["layer_aggregate_metrics_csv"])
    rows = {}
    for row in read_csv(path):
        if abs(float(row["step_scale"]) - 1.0) > 1e-12:
            continue
        name = row["layer_name"]
        if name in rows:
            raise ValueError(f"Duplicate full-step layer {name!r} in {path}")
        rows[name] = row
    return rows


def paired_layer_rows(
    checkpoint_row: dict,
    aqg_result: dict,
    ste_result: dict,
) -> list[dict]:
    aqg_layers = layer_metrics(aqg_result)
    ste_layers = layer_metrics(ste_result)
    if set(aqg_layers) != set(ste_layers):
        raise ValueError(
            "Layer sets differ between paired results: "
            f"{aqg_result['_result_path']} vs {ste_result['_result_path']}"
        )
    rows = []
    for name in sorted(aqg_layers):
        aqg = dict(aqg_layers[name])
        ste = dict(ste_layers[name])
        aqg["quantized_update_relative_energy"] = ratio(
            aqg.get("actual_quantized_update_energy"), aqg.get("q_before_energy")
        )
        ste["quantized_update_relative_energy"] = ratio(
            ste.get("actual_quantized_update_energy"), ste.get("q_before_energy")
        )
        row = {
            "label": checkpoint_row["label"],
            "checkpoint_step": checkpoint_row["checkpoint_step"],
            "comparison_type": checkpoint_row["comparison_type"],
            "layer_name": name,
        }
        for metric in (*METRICS, "quantized_update_relative_energy"):
            row[f"aqg_{metric}"] = number(aqg.get(metric))
            row[f"ste_{metric}"] = number(ste.get(metric))
            row[f"aqg_over_ste_{metric}"] = ratio(
                aqg.get(metric), ste.get(metric)
            )
        mismatch_ratio = row.get(
            "aqg_over_ste_actual_to_effective_weight_rms_gain"
        )
        row["aqg_lower_mismatch_rms_gain"] = (
            int(mismatch_ratio < 1.0) if mismatch_ratio is not None else None
        )
        rows.append(row)
    return rows


def comparison_summary(checkpoint_rows: list[dict], layer_rows: list[dict]) -> dict:
    mismatch_key = "aqg_over_ste_actual_to_effective_weight_rms_gain"
    checkpoint_mismatch = [number(row.get(mismatch_key)) for row in checkpoint_rows]
    checkpoint_mismatch = [value for value in checkpoint_mismatch if value is not None]
    layer_mismatch = [number(row.get(mismatch_key)) for row in layer_rows]
    layer_mismatch = [value for value in layer_mismatch if value is not None]
    return {
        "label": checkpoint_rows[0]["label"],
        "comparison_type": checkpoint_rows[0]["comparison_type"],
        "num_checkpoint_pairs": len(checkpoint_rows),
        "first_checkpoint_step": min(row["checkpoint_step"] for row in checkpoint_rows),
        "last_checkpoint_step": max(row["checkpoint_step"] for row in checkpoint_rows),
        "geomean_aqg_over_ste_mismatch_rms_gain": geometric_mean(
            checkpoint_mismatch
        ),
        "median_aqg_over_ste_mismatch_rms_gain": median(checkpoint_mismatch),
        "fraction_checkpoint_pairs_aqg_lower_mismatch": (
            sum(value < 1.0 for value in checkpoint_mismatch)
            / len(checkpoint_mismatch)
            if checkpoint_mismatch
            else None
        ),
        "geomean_aqg_over_ste_actual_quantized_update_energy": geometric_mean(
            row.get("aqg_over_ste_actual_quantized_update_energy")
            for row in checkpoint_rows
        ),
        "geomean_aqg_over_ste_effective_weight_update_energy": geometric_mean(
            row.get("aqg_over_ste_effective_weight_update_energy")
            for row in checkpoint_rows
        ),
        "geomean_aqg_over_ste_raw_code_transition_rate": geometric_mean(
            row.get("aqg_over_ste_actual_code_transition_rate")
            for row in checkpoint_rows
        ),
        "num_layer_checkpoint_pairs": len(layer_mismatch),
        "geomean_layer_aqg_over_ste_mismatch_rms_gain": geometric_mean(
            layer_mismatch
        ),
        "fraction_layer_checkpoint_pairs_aqg_lower_mismatch": (
            sum(value < 1.0 for value in layer_mismatch) / len(layer_mismatch)
            if layer_mismatch
            else None
        ),
    }


def main() -> None:
    args = parse_args()
    root = Path(args.results_root).expanduser().resolve()
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else root
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    results = load_results(root)

    checkpoint_rows = []
    all_layer_rows = []
    requested_pairs = []
    for label, aqg_experiment, ste_experiment in args.pair:
        requested_pairs.append(
            {
                "label": label,
                "aqg_experiment": aqg_experiment,
                "ste_experiment": ste_experiment,
            }
        )
        aqg_steps = {
            step
            for experiment, step, backward in results
            if experiment == aqg_experiment and backward in {"aqg", "ste"}
        }
        ste_steps = {
            step
            for experiment, step, backward in results
            if experiment == ste_experiment and backward in {"aqg", "ste"}
        }
        matched_steps = sorted(aqg_steps & ste_steps)
        for step in matched_steps:
            required = {
                "aqg_aqg": (aqg_experiment, step, "aqg"),
                "aqg_ste": (aqg_experiment, step, "ste"),
                "ste_aqg": (ste_experiment, step, "aqg"),
                "ste_ste": (ste_experiment, step, "ste"),
            }
            if any(key not in results for key in required.values()):
                continue
            comparisons = (
                (
                    "native_trajectory",
                    results[required["aqg_aqg"]],
                    results[required["ste_ste"]],
                ),
                (
                    "same_aqg_state",
                    results[required["aqg_aqg"]],
                    results[required["aqg_ste"]],
                ),
                (
                    "same_ste_state",
                    results[required["ste_aqg"]],
                    results[required["ste_ste"]],
                ),
            )
            for comparison_type, aqg_result, ste_result in comparisons:
                row = paired_row(
                    label,
                    step,
                    comparison_type,
                    aqg_result,
                    ste_result,
                    args.allow_data_mismatch,
                )
                checkpoint_rows.append(row)
                all_layer_rows.extend(
                    paired_layer_rows(row, aqg_result, ste_result)
                )

    if not checkpoint_rows:
        raise RuntimeError(
            "No complete state x backward-rule checkpoint pairs were found"
        )
    checkpoint_rows.sort(
        key=lambda row: (
            row["label"], row["comparison_type"], row["checkpoint_step"]
        )
    )
    all_layer_rows.sort(
        key=lambda row: (
            row["label"],
            row["comparison_type"],
            row["checkpoint_step"],
            row["layer_name"],
        )
    )

    grouped_checkpoints = defaultdict(list)
    grouped_layers = defaultdict(list)
    for row in checkpoint_rows:
        grouped_checkpoints[(row["label"], row["comparison_type"])].append(row)
    for row in all_layer_rows:
        grouped_layers[(row["label"], row["comparison_type"])].append(row)
    summary_rows = [
        comparison_summary(rows, grouped_layers[key])
        for key, rows in sorted(grouped_checkpoints.items())
    ]

    checkpoint_path = output_dir / "aqg_ste_update_mismatch_checkpoint_pairs.csv"
    layer_path = output_dir / "aqg_ste_update_mismatch_layer_pairs.csv"
    summary_path = output_dir / "aqg_ste_update_mismatch_summary.csv"
    write_csv(checkpoint_path, checkpoint_rows)
    write_csv(layer_path, all_layer_rows)
    write_csv(summary_path, summary_rows)

    manifest = {
        "results_root": str(root),
        "pairs": requested_pairs,
        "primary_statistic": (
            "actual_to_effective_weight_rms_gain = "
            "sqrt(E[Delta Q_actual^2] / E[Delta W_effective^2])"
        ),
        "interpretation": (
            "AQG lowers the measured update mismatch when AQG/STE RMS gain < 1."
        ),
        "comparison_types": {
            "native_trajectory": (
                "AQG checkpoint with AQG backward versus STE checkpoint with STE backward"
            ),
            "same_aqg_state": (
                "AQG versus STE backward on identical AQG checkpoint and AdamW state"
            ),
            "same_ste_state": (
                "AQG versus STE backward on identical STE checkpoint and AdamW state"
            ),
        },
        "data_matching": (
            "Diagnostic token SHA256 must match within every comparison unless "
            "--allow_data_mismatch is explicitly supplied."
        ),
        "artifacts": {
            "checkpoint_pairs": str(checkpoint_path),
            "layer_pairs": str(layer_path),
            "summary": str(summary_path),
        },
    }
    manifest_path = output_dir / "aqg_ste_update_mismatch_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")

    print(
        "label | comparison | checkpoints | AQG/STE RMS gain | "
        "AQG/STE E[dQ] | AQG/STE E[dW_eff] | fraction lower"
    )
    for row in summary_rows:
        def shown(key: str) -> str:
            value = number(row.get(key))
            return "NA" if value is None else f"{value:.6g}"

        print(
            f"{row['label']} | {row['comparison_type']} | "
            f"{row['num_checkpoint_pairs']} | "
            f"{shown('geomean_aqg_over_ste_mismatch_rms_gain')} | "
            f"{shown('geomean_aqg_over_ste_actual_quantized_update_energy')} | "
            f"{shown('geomean_aqg_over_ste_effective_weight_update_energy')} | "
            f"{shown('fraction_checkpoint_pairs_aqg_lower_mismatch')}"
        )
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
