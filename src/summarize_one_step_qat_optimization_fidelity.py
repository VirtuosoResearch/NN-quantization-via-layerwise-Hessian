"""Summarize one-step QAT optimization-fidelity probes across checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


PRIMARY_METRICS = (
    "actual_loss_delta",
    "raw_gradient_first_order_prediction",
    "first_order_residual",
    "prediction_relative_error",
    "trust_ratio_actual_over_predicted",
    "non_q_forward_update_effect",
    "quantized_weight_forward_change_effect",
    "transition_rate",
    "q_to_w_rms_ratio",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate one-step QAT fidelity JSON files across checkpoints."
    )
    parser.add_argument(
        "--results_root",
        default="./results/one_step_qat_optimization_fidelity",
    )
    parser.add_argument("--output_dir", default=None)
    parser.add_argument(
        "--reference_experiment",
        default="large-llama-3-1b-ste-w4a16",
        help="Experiment used for checkpoint-paired differences.",
    )
    return parser.parse_args()


def finite(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def experiment_label(name: str, result: dict) -> str:
    if "w1.58" in name.lower():
        return "W1.58"
    bits = int(result["w_bits"])
    return f"W{bits}"


def flatten(path: Path, root: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        result = json.load(handle)
    loss = result["loss"]
    jump = result["sampled_quantized_weight_step"]
    experiment = path.relative_to(root).parts[0]
    actual = finite(loss.get("actual_loss_delta"))
    predicted = finite(loss.get("raw_gradient_first_order_prediction"))
    row = {
        "experiment": experiment,
        "quantization": experiment_label(experiment, result),
        "checkpoint_step": int(result["checkpoint_step"]),
        "checkpoint": result["checkpoint"],
        "weight_quantizer": result.get("weight_quantizer"),
        "actual_loss_delta": actual,
        "raw_gradient_first_order_prediction": predicted,
        "first_order_residual": (
            actual - predicted if actual is not None and predicted is not None else None
        ),
        "prediction_relative_error": finite(loss.get("prediction_relative_error")),
        "trust_ratio_actual_over_predicted": finite(
            loss.get("trust_ratio_actual_over_predicted")
        ),
        "non_q_forward_update_effect": finite(
            loss.get("non_q_forward_update_effect")
        ),
        "quantized_weight_forward_change_effect": finite(
            loss.get("quantized_weight_forward_change_effect")
        ),
        "prediction_sign_agrees": bool(loss.get("prediction_sign_agrees")),
        "predicted_decrease_but_actual_increase": bool(
            loss.get("predicted_decrease_but_actual_increase")
        ),
        "transition_rate": finite(jump.get("transition_rate")),
        "q_to_w_rms_ratio": finite(jump.get("q_to_w_rms_ratio")),
        "rms_dw_all": finite(jump.get("rms_dw_all")),
        "rms_dq_all": finite(jump.get("rms_dq_all")),
    }
    return row


def describe(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "mean": None, "median": None, "min": None, "max": None}
    return {
        "count": len(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def paired_comparisons(rows: list[dict], reference: str) -> list[dict]:
    by_experiment_step = {
        (row["experiment"], row["checkpoint_step"]): row for row in rows
    }
    experiments = sorted({row["experiment"] for row in rows})
    reference_steps = {
        row["checkpoint_step"] for row in rows if row["experiment"] == reference
    }
    comparisons = []
    for experiment in experiments:
        if experiment == reference:
            continue
        experiment_steps = {
            row["checkpoint_step"]
            for row in rows
            if row["experiment"] == experiment
        }
        common_steps = sorted(reference_steps & experiment_steps)
        for metric in PRIMARY_METRICS:
            differences = []
            for step in common_steps:
                value = by_experiment_step[(experiment, step)].get(metric)
                baseline = by_experiment_step[(reference, step)].get(metric)
                if value is not None and baseline is not None:
                    differences.append(float(value) - float(baseline))
            summary = describe(differences)
            comparisons.append(
                {
                    "experiment": experiment,
                    "reference_experiment": reference,
                    "metric": metric,
                    "common_checkpoint_count": summary["count"],
                    "mean_paired_difference": summary["mean"],
                    "median_paired_difference": summary["median"],
                    "fraction_difference_positive": (
                        sum(value > 0 for value in differences) / len(differences)
                        if differences
                        else None
                    ),
                }
            )
    return comparisons


def main() -> None:
    args = parse_args()
    root = Path(args.results_root).expanduser().resolve()
    paths = sorted(root.glob("*/checkpoint-*/one_step_qat_optimization_fidelity.json"))
    if not paths:
        raise FileNotFoundError(f"No one-step result JSON files below {root}")
    rows = sorted(
        (flatten(path, root) for path in paths),
        key=lambda row: (row["experiment"], row["checkpoint_step"]),
    )
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["experiment"]].append(row)

    experiment_summary = []
    summary_json = {}
    for experiment, experiment_rows in sorted(grouped.items()):
        record = {
            "experiment": experiment,
            "quantization": experiment_rows[0]["quantization"],
            "checkpoint_count": len(experiment_rows),
            "prediction_sign_agreement_rate": statistics.fmean(
                float(row["prediction_sign_agrees"]) for row in experiment_rows
            ),
            "predicted_decrease_but_actual_increase_rate": statistics.fmean(
                float(row["predicted_decrease_but_actual_increase"])
                for row in experiment_rows
            ),
        }
        nested = {}
        for metric in PRIMARY_METRICS:
            values = [
                float(row[metric])
                for row in experiment_rows
                if row.get(metric) is not None
            ]
            stats = describe(values)
            nested[metric] = stats
            record[f"{metric}_mean"] = stats["mean"]
            record[f"{metric}_median"] = stats["median"]
        summary_json[experiment] = {
            "quantization": record["quantization"],
            "checkpoint_count": record["checkpoint_count"],
            "prediction_sign_agreement_rate": record[
                "prediction_sign_agreement_rate"
            ],
            "predicted_decrease_but_actual_increase_rate": record[
                "predicted_decrease_but_actual_increase_rate"
            ],
            "metrics": nested,
        }
        experiment_summary.append(record)

    paired = paired_comparisons(rows, args.reference_experiment)
    output_dir = (
        Path(args.output_dir).expanduser().resolve() if args.output_dir else root
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "checkpoint_metrics.csv", rows)
    write_csv(output_dir / "experiment_summary.csv", experiment_summary)
    write_csv(output_dir / "paired_vs_w4.csv", paired)
    payload = {
        "reference_experiment": args.reference_experiment,
        "interpretation": {
            "actual_loss_delta": "smaller is a better same-batch optimizer step",
            "first_order_residual": (
                "actual minus STE first-order prediction; positive means the forward "
                "improvement fell short of the surrogate prediction"
            ),
            "prediction_relative_error": "smaller means better local model fidelity",
            "trust_ratio_actual_over_predicted": (
                "near one is ideal when both changes are negative"
            ),
            "quantized_weight_forward_change_effect": (
                "positive means changing Q(W) raised loss conditional on all other "
                "post-step parameters"
            ),
            "paired_difference": "experiment value minus W4 at the same checkpoint",
        },
        "experiments": summary_json,
        "paired_comparisons": paired,
    }
    json_path = output_dir / "optimization_fidelity_summary.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    print(f"Read {len(rows)} checkpoints from {len(grouped)} experiments")
    print(f"Wrote {json_path}")


if __name__ == "__main__":
    main()
