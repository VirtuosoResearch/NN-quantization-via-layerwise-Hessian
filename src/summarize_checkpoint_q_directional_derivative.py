"""Summarize checkpoint-reconstructed one-step Q directional derivatives."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_root", required=True)
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict]):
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


def mean(values):
    values = [float(value) for value in values if value is not None]
    return statistics.fmean(values) if values else None


def median(values):
    values = [float(value) for value in values if value is not None]
    return statistics.median(values) if values else None


def load_rows(root: Path):
    rows = []
    for path in root.glob(
        "*/checkpoint-*/checkpoint_q_directional_derivative.json"
    ):
        result = json.loads(path.read_text(encoding="utf-8"))
        if result.get("analysis_version") not in (4, 5):
            continue
        metrics = result["metrics"]
        loss_metrics = result["loss_metrics"]
        rows.append(
            {
                "experiment": result["experiment"],
                "native_qat_baseline": result["native_qat_baseline"],
                "w_bits": result["w_bits"],
                "checkpoint_step": result["checkpoint_step"],
                "diagnostic_data_sha256": result["diagnostic_data_sha256"],
                "num_sequences": result["num_sequences"],
                "block_size": result["block_size"],
                "q_directional_derivative": metrics[
                    "q_directional_derivative"
                ],
                "q_directional_derivative_per_parameter": metrics[
                    "q_directional_derivative_per_parameter"
                ],
                "first_order_q_space_descent": metrics[
                    "first_order_q_space_descent"
                ],
                "delta_q_negative_q_gradient_cosine": metrics[
                    "delta_q_negative_q_gradient_cosine"
                ],
                "q_gradient_energy": metrics["q_gradient_energy"],
                "actual_quantized_update_energy": metrics[
                    "actual_quantized_update_energy"
                ],
                "actual_quantized_update_rms": metrics[
                    "actual_quantized_update_rms"
                ],
                "quantized_to_latent_rms_ratio": metrics[
                    "quantized_to_latent_rms_ratio"
                ],
                "old_model_old_q_loss": loss_metrics[
                    "old_model_old_q_loss"
                ],
                "optimizer_step_pre_loss_minus_recomputed_old_loss": (
                    loss_metrics[
                        "optimizer_step_pre_loss_minus_recomputed_old_loss"
                    ]
                ),
                "old_model_new_q_loss": loss_metrics[
                    "old_model_new_q_loss"
                ],
                "q_only_loss_delta": loss_metrics["q_only_loss_delta"],
                "full_model_loss_delta": loss_metrics[
                    "full_model_loss_delta"
                ],
                "q_taylor_remainder": loss_metrics["q_taylor_remainder"],
                "q_taylor_relative_remainder": loss_metrics[
                    "q_taylor_relative_remainder"
                ],
                "q_finite_to_first_order_ratio": loss_metrics[
                    "q_finite_to_first_order_ratio"
                ],
                "q_first_order_sign_agrees_with_finite_loss_delta": loss_metrics[
                    "q_first_order_sign_agrees_with_finite_loss_delta"
                ],
                "q_only_update_decreases_same_batch_loss": loss_metrics[
                    "q_only_update_decreases_same_batch_loss"
                ],
                "result_json": str(path.resolve()),
            }
        )
    rows.sort(key=lambda row: (row["experiment"], row["checkpoint_step"]))
    return rows


def summarize_experiments(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["experiment"]].append(row)
    output = []
    for experiment, group in sorted(groups.items()):
        output.append(
            {
                "experiment": experiment,
                "native_qat_baseline": group[0]["native_qat_baseline"],
                "w_bits": group[0]["w_bits"],
                "num_checkpoints": len(group),
                "first_checkpoint": min(
                    row["checkpoint_step"] for row in group
                ),
                "last_checkpoint": max(
                    row["checkpoint_step"] for row in group
                ),
                "mean_q_directional_derivative": mean(
                    row["q_directional_derivative"] for row in group
                ),
                "median_q_directional_derivative": median(
                    row["q_directional_derivative"] for row in group
                ),
                "median_q_directional_derivative_per_parameter": median(
                    row["q_directional_derivative_per_parameter"]
                    for row in group
                ),
                "fraction_checkpoints_first_order_q_space_descent": mean(
                    row["first_order_q_space_descent"] for row in group
                ),
                "mean_delta_q_negative_q_gradient_cosine": mean(
                    row["delta_q_negative_q_gradient_cosine"] for row in group
                ),
                "median_delta_q_negative_q_gradient_cosine": median(
                    row["delta_q_negative_q_gradient_cosine"] for row in group
                ),
                "median_actual_quantized_update_rms": median(
                    row["actual_quantized_update_rms"] for row in group
                ),
                "mean_q_only_loss_delta": mean(
                    row["q_only_loss_delta"] for row in group
                ),
                "median_q_only_loss_delta": median(
                    row["q_only_loss_delta"] for row in group
                ),
                "fraction_q_only_updates_decrease_same_batch_loss": mean(
                    row["q_only_update_decreases_same_batch_loss"]
                    for row in group
                ),
                "fraction_first_order_sign_agreement": mean(
                    row[
                        "q_first_order_sign_agrees_with_finite_loss_delta"
                    ]
                    for row in group
                ),
                "mean_q_taylor_remainder": mean(
                    row["q_taylor_remainder"] for row in group
                ),
                "median_q_taylor_remainder": median(
                    row["q_taylor_remainder"] for row in group
                ),
                "median_q_taylor_relative_remainder": median(
                    row["q_taylor_relative_remainder"] for row in group
                ),
                "median_q_finite_to_first_order_ratio": median(
                    row["q_finite_to_first_order_ratio"] for row in group
                ),
                "max_abs_pre_step_loss_replay_error": max(
                    abs(
                        row[
                            "optimizer_step_pre_loss_minus_recomputed_old_loss"
                        ]
                    )
                    for row in group
                ),
            }
        )
    return output


def paired_rows(rows):
    by_step = {
        (row["experiment"], row["checkpoint_step"]): row for row in rows
    }
    pairs = (
        (
            "W1",
            "large-llama-3-1b-aqg-w1a16-sigma0.25-scaleTrue",
            "large-llama-3-1b-ste-w1a16",
        ),
        (
            "W1.58",
            "large-llama-3-1b-aqg-w1.58a16-sigma0.25-scaleTrue",
            "large-llama-3-1b-ste-stretched-elastic-v3-w1.58a16",
        ),
        (
            "W2-sigma0.15",
            "large-llama-3-1b-aqg-w2a16-sigma0.15-scaleTrue",
            "large-llama-3-1b-ste-w2a16",
        ),
        (
            "W2-sigma0.25",
            "large-llama-3-1b-aqg-w2a16-sigma0.25-scaleTrue",
            "large-llama-3-1b-ste-w2a16",
        ),
    )
    output = []
    for label, aqg_name, ste_name in pairs:
        steps = sorted(
            {
                step
                for experiment, step in by_step
                if experiment == aqg_name
            }
            & {
                step
                for experiment, step in by_step
                if experiment == ste_name
            }
        )
        for step in steps:
            aqg = by_step[(aqg_name, step)]
            ste = by_step[(ste_name, step)]
            data_match = (
                aqg["diagnostic_data_sha256"]
                == ste["diagnostic_data_sha256"]
            )
            if not data_match:
                print(
                    f"Skip unmatched diagnostic batch for "
                    f"{label}/checkpoint-{step}"
                )
                continue
            aqg_cosine = aqg["delta_q_negative_q_gradient_cosine"]
            ste_cosine = ste["delta_q_negative_q_gradient_cosine"]
            output.append(
                {
                    "label": label,
                    "checkpoint_step": step,
                    "diagnostic_data_match": data_match,
                    "aqg_q_directional_derivative": aqg[
                        "q_directional_derivative"
                    ],
                    "ste_q_directional_derivative": ste[
                        "q_directional_derivative"
                    ],
                    "aqg_q_directional_derivative_per_parameter": aqg[
                        "q_directional_derivative_per_parameter"
                    ],
                    "ste_q_directional_derivative_per_parameter": ste[
                        "q_directional_derivative_per_parameter"
                    ],
                    "aqg_first_order_q_space_descent": aqg[
                        "first_order_q_space_descent"
                    ],
                    "ste_first_order_q_space_descent": ste[
                        "first_order_q_space_descent"
                    ],
                    "aqg_delta_q_negative_q_gradient_cosine": aqg_cosine,
                    "ste_delta_q_negative_q_gradient_cosine": ste_cosine,
                    "aqg_minus_ste_negative_gradient_cosine": (
                        aqg_cosine - ste_cosine
                        if aqg_cosine is not None and ste_cosine is not None
                        else None
                    ),
                    "aqg_actual_quantized_update_rms": aqg[
                        "actual_quantized_update_rms"
                    ],
                    "ste_actual_quantized_update_rms": ste[
                        "actual_quantized_update_rms"
                    ],
                    "aqg_q_only_loss_delta": aqg["q_only_loss_delta"],
                    "ste_q_only_loss_delta": ste["q_only_loss_delta"],
                    "aqg_minus_ste_q_only_loss_delta": (
                        aqg["q_only_loss_delta"] - ste["q_only_loss_delta"]
                    ),
                    "aqg_q_taylor_remainder": aqg[
                        "q_taylor_remainder"
                    ],
                    "ste_q_taylor_remainder": ste[
                        "q_taylor_remainder"
                    ],
                    "aqg_q_taylor_relative_remainder": aqg[
                        "q_taylor_relative_remainder"
                    ],
                    "ste_q_taylor_relative_remainder": ste[
                        "q_taylor_relative_remainder"
                    ],
                    "aqg_q_only_update_decreases_same_batch_loss": aqg[
                        "q_only_update_decreases_same_batch_loss"
                    ],
                    "ste_q_only_update_decreases_same_batch_loss": ste[
                        "q_only_update_decreases_same_batch_loss"
                    ],
                }
            )
    return output


def summarize_pairs(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["label"]].append(row)
    output = []
    for label, group in sorted(groups.items()):
        output.append(
            {
                "label": label,
                "num_checkpoint_pairs": len(group),
                "first_checkpoint": min(
                    row["checkpoint_step"] for row in group
                ),
                "last_checkpoint": max(
                    row["checkpoint_step"] for row in group
                ),
                "aqg_fraction_checkpoints_first_order_descent": mean(
                    row["aqg_first_order_q_space_descent"] for row in group
                ),
                "ste_fraction_checkpoints_first_order_descent": mean(
                    row["ste_first_order_q_space_descent"] for row in group
                ),
                "aqg_median_negative_gradient_cosine": median(
                    row["aqg_delta_q_negative_q_gradient_cosine"]
                    for row in group
                ),
                "ste_median_negative_gradient_cosine": median(
                    row["ste_delta_q_negative_q_gradient_cosine"]
                    for row in group
                ),
                "median_aqg_minus_ste_negative_gradient_cosine": median(
                    row["aqg_minus_ste_negative_gradient_cosine"]
                    for row in group
                ),
                "fraction_checkpoints_aqg_has_larger_negative_gradient_cosine": mean(
                    row["aqg_minus_ste_negative_gradient_cosine"] > 0.0
                    for row in group
                    if row["aqg_minus_ste_negative_gradient_cosine"] is not None
                ),
                "aqg_mean_q_only_loss_delta": mean(
                    row["aqg_q_only_loss_delta"] for row in group
                ),
                "ste_mean_q_only_loss_delta": mean(
                    row["ste_q_only_loss_delta"] for row in group
                ),
                "fraction_checkpoints_aqg_has_more_negative_q_only_loss_delta": mean(
                    row["aqg_minus_ste_q_only_loss_delta"] < 0.0
                    for row in group
                ),
                "aqg_mean_q_taylor_remainder": mean(
                    row["aqg_q_taylor_remainder"] for row in group
                ),
                "ste_mean_q_taylor_remainder": mean(
                    row["ste_q_taylor_remainder"] for row in group
                ),
                "aqg_median_q_taylor_relative_remainder": median(
                    row["aqg_q_taylor_relative_remainder"] for row in group
                ),
                "ste_median_q_taylor_relative_remainder": median(
                    row["ste_q_taylor_relative_remainder"] for row in group
                ),
            }
        )
    return output


def main():
    args = parse_args()
    root = Path(args.results_root).expanduser().resolve()
    rows = load_rows(root)
    if not rows:
        raise RuntimeError(f"No analysis-version-4/5 results under {root}")
    experiments = summarize_experiments(rows)
    pairs = paired_rows(rows)
    pair_summary = summarize_pairs(pairs)
    write_csv(root / "checkpoint_q_directional_trajectory.csv", rows)
    write_csv(root / "checkpoint_q_directional_experiment_summary.csv", experiments)
    write_csv(root / "checkpoint_q_directional_aqg_ste_pairs.csv", pairs)
    write_csv(root / "checkpoint_q_directional_aqg_ste_summary.csv", pair_summary)
    print(json.dumps(pair_summary, indent=2))


if __name__ == "__main__":
    main()
