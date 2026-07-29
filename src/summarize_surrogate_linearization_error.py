"""Summarize same-state STE/AQG surrogate linearization errors."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_root", required=True)
    return parser.parse_args()


def mean(values):
    values = [float(value) for value in values if value is not None]
    return statistics.fmean(values) if values else None


def median(values):
    values = [float(value) for value in values if value is not None]
    return statistics.median(values) if values else None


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


def load_rows(root: Path) -> list[dict]:
    rows = []
    for path in root.rglob("checkpoint_q_directional_derivative.json"):
        result = json.loads(path.read_text(encoding="utf-8"))
        if result.get("analysis_version", 0) < 7:
            continue
        metrics = result["metrics"]
        q_directional_derivative = metrics[
            "q_directional_derivative"
        ]
        surrogate_directional_derivative = metrics[
            "surrogate_parameter_directional_derivative"
        ]
        sqrt_descent_magnitude_gap = (
            abs(
                math.sqrt(-q_directional_derivative)
                - math.sqrt(-surrogate_directional_derivative)
            )
            if q_directional_derivative <= 0.0
            and surrogate_directional_derivative <= 0.0
            else None
        )
        directional_denominator = (
            abs(q_directional_derivative)
            + abs(surrogate_directional_derivative)
        )
        signed_normalized_directional_residual = (
            (
                q_directional_derivative
                - surrogate_directional_derivative
            )
            / directional_denominator
            if directional_denominator > 0.0
            else 0.0
        )
        rows.append(
            {
                "state_experiment": result["experiment"],
                "checkpoint_step": result["checkpoint_step"],
                "w_bits": result["w_bits"],
                "native_qat_baseline": result["native_qat_baseline"],
                "effective_qat_baseline": result[
                    "effective_qat_baseline"
                ],
                "diagnostic_data_sha256": result[
                    "diagnostic_data_sha256"
                ],
                "q_directional_derivative": q_directional_derivative,
                "surrogate_parameter_directional_derivative": (
                    surrogate_directional_derivative
                ),
                "sqrt_descent_magnitude_gap": (
                    sqrt_descent_magnitude_gap
                ),
                "signed_normalized_directional_residual": (
                    signed_normalized_directional_residual
                ),
                "latent_weight_surrogate_directional_derivative": metrics[
                    "latent_weight_surrogate_directional_derivative"
                ],
                "scale_surrogate_directional_derivative": metrics[
                    "scale_surrogate_directional_derivative"
                ],
                "surrogate_linearization_error": metrics[
                    "surrogate_linearization_error"
                ],
                "absolute_surrogate_linearization_error": metrics[
                    "absolute_surrogate_linearization_error"
                ],
                "symmetric_relative_surrogate_linearization_error": metrics[
                    "symmetric_relative_surrogate_linearization_error"
                ],
                "surrogate_actual_sign_agreement": metrics[
                    "surrogate_actual_sign_agreement"
                ],
                "actual_to_surrogate_directional_derivative_ratio": metrics[
                    "actual_to_surrogate_directional_derivative_ratio"
                ],
                "signed_surrogate_calibration_ratio": metrics[
                    "signed_surrogate_calibration_ratio"
                ],
                "surrogate_calibration_magnitude_ratio": metrics[
                    "surrogate_calibration_magnitude_ratio"
                ],
                "q_gradient_squared_norm": metrics[
                    "q_gradient_squared_norm"
                ],
                "q_gradient_norm": metrics["q_gradient_norm"],
                "actual_quantized_update_norm": metrics[
                    "actual_quantized_update_norm"
                ],
                "q_gradient_aligned_effective_step_size": metrics[
                    "q_gradient_aligned_effective_step_size"
                ],
                "surrogate_equivalent_q_space_step_size": metrics[
                    "surrogate_equivalent_q_space_step_size"
                ],
                "q_gradient_aligned_update_norm": metrics[
                    "q_gradient_aligned_update_norm"
                ],
                "q_gradient_orthogonal_update_norm": metrics[
                    "q_gradient_orthogonal_update_norm"
                ],
                "q_gradient_orthogonal_to_aligned_norm_ratio": metrics[
                    "q_gradient_orthogonal_to_aligned_norm_ratio"
                ],
                "q_gradient_orthogonal_inner_product": metrics[
                    "q_gradient_orthogonal_inner_product"
                ],
                "q_gradient_orthogonal_cosine": metrics[
                    "q_gradient_orthogonal_cosine"
                ],
                "q_step_size_calibration_identity_error": metrics[
                    "q_step_size_calibration_identity_error"
                ],
                "negative_curvature_magnitude": metrics[
                    "negative_curvature_magnitude"
                ],
                "positive_curvature_max": metrics[
                    "positive_curvature_max"
                ],
                "positive_curvature_stability_index": metrics[
                    "positive_curvature_stability_index"
                ],
                "positive_curvature_stability_margin": metrics[
                    "positive_curvature_stability_margin"
                ],
                "negative_curvature_amplification_factor": metrics[
                    "negative_curvature_amplification_factor"
                ],
                "selective_instability_condition": metrics[
                    "selective_instability_condition"
                ],
                "q_hessian_quadratic_form": metrics[
                    "q_hessian_quadratic_form"
                ],
                "negative_q_hessian_quadratic_form": metrics[
                    "negative_q_hessian_quadratic_form"
                ],
                "q_update_hessian_rayleigh_quotient": metrics[
                    "q_update_hessian_rayleigh_quotient"
                ],
                "q_hessian_quadratic_form_per_parameter": metrics[
                    "q_hessian_quadratic_form_per_parameter"
                ],
                "q_hessian_quadratic_form_measured": metrics[
                    "q_hessian_quadratic_form_measured"
                ],
                "actual_quantized_update_rms": metrics[
                    "actual_quantized_update_rms"
                ],
                "effective_latent_update_rms": metrics[
                    "effective_latent_update_rms"
                ],
                "gradient_artifact_root": (
                    result.get("gradient_artifacts") or {}
                ).get("root"),
                "result_json": str(path.resolve()),
            }
        )
    rows.sort(
        key=lambda row: (
            row["state_experiment"],
            row["checkpoint_step"],
            row["effective_qat_baseline"],
        )
    )
    return rows


def summarize_methods(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[
            (
                row["state_experiment"],
                row["effective_qat_baseline"],
            )
        ].append(row)
    output = []
    for (experiment, backward), group in sorted(groups.items()):
        output.append(
            {
                "state_experiment": experiment,
                "w_bits": group[0]["w_bits"],
                "native_qat_baseline": group[0]["native_qat_baseline"],
                "effective_qat_baseline": backward,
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
                "mean_surrogate_parameter_directional_derivative": mean(
                    row["surrogate_parameter_directional_derivative"]
                    for row in group
                ),
                "median_absolute_surrogate_linearization_error": median(
                    row["absolute_surrogate_linearization_error"]
                    for row in group
                ),
                "median_sqrt_descent_magnitude_gap": median(
                    row["sqrt_descent_magnitude_gap"] for row in group
                ),
                "median_signed_normalized_directional_residual": median(
                    row["signed_normalized_directional_residual"]
                    for row in group
                ),
                "median_absolute_normalized_directional_residual": median(
                    abs(row["signed_normalized_directional_residual"])
                    for row in group
                ),
                "median_symmetric_relative_surrogate_linearization_error": (
                    median(
                        row[
                            "symmetric_relative_surrogate_linearization_error"
                        ]
                        for row in group
                    )
                ),
                "mean_symmetric_relative_surrogate_linearization_error": (
                    mean(
                        row[
                            "symmetric_relative_surrogate_linearization_error"
                        ]
                        for row in group
                    )
                ),
                "fraction_surrogate_actual_sign_agreement": mean(
                    row["surrogate_actual_sign_agreement"]
                    for row in group
                ),
                "median_actual_to_surrogate_directional_derivative_ratio": (
                    median(
                        row[
                            "actual_to_surrogate_directional_derivative_ratio"
                        ]
                        for row in group
                    )
                ),
                "median_surrogate_calibration_magnitude_ratio": median(
                    row["surrogate_calibration_magnitude_ratio"]
                    for row in group
                ),
                "median_q_gradient_aligned_effective_step_size": median(
                    row["q_gradient_aligned_effective_step_size"]
                    for row in group
                ),
                "median_surrogate_equivalent_q_space_step_size": median(
                    row["surrogate_equivalent_q_space_step_size"]
                    for row in group
                ),
                "median_q_gradient_orthogonal_update_norm": median(
                    row["q_gradient_orthogonal_update_norm"]
                    for row in group
                ),
                "median_q_gradient_orthogonal_to_aligned_norm_ratio": median(
                    row[
                        "q_gradient_orthogonal_to_aligned_norm_ratio"
                    ]
                    for row in group
                ),
                "median_positive_curvature_stability_index": median(
                    row["positive_curvature_stability_index"]
                    for row in group
                ),
                "median_negative_curvature_amplification_factor": median(
                    row["negative_curvature_amplification_factor"]
                    for row in group
                ),
                "fraction_q_hessian_quadratic_form_measured": mean(
                    row["q_hessian_quadratic_form_measured"]
                    for row in group
                ),
                "median_q_hessian_quadratic_form": median(
                    row["q_hessian_quadratic_form"] for row in group
                ),
                "median_negative_q_hessian_quadratic_form": median(
                    row["negative_q_hessian_quadratic_form"]
                    for row in group
                ),
                "median_q_update_hessian_rayleigh_quotient": median(
                    row["q_update_hessian_rayleigh_quotient"]
                    for row in group
                ),
            }
        )
    return output


def same_state_pairs(rows: list[dict]) -> list[dict]:
    indexed = {
        (
            row["state_experiment"],
            row["checkpoint_step"],
            row["effective_qat_baseline"],
        ): row
        for row in rows
    }
    state_steps = sorted(
        {
            (experiment, step)
            for experiment, step, backward in indexed
            if backward == "ste"
        }
        & {
            (experiment, step)
            for experiment, step, backward in indexed
            if backward == "aqg"
        }
    )
    output = []
    for experiment, step in state_steps:
        ste = indexed[(experiment, step, "ste")]
        aqg = indexed[(experiment, step, "aqg")]
        if (
            ste["diagnostic_data_sha256"]
            != aqg["diagnostic_data_sha256"]
        ):
            raise RuntimeError(
                f"Diagnostic batch mismatch for {experiment}/checkpoint-{step}"
            )
        ste_error = ste[
            "symmetric_relative_surrogate_linearization_error"
        ]
        aqg_error = aqg[
            "symmetric_relative_surrogate_linearization_error"
        ]
        output.append(
            {
                "state_experiment": experiment,
                "w_bits": ste["w_bits"],
                "checkpoint_step": step,
                "diagnostic_data_match": True,
                "ste_q_directional_derivative": ste[
                    "q_directional_derivative"
                ],
                "ste_surrogate_parameter_directional_derivative": ste[
                    "surrogate_parameter_directional_derivative"
                ],
                "ste_sqrt_descent_magnitude_gap": ste[
                    "sqrt_descent_magnitude_gap"
                ],
                "ste_signed_normalized_directional_residual": ste[
                    "signed_normalized_directional_residual"
                ],
                "ste_symmetric_relative_error": ste_error,
                "ste_sign_agreement": ste[
                    "surrogate_actual_sign_agreement"
                ],
                "ste_signed_calibration_ratio": ste[
                    "signed_surrogate_calibration_ratio"
                ],
                "ste_calibration_magnitude_ratio": ste[
                    "surrogate_calibration_magnitude_ratio"
                ],
                "ste_q_gradient_aligned_effective_step_size": ste[
                    "q_gradient_aligned_effective_step_size"
                ],
                "ste_surrogate_equivalent_q_space_step_size": ste[
                    "surrogate_equivalent_q_space_step_size"
                ],
                "ste_q_gradient_orthogonal_update_norm": ste[
                    "q_gradient_orthogonal_update_norm"
                ],
                "ste_q_gradient_orthogonal_to_aligned_norm_ratio": ste[
                    "q_gradient_orthogonal_to_aligned_norm_ratio"
                ],
                "ste_negative_q_hessian_quadratic_form": ste[
                    "negative_q_hessian_quadratic_form"
                ],
                "ste_q_update_hessian_rayleigh_quotient": ste[
                    "q_update_hessian_rayleigh_quotient"
                ],
                "aqg_q_directional_derivative": aqg[
                    "q_directional_derivative"
                ],
                "aqg_surrogate_parameter_directional_derivative": aqg[
                    "surrogate_parameter_directional_derivative"
                ],
                "aqg_sqrt_descent_magnitude_gap": aqg[
                    "sqrt_descent_magnitude_gap"
                ],
                "aqg_signed_normalized_directional_residual": aqg[
                    "signed_normalized_directional_residual"
                ],
                "aqg_symmetric_relative_error": aqg_error,
                "aqg_sign_agreement": aqg[
                    "surrogate_actual_sign_agreement"
                ],
                "aqg_signed_calibration_ratio": aqg[
                    "signed_surrogate_calibration_ratio"
                ],
                "aqg_calibration_magnitude_ratio": aqg[
                    "surrogate_calibration_magnitude_ratio"
                ],
                "aqg_q_gradient_aligned_effective_step_size": aqg[
                    "q_gradient_aligned_effective_step_size"
                ],
                "aqg_surrogate_equivalent_q_space_step_size": aqg[
                    "surrogate_equivalent_q_space_step_size"
                ],
                "aqg_q_gradient_orthogonal_update_norm": aqg[
                    "q_gradient_orthogonal_update_norm"
                ],
                "aqg_q_gradient_orthogonal_to_aligned_norm_ratio": aqg[
                    "q_gradient_orthogonal_to_aligned_norm_ratio"
                ],
                "aqg_negative_q_hessian_quadratic_form": aqg[
                    "negative_q_hessian_quadratic_form"
                ],
                "aqg_q_update_hessian_rayleigh_quotient": aqg[
                    "q_update_hessian_rayleigh_quotient"
                ],
                "aqg_minus_ste_symmetric_relative_error": (
                    aqg_error - ste_error
                ),
                "aqg_over_ste_symmetric_relative_error": (
                    aqg_error / ste_error if ste_error != 0.0 else None
                ),
                "aqg_lowers_symmetric_relative_error": (
                    aqg_error < ste_error
                ),
                "aqg_minus_ste_sqrt_descent_magnitude_gap": (
                    aqg["sqrt_descent_magnitude_gap"]
                    - ste["sqrt_descent_magnitude_gap"]
                    if aqg["sqrt_descent_magnitude_gap"] is not None
                    and ste["sqrt_descent_magnitude_gap"] is not None
                    else None
                ),
                "aqg_lowers_sqrt_descent_magnitude_gap": (
                    aqg["sqrt_descent_magnitude_gap"]
                    < ste["sqrt_descent_magnitude_gap"]
                    if aqg["sqrt_descent_magnitude_gap"] is not None
                    and ste["sqrt_descent_magnitude_gap"] is not None
                    else None
                ),
                "aqg_lowers_absolute_normalized_directional_residual": (
                    abs(aqg["signed_normalized_directional_residual"])
                    < abs(ste["signed_normalized_directional_residual"])
                ),
                "aqg_over_ste_q_gradient_aligned_effective_step_size": (
                    aqg["q_gradient_aligned_effective_step_size"]
                    / ste["q_gradient_aligned_effective_step_size"]
                    if ste["q_gradient_aligned_effective_step_size"]
                    not in (None, 0.0)
                    else None
                ),
                "aqg_over_ste_q_gradient_orthogonal_update_norm": (
                    aqg["q_gradient_orthogonal_update_norm"]
                    / ste["q_gradient_orthogonal_update_norm"]
                    if ste["q_gradient_orthogonal_update_norm"]
                    not in (None, 0.0)
                    else None
                ),
                "aqg_minus_ste_negative_q_hessian_quadratic_form": (
                    aqg["negative_q_hessian_quadratic_form"]
                    - ste["negative_q_hessian_quadratic_form"]
                    if aqg["negative_q_hessian_quadratic_form"] is not None
                    and ste["negative_q_hessian_quadratic_form"] is not None
                    else None
                ),
            }
        )
    return output


def summarize_pairs(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[row["state_experiment"]].append(row)
    output = []
    for experiment, group in sorted(groups.items()):
        output.append(
            {
                "state_experiment": experiment,
                "w_bits": group[0]["w_bits"],
                "num_checkpoint_pairs": len(group),
                "ste_median_symmetric_relative_error": median(
                    row["ste_symmetric_relative_error"] for row in group
                ),
                "aqg_median_symmetric_relative_error": median(
                    row["aqg_symmetric_relative_error"] for row in group
                ),
                "median_aqg_over_ste_symmetric_relative_error": median(
                    row["aqg_over_ste_symmetric_relative_error"]
                    for row in group
                ),
                "fraction_checkpoints_aqg_lowers_error": mean(
                    row["aqg_lowers_symmetric_relative_error"]
                    for row in group
                ),
                "ste_median_sqrt_descent_magnitude_gap": median(
                    row["ste_sqrt_descent_magnitude_gap"]
                    for row in group
                ),
                "aqg_median_sqrt_descent_magnitude_gap": median(
                    row["aqg_sqrt_descent_magnitude_gap"]
                    for row in group
                ),
                "fraction_checkpoints_aqg_lowers_sqrt_descent_magnitude_gap": mean(
                    row["aqg_lowers_sqrt_descent_magnitude_gap"]
                    for row in group
                ),
                "ste_median_signed_normalized_directional_residual": median(
                    row["ste_signed_normalized_directional_residual"]
                    for row in group
                ),
                "aqg_median_signed_normalized_directional_residual": median(
                    row["aqg_signed_normalized_directional_residual"]
                    for row in group
                ),
                "fraction_checkpoints_aqg_lowers_absolute_normalized_directional_residual": mean(
                    row[
                        "aqg_lowers_absolute_normalized_directional_residual"
                    ]
                    for row in group
                ),
                "ste_fraction_sign_agreement": mean(
                    row["ste_sign_agreement"] for row in group
                ),
                "aqg_fraction_sign_agreement": mean(
                    row["aqg_sign_agreement"] for row in group
                ),
                "ste_median_calibration_magnitude_ratio": median(
                    row["ste_calibration_magnitude_ratio"]
                    for row in group
                ),
                "aqg_median_calibration_magnitude_ratio": median(
                    row["aqg_calibration_magnitude_ratio"]
                    for row in group
                ),
                "ste_median_q_gradient_aligned_effective_step_size": median(
                    row["ste_q_gradient_aligned_effective_step_size"]
                    for row in group
                ),
                "aqg_median_q_gradient_aligned_effective_step_size": median(
                    row["aqg_q_gradient_aligned_effective_step_size"]
                    for row in group
                ),
                "ste_median_q_gradient_orthogonal_update_norm": median(
                    row["ste_q_gradient_orthogonal_update_norm"]
                    for row in group
                ),
                "aqg_median_q_gradient_orthogonal_update_norm": median(
                    row["aqg_q_gradient_orthogonal_update_norm"]
                    for row in group
                ),
                "median_aqg_over_ste_q_gradient_aligned_effective_step_size": median(
                    row[
                        "aqg_over_ste_q_gradient_aligned_effective_step_size"
                    ]
                    for row in group
                ),
                "median_aqg_over_ste_q_gradient_orthogonal_update_norm": median(
                    row["aqg_over_ste_q_gradient_orthogonal_update_norm"]
                    for row in group
                ),
                "ste_median_negative_q_hessian_quadratic_form": median(
                    row["ste_negative_q_hessian_quadratic_form"]
                    for row in group
                ),
                "aqg_median_negative_q_hessian_quadratic_form": median(
                    row["aqg_negative_q_hessian_quadratic_form"]
                    for row in group
                ),
                "ste_median_q_update_hessian_rayleigh_quotient": median(
                    row["ste_q_update_hessian_rayleigh_quotient"]
                    for row in group
                ),
                "aqg_median_q_update_hessian_rayleigh_quotient": median(
                    row["aqg_q_update_hessian_rayleigh_quotient"]
                    for row in group
                ),
            }
        )
    return output


def main() -> None:
    args = parse_args()
    root = Path(args.results_root).expanduser().resolve()
    rows = load_rows(root)
    if not rows:
        raise RuntimeError(f"No analysis-version-7 results under {root}")
    methods = summarize_methods(rows)
    pairs = same_state_pairs(rows)
    pair_summary = summarize_pairs(pairs)
    write_csv(root / "surrogate_linearization_trajectory.csv", rows)
    write_csv(root / "surrogate_linearization_method_summary.csv", methods)
    write_csv(root / "surrogate_linearization_same_state_pairs.csv", pairs)
    write_csv(
        root / "surrogate_linearization_same_state_summary.csv",
        pair_summary,
    )
    print(json.dumps(pair_summary, indent=2))


if __name__ == "__main__":
    main()
