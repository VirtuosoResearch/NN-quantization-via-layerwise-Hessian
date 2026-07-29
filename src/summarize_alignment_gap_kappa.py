"""Aggregate the sampled RMS relation between A_t and nu_t."""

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


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def rms(values) -> float:
    values = [float(value) for value in values]
    return math.sqrt(math.fsum(value * value for value in values) / len(values))


def rms_ratio(numerators, denominators) -> float | None:
    numerator_sq = math.fsum(float(value) ** 2 for value in numerators)
    denominator_sq = math.fsum(
        float(value) ** 2 for value in denominators
    )
    return (
        math.sqrt(numerator_sq / denominator_sq)
        if denominator_sq > 0.0
        else None
    )


def main() -> None:
    args = parse_args()
    root = Path(args.results_root).expanduser().resolve()
    rows = []
    for path in root.rglob("alignment_gap_kappa.json"):
        result = json.loads(path.read_text(encoding="utf-8"))
        if result.get("analysis_version") != 1:
            continue
        metrics = result["metrics"]
        ritz = result["minimum_ritz_pair"]
        alignment_gap = float(metrics["normalized_alignment_gap"])
        nu = float(metrics["projected_update_gap_nu"])
        cosine = float(metrics["projected_update_gap_cosine"])
        rows.append(
            {
                "experiment": result["experiment"],
                "w_bits": result["w_bits"],
                "checkpoint_step": result["checkpoint_step"],
                "native_qat_baseline": result["native_qat_baseline"],
                "effective_qat_baseline": result[
                    "effective_qat_baseline"
                ],
                "diagnostic_data_sha256": result[
                    "diagnostic_data_sha256"
                ],
                "minimum_ritz_value": ritz[
                    "estimated_minimum_eigenvalue"
                ],
                "negative_curvature_detected": ritz[
                    "negative_curvature_detected"
                ],
                "normalized_alignment_gap": alignment_gap,
                "absolute_normalized_alignment_gap": abs(alignment_gap),
                "weight_only_normalized_alignment_gap": metrics[
                    "weight_only_normalized_alignment_gap"
                ],
                "projected_update_gap_nu": nu,
                "absolute_projected_update_gap_nu": abs(nu),
                "update_gap_norm": metrics["update_gap_norm"],
                "update_gap_rms": metrics["update_gap_rms"],
                "projected_update_gap_cosine": cosine,
                "absolute_projected_update_gap_cosine": abs(cosine),
                "single_step_kappa_A": metrics[
                    "single_step_kappa_A"
                ],
                "clip_scaled_projected_update_gap_nu": metrics[
                    "clip_scaled_projected_update_gap_nu"
                ],
                "source_json": str(path.resolve()),
            }
        )
    rows.sort(
        key=lambda row: (
            row["experiment"],
            row["effective_qat_baseline"],
            int(row["checkpoint_step"]),
        )
    )
    if not rows:
        raise RuntimeError(f"No completed results under {root}")
    write_csv(root / "alignment_gap_kappa_trajectory.csv", rows)

    groups = defaultdict(list)
    for row in rows:
        groups[
            (row["experiment"], row["effective_qat_baseline"])
        ].append(row)
    summaries = []
    for (experiment, backward), group in sorted(groups.items()):
        negative_group = [
            row for row in group if row["negative_curvature_detected"]
        ]
        if not negative_group:
            continue
        alignment_gaps = [
            row["normalized_alignment_gap"] for row in negative_group
        ]
        weight_only_gaps = [
            row["weight_only_normalized_alignment_gap"]
            for row in negative_group
        ]
        nus = [
            row["projected_update_gap_nu"] for row in negative_group
        ]
        clipped_nus = [
            row["clip_scaled_projected_update_gap_nu"]
            for row in negative_group
        ]
        cosines = [
            row["projected_update_gap_cosine"]
            for row in negative_group
        ]
        single_step_kappas = [
            float(row["single_step_kappa_A"])
            for row in negative_group
            if row["single_step_kappa_A"] is not None
        ]
        summaries.append(
            {
                "experiment": experiment,
                "w_bits": negative_group[0]["w_bits"],
                "effective_qat_baseline": backward,
                "num_completed_checkpoints": len(group),
                "num_negative_curvature_checkpoints": len(
                    negative_group
                ),
                "first_checkpoint": min(
                    int(row["checkpoint_step"])
                    for row in negative_group
                ),
                "last_checkpoint": max(
                    int(row["checkpoint_step"])
                    for row in negative_group
                ),
                "rms_normalized_alignment_gap": rms(alignment_gaps),
                "median_absolute_normalized_alignment_gap": (
                    statistics.median(
                        abs(float(value)) for value in alignment_gaps
                    )
                ),
                "rms_projected_update_gap_nu": rms(nus),
                "pooled_one_step_kappa_A_hat": rms_ratio(
                    nus, alignment_gaps
                ),
                "kappa_A_hat": rms_ratio(nus, alignment_gaps),
                "weight_only_kappa_A_hat": rms_ratio(
                    nus, weight_only_gaps
                ),
                "clip_scaled_kappa_A_hat": rms_ratio(
                    clipped_nus, alignment_gaps
                ),
                "rms_projected_update_gap_cosine": rms(cosines),
                "cosine_normalized_kappa_A_control": rms_ratio(
                    cosines, alignment_gaps
                ),
                "minimum_single_step_kappa_A": (
                    min(single_step_kappas)
                    if single_step_kappas
                    else None
                ),
                "median_single_step_kappa_A": (
                    statistics.median(single_step_kappas)
                    if single_step_kappas
                    else None
                ),
            }
        )
    write_csv(root / "alignment_gap_kappa_summary.csv", summaries)
    report = {
        "sampled_relation": (
            "Each row is an exact T=1 local test with "
            "kappa_A,t=|nu_t|/|A_t|. pooled_one_step_kappa_A_hat="
            "sqrt(sum_t nu_t^2/sum_t A_t^2) pools independent checkpoint "
            "tests where the estimated minimum Ritz value is negative."
        ),
        "units_warning": (
            "A_t is dimensionless and nu_t has quantized-weight units, so "
            "kappa_A_hat has quantized-weight units. A numerical value such "
            "as 0.1 is not invariant to a rescaling of the weight coordinate."
        ),
        "sampling_warning": (
            "The rows are independent one-step reconstructions at saved "
            "checkpoints, and each checkpoint has its own local minimum Ritz "
            "direction. They test T=1 instances and a pooled checkpoint "
            "relation; they are not consecutive iterates using one fixed "
            "v_min from one reference q_s. An exact T>1 test requires a local "
            "rollout that keeps the reference v_min fixed."
        ),
        "dimensionless_control": (
            "cosine_normalized_kappa_A_control replaces nu_t by "
            "nu_t/||DeltaQ_t+eta*g_Q,t||_2. It is a scale-free diagnostic, "
            "not the kappa_A in the stated assumption."
        ),
        "num_rows": len(rows),
        "groups": summaries,
    }
    (root / "alignment_gap_kappa_summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
