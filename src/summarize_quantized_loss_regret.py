"""Aggregate fixed-grid quantized-loss-regret diagnostics across checkpoints."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from analyze_one_step_qat_optimization_fidelity import write_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_root", required=True)
    return parser.parse_args()


def linear_slope(rows: list[dict], key: str):
    pairs = [
        (float(row["checkpoint_step"]), float(row[key]))
        for row in rows
        if row.get(key) is not None and math.isfinite(float(row[key]))
    ]
    if len(pairs) < 2:
        return None
    x_mean = sum(x for x, _ in pairs) / len(pairs)
    y_mean = sum(y for _, y in pairs) / len(pairs)
    denominator = sum((x - x_mean) ** 2 for x, _ in pairs)
    if denominator == 0:
        return None
    return sum((x - x_mean) * (y - y_mean) for x, y in pairs) / denominator


def endpoint_ratio(first, last, key):
    start = first.get(key)
    end = last.get(key)
    if start is None or end is None or abs(float(start)) < 1e-30:
        return None
    return float(end) / float(start)


def main() -> None:
    args = parse_args()
    root = Path(args.results_root).expanduser().resolve()
    json_paths = sorted(root.glob("**/quantized_loss_regret.json"))
    if not json_paths:
        raise FileNotFoundError(f"No quantized_loss_regret.json below {root}")

    overview_rows = []
    sample_rows = []
    controls = []
    for path in json_paths:
        with path.open(encoding="utf-8") as handle:
            result = json.load(handle)
        common = {
            "experiment": result["experiment"],
            "checkpoint_step": result["checkpoint_step"],
            "w_bits": result["w_bits"],
            "weight_quantizer": result.get("weight_quantizer"),
            "evaluation_dtype": result["evaluation_dtype"],
            "num_trials": result["num_trials"],
            "result_json": str(path),
        }
        control = result["implementation_controls"]
        controls.append(
            {
                **common,
                "all_nonquantized_parameters_restored": control[
                    "all_nonquantized_parameters_restored"
                ],
                "all_lambda_one_endpoints_reconstructed": control[
                    "all_lambda_one_endpoints_reconstructed"
                ],
                "maximum_nonquantized_restore_error": control[
                    "maximum_nonquantized_restore_error"
                ],
                "maximum_endpoint_reconstruction_error": control[
                    "maximum_endpoint_reconstruction_error"
                ],
            }
        )
        for domain, aggregate in result["aggregate"].items():
            overview_rows.append({**common, **aggregate, "domain": domain})
        for sample in result["samples"]:
            sample_rows.append({**common, **sample})

    overview_rows.sort(
        key=lambda row: (row["experiment"], row["domain"], row["checkpoint_step"])
    )
    sample_rows.sort(
        key=lambda row: (
            row["experiment"],
            row["checkpoint_step"],
            row["trial"],
            row["domain"],
        )
    )
    groups = defaultdict(list)
    for row in overview_rows:
        groups[(row["experiment"], row["domain"])].append(row)

    trajectory_rows = []
    for (experiment, domain), rows in sorted(groups.items()):
        rows.sort(key=lambda row: row["checkpoint_step"])
        first, last = rows[0], rows[-1]
        trajectory_rows.append(
            {
                "experiment": experiment,
                "w_bits": first["w_bits"],
                "domain": domain,
                "checkpoints": len(rows),
                "first_step": first["checkpoint_step"],
                "last_step": last["checkpoint_step"],
                "first_mean_jump_energy": first["mean_jump_energy"],
                "last_mean_jump_energy": last["mean_jump_energy"],
                "jump_energy_endpoint_ratio": endpoint_ratio(
                    first, last, "mean_jump_energy"
                ),
                "first_mean_regret": first["mean_quantized_loss_regret"],
                "last_mean_regret": last["mean_quantized_loss_regret"],
                "regret_endpoint_ratio": endpoint_ratio(
                    first, last, "mean_quantized_loss_regret"
                ),
                "first_cancellation_ratio": first[
                    "aggregate_cancellation_ratio"
                ],
                "last_cancellation_ratio": last[
                    "aggregate_cancellation_ratio"
                ],
                "first_energy_weighted_curvature": first[
                    "energy_weighted_jump_aligned_curvature"
                ],
                "last_energy_weighted_curvature": last[
                    "energy_weighted_jump_aligned_curvature"
                ],
                "positive_regret_checkpoint_fraction": sum(
                    float(row["mean_quantized_loss_regret"]) > 0 for row in rows
                )
                / len(rows),
                "jump_energy_slope_per_step": linear_slope(
                    rows, "mean_jump_energy"
                ),
                "regret_slope_per_step": linear_slope(
                    rows, "mean_quantized_loss_regret"
                ),
                "cancellation_ratio_slope_per_step": linear_slope(
                    rows, "aggregate_cancellation_ratio"
                ),
            }
        )

    write_csv(root / "quantized_loss_regret_overview.csv", overview_rows)
    write_csv(root / "quantized_loss_regret_samples_all.csv", sample_rows)
    write_csv(root / "quantized_loss_regret_controls.csv", controls)
    write_csv(root / "quantized_loss_regret_trajectory.csv", trajectory_rows)
    summary = {
        "analysis_version": 1,
        "results_root": str(root),
        "checkpoint_results": len(json_paths),
        "all_controls_pass": all(
            row["all_nonquantized_parameters_restored"]
            and row["all_lambda_one_endpoints_reconstructed"]
            for row in controls
        ),
        "trajectory": trajectory_rows,
        "artifacts": {
            "overview_csv": str(root / "quantized_loss_regret_overview.csv"),
            "samples_csv": str(root / "quantized_loss_regret_samples_all.csv"),
            "controls_csv": str(root / "quantized_loss_regret_controls.csv"),
            "trajectory_csv": str(root / "quantized_loss_regret_trajectory.csv"),
        },
    }
    with (root / "quantized_loss_regret_summary.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
