"""Summarize one-step residual directional exposure over checkpoints."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--results_root", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--kappa_floor", type=float, default=0.1)
    return p.parse_args()


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    a = args()
    root, out = Path(a.results_root), Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in root.glob("*/checkpoint-*/one_step_residual_directional_exposure.json"):
        data = json.loads(path.read_text())
        ritz = data["minimum_ritz_pair"]
        exposure = data["actual_residual_exposure"]
        norm = float(ritz["direction_norm"])
        kappa = float(exposure["directional_exposure_kappa_hat"]) / norm**2
        projection = abs(float(exposure["actual_residual_dot_minimum_ritz_direction"])) / norm
        admissible = min(1.0, max(0.0, kappa))
        negative = float(ritz["estimated_minimum_eigenvalue"]) < 0
        rows.append({
            "experiment": data["experiment"],
            "w_bits": data["w_bits"],
            "checkpoint_step": data["checkpoint_step"],
            "minimum_ritz_value": ritz["estimated_minimum_eigenvalue"],
            "negative_curvature_detected": negative,
            "effective_latent_update_rms": exposure["effective_latent_update_rms"],
            "actual_quantized_update_rms": exposure["actual_quantized_update_rms"],
            "actual_residual_rms": exposure["actual_residual_rms"],
            "quantized_to_latent_rms_ratio": exposure["actual_quantized_to_latent_rms_ratio"],
            "direction_norm_recorded": norm,
            "directional_exposure_kappa": kappa,
            "largest_admissible_kappa_capped_at_1": admissible,
            "absolute_residual_projection": projection,
            "meets_kappa_floor": negative and admissible >= a.kappa_floor,
            "source_json": str(path.resolve()),
        })
    rows.sort(key=lambda x: (float(x["w_bits"]), int(x["checkpoint_step"])))
    if not rows:
        raise RuntimeError(f"No completed results under {root}")
    write_csv(out / "directional_exposure_trajectory.csv", rows)

    summaries = []
    for experiment in sorted({r["experiment"] for r in rows}):
        group = [r for r in rows if r["experiment"] == experiment]
        kappas = [float(r["directional_exposure_kappa"]) for r in group]
        admissible = [float(r["largest_admissible_kappa_capped_at_1"]) for r in group]
        projections = [float(r["absolute_residual_projection"]) for r in group]
        ratios = [float(r["quantized_to_latent_rms_ratio"]) for r in group]
        summaries.append({
            "experiment": experiment,
            "w_bits": group[0]["w_bits"],
            "num_checkpoints": len(group),
            "first_step": min(int(r["checkpoint_step"]) for r in group),
            "last_step": max(int(r["checkpoint_step"]) for r in group),
            "negative_curvature_fraction": mean(bool(r["negative_curvature_detected"]) for r in group),
            "common_kappa_lower_bound": min(admissible),
            "kappa_min": min(kappas),
            "kappa_median": median(kappas),
            "kappa_mean": mean(kappas),
            "kappa_max": max(kappas),
            "fraction_meeting_kappa_floor": mean(bool(r["meets_kappa_floor"]) for r in group),
            "median_absolute_residual_projection": median(projections),
            "median_quantized_to_latent_rms_ratio": median(ratios),
        })
    write_csv(out / "directional_exposure_experiment_summary.csv", summaries)
    report = {
        "definition": "kappa_t = d*(v_min^T e_t)^2/||e_t||^2; reported values correct the recorded direction norm",
        "interpretation": "For a one-step local test, the largest kappa allowed by the paper assumption is min(1, kappa_t). A trajectory-wide common lower bound is the minimum over checkpoints.",
        "kappa_floor_for_coverage": a.kappa_floor,
        "num_results": len(rows),
        "experiments": summaries,
    }
    (out / "directional_exposure_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
