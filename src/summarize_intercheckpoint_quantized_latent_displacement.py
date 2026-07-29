"""Summarize net latent/quantized displacement over adjacent checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


METRIC_NAMES = (
    "latent_displacement_energy",
    "quantized_displacement_energy",
    "raw_residual_energy",
    "latent_displacement_rms",
    "quantized_displacement_rms",
    "raw_residual_rms",
    "quantized_to_latent_energy_ratio",
    "quantized_to_latent_rms_ratio",
    "residual_to_latent_energy_ratio",
    "residual_to_latent_rms_ratio",
    "delta_q_delta_w_cosine",
    "rms_magnitude_gap",
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--results_root", required=True)
    p.add_argument(
        "--pair",
        action="append",
        default=[],
        metavar="LABEL,NUMERATOR_EXPERIMENT,DENOMINATOR_EXPERIMENT",
        help="Add an interval-matched comparison, for example W1_AQG_vs_STE,aqg_name,ste_name",
    )
    return p.parse_args()


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    keys = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def finite(values):
    return [float(x) for x in values if x is not None and math.isfinite(float(x))]


def mean(values):
    values = finite(values)
    return statistics.fmean(values) if values else None


def median(values):
    values = finite(values)
    return statistics.median(values) if values else None


def ratio(a, b):
    if a is None or b is None or b == 0:
        return None
    return a / b


def load_rows(root: Path):
    rows = []
    pattern = "*/checkpoint-*-to-*/intercheckpoint_quantized_latent_displacement.json"
    for path in sorted(root.glob(pattern)):
        result = json.loads(path.read_text(encoding="utf-8"))
        if result.get("analysis_version") != 1:
            continue
        metrics = result["metrics"]
        row = {
            "experiment": result["experiment"],
            "native_qat_baseline": result.get("native_qat_baseline"),
            "w_bits": result.get("w_bits"),
            "checkpoint_step_a": result["checkpoint_step_a"],
            "checkpoint_step_b": result["checkpoint_step_b"],
            "optimizer_step_gap": result["optimizer_step_gap"],
            "selected_quantized_layers": result["selected_quantized_layers"],
            "dimension": metrics["dimension"],
            "result_json": str(path.resolve()),
        }
        for name in METRIC_NAMES:
            row[name] = metrics.get(name)
        rows.append(row)
    rows.sort(key=lambda x: (x["experiment"], x["checkpoint_step_a"], x["checkpoint_step_b"]))
    return rows


def summarize_experiments(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["experiment"]].append(row)
    output = []
    for experiment, group in sorted(groups.items()):
        group.sort(key=lambda x: (x["checkpoint_step_a"], x["checkpoint_step_b"]))
        first, last = group[0], group[-1]
        row = {
            "experiment": experiment,
            "native_qat_baseline": first["native_qat_baseline"],
            "w_bits": first["w_bits"],
            "num_checkpoint_intervals": len(group),
            "first_checkpoint_step": first["checkpoint_step_a"],
            "last_checkpoint_step": last["checkpoint_step_b"],
        }
        for name in METRIC_NAMES:
            values = [x[name] for x in group]
            row[f"mean_{name}"] = mean(values)
            row[f"median_{name}"] = median(values)
            row[f"last_over_first_{name}"] = ratio(last[name], first[name])
        output.append(row)
    return output


def parse_pairs(specs):
    pairs = []
    for spec in specs:
        fields = [x.strip() for x in spec.split(",")]
        if len(fields) != 3 or not all(fields):
            raise ValueError(f"Invalid --pair {spec!r}; expected LABEL,NUMERATOR,DENOMINATOR")
        pairs.append(tuple(fields))
    return pairs


def compare_pairs(rows, pair_specs):
    by_experiment_interval = {
        (row["experiment"], row["checkpoint_step_a"], row["checkpoint_step_b"]): row
        for row in rows
    }
    paired_rows = []
    summary_rows = []
    metric_subset = (
        "latent_displacement_energy",
        "quantized_displacement_energy",
        "raw_residual_energy",
        "quantized_to_latent_rms_ratio",
        "residual_to_latent_rms_ratio",
        "delta_q_delta_w_cosine",
    )
    for label, numerator, denominator in pair_specs:
        numerator_rows = [r for r in rows if r["experiment"] == numerator]
        comparison = []
        for num in numerator_rows:
            key = (denominator, num["checkpoint_step_a"], num["checkpoint_step_b"])
            den = by_experiment_interval.get(key)
            if den is None:
                continue
            row = {
                "comparison": label,
                "numerator_experiment": numerator,
                "denominator_experiment": denominator,
                "checkpoint_step_a": num["checkpoint_step_a"],
                "checkpoint_step_b": num["checkpoint_step_b"],
            }
            for name in metric_subset:
                row[f"numerator_{name}"] = num[name]
                row[f"denominator_{name}"] = den[name]
                row[f"numerator_over_denominator_{name}"] = ratio(num[name], den[name])
            paired_rows.append(row)
            comparison.append(row)
        if not comparison:
            continue
        summary = {
            "comparison": label,
            "numerator_experiment": numerator,
            "denominator_experiment": denominator,
            "num_matched_intervals": len(comparison),
            "first_checkpoint_step": min(r["checkpoint_step_a"] for r in comparison),
            "last_checkpoint_step": max(r["checkpoint_step_b"] for r in comparison),
        }
        for name in metric_subset:
            values = [r[f"numerator_over_denominator_{name}"] for r in comparison]
            summary[f"mean_ratio_{name}"] = mean(values)
            summary[f"median_ratio_{name}"] = median(values)
        summary["fraction_numerator_has_smaller_raw_residual_energy"] = mean(
            r["numerator_raw_residual_energy"] < r["denominator_raw_residual_energy"]
            for r in comparison
        )
        summary_rows.append(summary)
    return paired_rows, summary_rows


def main():
    args = parse_args()
    root = Path(args.results_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    rows = load_rows(root)
    if not rows:
        raise RuntimeError(f"No completed inter-checkpoint results under {root}")
    experiment_rows = summarize_experiments(rows)
    paired_rows, pair_summary = compare_pairs(rows, parse_pairs(args.pair))
    write_csv(root / "intercheckpoint_displacement_trajectory.csv", rows)
    write_csv(root / "intercheckpoint_displacement_experiment_summary.csv", experiment_rows)
    write_csv(root / "intercheckpoint_displacement_paired_trajectory.csv", paired_rows)
    write_csv(root / "intercheckpoint_displacement_paired_summary.csv", pair_summary)
    print(f"Wrote {len(rows)} intervals from {len(experiment_rows)} experiments to {root}")
    for row in experiment_rows:
        print(
            f"  {row['experiment']}: intervals={row['num_checkpoint_intervals']}, "
            f"median Q/W RMS={row['median_quantized_to_latent_rms_ratio']:.6g}, "
            f"median residual/W RMS={row['median_residual_to_latent_rms_ratio']:.6g}, "
            f"median cos(dQ,dW)={row['median_delta_q_delta_w_cosine']:.6g}"
        )


if __name__ == "__main__":
    main()
