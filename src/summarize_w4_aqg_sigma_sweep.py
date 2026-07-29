#!/usr/bin/env python3
"""Summarize a W4 AQG sigma sweep against same-state STE updates."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_root", type=Path, required=True)
    return parser.parse_args()


def alignment_gap(payload: dict) -> float:
    metrics = payload["metrics"]
    d_q = float(metrics["q_directional_derivative"])
    d_sur = float(metrics["surrogate_parameter_directional_derivative"])
    denominator = abs(d_q) + abs(d_sur)
    if denominator == 0.0:
        raise ValueError("A_t is undefined because D_Q and D_sur are both zero")
    return (d_q - d_sur) / denominator


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def population_std(values: list[float]) -> float:
    mean = sum(values) / len(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))


def main() -> None:
    args = parse_args()
    root = args.results_root.expanduser().resolve()

    ste_by_step: dict[int, float] = {}
    for path in sorted(root.glob("checkpoint-*/backward-ste/one_step_actual_update_residual.json")):
        payload = load_json(path)
        ste_by_step[int(payload["checkpoint_step"])] = alignment_gap(payload)

    rows: list[dict] = []
    for path in sorted(root.glob("checkpoint-*/sigma-*/backward-aqg/one_step_actual_update_residual.json")):
        payload = load_json(path)
        step = int(payload["checkpoint_step"])
        if step not in ste_by_step:
            continue
        sigma = float(payload["aqg_configuration"]["sigma_step_ratio"])
        a_aqg = alignment_gap(payload)
        a_ste = ste_by_step[step]
        rows.append(
            {
                "checkpoint_step": step,
                "sigma_step_ratio": sigma,
                "A_ste": a_ste,
                "A_aqg": a_aqg,
                "absolute_A_difference": abs(a_aqg - a_ste),
            }
        )

    rows.sort(key=lambda row: (float(row["sigma_step_ratio"]), int(row["checkpoint_step"])))
    trajectory_path = root / "w4_aqg_sigma_sweep_trajectory.csv"
    write_csv(trajectory_path, rows)

    grouped: dict[float, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[float(row["sigma_step_ratio"])].append(row)

    summaries: list[dict] = []
    for sigma, group in grouped.items():
        ste_values = [float(row["A_ste"]) for row in group]
        aqg_values = [float(row["A_aqg"]) for row in group]
        differences = [float(row["absolute_A_difference"]) for row in group]
        summaries.append(
            {
                "sigma_step_ratio": sigma,
                "num_checkpoints": len(group),
                "mean_A_ste": sum(ste_values) / len(ste_values),
                "std_A_ste": population_std(ste_values),
                "mean_A_aqg": sum(aqg_values) / len(aqg_values),
                "std_A_aqg": population_std(aqg_values),
                "mean_absolute_A_difference": sum(differences) / len(differences),
                "max_absolute_A_difference": max(differences),
            }
        )

    summaries.sort(
        key=lambda row: (
            float(row["mean_absolute_A_difference"]),
            float(row["sigma_step_ratio"]),
        )
    )
    summary_path = root / "w4_aqg_sigma_sweep_summary.csv"
    write_csv(summary_path, summaries)

    print(f"Wrote {trajectory_path}")
    print(f"Wrote {summary_path}")
    if summaries:
        best = summaries[0]
        print(
            "Best measured sigma by mean |A_aqg-A_ste|: "
            f"sigma={best['sigma_step_ratio']}, "
            f"mean_A_aqg={best['mean_A_aqg']:.6f}, "
            f"mean_A_ste={best['mean_A_ste']:.6f}, "
            f"mean_abs_difference={best['mean_absolute_A_difference']:.6f}, "
            f"num_checkpoints={best['num_checkpoints']}"
        )


if __name__ == "__main__":
    main()
