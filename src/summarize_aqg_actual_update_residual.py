"""Pair native AQG and STE one-step residual measurements by checkpoint step."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import geometric_mean, median


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--results_root", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--pair", action="append", required=True)
    p.add_argument("--allow_data_mismatch", action="store_true")
    return p.parse_args()


def write_csv(path, rows):
    if not rows:
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)


def main():
    a = parse_args(); root = Path(a.results_root); out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)
    indexed = {}
    for path in root.glob("*/checkpoint-*/one_step_actual_update_residual.json"):
        d = json.loads(path.read_text()); indexed[(d["experiment"], int(d["checkpoint_step"]))] = (d, path)
    rows = []
    for spec in a.pair:
        label, names = spec.split("=", 1); aqg_name, ste_name = names.split(",", 1)
        steps = sorted({s for e, s in indexed if e == aqg_name} & {s for e, s in indexed if e == ste_name})
        for step in steps:
            aqg, ap = indexed[(aqg_name, step)]; ste, sp = indexed[(ste_name, step)]
            match = aqg["diagnostic_data_sha256"] == ste["diagnostic_data_sha256"]
            if not match and not a.allow_data_mismatch:
                raise RuntimeError(f"Diagnostic data mismatch for {label}/checkpoint-{step}")
            am, sm = aqg["metrics"], ste["metrics"]
            row = {"label": label, "checkpoint_step": step, "diagnostic_data_match": match,
                   "aqg_experiment": aqg_name, "ste_experiment": ste_name,
                   "aqg_result": str(ap.resolve()), "ste_result": str(sp.resolve())}
            for key in ("effective_latent_update_energy", "actual_quantized_update_energy",
                        "raw_actual_update_residual_energy", "q_gradient_energy",
                        "ideal_q_space_descent_energy", "descent_residual_energy",
                        "clip_scaled_descent_residual_energy", "effective_latent_update_rms",
                        "actual_quantized_update_rms", "raw_actual_update_residual_rms",
                        "ideal_q_space_descent_rms", "descent_residual_rms",
                        "clip_scaled_descent_residual_rms",
                        "descent_residual_to_ideal_rms_ratio",
                        "quantized_to_latent_rms_ratio"):
                av, sv = float(am[key]), float(sm[key]); row[f"aqg_{key}"] = av; row[f"ste_{key}"] = sv
                row[f"aqg_over_ste_{key}"] = av / sv if sv else None
            row["aqg_lowers_descent_residual_energy"] = am["descent_residual_energy"] < sm["descent_residual_energy"]
            rows.append(row)
    if not rows: raise RuntimeError("No matched AQG/STE checkpoint results")
    rows.sort(key=lambda r: (r["label"], r["checkpoint_step"])); write_csv(out / "aqg_ste_actual_residual_pairs.csv", rows)
    summary = []
    for label in sorted({r["label"] for r in rows}):
        group = [r for r in rows if r["label"] == label]
        ratios = [r["aqg_over_ste_descent_residual_energy"] for r in group]
        clipped_ratios = [r["aqg_over_ste_clip_scaled_descent_residual_energy"] for r in group]
        summary.append({"label": label, "num_checkpoint_pairs": len(group),
                        "first_step": min(r["checkpoint_step"] for r in group),
                        "last_step": max(r["checkpoint_step"] for r in group),
                        "geomean_aqg_over_ste_descent_residual_energy": geometric_mean(ratios),
                        "median_aqg_over_ste_descent_residual_energy": median(ratios),
                        "fraction_checkpoints_aqg_lowers_descent_residual_energy": sum(x < 1 for x in ratios) / len(ratios),
                        "geomean_aqg_over_ste_clip_scaled_descent_residual_energy": geometric_mean(clipped_ratios),
                        "all_diagnostic_data_match": all(r["diagnostic_data_match"] for r in group)})
    write_csv(out / "aqg_ste_actual_residual_summary.csv", summary)
    (out / "aqg_ste_actual_residual_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__": main()
