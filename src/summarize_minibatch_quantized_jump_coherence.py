"""Summarize minibatch quantized-jump coherence results across experiments."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


RESULT_NAME = "minibatch_quantized_jump_coherence.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_root", required=True)
    parser.add_argument("--output_csv", default=None)
    return parser.parse_args()


def scale_row(curve: list[dict], scale: float):
    for row in curve:
        if abs(float(row["step_scale"]) - scale) <= 1e-12:
            return row
    return {}


def main() -> None:
    args = parse_args()
    root = Path(args.results_root).expanduser().resolve()
    paths = sorted(root.rglob(RESULT_NAME))
    if not paths:
        raise FileNotFoundError(f"No {RESULT_NAME} found under {root}")

    rows = []
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            result = json.load(handle)
        main_metrics = result["main_metrics"]
        full_step = scale_row(main_metrics["scale_curve"], 1.0)
        smallest_scale_value = min(
            float(row["step_scale"]) for row in main_metrics["scale_curve"]
        )
        smallest_step = scale_row(main_metrics["scale_curve"], smallest_scale_value)
        rows.append(
            {
                "experiment": result["experiment"],
                "checkpoint_step": result["checkpoint_step"],
                "w_bits": result["w_bits"],
                "weight_quantizer": result["weight_quantizer"],
                "latent_update_coherence": main_metrics[
                    "latent_update_coherence"
                ],
                "quantized_jump_coherence": main_metrics[
                    "quantized_jump_coherence"
                ],
                "jump_over_latent_coherence": main_metrics[
                    "jump_over_latent_coherence"
                ],
                "jump_energy_scaling_gamma": main_metrics[
                    "jump_energy_scaling_gamma"
                ],
                "fp32_fixed_jump_energy_scaling_gamma": result[
                    "all_scaling_gamma"
                ].get("fp32_latent/fixed"),
                "mean_pairwise_latent_update_cosine": main_metrics[
                    "mean_pairwise_latent_update_cosine"
                ],
                "mean_pairwise_quantized_jump_cosine": main_metrics[
                    "mean_pairwise_quantized_jump_cosine"
                ],
                "mean_pairwise_jump_support_jaccard": main_metrics[
                    "mean_pairwise_jump_support_jaccard"
                ],
                "mean_pairwise_opposite_sign_rate": main_metrics[
                    "mean_pairwise_opposite_sign_rate_on_shared_support"
                ],
                "full_step_transition_rate": full_step.get("transition_rate"),
                "full_step_jump_energy": full_step.get("jump_energy"),
                "full_step_latent_update_energy": full_step.get(
                    "latent_update_energy"
                ),
                "full_step_q_to_w_rms_ratio": full_step.get(
                    "q_to_w_rms_ratio"
                ),
                "smallest_step_scale": smallest_scale_value,
                "smallest_step_transition_rate": smallest_step.get(
                    "transition_rate"
                ),
                "smallest_step_jump_energy": smallest_step.get("jump_energy"),
                "result_json": str(path),
            }
        )
    rows.sort(key=lambda row: (row["checkpoint_step"], row["experiment"]))

    output = (
        Path(args.output_csv).expanduser().resolve()
        if args.output_csv
        else root / "jump_coherence_overview.csv"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Found {len(rows)} checkpoint results")
    print(
        "experiment | step | C_Q/C_W | gamma | jump cosine | "
        "support Jaccard | opposite sign"
    )
    for row in rows:
        def shown(key):
            value = row[key]
            return "NA" if value is None else f"{float(value):.6g}"

        print(
            f"{row['experiment']} | {row['checkpoint_step']} | "
            f"{shown('jump_over_latent_coherence')} | "
            f"{shown('jump_energy_scaling_gamma')} | "
            f"{shown('mean_pairwise_quantized_jump_cosine')} | "
            f"{shown('mean_pairwise_jump_support_jaccard')} | "
            f"{shown('mean_pairwise_opposite_sign_rate')}"
        )
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
