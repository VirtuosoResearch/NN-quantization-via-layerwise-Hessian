from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("jsonl")
    parser.add_argument("--output_dir", default=None)
    args = parser.parse_args()
    jsonl_path = Path(args.jsonl)
    output_dir = Path(args.output_dir or jsonl_path.parent)
    output_dir.mkdir(parents=True, exist_ok=True)

    records = []
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if not record.get("baseline", False):
                records.append({k: v for k, v in record.items() if k != "layers"})
    if not records:
        raise ValueError(f"No transition records found in {jsonl_path}")

    with (output_dir / "qweight_jump_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        fieldnames = []
        seen = set()
        for record in records:
            for key in record:
                if key not in seen:
                    seen.add(key)
                    fieldnames.append(key)
        writer = csv.DictWriter(handle, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(records)

    import matplotlib.pyplot as plt

    steps = [record["step"] for record in records]
    figure, axes = plt.subplots(4, 1, figsize=(9, 12), sharex=True)
    axes[0].plot(
        steps,
        [r["transition_rate"] for r in records],
        marker="o",
        label="actual alpha",
    )
    axes[0].plot(
        steps,
        [r["fixed_alpha_transition_rate"] for r in records],
        marker="o",
        label="fixed previous alpha",
    )
    axes[0].set_ylabel("code transition rate")
    axes[0].legend()

    axes[1].plot(
        steps,
        [r.get("transition_median_dq_over_dw", 0.0) for r in records],
        marker="o",
        label="median |dQ| / |dW|",
    )
    axes[1].plot(
        steps,
        [r["q_to_w_rms_ratio"] for r in records],
        marker="o",
        label="global RMS ratio",
    )
    axes[1].set_ylabel("Q jump amplification")
    axes[1].legend()

    axes[2].plot(
        steps,
        [r.get("transition_median_dw_over_qstep", 0.0) for r in records],
        marker="o",
        label="median |dW| / qstep",
    )
    axes[2].plot(
        steps,
        [r["transition_fraction_dw_lt_0p01_qstep"] for r in records],
        marker="o",
        label="fraction |dW| < 0.01 qstep",
    )
    axes[2].plot(
        steps,
        [r["transition_fraction_dw_lt_0p1_qstep"] for r in records],
        marker="o",
        label="fraction |dW| < 0.1 qstep",
    )
    axes[2].set_ylabel("latent move vs qstep")
    axes[2].legend()

    axes[3].plot(
        steps,
        [r["transition_mean_prior_boundary_over_qstep"] for r in records],
        marker="o",
    )
    axes[3].set_ylabel("prior margin / qstep")
    axes[3].set_xlabel("optimizer step")
    for axis in axes:
        axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_dir / "qweight_jump_metrics.png", dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    main()
