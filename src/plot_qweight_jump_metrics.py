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
    records_with_layers = []
    baseline = None
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record.get("baseline", False):
                baseline = record
                continue
            records_with_layers.append(record)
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

    final = records_with_layers[-1]
    comparisons = sum(
        float(record.get("estimated_direction_history_comparison_count", 0.0))
        for record in records
    )
    reversals = sum(
        float(record.get("estimated_reversal_event_count", 0.0))
        for record in records
    )
    exact_flipbacks = sum(
        float(record.get("exact_flipback_fraction_given_direction_history", 0.0))
        * float(record.get("estimated_direction_history_comparison_count", 0.0))
        for record in records
    )
    transitions = sum(
        float(record.get("estimated_transition_count", 0.0))
        for record in records
    )
    summary = {
        "source_jsonl": str(jsonl_path),
        "baseline_step": baseline.get("step") if baseline else None,
        "last_step": final["step"],
        "tracked_snapshots": len(records),
        "tracked_optimizer_steps": sum(
            int(record.get("steps_since_snapshot", 1)) for record in records
        ),
        "snapshot_interval_is_one": all(
            int(record.get("steps_since_snapshot", 1)) == 1 for record in records
        ),
        "sampled_weights": final.get("sampled_weights"),
        "represented_weights": final.get("represented_weights"),
        "estimated_transition_count_window": transitions,
        "estimated_direction_comparison_count_window": comparisons,
        "estimated_reversal_count_window": reversals,
        "reversal_fraction_given_direction_history_window": reversals
        / max(1.0, comparisons),
        "exact_flipback_fraction_given_direction_history_window": exact_flipbacks
        / max(1.0, comparisons),
        "transition_fraction_with_direction_history_window": comparisons
        / max(1.0, transitions),
        "mean_transition_rate": sum(
            float(record.get("transition_rate", 0.0)) for record in records
        )
        / len(records),
        "mean_reversal_rate_all_weights": sum(
            float(record.get("reversal_rate_all_weights", 0.0))
            for record in records
        )
        / len(records),
        "final_cumulative_fraction_weights_ever_transitioned": final.get(
            "cumulative_fraction_weights_ever_transitioned"
        ),
        "final_cumulative_fraction_weights_ever_reversed": final.get(
            "cumulative_fraction_weights_ever_reversed"
        ),
        "final_cumulative_reversal_fraction_given_direction_history": final.get(
            "cumulative_reversal_fraction_given_direction_history"
        ),
        "final_cumulative_exact_flipback_fraction_given_direction_history": final.get(
            "cumulative_exact_flipback_fraction_given_direction_history"
        ),
        "final_mean_oscillation_ema": final.get("mean_oscillation_ema"),
        "final_oscillating_weight_fraction_ema": final.get(
            "oscillating_weight_fraction_ema"
        ),
        "oscillation_ema_decay": final.get("oscillation_ema_decay"),
        "oscillation_threshold": final.get("oscillation_threshold"),
    }
    with (output_dir / "qweight_oscillation_summary.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")

    final_layers = final.get("layers", {})
    if final_layers:
        layer_rows = [
            {"layer": layer, **metrics}
            for layer, metrics in sorted(final_layers.items())
        ]
        fieldnames = []
        seen = set()
        for row in layer_rows:
            for key in row:
                if key not in seen:
                    seen.add(key)
                    fieldnames.append(key)
        with (output_dir / "qweight_oscillation_layerwise.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, restval="")
            writer.writeheader()
            writer.writerows(layer_rows)

    import matplotlib.pyplot as plt

    steps = [record["step"] for record in records]
    figure, axes = plt.subplots(5, 1, figsize=(9, 15), sharex=True)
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
    axes[0].plot(
        steps,
        [r.get("reversal_rate_all_weights", 0.0) for r in records],
        marker="o",
        label="direction reversal",
    )
    axes[0].set_ylabel("code transition rate")
    axes[0].legend()

    axes[1].plot(
        steps,
        [r.get("reversal_fraction_given_direction_history", 0.0) for r in records],
        marker="o",
        label="direction reversal",
    )
    axes[1].plot(
        steps,
        [
            r.get("exact_flipback_fraction_given_direction_history", 0.0)
            for r in records
        ],
        marker="o",
        label="exact flip-back",
    )
    axes[1].set_ylabel("fraction of comparable jumps")
    axes[1].legend()

    axes[2].plot(
        steps,
        [r.get("oscillating_weight_fraction_ema", 0.0) for r in records],
        marker="o",
        label="EMA-classified oscillating weights",
    )
    axes[2].plot(
        steps,
        [r.get("cumulative_fraction_weights_ever_reversed", 0.0) for r in records],
        marker="o",
        label="ever reversed in trace",
    )
    axes[2].set_ylabel("weight fraction")
    axes[2].legend()

    axes[3].plot(
        steps,
        [r.get("transition_median_dq_over_dw", 0.0) for r in records],
        marker="o",
        label="median |dQ| / |dW|",
    )
    axes[3].plot(
        steps,
        [r["q_to_w_rms_ratio"] for r in records],
        marker="o",
        label="global RMS ratio",
    )
    axes[3].set_ylabel("Q jump amplification")
    axes[3].legend()

    axes[4].plot(
        steps,
        [r["transition_mean_prior_boundary_over_qstep"] for r in records],
        marker="o",
    )
    axes[4].set_ylabel("prior margin / qstep")
    axes[4].set_xlabel("optimizer step")
    for axis in axes:
        axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_dir / "qweight_jump_metrics.png", dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    main()
