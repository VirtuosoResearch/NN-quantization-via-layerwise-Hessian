"""Plot STE W1/W2/W4 training loss from checkpoint Trainer states."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import deque
from pathlib import Path
from typing import Any


DEFAULT_EXPERIMENTS = (
    ("W1", "large-llama-3-1b-ste-w1a16"),
    ("W2", "large-llama-3-1b-ste-w2a16"),
    ("W4", "large-llama-3-1b-ste-w4a16"),
)
CHECKPOINT_PATTERN = re.compile(r"checkpoint-(\d+)$")


def latest_trainer_state(experiment_dir: Path) -> Path:
    """Return trainer_state.json from the highest complete checkpoint."""
    candidates: list[tuple[int, Path]] = []
    for checkpoint_dir in experiment_dir.glob("checkpoint-*"):
        match = CHECKPOINT_PATTERN.fullmatch(checkpoint_dir.name)
        state_path = checkpoint_dir / "trainer_state.json"
        if match and state_path.is_file():
            candidates.append((int(match.group(1)), state_path))
    if not candidates:
        raise FileNotFoundError(
            f"No checkpoint-STEP/trainer_state.json found under {experiment_dir}"
        )
    return max(candidates, key=lambda item: item[0])[1]


def moving_average(values: list[float], window: int) -> list[float]:
    queue: deque[float] = deque()
    running_sum = 0.0
    averages = []
    for value in values:
        queue.append(value)
        running_sum += value
        if len(queue) > window:
            running_sum -= queue.popleft()
        averages.append(running_sum / len(queue))
    return averages


def load_loss_history(
    label: str, experiment_dir: Path, smoothing_window: int
) -> tuple[list[dict[str, Any]], Path]:
    state_path = latest_trainer_state(experiment_dir)
    with state_path.open("r", encoding="utf-8") as handle:
        state = json.load(handle)

    # A resumed Trainer state can contain repeated records for a step. Keep the
    # final loss record so that each optimizer step occurs once in the CSV/plot.
    by_step: dict[int, dict[str, Any]] = {}
    for record in state.get("log_history", []):
        if "step" not in record or "loss" not in record:
            continue
        step = int(record["step"])
        by_step[step] = {
            "experiment": label,
            "step": step,
            "loss": float(record["loss"]),
            "learning_rate": record.get("learning_rate", ""),
            "grad_norm": record.get("grad_norm", ""),
            "epoch": record.get("epoch", ""),
            "source_trainer_state": str(state_path),
        }

    records = [by_step[step] for step in sorted(by_step)]
    if not records:
        raise ValueError(f"No per-step loss records found in {state_path}")
    smoothed = moving_average([row["loss"] for row in records], smoothing_window)
    for row, value in zip(records, smoothed):
        row["smoothed_loss"] = value
    return records, state_path


def parse_run(value: str) -> tuple[str, Path]:
    try:
        label, experiment_dir = value.split("=", 1)
    except ValueError as error:
        raise argparse.ArgumentTypeError("--run must be LABEL=EXPERIMENT_DIR") from error
    if not label or not experiment_dir:
        raise argparse.ArgumentTypeError("--run must be LABEL=EXPERIMENT_DIR")
    return label, Path(experiment_dir)


def summarize_intervals(
    records: list[dict[str, Any]], interval: int
) -> list[dict[str, Any]]:
    """Summarize complete, non-overlapping optimizer-step intervals."""
    by_step = {int(row["step"]): row for row in records}
    last_complete_step = int(records[-1]["step"]) // interval * interval
    summaries = []
    for checkpoint_step in range(interval, last_complete_step + 1, interval):
        window_start = checkpoint_step - interval + 1
        window = [
            by_step[step]
            for step in range(window_start, checkpoint_step + 1)
            if step in by_step
        ]
        if not window:
            continue
        losses = [float(row["loss"]) for row in window]
        mean_loss = sum(losses) / len(losses)
        variance = sum((loss - mean_loss) ** 2 for loss in losses) / len(losses)
        endpoint = by_step.get(checkpoint_step)
        summaries.append(
            {
                "experiment": records[0]["experiment"],
                "checkpoint_step": checkpoint_step,
                "window_start_step": window_start,
                "window_end_step": checkpoint_step,
                "num_logged_steps": len(window),
                "mean_loss": mean_loss,
                "std_loss": math.sqrt(variance),
                "min_loss": min(losses),
                "max_loss": max(losses),
                "loss_at_checkpoint_step": endpoint["loss"] if endpoint else "",
                "learning_rate_at_checkpoint_step": (
                    endpoint["learning_rate"] if endpoint else ""
                ),
                "source_trainer_state": records[0]["source_trainer_state"],
            }
        )
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint_root",
        type=Path,
        default=Path("/scratch/zhang_zhens_neu/QAT/checkpoint"),
        help="Root containing the default W1/W2/W4 experiment directories.",
    )
    parser.add_argument(
        "--run",
        action="append",
        type=parse_run,
        default=None,
        metavar="LABEL=EXPERIMENT_DIR",
        help="Custom run; repeat for multiple curves. Overrides the defaults.",
    )
    parser.add_argument("--smoothing_window", type=int, default=200)
    parser.add_argument(
        "--summary_interval",
        type=int,
        default=2000,
        help="Optimizer steps per non-overlapping CSV summary interval.",
    )
    parser.add_argument(
        "--output_dir", type=Path, default=Path("results/ste_training_curves")
    )
    args = parser.parse_args()
    if args.smoothing_window < 1:
        parser.error("--smoothing_window must be at least 1")
    if args.summary_interval < 1:
        parser.error("--summary_interval must be at least 1")

    runs = args.run or [
        (label, args.checkpoint_root / experiment)
        for label, experiment in DEFAULT_EXPERIMENTS
    ]
    all_records: list[dict[str, Any]] = []
    histories: list[tuple[str, list[dict[str, Any]]]] = []
    for label, experiment_dir in runs:
        records, state_path = load_loss_history(
            label, experiment_dir, args.smoothing_window
        )
        histories.append((label, records))
        all_records.extend(records)
        print(
            f"{label}: {len(records)} loss records, steps "
            f"{records[0]['step']}--{records[-1]['step']} from {state_path}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "ste_w1_w2_w4_training_loss.csv"
    fieldnames = (
        "experiment",
        "step",
        "loss",
        "smoothed_loss",
        "learning_rate",
        "grad_norm",
        "epoch",
        "source_trainer_state",
    )
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_records)

    interval_records = []
    for _, records in histories:
        interval_records.extend(summarize_intervals(records, args.summary_interval))
    interval_csv_path = (
        args.output_dir
        / f"ste_w1_w2_w4_training_loss_every_{args.summary_interval}_steps.csv"
    )
    interval_fieldnames = (
        "experiment",
        "checkpoint_step",
        "window_start_step",
        "window_end_step",
        "num_logged_steps",
        "mean_loss",
        "std_loss",
        "min_loss",
        "max_loss",
        "loss_at_checkpoint_step",
        "learning_rate_at_checkpoint_step",
        "source_trainer_state",
    )
    with interval_csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=interval_fieldnames)
        writer.writeheader()
        writer.writerows(interval_records)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"W1": "#D55E00", "W2": "#0072B2", "W4": "#009E73"}
    figure, axis = plt.subplots(figsize=(10, 5.8))
    for curve_index, (label, records) in enumerate(histories):
        color = colors.get(label, f"C{curve_index}")
        steps = [row["step"] for row in records]
        losses = [row["loss"] for row in records]
        smoothed_losses = [row["smoothed_loss"] for row in records]
        axis.plot(steps, losses, color=color, alpha=0.08, linewidth=0.45)
        axis.plot(
            steps,
            smoothed_losses,
            color=color,
            linewidth=1.8,
            label=f"STE {label}",
        )

    axis.set_title(f"STE Training Curves ({args.smoothing_window}-step moving average)")
    axis.set_xlabel("Optimizer step")
    axis.set_ylabel("Training loss")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    axis.set_xlim(left=0)
    figure.tight_layout()

    png_path = args.output_dir / "ste_w1_w2_w4_training_loss.png"
    pdf_path = args.output_dir / "ste_w1_w2_w4_training_loss.pdf"
    figure.savefig(png_path, dpi=240, bbox_inches="tight")
    figure.savefig(pdf_path, bbox_inches="tight")
    plt.close(figure)
    print(f"Wrote {csv_path}")
    print(f"Wrote {interval_csv_path}")
    print(f"Wrote {png_path}")
    print(f"Wrote {pdf_path}")


if __name__ == "__main__":
    main()
