"""Summarize LLaMA AQG backward and Gaussian-width ablations."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path


DOWNSTREAM_TASKS = (
    "arc_easy",
    "arc_challenge",
    "boolq",
    "piqa",
    "social_iqa",
    "hellaswag",
    "openbookqa",
    "winogrande",
)


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def final_logged_loss(trainer_state: dict) -> tuple[float, int]:
    losses = [
        (int(row["step"]), float(row["loss"]))
        for row in trainer_state.get("log_history", [])
        if "step" in row and "loss" in row
    ]
    if not losses:
        raise ValueError("trainer_state.json has no logged step loss")
    step, loss = max(losses, key=lambda item: item[0])
    return loss, step


def resolved_backward(training_args: dict) -> tuple[str, str]:
    if training_args.get("qat_baseline") == "ste":
        return "ste", "ste"
    weight = training_args.get("aqg_weight_backward") or "aqg"
    scale = training_args.get("aqg_scale_backward")
    if scale is None:
        scale = (
            "aqg"
            if training_args.get("aqg_analytic_scale_response", True)
            else "frozen"
        )
    return str(weight), str(scale)


def summarize_experiment(
    checkpoint_root: Path,
    results_root: Path,
    experiment: str,
) -> dict:
    experiment_dir = checkpoint_root / experiment
    run_config = load_json(experiment_dir / "large_run_config.json")
    training_args = run_config["training_args"]
    model_args = run_config["model_args"]

    benchmark_paths = sorted(
        (results_root / experiment).glob(
            "checkpoint-*/benchmark_eval_results.json"
        )
    )
    if len(benchmark_paths) != 1:
        raise ValueError(
            f"Expected one benchmark result for {experiment}, found "
            f"{len(benchmark_paths)}"
        )
    benchmark = load_json(benchmark_paths[0])
    final_checkpoint = Path(benchmark["checkpoint"]["checkpoint_dir"])
    final_step = int(final_checkpoint.name.removeprefix("checkpoint-"))
    trainer_state = load_json(final_checkpoint / "trainer_state.json")
    loss, loss_step = final_logged_loss(trainer_state)

    alignment_paths = sorted(
        (results_root / experiment).glob(
            "checkpoint-*/alignment/one_step_actual_update_residual.json"
        )
    )
    gaps = []
    alignment_steps = []
    for path in alignment_paths:
        payload = load_json(path)
        metrics = payload["metrics"]
        gap = metrics.get("normalized_alignment_gap")
        if gap is None:
            d_q = float(metrics["q_directional_derivative"])
            d_sur = float(
                metrics["surrogate_parameter_directional_derivative"]
            )
            denominator = abs(d_q) + abs(d_sur)
            gap = (d_q - d_sur) / denominator if denominator else 0.0
        gaps.append(abs(float(gap)))
        alignment_steps.append(int(payload["checkpoint_step"]))
    if not gaps:
        raise ValueError(f"No alignment-gap results found for {experiment}")

    weight_backward, scale_backward = resolved_backward(training_args)
    summary = benchmark["summary"]
    row = {
        "experiment": experiment,
        "w_bits": int(model_args["w_bits"]),
        "weight_quantizer": model_args.get("weight_quantizer"),
        "weight_backward": weight_backward,
        "scale_backward": scale_backward,
        "sigma_step_ratio": float(
            training_args.get("aqg_sigma_step_ratio", 0.25)
        ),
        "source_checkpoint_step": 40000,
        "final_checkpoint_step": final_step,
        "final_training_loss": loss,
        "final_training_loss_step": loss_step,
        "wikitext2_perplexity": float(summary["perplexity"]),
        "downstream_mean_accuracy": float(summary["test_accuracy"]),
        "mean_absolute_alignment_gap": statistics.fmean(gaps),
        "alignment_checkpoint_count": len(gaps),
        "alignment_checkpoint_steps": " ".join(map(str, alignment_steps)),
        "benchmark_result": str(benchmark_paths[0].resolve()),
    }
    for task in DOWNSTREAM_TASKS:
        row[f"accuracy_{task}"] = float(summary["qa_accuracy"][task])
    return row


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_root", required=True)
    parser.add_argument("--results_root", required=True)
    parser.add_argument("--experiment", action="append", default=[])
    parser.add_argument("--experiment_glob", action="append", default=[])
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--output_json", required=True)
    args = parser.parse_args()

    checkpoint_root = Path(args.checkpoint_root).expanduser().resolve()
    results_root = Path(args.results_root).expanduser().resolve()
    experiments = list(args.experiment)
    for pattern in args.experiment_glob:
        experiments.extend(
            path.name for path in sorted(checkpoint_root.glob(pattern))
            if path.is_dir()
        )
    experiments = sorted(set(experiments))
    if not experiments:
        parser.error("No experiments selected")

    rows = [
        summarize_experiment(checkpoint_root, results_root, experiment)
        for experiment in experiments
    ]
    output_csv = Path(args.output_csv).expanduser().resolve()
    output_json = Path(args.output_json).expanduser().resolve()
    write_csv(output_csv, rows)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output_csv}")
    print(f"Wrote {output_json}")


if __name__ == "__main__":
    main()
