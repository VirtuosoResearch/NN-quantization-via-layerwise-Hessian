from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Dict, Iterable, Optional


QA_TASKS = (
    "arc_easy",
    "arc_challenge",
    "boolq",
    "piqa",
    "social_iqa",
    "hellaswag",
    "openbookqa",
    "winogrande",
)


def _write_json_atomic(path: Path, value: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")
    temporary_path.replace(path)


def _metric_statistics(values_by_checkpoint: Dict[str, float]) -> Dict:
    values = list(values_by_checkpoint.values())
    if not values:
        raise ValueError("Cannot summarize an empty metric")
    return {
        "values_by_checkpoint": values_by_checkpoint,
        "mean": statistics.fmean(values),
        "std": statistics.pstdev(values),
        "num_checkpoints": len(values),
    }


def _load_checkpoint_result(path: Path) -> Dict:
    with path.open(encoding="utf-8") as handle:
        result = json.load(handle)
    summary = result.get("summary")
    checkpoint = result.get("checkpoint")
    if not isinstance(summary, dict) or not isinstance(checkpoint, dict):
        raise ValueError(f"Missing summary/checkpoint data in {path}")
    checkpoint_dir = Path(checkpoint.get("checkpoint_dir", ""))
    checkpoint_name = checkpoint_dir.name
    if not checkpoint_name.startswith("checkpoint-"):
        raise ValueError(f"Invalid checkpoint directory in {path}: {checkpoint_dir}")
    try:
        checkpoint_step = int(checkpoint_name.removeprefix("checkpoint-"))
    except ValueError as exc:
        raise ValueError(
            f"Non-numeric checkpoint directory in {path}: {checkpoint_dir}"
        ) from exc
    return {
        "path": str(path.resolve()),
        "checkpoint_dir": str(checkpoint_dir),
        "checkpoint_step": checkpoint_step,
        "summary": summary,
    }


def _collect_metric(
    records: Iterable[Dict],
    field: str,
    task: Optional[str] = None,
) -> Dict[str, float]:
    values = {}
    for record in records:
        summary = record["summary"]
        value = summary.get(field)
        if task is not None:
            value = value.get(task) if isinstance(value, dict) else None
        if value is None:
            continue
        values[str(record["checkpoint_step"])] = float(value)
    return values


def _wandb_payload(summary: Dict) -> Dict[str, float]:
    metrics = summary["metrics"]
    payload = {
        "eval/perplexity_mean": metrics["perplexity"]["mean"],
        "eval/perplexity_std": metrics["perplexity"]["std"],
        "eval/test_accuracy_mean": metrics["test_accuracy"]["mean"],
        "eval/test_accuracy_std": metrics["test_accuracy"]["std"],
        "eval/num_checkpoints": summary["num_checkpoints"],
    }
    for task, task_metrics in metrics["qa_accuracy"].items():
        payload[f"eval/{task}/accuracy_mean"] = task_metrics["mean"]
        payload[f"eval/{task}/accuracy_std"] = task_metrics["std"]
    return payload


def summarize_experiment(args: argparse.Namespace) -> None:
    records = sorted(
        (_load_checkpoint_result(Path(path)) for path in args.result_paths),
        key=lambda record: record["checkpoint_step"],
    )
    if len(records) != args.expected_checkpoints:
        raise ValueError(
            f"Expected {args.expected_checkpoints} checkpoint results for "
            f"{args.experiment_name}, found {len(records)}"
        )
    steps = [record["checkpoint_step"] for record in records]
    if len(set(steps)) != len(steps):
        raise ValueError(
            f"Duplicate checkpoint steps for {args.experiment_name}: {steps}"
        )

    perplexity = _collect_metric(records, "perplexity")
    test_accuracy = _collect_metric(records, "test_accuracy")
    if len(perplexity) != len(records) or len(test_accuracy) != len(records):
        raise ValueError(
            f"Every checkpoint for {args.experiment_name} must contain "
            "perplexity and test_accuracy"
        )

    qa_accuracy = {}
    for task in QA_TASKS:
        values = _collect_metric(records, "qa_accuracy", task=task)
        if len(values) != len(records):
            raise ValueError(
                f"Every checkpoint for {args.experiment_name} must contain "
                f"accuracy for {task}"
            )
        qa_accuracy[task] = _metric_statistics(values)

    summary = {
        "experiment_name": args.experiment_name,
        "checkpoint_steps": steps,
        "num_checkpoints": len(records),
        "std_ddof": 0,
        "metrics": {
            "perplexity": _metric_statistics(perplexity),
            "test_accuracy": _metric_statistics(test_accuracy),
            "qa_accuracy": qa_accuracy,
        },
        "checkpoint_results": records,
    }
    output_path = Path(args.output_path).expanduser().resolve()
    _write_json_atomic(output_path, summary)

    print(f"Experiment: {args.experiment_name}")
    print(f"Checkpoint steps: {steps}")
    print(
        "WikiText2 perplexity: "
        f"{summary['metrics']['perplexity']['mean']:.6f} +/- "
        f"{summary['metrics']['perplexity']['std']:.6f}"
    )
    print(
        "QA mean test accuracy: "
        f"{summary['metrics']['test_accuracy']['mean']:.6f} +/- "
        f"{summary['metrics']['test_accuracy']['std']:.6f}"
    )
    for task, metric in qa_accuracy.items():
        print(f"{task}: {metric['mean']:.6f} +/- {metric['std']:.6f}")
    print(f"Summary: {output_path}")

    if args.log_to_wandb:
        try:
            import wandb
        except ImportError as exc:
            raise ImportError("wandb is required when --log_to_wandb is set") from exc
        run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.wandb_run_name,
            job_type="evaluation",
            config={
                "experiment_name": args.experiment_name,
                "checkpoint_steps": steps,
                "num_checkpoints": len(records),
                "std_ddof": 0,
            },
        )
        payload = _wandb_payload(summary)
        run.log(payload)
        run.summary.update(payload)
        run.finish()


def _flatten_summary(summary: Dict) -> Dict:
    metrics = summary["metrics"]
    row = {
        "experiment_name": summary["experiment_name"],
        "checkpoint_steps": ",".join(
            str(step) for step in summary["checkpoint_steps"]
        ),
        "num_checkpoints": summary["num_checkpoints"],
        "perplexity_mean": metrics["perplexity"]["mean"],
        "perplexity_std": metrics["perplexity"]["std"],
        "test_accuracy_mean": metrics["test_accuracy"]["mean"],
        "test_accuracy_std": metrics["test_accuracy"]["std"],
    }
    for task in QA_TASKS:
        task_metrics = metrics["qa_accuracy"][task]
        row[f"{task}_accuracy_mean"] = task_metrics["mean"]
        row[f"{task}_accuracy_std"] = task_metrics["std"]
    return row


def summarize_collection(args: argparse.Namespace) -> None:
    summaries = []
    for path_text in args.summary_paths:
        path = Path(path_text).expanduser().resolve()
        with path.open(encoding="utf-8") as handle:
            summary = json.load(handle)
        summary["summary_path"] = str(path)
        summaries.append(summary)
    summaries.sort(key=lambda summary: summary["experiment_name"])

    output = {
        "num_experiments": len(summaries),
        "std_ddof": 0,
        "experiments": summaries,
    }
    output_json = Path(args.output_json).expanduser().resolve()
    _write_json_atomic(output_json, output)

    rows = [_flatten_summary(summary) for summary in summaries]
    output_csv = Path(args.output_csv).expanduser().resolve()
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    temporary_csv = output_csv.with_name(f".{output_csv.name}.tmp")
    with temporary_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    temporary_csv.replace(output_csv)
    print(f"Experiment summaries: {len(summaries)}")
    print(f"Collection JSON: {output_json}")
    print(f"Collection CSV: {output_csv}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize benchmark evaluation across checkpoints."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    experiment = subparsers.add_parser("experiment")
    experiment.add_argument("--experiment_name", required=True)
    experiment.add_argument("--output_path", required=True)
    experiment.add_argument("--expected_checkpoints", type=int, default=3)
    experiment.add_argument("--log_to_wandb", action="store_true")
    experiment.add_argument("--wandb_project", default="NN-quantization-large")
    experiment.add_argument("--wandb_entity")
    experiment.add_argument("--wandb_run_name")
    experiment.add_argument("result_paths", nargs="+")
    experiment.set_defaults(func=summarize_experiment)

    collection = subparsers.add_parser("collection")
    collection.add_argument("--output_json", required=True)
    collection.add_argument("--output_csv", required=True)
    collection.add_argument("summary_paths", nargs="+")
    collection.set_defaults(func=summarize_collection)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
