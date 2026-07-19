"""Evaluate saved WinQ checkpoints on one fixed loss/boundary probe.

This is a persistence check for the paired intervention in
``analyze_winq_recentering_causal.py``.  Every checkpoint is evaluated on the
same tokens beginning at the source STE checkpoint's saved cursor.  Adjacent
sampled Q(W) changes are also reported.  Because no per-step STE checkpoint
control exists, this trajectory is descriptive and is not itself a causal
comparison.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
from pathlib import Path

import torch
import transformers

from analyze_checkpoint_surrogate_hessian_spectrum import (
    build_checkpoint_streaming_batches,
)
from analyze_one_step_qat_optimization_fidelity import (
    collate_micro_batches,
    mean_fixed_loss,
    selected_handles,
    write_csv,
)
from analyze_winq_gradient_contribution import load_model, load_run_config
from analyze_winq_recentering_causal import (
    boundary_summary,
    make_tracker,
    reset_seed,
    transition_summary,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure fixed-evaluation loss and crossing along WinQ checkpoints."
    )
    parser.add_argument("--source_checkpoint", required=True)
    parser.add_argument("--winq_root", required=True)
    parser.add_argument("--checkpoint_steps", default=None)
    parser.add_argument(
        "--skip_sequences",
        type=int,
        default=8,
        help="Skip the paired experiment's update sequences before evaluation.",
    )
    parser.add_argument("--num_sequences", type=int, default=8)
    parser.add_argument("--micro_batch_size", type=int, default=1)
    parser.add_argument("--block_size", type=int, default=128)
    parser.add_argument("--samples_per_layer", type=int, default=65536)
    parser.add_argument("--include_regex", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cache_dir", default=None)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.num_sequences <= 0 or args.micro_batch_size <= 0:
        parser.error("--num_sequences and --micro_batch_size must be positive")
    if args.skip_sequences < 0:
        parser.error("--skip_sequences must be non-negative")
    if args.block_size <= 1:
        parser.error("--block_size must be greater than one")
    return args


def step_of(path: Path) -> int:
    match = re.fullmatch(r"checkpoint-(\d+)", path.name)
    if match is None:
        raise ValueError(f"Expected checkpoint-<step>: {path}")
    return int(match.group(1))


def discover_checkpoints(root: Path, requested: str | None) -> list[Path]:
    if requested:
        steps = [int(item) for item in requested.replace(",", " ").split()]
        paths = [root / f"checkpoint-{step}" for step in steps]
    else:
        paths = [path for path in root.glob("checkpoint-*") if path.is_dir()]
        paths.sort(key=step_of)
    missing = [str(path) for path in paths if not (path / "model.safetensors").is_file()]
    if missing:
        raise FileNotFoundError(f"Missing model checkpoints: {missing}")
    if not paths:
        raise FileNotFoundError(f"No checkpoint-* directories below {root}")
    return paths


def main() -> None:
    args = parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    source = Path(args.source_checkpoint).expanduser().resolve()
    winq_root = Path(args.winq_root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    winq_checkpoints = discover_checkpoints(winq_root, args.checkpoint_steps)
    paths = [source, *winq_checkpoints]

    run_config, run_config_path = load_run_config(source)
    model_args = run_config["model_args"]
    cache_dir = args.cache_dir or run_config["training_args"].get("cache_dir")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args["input_model_name_or_path"],
        cache_dir=cache_dir,
        model_max_length=int(run_config["training_args"].get("model_max_length", args.block_size)),
        padding_side="right",
        add_bos_token=bool(model_args.get("add_bos_token", False)),
        add_eos_token=bool(model_args.get("add_eos_token", False)),
    )
    raw_blocks, data_cursor = build_checkpoint_streaming_batches(
        run_config,
        tokenizer,
        source,
        args.block_size,
        args.skip_sequences + args.num_sequences,
        cache_dir,
    )
    batches = collate_micro_batches(
        raw_blocks[args.skip_sequences :], args.micro_batch_size
    )

    rows = []
    layer_rows = []
    previous_snapshot = None
    previous_step = None
    source_loss = None
    for index, checkpoint in enumerate(paths):
        step = step_of(checkpoint)
        branch = "source_ste" if index == 0 else "winq"
        print(f"[{index + 1}/{len(paths)}] {branch} checkpoint-{step}")
        reset_seed(args.seed)
        model = load_model(checkpoint, run_config, args.device, cache_dir)
        handles = selected_handles(model, args.include_regex)
        tracker = make_tracker(model, args)
        snapshot = tracker._snapshot()
        boundary, boundary_layers = boundary_summary(snapshot)
        loss, _ = mean_fixed_loss(model, batches, torch.device(args.device))
        if source_loss is None:
            source_loss = loss
        transition = {}
        transition_layers = []
        if previous_snapshot is not None:
            transition, transition_layers = transition_summary(previous_snapshot, snapshot)
        row = {
            "branch": branch,
            "checkpoint": str(checkpoint),
            "step": step,
            "steps_from_source": step - step_of(source),
            "fixed_evaluation_loss": loss,
            "fixed_evaluation_loss_minus_source": loss - source_loss,
            **boundary,
            **{f"adjacent_{key}": value for key, value in transition.items()},
        }
        rows.append(row)
        transition_by_layer = {
            item["layer_name"]: item for item in transition_layers
        }
        for boundary_row in boundary_layers:
            name = boundary_row["layer_name"]
            layer_rows.append(
                {
                    "branch": branch,
                    "step": step,
                    "previous_step": previous_step,
                    **boundary_row,
                    **{
                        f"adjacent_{key}": value
                        for key, value in transition_by_layer.get(name, {}).items()
                        if key != "layer_name"
                    },
                }
            )
        previous_snapshot = snapshot
        previous_step = step
        del tracker, handles, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    record_path = winq_root / "winq_reinitialization.json"
    winq_record = None
    if record_path.is_file():
        with record_path.open(encoding="utf-8") as handle:
            winq_record = json.load(handle)
    winq_rows = rows[1:]
    summary = {
        "analysis_version": 1,
        "source_checkpoint": str(source),
        "winq_root": str(winq_root),
        "run_config": str(run_config_path),
        "winq_reinitialization": winq_record,
        "fixed_evaluation_definition": (
            "All models evaluated on identical tokens beginning at the source "
            "STE checkpoint's saved streaming cursor."
        ),
        "causal_warning": (
            "The saved WinQ trajectory has no matched per-step STE weight "
            "checkpoints. Use this only as persistence evidence; use the paired "
            "fixed-update dose experiment for the causal crossing/loss test."
        ),
        "data_cursor": data_cursor,
        "skipped_update_sequences": args.skip_sequences,
        "evaluation_sequences": args.num_sequences,
        "source": rows[0],
        "first_winq": winq_rows[0],
        "last_winq": winq_rows[-1],
        "minimum_winq_fixed_evaluation_loss": min(
            row["fixed_evaluation_loss"] for row in winq_rows
        ),
        "artifacts": {
            "trajectory_csv": str(output_dir / "winq_recentering_trajectory.csv"),
            "layer_trajectory_csv": str(output_dir / "winq_recentering_layer_trajectory.csv"),
        },
    }
    write_csv(output_dir / "winq_recentering_trajectory.csv", rows)
    write_csv(output_dir / "winq_recentering_layer_trajectory.csv", layer_rows)
    with (output_dir / "winq_recentering_trajectory_summary.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
