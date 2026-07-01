"""CLI: run layerwise two_point analysis and write JSON/CSV records."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import List, Optional

import torch

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from analysis.analyze import analyze_layerwise, write_outputs
from config.layerwise import DEFAULT_METRICS_STR, DEFAULT_NUM_BATCHES
from runners.layerwise_large import run_large
from runners.layerwise_support import (
    needs_batches,
    parse_bits,
    prepare_small_model_for_analysis,
    strip_argv_separator,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Layerwise two_point_omega analysis.",
        allow_abbrev=False,
    )
    parser.add_argument("--analysis-path", choices=["small", "large"], required=True)
    parser.add_argument("--metrics", default=DEFAULT_METRICS_STR)
    parser.add_argument("--bits", default=None)
    parser.add_argument("--include-regex", default=None)
    parser.add_argument("--exclude-regex", default=None)
    parser.add_argument("--max-modules", type=int, default=None)
    parser.add_argument("--num-batches", type=int, default=DEFAULT_NUM_BATCHES)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-csv", default=None)
    args, remainder = parser.parse_known_args()
    remainder = strip_argv_separator(remainder)

    if args.analysis_path == "small":
        from config import parse_args_with_format

        small_parser = argparse.ArgumentParser(allow_abbrev=False)
        small_parser.add_argument("--config_format", default="base", choices=["base"])
        small_namespace, small_remainder = small_parser.parse_known_args(remainder)
        args.small_args = parse_args_with_format(
            format=small_namespace.config_format,
            base_parser=small_parser,
            args=small_remainder,
            namespace=small_namespace,
        )
    else:
        large_parser = argparse.ArgumentParser(allow_abbrev=False)
        large_parser.add_argument("--input_model_name_or_path", required=True)
        large_parser.add_argument("--train_jsonl", default=None)
        large_parser.add_argument("--eval_jsonl", default=None)
        large_parser.add_argument("--eval_holdout_records", type=int, default=10000)
        large_parser.add_argument("--cache_dir", default=None)
        large_parser.add_argument("--model_max_length", type=int, default=2048)
        large_parser.add_argument("--per_device_eval_batch_size", type=int, default=1)
        large_parser.add_argument("--w_bits", type=int, default=4)
        large_parser.add_argument(
            "--qat_baseline",
            choices=["ste", "quest", "cage", "winq"],
            default="winq",
        )
        large_parser.add_argument("--contain_weight_clip_val", action="store_true")
        large_parser.add_argument("--share_embedding", action="store_true")
        large_parser.add_argument("--add_bos_token", action="store_true")
        large_parser.add_argument("--add_eos_token", action="store_true")
        large_parser.add_argument("--bf16", action="store_true")
        large_parser.add_argument(
            "--device",
            default="cuda:0" if torch.cuda.is_available() else "cpu",
        )
        large_parser.add_argument("--cage_lambda", type=float, default=0.1)
        large_parser.add_argument("--cage_silence_ratio", type=float, default=0.9)
        large_parser.add_argument("--cage_schedule", default="linear_ramp")
        large_parser.add_argument("--winq_reinit_steps", type=int, default=200)
        large_parser.add_argument("--winq_reinit_alpha", type=float, default=0.2)
        large_parser.add_argument("--winq_noise_sigma", type=float, default=0.0)
        large_parser.add_argument("--winq_clip_noise_sigma", type=float, default=0.0)
        large_parser.add_argument(
            "--winq_noise_location",
            choices=["none", "pre", "post", "both"],
            default="none",
        )
        large_parser.add_argument("--winq_freeze_noise", action="store_true")
        args.large_args = large_parser.parse_args(remainder)
    return args


def main():
    args = parse_args()
    metrics = [item.strip() for item in args.metrics.split(",") if item.strip()]
    bits = parse_bits(args.bits)

    if args.analysis_path == "small":
        payload = run_small(args, metrics, bits)
    else:
        payload = run_large(args, metrics, bits)

    write_outputs(payload, args.out_json, args.out_csv)
    print(f"[layerwise] wrote {args.out_json}")
    if args.out_csv:
        print(f"[layerwise] wrote {args.out_csv}")


def run_small(args, metrics: List[str], bits: List[Optional[float]]):
    model, batches, loss_from_batch, cfg = prepare_small_model_for_analysis(
        args.small_args,
        checkpoint=args.checkpoint,
        num_batches=args.num_batches,
        metrics=metrics,
    )
    result = analyze_layerwise(
        model=model,
        batches=batches,
        loss_from_batch=loss_from_batch,
        bits=bits,
        metrics=metrics,
        include_regex=args.include_regex,
        exclude_regex=args.exclude_regex,
        max_modules=args.max_modules,
    )
    result["run"] = {
        "analysis_path": "small",
        "dataset": cfg.dataset,
        "model": cfg.model,
        "checkpoint": cfg.resume_from,
        "qat_baseline": cfg.qat_baseline,
        "num_batches": args.num_batches,
        "metrics": metrics,
    }
    return result


if __name__ == "__main__":
    main()
