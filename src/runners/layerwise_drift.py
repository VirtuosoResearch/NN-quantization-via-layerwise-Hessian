"""Phase 1: compare two_point ranking drift across analysis snapshots or checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from analysis.analyze import analyze_layerwise
from analysis.drift import summarize_drift, write_drift_report
from config.layerwise import DEFAULT_NUM_BATCHES
from runners.layerwise_support import (
    prepare_small_model_for_analysis,
    strip_argv_separator,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Phase-1 drift check: does two_point ranking change across training "
            "snapshots? Compare existing analysis JSON files and/or run analysis "
            "on one or more checkpoints."
        ),
        allow_abbrev=False,
    )
    parser.add_argument(
        "--analysis-json",
        action="append",
        default=[],
        metavar="LABEL=PATH",
        help="Existing analysis JSON. Repeat for multiple snapshots.",
    )
    parser.add_argument(
        "--checkpoint",
        action="append",
        default=[],
        metavar="LABEL=PATH",
        help="Checkpoint to analyze (loads weights, runs two_point). Repeat as needed.",
    )
    parser.add_argument(
        "--reference",
        required=True,
        help="Label of the reference snapshot (must match a --analysis-json or --checkpoint label).",
    )
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--score-key", default="two_point_omega")
    parser.add_argument("--num-batches", type=int, default=DEFAULT_NUM_BATCHES)
    parser.add_argument("--analysis-path", choices=["small", "large"], default="small")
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
        parser.error("Only --analysis-path small is supported for --checkpoint mode today.")

    if not args.analysis_json and not args.checkpoint:
        parser.error("Provide at least one --analysis-json LABEL=PATH or --checkpoint LABEL=PATH.")
    return args


def _parse_label_path(raw: str, flag: str) -> tuple[str, Path]:
    if "=" not in raw:
        raise ValueError(f"{flag} must be LABEL=PATH, got {raw!r}")
    label, path_str = raw.split("=", 1)
    label = label.strip()
    path = Path(path_str.strip())
    if not label:
        raise ValueError(f"Missing label in {raw!r}")
    return label, path


def _load_snapshot_from_json(label: str, path: Path) -> Dict:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    records = payload.get("records", [])
    return {
        "label": label,
        "source": str(path),
        "records": records,
        "payload": payload,
    }


def _analyze_checkpoint(label: str, ckpt_path: Path, args) -> Dict:
    if ckpt_path.is_dir():
        ckpt_file = ckpt_path / "main.pt"
    else:
        ckpt_file = ckpt_path
    print(f"[layerwise-drift] loading {label}: {ckpt_file}")

    model, batches, loss_from_batch, cfg = prepare_small_model_for_analysis(
        args.small_args,
        checkpoint=ckpt_file,
        num_batches=args.num_batches,
        metrics=["two_point"],
    )
    payload = analyze_layerwise(
        model=model,
        batches=batches,
        loss_from_batch=loss_from_batch,
        bits=[],
        metrics=["two_point"],
    )
    payload["run"] = {
        "analysis_path": "small",
        "phase": "drift_checkpoint",
        "label": label,
        "checkpoint": str(ckpt_file),
        "num_batches": args.num_batches,
        "metrics": ["two_point"],
        "dataset": cfg.dataset,
        "model": cfg.model,
    }
    return {
        "label": label,
        "source": str(ckpt_file),
        "records": payload.get("records", []),
        "payload": payload,
    }


def main():
    args = parse_args()
    snapshots: List[Dict] = []

    for raw in args.analysis_json:
        label, path = _parse_label_path(raw, "--analysis-json")
        if not path.exists():
            raise FileNotFoundError(path)
        snapshots.append(_load_snapshot_from_json(label, path))

    for raw in args.checkpoint:
        label, path = _parse_label_path(raw, "--checkpoint")
        if not path.exists():
            raise FileNotFoundError(path)
        snapshots.append(_analyze_checkpoint(label, path, args))

    labels = {snap["label"] for snap in snapshots}
    if args.reference not in labels:
        raise ValueError(
            f"Unknown --reference {args.reference!r}; available={sorted(labels)}"
        )

    summary = summarize_drift(
        snapshots,
        reference_label=args.reference,
        score_key=args.score_key,
        topk=args.topk,
    )
    summary["snapshots_analyzed"] = [
        {
            "label": snap["label"],
            "source": snap["source"],
            "num_records": len(snap["records"]),
        }
        for snap in snapshots
    ]

    out_path = write_drift_report(summary, args.out_json)
    print(f"[layerwise-drift] reference={args.reference} score={args.score_key}")
    for item in summary["comparisons"]:
        overlap_key = f"top{args.topk}_overlap"
        print(
            f"  {item['snapshot']} vs {item['reference']}: "
            f"spearman={item.get('spearman_rho')} "
            f"top{args.topk}_overlap={item.get(overlap_key)} "
            f"mean_abs_rank_delta={item.get('mean_abs_rank_delta')} "
            f"(n={item.get('num_modules')})"
        )
    print(f"[layerwise-drift] wrote {out_path}")


if __name__ == "__main__":
    main()
