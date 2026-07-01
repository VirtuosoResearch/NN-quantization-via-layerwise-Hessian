"""CLI: DP bit allocation + QAT order from layerwise analysis JSON."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from analysis.allocate import (
    allocate_bits_dp,
    base_module_records,
    build_qat_order,
    weighted_average_bits,
)
from analysis.io import load_analysis_records, write_csv, write_json
from config.layerwise import (
    DEFAULT_BITS_STR,
    DEFAULT_QAT_ORDER,
    DEFAULT_SCORE,
    DEFAULT_TARGET_AVG_BITS,
    QAT_ORDER_CHOICES,
    SCORE_CHOICES,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="DP bit allocation + QAT order from layerwise analysis JSON."
    )
    parser.add_argument("--analysis-json", required=True)
    parser.add_argument("--bits", default=DEFAULT_BITS_STR)
    parser.add_argument("--target-avg-bits", type=float, default=None)
    parser.add_argument("--target-total-bits", type=int, default=None)
    parser.add_argument("--score", default=DEFAULT_SCORE, choices=list(SCORE_CHOICES))
    parser.add_argument("--order", default=DEFAULT_QAT_ORDER, choices=list(QAT_ORDER_CHOICES))
    parser.add_argument("--out-bit-config", required=True)
    parser.add_argument("--out-order", default=None)
    parser.add_argument("--out-csv", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    records = load_analysis_records(args.analysis_json)
    bit_set = [int(item.strip()) for item in args.bits.split(",") if item.strip()]
    if not bit_set:
        raise ValueError("--bits is empty")

    target_total_bits = args.target_total_bits
    if target_total_bits is None:
        target_avg = (
            float(args.target_avg_bits)
            if args.target_avg_bits is not None
            else DEFAULT_TARGET_AVG_BITS
        )
        base_records = base_module_records(records)
        total_params = sum(int(row["numel"]) for row in base_records)
        target_total_bits = int(total_params * target_avg)

    allocation, used_bits = allocate_bits_dp(
        records=records,
        bit_set=bit_set,
        target_total_bits=int(target_total_bits),
        score_name=args.score,
    )
    modules = build_qat_order(allocation, order=args.order)
    payload = {
        "analysis_json": args.analysis_json,
        "allocator": "dp_non_greedy",
        "score": args.score,
        "bits_set": bit_set,
        "target_total_bits": int(target_total_bits),
        "budget_used_bits": int(used_bits),
        "budget_utilization": float(used_bits) / max(int(target_total_bits), 1),
        "avg_bits": weighted_average_bits(modules),
        "order": args.order,
        "modules": modules,
        "qat_order": [row["name"] for row in modules],
    }
    write_json(payload, args.out_bit_config)
    if args.out_order:
        write_json({"order": args.order, "qat_order": payload["qat_order"]}, args.out_order)
    if args.out_csv:
        write_csv(modules, args.out_csv)
    print(f"[layerwise] wrote bit config {args.out_bit_config}")


if __name__ == "__main__":
    main()
