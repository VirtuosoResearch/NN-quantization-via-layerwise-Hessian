"""Diagnostic: Spearman correlation of scores vs loss_damage ground truth."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Optional, Sequence

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from analysis.drift import ranks_from_records, spearman_rho
from analysis.io import load_analysis_records, write_json


def compare_to_loss_damage(
    records: Sequence[Dict],
    *,
    reference_key: str = "loss_damage",
    metric_keys: Sequence[str] = ("two_point_omega",),
) -> Dict[str, object]:
    ref_ranks = ranks_from_records(records, reference_key)
    correlations: Dict[str, Dict[str, Optional[float]]] = {}
    for field_key in metric_keys:
        metric_ranks = ranks_from_records(records, field_key)
        shared = sorted(set(ref_ranks) & set(metric_ranks))
        correlations[field_key] = {
            "spearman_rho": (
                spearman_rho(
                    {name: ref_ranks[name] for name in shared},
                    {name: metric_ranks[name] for name in shared},
                )
                if len(shared) >= 2
                else None
            ),
            "num_modules": len(shared),
        }
    return {"reference": reference_key, "correlations": correlations}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Spearman correlation vs loss_damage (personal diagnostic)."
    )
    parser.add_argument("--analysis-json", required=True)
    parser.add_argument("--reference", default="loss_damage")
    parser.add_argument("--out-json", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    records = load_analysis_records(args.analysis_json)
    summary = compare_to_loss_damage(records, reference_key=args.reference)
    print(f"[layerwise] Ground truth: {summary['reference']}")
    for metric_name, stats in summary["correlations"].items():
        print(
            f"  {metric_name}: spearman_rho={stats.get('spearman_rho')} "
            f"(n={stats.get('num_modules')})"
        )
    if args.out_json:
        write_json(summary, args.out_json)
        print(f"[layerwise] wrote {args.out_json}")


if __name__ == "__main__":
    main()
