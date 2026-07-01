"""Ranking drift utilities for layerwise two_point snapshots."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

from .io import write_json


def ranks_from_records(
    records: Sequence[Mapping[str, object]],
    key: str = "two_point_omega",
    *,
    descending: bool = True,
) -> Dict[str, int]:
    sortable: List[tuple[str, float]] = []
    for record in records:
        if record.get("error"):
            continue
        value = record.get(key)
        if value is None:
            continue
        value_f = float(value)
        if not math.isfinite(value_f):
            continue
        sortable.append((str(record["name"]), value_f))
    sortable.sort(key=lambda item: item[1], reverse=descending)
    return {name: rank for rank, (name, _) in enumerate(sortable, start=1)}


def spearman_rho(ranks_a: Mapping[str, int], ranks_b: Mapping[str, int]) -> Optional[float]:
    names = sorted(set(ranks_a) & set(ranks_b))
    n = len(names)
    if n < 2:
        return None
    diff_sq = sum((int(ranks_a[name]) - int(ranks_b[name])) ** 2 for name in names)
    return 1.0 - (6.0 * diff_sq) / (n * (n * n - 1))


def topk_overlap(
    ranks_a: Mapping[str, int],
    ranks_b: Mapping[str, int],
    *,
    k: int = 5,
) -> Optional[float]:
    if k <= 0:
        return None
    top_a = {name for name, rank in ranks_a.items() if rank <= k}
    top_b = {name for name, rank in ranks_b.items() if rank <= k}
    if not top_a or not top_b:
        return None
    return len(top_a & top_b) / float(k)


def scores_by_module(
    records: Sequence[Mapping[str, object]],
    key: str = "two_point_omega",
) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for record in records:
        if record.get("error"):
            continue
        value = record.get(key)
        if value is None:
            continue
        value_f = float(value)
        if not math.isfinite(value_f):
            continue
        out[str(record["name"])] = value_f
    return out


def compare_snapshot_to_reference(
    *,
    reference_records: Sequence[Mapping[str, object]],
    snapshot_records: Sequence[Mapping[str, object]],
    reference_label: str,
    snapshot_label: str,
    score_key: str = "two_point_omega",
    topk: int = 5,
) -> Dict[str, object]:
    ref_ranks = ranks_from_records(reference_records, score_key)
    snap_ranks = ranks_from_records(snapshot_records, score_key)
    ref_scores = scores_by_module(reference_records, score_key)
    snap_scores = scores_by_module(snapshot_records, score_key)
    shared = sorted(set(ref_scores) & set(snap_scores))

    rank_delta = {
        name: int(snap_ranks[name]) - int(ref_ranks[name])
        for name in shared
        if name in ref_ranks and name in snap_ranks
    }
    abs_rank_delta = [abs(delta) for delta in rank_delta.values()]
    score_delta = {name: snap_scores[name] - ref_scores[name] for name in shared}

    return {
        "reference": reference_label,
        "snapshot": snapshot_label,
        "score_key": score_key,
        "num_modules": len(shared),
        "spearman_rho": spearman_rho(ref_ranks, snap_ranks),
        f"top{topk}_overlap": topk_overlap(ref_ranks, snap_ranks, k=topk),
        "mean_abs_rank_delta": (
            sum(abs_rank_delta) / len(abs_rank_delta) if abs_rank_delta else None
        ),
        "max_abs_rank_delta": max(abs_rank_delta) if abs_rank_delta else None,
        "rank_delta_by_module": rank_delta,
        "score_delta_by_module": score_delta,
    }


def summarize_drift(
    snapshots: Sequence[Mapping[str, object]],
    *,
    reference_label: str,
    score_key: str = "two_point_omega",
    topk: int = 5,
) -> Dict[str, object]:
    by_label = {str(item["label"]): item for item in snapshots}
    if reference_label not in by_label:
        raise ValueError(
            f"Unknown reference label {reference_label!r}; "
            f"available={sorted(by_label)}"
        )

    reference_records = by_label[reference_label]["records"]
    comparisons = []
    for label, payload in by_label.items():
        if label == reference_label:
            continue
        comparisons.append(
            compare_snapshot_to_reference(
                reference_records=reference_records,
                snapshot_records=payload["records"],
                reference_label=reference_label,
                snapshot_label=label,
                score_key=score_key,
                topk=topk,
            )
        )

    return {
        "reference": reference_label,
        "score_key": score_key,
        "topk": topk,
        "snapshots": [
            {
                "label": label,
                "num_modules": len(payload["records"]),
                "source": payload.get("source"),
            }
            for label, payload in by_label.items()
        ],
        "comparisons": comparisons,
    }


def write_drift_report(payload: Dict[str, object], out_json: str | Path) -> Path:
    return write_json(payload, out_json)
