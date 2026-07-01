"""In-training two_point snapshots (Phase 1: log only, no bit updates)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import torch

from config.layerwise import DEFAULT_NUM_BATCHES
from optim.utils import get_batch

from .analyze import analyze_layerwise
from .drift import compare_snapshot_to_reference, scores_by_module
from .io import load_analysis_records, write_json


def run_two_point_track(
    *,
    model: torch.nn.Module,
    batches: Sequence,
    loss_from_batch: Callable[[torch.nn.Module, object], torch.Tensor],
) -> Dict:
    was_training = model.training
    model.eval()
    try:
        return analyze_layerwise(
            model=model,
            batches=batches,
            loss_from_batch=loss_from_batch,
            bits=[],
            metrics=["two_point"],
        )
    finally:
        if was_training:
            model.train()


def _reference_records(track_dir: Path, reference_json: Optional[str]) -> List[Dict]:
    if reference_json:
        return load_analysis_records(reference_json)

    if not track_dir.exists():
        return []
    snapshots = sorted(
        track_dir.glob("iter_*.json"),
        key=lambda path: int(path.stem.split("_", 1)[1]),
    )
    if not snapshots:
        return []
    with snapshots[0].open(encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload.get("records", [])


def _omega_summary(records: Sequence[Dict]) -> Dict[str, float]:
    scores = list(scores_by_module(records, "two_point_omega").values())
    if not scores:
        return {}
    abs_scores = [abs(value) for value in scores]
    return {
        "omega_mean": float(sum(scores) / len(scores)),
        "omega_mean_abs": float(sum(abs_scores) / len(abs_scores)),
        "omega_max": float(max(scores)),
        "omega_min": float(min(scores)),
        "omega_max_abs": float(max(abs_scores)),
        "omega_l2": float(sum(value * value for value in scores) ** 0.5),
    }


def write_track_snapshot(
    *,
    out_dir: str | Path,
    curr_iter: int,
    payload: Dict,
    reference_json: Optional[str] = None,
) -> tuple[Path, Dict]:
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    out_path = out_root / f"iter_{curr_iter:06d}.json"
    enriched = {
        **payload,
        "iter": int(curr_iter),
        "written_at_unix": time.time(),
    }
    ref_records = _reference_records(out_root, reference_json)
    if ref_records:
        ref_label = "reference_json" if reference_json else "iter_0"
        enriched["drift_vs_reference"] = compare_snapshot_to_reference(
            reference_records=ref_records,
            snapshot_records=payload.get("records", []),
            reference_label=ref_label,
            snapshot_label=f"iter_{curr_iter}",
        )
        if reference_json:
            enriched["reference_json"] = str(reference_json)
        else:
            enriched["reference"] = ref_label
    enriched["omega_summary"] = _omega_summary(payload.get("records", []))
    write_json(enriched, out_path)
    return out_path, enriched


def maybe_track_layerwise_at_eval(
    *,
    curr_iter: int,
    model: torch.nn.Module,
    val_reader,
    device: str,
    cfg,
    type_ctx,
    exp_dir: Path,
) -> None:
    interval = int(getattr(cfg, "layerwise_track_interval", 0) or 0)
    if interval <= 0 or curr_iter % interval != 0:
        return

    num_batches = int(getattr(cfg, "layerwise_track_batches", DEFAULT_NUM_BATCHES))
    batch_step = int(getattr(cfg, "layerwise_track_batch_step", 0))

    batches: List = []
    val_reader.set_step(batch_step)
    for _ in range(num_batches):
        batches.append(get_batch(val_reader, device=device))
    val_reader.set_step(batch_step)

    def loss_from_batch(eval_model, batch):
        x, y = batch
        with type_ctx:
            return eval_model(x, targets=y)["loss"]

    raw_model = model
    if hasattr(model, "module"):
        raw_model = model.module

    payload = run_two_point_track(
        model=raw_model,
        batches=batches,
        loss_from_batch=loss_from_batch,
    )
    payload["run"] = {
        "phase": "track",
        "iter": int(curr_iter),
        "num_batches": num_batches,
        "metrics": ["two_point"],
    }

    track_dir = Path(getattr(cfg, "layerwise_track_dir", exp_dir / "layerwise_track"))
    reference_json = getattr(cfg, "layerwise_track_reference_json", None)
    out_path, enriched = write_track_snapshot(
        out_dir=track_dir,
        curr_iter=curr_iter,
        payload=payload,
        reference_json=reference_json,
    )
    print(f"[layerwise-track] wrote {out_path}")
    stats = enriched.get("drift_vs_reference")
    if stats:
        overlap_key = next(
            (key for key in stats if key.startswith("top") and key.endswith("_overlap")),
            None,
        )
        print(
            "[layerwise-track] vs reference: "
            f"spearman={stats.get('spearman_rho')} "
            f"overlap={stats.get(overlap_key) if overlap_key else None} "
            f"mean_abs_rank_delta={stats.get('mean_abs_rank_delta')}"
        )
