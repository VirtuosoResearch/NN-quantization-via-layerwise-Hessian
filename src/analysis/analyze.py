"""Per-module two_point_omega scoring over quantized linear layers."""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import torch

from algorithms.adapters import QuantizedWeightHandle, iter_quantized_weight_handles
from config.layerwise import ALLOWED_METRICS

from .io import write_csv, write_json
from .module_utils import get_current_bits, temporary_bits
from .sensitivity import loss_damage, mean_loss, two_point_omega


@dataclass
class LayerwiseRecord:
    name: str
    bits: Optional[float]
    numel: int
    shape: List[int]
    weight_norm_l2: float
    two_point_omega: Optional[float] = None
    loss_damage: Optional[float] = None
    ppl_damage: Optional[float] = None
    score: Optional[float] = None
    rank: Optional[int] = None
    error: Optional[str] = None


def select_handles(
    model: torch.nn.Module,
    include_regex: Optional[str] = None,
    exclude_regex: Optional[str] = None,
    max_modules: Optional[int] = None,
) -> List[QuantizedWeightHandle]:
    handles = list(iter_quantized_weight_handles(model))
    if include_regex:
        pattern = re.compile(include_regex)
        handles = [h for h in handles if pattern.search(h.name)]
    if exclude_regex:
        pattern = re.compile(exclude_regex)
        handles = [h for h in handles if not pattern.search(h.name)]
    if max_modules is not None:
        handles = handles[: int(max_modules)]
    return handles


def analyze_layerwise(
    *,
    model: torch.nn.Module,
    batches: Sequence,
    loss_from_batch: Callable[[torch.nn.Module, object], torch.Tensor],
    bits: Sequence[Optional[float]],
    metrics: Iterable[str],
    include_regex: Optional[str] = None,
    exclude_regex: Optional[str] = None,
    max_modules: Optional[int] = None,
) -> Dict:
    metrics = set(metrics)
    unknown = metrics - ALLOWED_METRICS
    if unknown:
        raise ValueError(f"Unknown metrics: {sorted(unknown)}. Supported: {sorted(ALLOWED_METRICS)}")

    handles = select_handles(model, include_regex, exclude_regex, max_modules)
    baseline = _baseline_loss(model, batches, loss_from_batch, metrics)

    records: List[LayerwiseRecord] = []
    for handle in handles:
        bit_values = list(bits) or [get_current_bits(handle.module)]
        for bit_value in bit_values:
            with temporary_bits(handle.module, bit_value):
                record = LayerwiseRecord(
                    name=handle.name,
                    bits=get_current_bits(handle.module),
                    numel=int(handle.weight.numel()),
                    shape=list(handle.weight.shape),
                    weight_norm_l2=float(
                        handle.weight.detach().float().pow(2).sum().sqrt().cpu().item()
                    ),
                )
                try:
                    if "two_point" in metrics:
                        record.two_point_omega = two_point_omega(
                            model=model,
                            handle=handle,
                            batches=batches,
                            loss_from_batch=loss_from_batch,
                        )
                    if "loss_damage" in metrics:
                        delta_loss = loss_damage(
                            model=model,
                            handle=handle,
                            batches=batches,
                            loss_from_batch=loss_from_batch,
                        )
                        record.loss_damage = delta_loss
                        if delta_loss is not None and baseline:
                            perturbed_loss = float(baseline["loss"]) + float(delta_loss)
                            record.ppl_damage = _ppl(perturbed_loss) - float(baseline["ppl"])
                    record.score = _default_score(record)
                except Exception as exc:
                    # ponytail: keep the sweep going past a single bad module (OOM,
                    # shape mismatch, etc.) instead of aborting the whole analysis run.
                    record.error = f"{type(exc).__name__}: {exc}"
                    print(f"[layerwise] {handle.name} failed: {record.error}")
                finally:
                    model.zero_grad(set_to_none=True)
                records.append(record)
                _clear_cuda_cache()

    _rank_records(records)
    return {
        "baseline": baseline,
        "metrics": sorted(metrics),
        "num_modules": len(handles),
        "records": [asdict(record) for record in records],
    }


def write_outputs(payload: Dict, out_json: str, out_csv: Optional[str] = None) -> None:
    write_json(payload, out_json)
    if out_csv:
        write_csv(payload.get("records", []), out_csv)


def _baseline_loss(
    model: torch.nn.Module,
    batches: Sequence,
    loss_from_batch: Callable[[torch.nn.Module, object], torch.Tensor],
    metrics: set[str],
) -> Dict[str, float]:
    if "loss_damage" not in metrics or not batches:
        return {}
    loss_value = mean_loss(model, batches, loss_from_batch)
    return {"loss": loss_value, "ppl": _ppl(loss_value)}


def _ppl(loss_value: float) -> float:
    return math.exp(loss_value) if loss_value < 20 else float("inf")


def _default_score(record: LayerwiseRecord) -> Optional[float]:
    for attr in ("two_point_omega", "loss_damage"):
        value = getattr(record, attr)
        if value is not None and math.isfinite(float(value)):
            return float(value)
    return None


def _rank_records(records: List[LayerwiseRecord]) -> None:
    sortable = [
        record
        for record in records
        if record.score is not None and math.isfinite(record.score)
    ]
    sortable.sort(key=lambda record: float(record.score), reverse=True)
    for rank, record in enumerate(sortable, start=1):
        record.rank = rank


def _clear_cuda_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
