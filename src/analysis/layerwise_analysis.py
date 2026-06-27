from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import torch

from algorithms.adapters import QuantizedWeightHandle, iter_quantized_weight_handles

from .layerwise_metrics import (
    directional_quadratic_form,
    get_current_bits,
    grad_dot_delta,
    hutchinson_trace,
    quant_delta_l2,
    quant_delta_relative_l2,
    temporary_bits,
)


@dataclass
class LayerwiseRecord:
    name: str
    bits: Optional[float]
    numel: int
    shape: List[int]
    weight_norm_l2: float
    quant_delta_l2: Optional[float] = None
    quant_delta_rel_l2: Optional[float] = None
    loss: Optional[float] = None
    ppl: Optional[float] = None
    loss_damage: Optional[float] = None
    ppl_damage: Optional[float] = None
    grad_dot_delta: Optional[float] = None
    directional_q: Optional[float] = None
    hutchinson_trace: Optional[float] = None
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


def evaluate_loss(
    model: torch.nn.Module,
    batches: Sequence,
    loss_from_batch: Callable[[torch.nn.Module, object], torch.Tensor],
) -> Dict[str, float]:
    was_training = model.training
    model.eval()
    losses = []
    with torch.no_grad():
        for batch in batches:
            loss = loss_from_batch(model, batch)
            losses.append(loss.detach().float().cpu())
    if was_training:
        model.train()
    _clear_cuda_cache()
    loss_value = float(torch.stack(losses).mean().item()) if losses else float("nan")
    return {
        "loss": loss_value,
        "ppl": math.exp(loss_value) if loss_value < 20 else float("inf"),
    }


def compute_average_gradients(
    model: torch.nn.Module,
    batches: Sequence,
    loss_from_batch: Callable[[torch.nn.Module, object], torch.Tensor],
) -> None:
    model.zero_grad(set_to_none=True)
    was_training = model.training
    model.eval()
    for batch in batches:
        loss = loss_from_batch(model, batch) / max(len(batches), 1)
        loss.backward()
        _clear_cuda_cache()
    if was_training:
        model.train()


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
    hutchinson_probes: int = 0,
) -> Dict:
    metrics = set(metrics)
    handles = select_handles(model, include_regex, exclude_regex, max_modules)
    baseline = evaluate_loss(model, batches, loss_from_batch) if "loss_damage" in metrics else {}

    if "grad_dot_delta" in metrics:
        compute_average_gradients(model, batches, loss_from_batch)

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
                    weight_norm_l2=float(handle.weight.detach().float().pow(2).sum().sqrt().cpu().item()),
                )
                try:
                    if "quant_error" in metrics:
                        record.quant_delta_l2 = quant_delta_l2(handle)
                        record.quant_delta_rel_l2 = quant_delta_relative_l2(handle)
                    if "loss_damage" in metrics:
                        eval_stats = evaluate_loss(model, batches, loss_from_batch)
                        record.loss = eval_stats["loss"]
                        record.ppl = eval_stats["ppl"]
                        record.loss_damage = eval_stats["loss"] - baseline["loss"]
                        record.ppl_damage = eval_stats["ppl"] - baseline["ppl"]
                    if "grad_dot_delta" in metrics:
                        record.grad_dot_delta = grad_dot_delta(handle)
                    if "directional_hessian" in metrics or "hutchinson_trace" in metrics:
                        deltas = [(handle.quantized_weight() - handle.weight).detach()]

                        def loss_fn():
                            return sum(loss_from_batch(model, batch) for batch in batches) / max(len(batches), 1)

                        if "directional_hessian" in metrics:
                            record.directional_q = directional_quadratic_form(
                                loss_fn, [handle.weight], deltas
                            )
                        if "hutchinson_trace" in metrics:
                            record.hutchinson_trace = hutchinson_trace(
                                loss_fn, [handle.weight], hutchinson_probes
                            )
                    record.score = _default_score(record)
                except Exception as exc:
                    record.error = f"{type(exc).__name__}: {exc}"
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
    out_path = Path(out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    if not out_csv:
        return
    import csv

    records = payload.get("records", [])
    csv_path = Path(out_csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(records[0].keys()) if records else []
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(records)


def _default_score(record: LayerwiseRecord) -> Optional[float]:
    for attr in ("loss_damage", "directional_q", "grad_dot_delta", "quant_delta_l2"):
        value = getattr(record, attr)
        if value is not None and math.isfinite(float(value)):
            return float(value)
    return None


def _rank_records(records: List[LayerwiseRecord]) -> None:
    sortable = [record for record in records if record.score is not None and math.isfinite(record.score)]
    sortable.sort(key=lambda record: float(record.score), reverse=True)
    for rank, record in enumerate(sortable, start=1):
        record.rank = rank


def _clear_cuda_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
