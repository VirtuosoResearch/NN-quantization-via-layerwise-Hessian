"""Per-module loss sensitivity via forward perturbation (two-point and loss_damage)."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, List, Optional, Sequence

import torch

from algorithms.adapters import QuantizedWeightHandle

from .module_utils import quant_delta


def mean_loss(
    model: torch.nn.Module,
    batches: Sequence,
    loss_from_batch: Callable[[torch.nn.Module, object], torch.Tensor],
) -> float:
    was_training = model.training
    model.eval()
    losses: List[torch.Tensor] = []
    with torch.no_grad():
        for batch in batches:
            losses.append(loss_from_batch(model, batch).detach().float().cpu())
    if was_training:
        model.train()
    if not losses:
        return float("nan")
    return float(torch.stack(losses).mean().item())


@contextmanager
def _perturb_weight(handle: QuantizedWeightHandle, delta: torch.Tensor, alpha: float):
    weight = handle.weight
    original = weight.data.clone()
    try:
        weight.data.add_(delta.to(device=weight.device, dtype=weight.dtype), alpha=alpha)
        yield
    finally:
        weight.data.copy_(original)


def loss_damage(
    *,
    model: torch.nn.Module,
    handle: QuantizedWeightHandle,
    batches: Sequence,
    loss_from_batch: Callable[[torch.nn.Module, object], torch.Tensor],
) -> Optional[float]:
    """Ground-truth single-module effect: f(W+Delta)-f(W)."""

    if not batches:
        return None

    delta = quant_delta(handle)
    base_loss = mean_loss(model, batches, loss_from_batch)
    with _perturb_weight(handle, delta, 1.0):
        perturbed_loss = mean_loss(model, batches, loss_from_batch)
    return perturbed_loss - base_loss


def two_point_omega(
    *,
    model: torch.nn.Module,
    handle: QuantizedWeightHandle,
    batches: Sequence,
    loss_from_batch: Callable[[torch.nn.Module, object], torch.Tensor],
) -> Optional[float]:
    """NSO-style score: 0.5*(f(W+Delta)+f(W-Delta))-f(W)."""

    if not batches:
        return None

    delta = quant_delta(handle)
    base_loss = mean_loss(model, batches, loss_from_batch)
    with _perturb_weight(handle, delta, 1.0): # W + Delta
        loss_plus = mean_loss(model, batches, loss_from_batch)
    with _perturb_weight(handle, delta, -1.0): # W - Delta
        loss_minus = mean_loss(model, batches, loss_from_batch)
    return 0.5 * (loss_plus + loss_minus) - base_loss # 0.5 * (f(W+Delta) + f(W-Delta)) - f(W)
