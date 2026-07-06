"""Per-module loss sensitivity via forward perturbation (two-point and loss_damage)."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, List, Optional, Sequence

import torch
import torch.nn.functional as F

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


@contextmanager
def _perturb_quantized_output(
    handle: QuantizedWeightHandle,
    delta_weight: torch.Tensor,
    sign: float,
):
    """Add sign*Δ to the linear output so forward uses Q(W) ± Δ, not Q(W±Δ)."""

    layer = handle.module
    delta_ref = delta_weight.detach()

    def hook_fn(_module, inputs, output):
        x = inputs[0]
        d = delta_ref.to(device=x.device, dtype=x.dtype)
        return output + sign * F.linear(x, d)

    hook = layer.register_forward_hook(hook_fn)
    try:
        yield
    finally:
        hook.remove()


def loss_damage(
    *,
    model: torch.nn.Module,
    handle: QuantizedWeightHandle,
    batches: Sequence,
    loss_from_batch: Callable[[torch.nn.Module, object], torch.Tensor],
) -> Optional[float]:
    """Legacy weight-space probe: f(W+Delta)-f(W) via weight.data perturbation."""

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
    """NSO two-point score around Q(W): 0.5*(f(Q(W)+Δ)+f(Q(W)-Δ))-f(Q(W))."""

    if not batches:
        return None

    delta = quant_delta(handle)
    base_loss = mean_loss(model, batches, loss_from_batch)
    with _perturb_quantized_output(handle, delta, 1.0):
        loss_plus = mean_loss(model, batches, loss_from_batch)
    with _perturb_quantized_output(handle, delta, -1.0):
        loss_minus = mean_loss(model, batches, loss_from_batch)
    return 0.5 * (loss_plus + loss_minus) - base_loss


def two_point_breakdown(
    *,
    model: torch.nn.Module,
    handle: QuantizedWeightHandle,
    batches: Sequence,
    loss_from_batch: Callable[[torch.nn.Module, object], torch.Tensor],
) -> Optional[dict]:
    """Per-branch losses for two_point around Q(W), plus symmetry checks."""

    if not batches:
        return None

    delta = quant_delta(handle)
    base_loss = mean_loss(model, batches, loss_from_batch)
    with _perturb_quantized_output(handle, delta, 1.0):
        loss_plus = mean_loss(model, batches, loss_from_batch)
    with _perturb_quantized_output(handle, delta, -1.0):
        loss_minus = mean_loss(model, batches, loss_from_batch)

    legacy_damage = loss_damage(
        model=model,
        handle=handle,
        batches=batches,
        loss_from_batch=loss_from_batch,
    )

    plus_shift = float(loss_plus - base_loss)
    minus_shift = float(loss_minus - base_loss)
    asymmetry_ratio = abs(plus_shift) / (abs(minus_shift) + 1e-12)
    return {
        "base_loss": base_loss,
        "loss_plus": loss_plus,
        "loss_minus": loss_minus,
        "two_point_omega": 0.5 * (loss_plus + loss_minus) - base_loss,
        "loss_damage_legacy": legacy_damage,
        "plus_shift": plus_shift,
        "minus_shift": minus_shift,
        "asymmetry_ratio": asymmetry_ratio,
        "symmetric_magnitude": 0.5 < asymmetry_ratio < 2.0,
        "nonnegative_shifts": plus_shift > 0 and minus_shift > 0,
        "distinct_from_loss_damage": legacy_damage is None
        or abs(plus_shift - legacy_damage) > 1e-6,
        "delta_l2": float(delta.norm().item()),
    }
