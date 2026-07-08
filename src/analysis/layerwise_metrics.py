from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, Iterator, List, Optional, Sequence

import torch

from algorithms.adapters import QuantizedWeightHandle


def quant_delta(handle: QuantizedWeightHandle) -> torch.Tensor:
    """Return Q(W)-W without training-time quantization noise."""

    handle.reset_noise()
    return (handle.quantized_weight().detach() - handle.weight.detach()).detach()


def quant_delta_l2(handle: QuantizedWeightHandle) -> float:
    delta = quant_delta(handle)
    return float(delta.float().pow(2).sum().detach().cpu().item())


def quant_delta_relative_l2(handle: QuantizedWeightHandle, eps: float = 1e-12) -> float:
    delta = quant_delta(handle)
    weight_norm = handle.weight.detach().float().pow(2).sum().sqrt()
    delta_norm = delta.float().pow(2).sum().sqrt()
    return float((delta_norm / weight_norm.clamp_min(eps)).detach().cpu().item())


def grad_dot_delta(handle: QuantizedWeightHandle) -> Optional[float]:
    if handle.weight.grad is None:
        return None
    delta = quant_delta(handle).to(handle.weight.grad.device)
    return float((handle.weight.grad.detach().float() * delta.float()).sum().cpu().item())


def directional_quadratic_form(
    loss_fn: Callable[[], torch.Tensor],
    params: Sequence[torch.nn.Parameter],
    deltas: Sequence[torch.Tensor],
) -> Optional[float]:
    """Compute delta^T H delta for one parameter group via one HVP."""

    if not params or not deltas:
        return None
    loss = loss_fn()
    grads = torch.autograd.grad(loss, params, create_graph=True, retain_graph=True)
    grad_delta = sum((g * d.to(g.device, dtype=g.dtype)).sum() for g, d in zip(grads, deltas))
    hvp = torch.autograd.grad(grad_delta, params, retain_graph=False, create_graph=False)
    value = sum(
        (h.detach().float() * d.to(h.device).detach().float()).sum()
        for h, d in zip(hvp, deltas)
    )
    return float(value.detach().cpu().item())


def hutchinson_trace(
    loss_fn: Callable[[], torch.Tensor],
    params: Sequence[torch.nn.Parameter],
    probes: int,
) -> Optional[float]:
    if not params or probes <= 0:
        return None

    estimates: List[float] = []
    for _ in range(probes):
        loss = loss_fn()
        grads = torch.autograd.grad(loss, params, create_graph=True, retain_graph=True)
        vectors = [
            torch.randint_like(p, low=0, high=2, dtype=torch.int64).to(p.dtype) * 2 - 1
            for p in params
        ]
        grad_vector = sum((g * v).sum() for g, v in zip(grads, vectors))
        hvp = torch.autograd.grad(grad_vector, params, retain_graph=False, create_graph=False)
        estimate = sum((h.detach().float() * v.detach().float()).sum() for h, v in zip(hvp, vectors))
        estimates.append(float(estimate.detach().cpu().item()))
    return float(sum(estimates) / len(estimates))


def get_current_bits(module: torch.nn.Module) -> Optional[float]:
    if hasattr(module, "w_bits"):
        return getattr(module, "w_bits")
    quantizer = getattr(module, "weight_quantizer", None)
    if quantizer is not None and hasattr(quantizer, "bits"):
        return getattr(quantizer, "bits")
    return None


@contextmanager
def temporary_bits(module: torch.nn.Module, bits: Optional[float]) -> Iterator[None]:
    """Temporarily set the bit-width on supported small and large QAT modules."""

    if bits is None:
        yield
        return

    old_w_bits = getattr(module, "w_bits", None)
    quantizer = getattr(module, "weight_quantizer", None)
    old_quantizer_bits = getattr(quantizer, "bits", None) if quantizer is not None else None
    old_quantizer_levels = getattr(quantizer, "n_levels", None) if quantizer is not None else None

    try:
        if hasattr(module, "w_bits"):
            module.w_bits = int(bits)
        if quantizer is not None and hasattr(quantizer, "bits"):
            quantizer.bits = bits
            if hasattr(quantizer, "n_levels"):
                quantizer.n_levels = 2 ** bits
        yield
    finally:
        if old_w_bits is not None:
            module.w_bits = old_w_bits
        if quantizer is not None and old_quantizer_bits is not None:
            quantizer.bits = old_quantizer_bits
        if quantizer is not None and old_quantizer_levels is not None:
            quantizer.n_levels = old_quantizer_levels

