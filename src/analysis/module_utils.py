"""Quantization helpers shared by layerwise analysis (delta, bit-width overrides)."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, Optional

import torch

from algorithms.adapters import QuantizedWeightHandle


def quant_delta(handle: QuantizedWeightHandle) -> torch.Tensor:
    r"""Return \delta = Q(W)-W with training-time noise cleared."""

    handle.reset_noise()
    return (handle.quantized_weight().detach() - handle.weight.detach()).detach()


def get_module_bits(module: torch.nn.Module) -> Optional[int]:
    if hasattr(module, "w_bits"):
        return int(getattr(module, "w_bits"))
    quantizer = getattr(module, "weight_quantizer", None)
    if quantizer is not None and hasattr(quantizer, "bits"):
        return int(getattr(quantizer, "bits"))
    return None


def get_current_bits(module: torch.nn.Module) -> Optional[float]:
    bits = get_module_bits(module)
    return float(bits) if bits is not None else None


def set_module_bits(module: torch.nn.Module, bits: int) -> None:
    if hasattr(module, "w_bits"):
        module.w_bits = int(bits)
    quantizer = getattr(module, "weight_quantizer", None)
    if quantizer is not None and hasattr(quantizer, "bits"):
        quantizer.bits = int(bits)
        if hasattr(quantizer, "n_levels"):
            quantizer.n_levels = 2 ** int(bits)
        if hasattr(quantizer, "levels") and callable(
            getattr(quantizer, "_compute_gaussian_levels", None)
        ):
            levels = quantizer._compute_gaussian_levels()
            quantizer.levels = torch.as_tensor(
                levels,
                dtype=quantizer.levels.dtype,
                device=quantizer.levels.device,
            )


@contextmanager
def temporary_bits(module: torch.nn.Module, bits: Optional[float]) -> Iterator[None]:
    """Temporarily override weight bit-width on a single module."""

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
