from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import torch


@dataclass(frozen=True)
class QuantizedWeightHandle:
    module: torch.nn.Module
    weight: torch.nn.Parameter
    quantized_weight: Callable[[], torch.Tensor]
    reset_noise: Callable[[], None]
    name: str = ""


def _quantized_weight_for(module: torch.nn.Module) -> torch.Tensor:
    """Call quantized_weight without training-time noise across local module APIs."""

    quantizer = getattr(module, "weight_quantizer", None)
    quantize_hard = getattr(quantizer, "quantize_hard", None)
    if callable(quantize_hard):
        # LOTION-style quantizers are identity in train mode; NSO and the
        # layerwise analyses need the actual RTN grid point regardless of mode.
        return quantize_hard(module.weight)
    try:
        return module.quantized_weight(apply_winq_noise=False)
    except TypeError:
        return module.quantized_weight(dtype=module.weight.dtype, apply_noise=False)


def _reset_noise_for(module: torch.nn.Module) -> None:
    if hasattr(module, "reset_winq_noise"):
        module.reset_winq_noise()
    elif hasattr(module, "reset_noise_buffers"):
        module.reset_noise_buffers()


def iter_quantized_weight_handles(
    model: torch.nn.Module,
) -> Iterable[QuantizedWeightHandle]:
    """Yield quantized linear-like modules from small and large QAT paths."""

    for name, module in model.named_modules():
        weight = getattr(module, "weight", None)
        if not isinstance(weight, torch.nn.Parameter):
            continue
        if not callable(getattr(module, "quantized_weight", None)):
            continue
        yield QuantizedWeightHandle(
            module=module,
            weight=weight,
            quantized_weight=lambda module=module: _quantized_weight_for(module),
            reset_noise=lambda module=module: _reset_noise_for(module),
            name=name,
        )


def configure_small_model_winq_noise(
    model: torch.nn.Module,
    sigma: float,
    location: str,
    freeze: bool,
) -> None:
    """Configure optional WinQ-style noise on modules exposing that hook."""

    for handle in iter_quantized_weight_handles(model):
        configure = getattr(handle.module, "configure_winq_noise", None)
        if callable(configure):
            configure(sigma=sigma, location=location, freeze=freeze)
