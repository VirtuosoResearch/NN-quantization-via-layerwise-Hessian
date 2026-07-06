"""
NSO-QAT auxiliary loss: computes f(2W - Q(W)) for all quantized layers.

Theory:
    Standard QAT minimizes f(Q(W)) via STE.
    This module adds f(2W - Q(W)) as a symmetric counterpart,
    making training robust to quantization noise in BOTH directions:
        +Delta direction: f(Q(W))      [standard QAT, already present]
        -Delta direction: f(2W - Q(W)) [this module]

    Together they approximate the NSO two-point objective:
        0.5 * [f(Q(W) + Delta) + f(Q(W) - Delta)]
    which implicitly regularizes the Hessian trace in the quantization direction.

Gradient (via STE):
    grad_W L_minus = grad f(2W - Q(W))
    Since d/dW (2W - Q(W)) = 2I - I = I under STE,
    the gradient flows back identically through the minus branch.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn as nn

from algorithms.adapters import QuantizedWeightHandle, iter_quantized_weight_handles
from analysis.sensitivity import _perturb_weight


def _unwrap_model(model: nn.Module) -> nn.Module:
    while True:
        if hasattr(model, "_orig_mod"):
            model = model._orig_mod
            continue
        if hasattr(model, "module"):
            model = model.module
            continue
        return model


def _get_quantized_linear_layers(model: nn.Module) -> List[QuantizedWeightHandle]:
    return list(iter_quantized_weight_handles(_unwrap_model(model)))


@contextmanager
def _perturb_all_weights_minus(
    model: nn.Module,
) -> Iterator[List[QuantizedWeightHandle]]:
    """Temporarily set all quantized layer weights to 2W - Q(W), then restore."""
    layers = _get_quantized_linear_layers(model)
    original_weights: List[Tuple[QuantizedWeightHandle, torch.Tensor]] = []

    for handle in layers:
        weight = handle.weight
        original = weight.data.clone()
        with torch.no_grad():
            handle.reset_noise()
            q_w = handle.quantized_weight().detach()
        original_weights.append((handle, original))
        weight.data = 2.0 * original - q_w

    try:
        yield layers
    finally:
        for handle, original in original_weights:
            handle.weight.data.copy_(original)


def compute_nso_aux_loss(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    type_ctx,
) -> torch.Tensor:
    """Compute f(2W - Q(W)) with a full-model forward under perturbed weights."""
    with _perturb_all_weights_minus(model):
        with type_ctx:
            outputs = model(x, targets=y)
    return outputs["loss"]


def compute_nso_aux_loss_layerwise(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    type_ctx,
    layer_lambdas: Dict[str, float],
    *,
    acc_steps: int = 1,
) -> torch.Tensor:
    """Per-layer weighted aux loss; one forward pass per active layer.

    Backward runs inside the loop so only one layer's graph is live at a time.
    Returns a detached scalar for logging (gradients already applied).
    """
    layers = _get_quantized_linear_layers(model)
    total_aux_loss = 0.0

    for handle in layers:
        lam = layer_lambdas.get(handle.name, 0.0)
        if lam <= 0.0:
            continue

        with torch.no_grad():
            handle.reset_noise()
            delta = handle.quantized_weight().detach() - handle.weight.detach()

        with _perturb_weight(handle, delta, -1.0):
            with type_ctx:
                layer_loss = model(x, targets=y)["loss"]
            (lam * layer_loss / acc_steps).backward()

        total_aux_loss += float((lam * layer_loss).detach())

    return torch.tensor(total_aux_loss, device=x.device)


def _omegas_from_bit_config(layerwise_bit_config: Optional[dict]) -> Dict[str, float]:
    if not layerwise_bit_config:
        return {}

    omegas: Dict[str, float] = {}
    modules = layerwise_bit_config.get("modules")
    if modules is not None:
        entries = {item["name"]: item for item in modules if "name" in item}
    else:
        entries = {
            name: value
            for name, value in layerwise_bit_config.items()
            if isinstance(value, dict)
        }

    for name, cfg_entry in entries.items():
        omega = cfg_entry.get("omega", cfg_entry.get("two_point_omega"))
        if omega is None:
            continue
        omega = abs(float(omega))
        if omega > 0.0:
            omegas[name] = omega
    return omegas


def make_layer_lambdas(
    model: nn.Module,
    base_lambda: float,
    layerwise_bit_config: Optional[dict] = None,
) -> Dict[str, float]:
    """lambda_ell = base_lambda * (omega_ell / mean_omega), else uniform."""
    layer_names = [handle.name for handle in _get_quantized_linear_layers(model)]
    if not layer_names:
        return {}

    omegas = _omegas_from_bit_config(layerwise_bit_config)
    if not omegas:
        return {name: base_lambda for name in layer_names}

    mean_omega = sum(omegas.values()) / len(omegas)
    layer_lambdas = {}
    for name in layer_names:
        if name in omegas:
            layer_lambdas[name] = base_lambda * (omegas[name] / mean_omega)
        else:
            layer_lambdas[name] = base_lambda
    return layer_lambdas


def load_layer_lambdas_from_cfg(
    model: nn.Module,
    cfg,
) -> Optional[Dict[str, float]]:
    """Build per-layer lambdas when --nso-layerwise-lambda is enabled."""
    base_lambda = float(getattr(cfg, "nso_lambda", 0.0))
    if base_lambda <= 0.0:
        return None

    bit_config_path = getattr(cfg, "layerwise_bit_config", None)
    if not bit_config_path:
        return make_layer_lambdas(model, base_lambda, None)

    from analysis.bit_config import load_bit_config

    return make_layer_lambdas(model, base_lambda, load_bit_config(bit_config_path))
