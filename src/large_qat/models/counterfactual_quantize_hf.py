"""HF projection replacement used only by counterfactual training."""

from __future__ import annotations

import torch
from torch import nn

from .counterfactual_grid_phase import CounterfactualGridPhaseLinear
from .quantize_hf import LM_QAT_LINEAR_NAMES


@torch.no_grad()
def quantize_counterfactual_lm_projection_linears(
    model: nn.Module, w_bits: int, quant_config
) -> nn.Module:
    if getattr(quant_config, "qat_baseline", None) != "ste":
        raise ValueError("Counterfactual grid-phase training currently supports STE only")
    if not bool(getattr(quant_config, "counterfactual_grid_phase_experiment", False)):
        raise RuntimeError("Missing counterfactual experiment marker in model config")
    _replace_linears(model, w_bits=w_bits, quant_config=quant_config)
    return model


def _replace_linears(parent: nn.Module, w_bits: int, quant_config) -> None:
    for child_name, child in list(parent.named_children()):
        if isinstance(child, nn.Linear) and child_name in LM_QAT_LINEAR_NAMES:
            parent._modules[child_name] = _clone_counterfactual_linear(
                child, w_bits=w_bits, quant_config=quant_config
            )
        else:
            _replace_linears(child, w_bits=w_bits, quant_config=quant_config)


@torch.no_grad()
def _clone_counterfactual_linear(
    dense: nn.Linear, w_bits: int, quant_config
) -> CounterfactualGridPhaseLinear:
    quantized = CounterfactualGridPhaseLinear(
        dense.in_features,
        dense.out_features,
        bias=dense.bias is not None,
        w_bits=w_bits,
        config=quant_config,
    )
    quantized.to(device=dense.weight.device, dtype=dense.weight.dtype)
    quantized.weight.copy_(dense.weight)
    if dense.bias is not None:
        quantized.bias.copy_(dense.bias)
    quantized.train(dense.training)
    return quantized
