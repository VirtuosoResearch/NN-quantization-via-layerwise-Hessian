from __future__ import annotations

import torch
from torch import nn

from .quest import QuestLinear
from .utils_quant import QuantizeLinear


LM_QAT_LINEAR_NAMES = {
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
}

LLAMA_QAT_LINEAR_NAMES = LM_QAT_LINEAR_NAMES


@torch.no_grad()
def quantize_lm_projection_linears(model: nn.Module, w_bits: int, quant_config) -> nn.Module:
    """Replace HF decoder-LM projections with the selected large QAT linear."""

    _replace_linears(model, w_bits=w_bits, quant_config=quant_config)
    return model


@torch.no_grad()
def quantize_llama_linears(model: nn.Module, w_bits: int, quant_config) -> nn.Module:
    """Backward-compatible alias for older large-model scripts."""

    return quantize_lm_projection_linears(model, w_bits=w_bits, quant_config=quant_config)


def _replace_linears(parent: nn.Module, w_bits: int, quant_config) -> None:
    for child_name, child in list(parent.named_children()):
        if isinstance(child, nn.Linear) and child_name in LM_QAT_LINEAR_NAMES:
            parent._modules[child_name] = _clone_quantized_linear(
                child,
                w_bits=w_bits,
                quant_config=quant_config,
            )
        else:
            _replace_linears(child, w_bits=w_bits, quant_config=quant_config)


@torch.no_grad()
def _clone_quantized_linear(
    dense: nn.Linear,
    w_bits: int,
    quant_config,
) -> nn.Linear:
    if getattr(quant_config, "qat_baseline", None) == "quest":
        quantized = QuestLinear(
            dense.in_features,
            dense.out_features,
            bias=dense.bias is not None,
            w_bits=w_bits,
            a_bits=quant_config.a_bits,
            block_size=quant_config.quest_hadamard_block_size,
            weight_trust=quant_config.quest_weight_trust,
            activation_trust=quant_config.quest_activation_trust,
        )
    else:
        quantized = QuantizeLinear(
            dense.in_features,
            dense.out_features,
            bias=dense.bias is not None,
            w_bits=w_bits,
            config=quant_config,
        )
    quantized.to(device=dense.weight.device, dtype=dense.weight.dtype)
    # Learned quantization scales and JacQuant's EMA gains need FP32 update
    # resolution. Casting them to BF16 can make small optimizer/EMA updates
    # disappear. The large latent matrices stay in the model dtype; only the
    # small row-wise scales and group-wise gains are promoted.
    weight_clip_val = getattr(quantized, "weight_clip_val", None)
    if isinstance(weight_clip_val, nn.Parameter):
        weight_clip_val.data = weight_clip_val.data.float()
    jacquant_group_gain = getattr(quantized, "jacquant_group_gain", None)
    if isinstance(jacquant_group_gain, torch.Tensor):
        quantized.jacquant_group_gain = jacquant_group_gain.float()
    quantized.weight.copy_(dense.weight)
    if dense.bias is not None:
        quantized.bias.copy_(dense.bias)
    quantized.train(dense.training)
    return quantized
