from types import SimpleNamespace

import torch
from torch import nn

from algorithms.jacquant import JacQuantProbe
from large_qat.models.quantize_hf import _clone_quantized_linear
from large_qat.models.utils_quant import QuantizeLinear


def _jacquant_config(group_size=2):
    return SimpleNamespace(
        weight_quantizer="stretched_elastic",
        a_bits=16,
        qat_baseline="jacquant",
        jacquant_group_size=group_size,
    )


def test_jacquant_replaces_weight_ste_with_group_gain():
    layer = QuantizeLinear(
        4,
        1,
        bias=False,
        w_bits=2,
        config=_jacquant_config(),
    )
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[-0.6, -0.2, 0.2, 0.6]]))
        layer.weight_clip_val.fill_(0.25)
        layer.jacquant_group_gain.copy_(torch.tensor([[0.25, 0.75]]))

    layer.quantized_weight(dtype=torch.float32).sum().backward()

    expected = torch.tensor([[0.25, 0.25, 0.75, 0.75]])
    torch.testing.assert_close(layer.weight.grad, expected)
    assert layer.weight_clip_val.grad is not None


class _LinearSensitivityModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.arange(8, dtype=torch.float32).reshape(2, 4))
        self.jacquant_group_size = 2
        self.register_buffer(
            "jacquant_group_gain", torch.ones(2, 2), persistent=False
        )

    def quantized_weight(self, dtype=None, apply_noise=False):
        del apply_noise
        return self.hard_quantized_weight(self.weight, dtype=dtype)

    def hard_quantized_weight(self, weight, dtype=None):
        return (0.4 * weight).to(dtype or weight.dtype)


def test_jacquant_probe_learns_group_slope_and_restores_state():
    model = nn.Sequential(_LinearSensitivityModule())
    probe = JacQuantProbe(
        model,
        group_size=2,
        update_interval=1,
        probe_sigma=1e-2,
        beta=1.0,
        eps=1e-12,
        seed=7,
    )

    stats = probe.step()

    torch.testing.assert_close(
        model[0].jacquant_group_gain,
        torch.full((2, 2), 0.4),
        atol=1e-5,
        rtol=1e-5,
    )
    assert stats["jacquant/refreshed"] == 1.0

    restored_model = nn.Sequential(_LinearSensitivityModule())
    restored = JacQuantProbe(
        restored_model,
        group_size=2,
        update_interval=1,
        probe_sigma=1e-2,
        beta=1.0,
        eps=1e-12,
        seed=7,
    )
    restored.load_state_dict(probe.state_dict())
    torch.testing.assert_close(
        restored_model[0].jacquant_group_gain,
        model[0].jacquant_group_gain,
    )
    assert restored.step_count == probe.step_count


def test_jacquant_gain_stays_fp32_when_model_weights_are_bf16():
    dense = nn.Linear(4, 2, bias=False, dtype=torch.bfloat16)
    layer = _clone_quantized_linear(
        dense,
        w_bits=2,
        quant_config=_jacquant_config(),
    )

    assert layer.weight.dtype == torch.bfloat16
    assert layer.jacquant_group_gain.dtype == torch.float32


if __name__ == "__main__":
    test_jacquant_replaces_weight_ste_with_group_gain()
    test_jacquant_probe_learns_group_slope_and_restores_state()
    test_jacquant_gain_stays_fp32_when_model_weights_are_bf16()
    print("JacQuant tests passed.")
