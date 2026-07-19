from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import torch


sys.path.insert(0, str(Path(__file__).resolve().parent))

from large_qat.models.utils_quant import (  # noqa: E402
    AnalyticGaussianUniformQuant,
    LsqBinaryTernaryExtension,
    StretchedElasticQuant,
)
from large_qat.quantization_scheme import LSQ, STRETCHED_ELASTIC  # noqa: E402


def _aqg(weight, alpha, bits, family, ratio=0.25):
    return AnalyticGaussianUniformQuant.apply(
        weight,
        alpha,
        bits,
        False,
        family,
        ratio,
        6.0,
        True,
    )


class AnalyticGaussianUniformQuantTests(unittest.TestCase):
    def test_forward_matches_existing_hard_quantizers(self):
        values = torch.linspace(-2.0, 2.0, 101).reshape(1, -1)
        alpha = torch.ones(1, 1)
        cases = (
            (0, STRETCHED_ELASTIC, StretchedElasticQuant),
            (2, STRETCHED_ELASTIC, StretchedElasticQuant),
            (1, LSQ, LsqBinaryTernaryExtension),
            (4, LSQ, LsqBinaryTernaryExtension),
        )
        for bits, family, reference in cases:
            with self.subTest(bits=bits, family=family):
                expected = reference.apply(values, alpha, bits, False)
                actual = _aqg(values, alpha, bits, family)
                torch.testing.assert_close(actual, expected)

    def test_bf16_forward_preserves_fp32_scale_quantization(self):
        values = torch.tensor([[-0.8, -0.2, 0.2, 0.8]], dtype=torch.bfloat16)
        alpha = torch.tensor([[0.997]], dtype=torch.float32)
        expected = StretchedElasticQuant.apply(values, alpha, 0, False).to(
            dtype=values.dtype
        )
        actual = _aqg(values, alpha, 0, STRETCHED_ELASTIC).to(dtype=values.dtype)
        torch.testing.assert_close(actual, expected)

    def test_w0_weight_response_matches_gaussian_boundary_sum(self):
        weight = torch.tensor([[0.0]], requires_grad=True)
        alpha = torch.ones(1, 1, requires_grad=True)
        _aqg(weight, alpha, 0, STRETCHED_ELASTIC).sum().backward()

        # W0 has normalized boundaries +/-1/3 and level spacing 2/3.
        # sigma is 0.25 level spacings, so both standardized distances are 2.
        phi_at_two = math.exp(-2.0) / math.sqrt(2.0 * math.pi)
        expected = torch.tensor(2.0 * phi_at_two / 0.25)
        torch.testing.assert_close(weight.grad.squeeze(), expected)

    def test_w0_scale_response_matches_closed_form(self):
        ratio = 0.25
        value = 0.2
        weight = torch.tensor([[value]], requires_grad=True)
        alpha = torch.ones(1, 1, requires_grad=True)
        _aqg(weight, alpha, 0, STRETCHED_ELASTIC, ratio).sum().backward()

        level_step = 2.0 / 3.0
        sigma = ratio * level_step
        boundaries = (-1.0 / 3.0, 1.0 / 3.0)

        def phi(z):
            return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)

        def cdf(z):
            return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

        standardized = [(value - boundary) / sigma for boundary in boundaries]
        smoothed_code = -2.0 / 3.0 + level_step * sum(
            cdf(z) for z in standardized
        )
        expected = smoothed_code - sum(
            boundary * phi(z) / ratio
            for boundary, z in zip(boundaries, standardized)
        )
        torch.testing.assert_close(alpha.grad.squeeze(), torch.tensor(expected))


if __name__ == "__main__":
    unittest.main()
