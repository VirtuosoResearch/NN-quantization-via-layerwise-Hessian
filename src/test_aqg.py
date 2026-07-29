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


def _aqg(
    weight,
    alpha,
    bits,
    family,
    ratio=0.25,
    weight_backward="aqg",
    scale_backward="aqg",
):
    return AnalyticGaussianUniformQuant.apply(
        weight,
        alpha,
        bits,
        False,
        family,
        ratio,
        6.0,
        weight_backward,
        scale_backward,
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

    def test_scale_response_does_not_change_weight_hessian(self):
        values = torch.tensor([[-0.7, -0.1, 0.2, 0.8]])

        def weight_hessian_diagonal(scale_response):
            weight = values.clone().requires_grad_(True)
            alpha = torch.ones(1, 1, requires_grad=True)
            output = _aqg(
                weight,
                alpha,
                2,
                STRETCHED_ELASTIC,
                scale_backward="aqg" if scale_response else "frozen",
            ).sum()
            weight_gradient = torch.autograd.grad(
                output, weight, create_graph=True
            )[0]
            return torch.autograd.grad(weight_gradient.sum(), weight)[0]

        with_scale_response = weight_hessian_diagonal(True)
        without_scale_response = weight_hessian_diagonal(False)
        torch.testing.assert_close(without_scale_response, with_scale_response)

    def test_independent_weight_and_scale_backward_configurations(self):
        values = torch.tensor([[-1.2, -0.2, 0.3, 1.1]])

        def gradients(weight_backward, scale_backward):
            weight = values.clone().requires_grad_(True)
            alpha = torch.ones(1, 1, requires_grad=True)
            output = _aqg(
                weight,
                alpha,
                2,
                STRETCHED_ELASTIC,
                weight_backward=weight_backward,
                scale_backward=scale_backward,
            )
            output.sum().backward()
            return weight.grad, alpha.grad

        ste_weight = values.clone().requires_grad_(True)
        ste_alpha = torch.ones(1, 1, requires_grad=True)
        StretchedElasticQuant.apply(
            ste_weight, ste_alpha, 2, False
        ).sum().backward()
        aqg_weight_grad, aqg_scale_grad = gradients("aqg", "aqg")

        weight_only_weight_grad, weight_only_scale_grad = gradients(
            "aqg", "ste"
        )
        torch.testing.assert_close(weight_only_weight_grad, aqg_weight_grad)
        torch.testing.assert_close(weight_only_scale_grad, ste_alpha.grad)

        scale_only_weight_grad, scale_only_scale_grad = gradients(
            "ste", "aqg"
        )
        torch.testing.assert_close(scale_only_weight_grad, ste_weight.grad)
        torch.testing.assert_close(scale_only_scale_grad, aqg_scale_grad)

        ste_only_weight_grad, ste_only_scale_grad = gradients("ste", "ste")
        torch.testing.assert_close(ste_only_weight_grad, ste_weight.grad)
        torch.testing.assert_close(ste_only_scale_grad, ste_alpha.grad)


if __name__ == "__main__":
    unittest.main()
