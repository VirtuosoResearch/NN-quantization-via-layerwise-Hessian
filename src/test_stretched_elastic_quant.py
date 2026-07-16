from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch


sys.path.insert(0, str(Path(__file__).resolve().parent))

from large_qat.models.utils_quant import (  # noqa: E402
    STRETCHED_TERNARY_OUTPUT_OVER_RMS,
    StretchedElasticQuant,
    stretched_ternary_alpha_from_weight,
)
from large_qat.quantization_scheme import (  # noqa: E402
    LSQ,
    STRETCHED_ELASTIC,
    infer_weight_quantizer,
    normalize_weight_quantizer,
)


class StretchedElasticQuantTests(unittest.TestCase):
    def test_w2_defaults_to_canonical_stretched_elastic_name(self):
        self.assertEqual(
            infer_weight_quantizer({"w_bits": 2}), STRETCHED_ELASTIC
        )
        self.assertEqual(infer_weight_quantizer({"w_bits": 4}), LSQ)

    def test_old_checkpoint_name_normalizes_to_canonical_name(self):
        self.assertEqual(
            normalize_weight_quantizer("legacy_stretched_w2", 2),
            STRETCHED_ELASTIC,
        )

    def test_w2_rejects_lsq_override(self):
        with self.assertRaisesRegex(ValueError, "fixed 'stretched_elastic'"):
            normalize_weight_quantizer(LSQ, 2)

    def test_w0_alpha_initializes_optimal_ternary_output_levels(self):
        weight = torch.tensor([[-1.0, 0.0, 1.0]])
        alpha = stretched_ternary_alpha_from_weight(weight)
        quantized = StretchedElasticQuant.apply(weight, alpha, 0, False)

        rms = torch.sqrt(torch.mean(weight.square(), dim=-1, keepdim=True))
        expected_level = STRETCHED_TERNARY_OUTPUT_OVER_RMS * rms
        torch.testing.assert_close(
            quantized,
            torch.cat(
                (-expected_level, torch.zeros_like(expected_level), expected_level),
                dim=1,
            ),
        )

    def test_rowwise_alpha_gradient_does_not_depend_on_output_row_count(self):
        one_row_weight = torch.tensor([[0.2, 0.4]], requires_grad=True)
        one_row_alpha = torch.ones(1, 1, requires_grad=True)
        StretchedElasticQuant.apply(
            one_row_weight, one_row_alpha, 0, False
        ).sum().backward()

        two_row_weight = torch.tensor(
            [[0.2, 0.4], [0.2, 0.4]], requires_grad=True
        )
        two_row_alpha = torch.ones(2, 1, requires_grad=True)
        StretchedElasticQuant.apply(
            two_row_weight, two_row_alpha, 0, False
        ).sum().backward()

        torch.testing.assert_close(
            two_row_alpha.grad,
            one_row_alpha.grad.expand_as(two_row_alpha),
        )


if __name__ == "__main__":
    unittest.main()
