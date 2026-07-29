from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch


sys.path.insert(0, str(Path(__file__).resolve().parent))

from large_qat.models.quest import (  # noqa: E402
    OPTIMAL_GAUSSIAN_SCALES,
    QuestHadamardTrustQuantizer,
    QuestLinear,
    block_hadamard_transform,
)


class QuestTernaryTests(unittest.TestCase):
    def test_w0_uses_three_symmetric_levels(self):
        inputs = torch.tensor(
            [[-3.0, -1.0, 1.0, 3.0], [3.0, 1.0, -1.0, -3.0]]
        )
        quantizer = QuestHadamardTrustQuantizer(bits=0, block_size=4)

        quantized = quantizer(inputs)
        transformed = block_hadamard_transform(inputs, block_size=4)
        std = torch.sqrt(
            torch.mean(transformed.float().square(), dim=-1, keepdim=True)
        )
        scale = OPTIMAL_GAUSSIAN_SCALES[0] * std + 1e-8
        expected_codes = torch.round(torch.clamp(transformed, -scale, scale) / scale)

        torch.testing.assert_close(quantized, expected_codes * scale)
        torch.testing.assert_close(
            torch.unique(expected_codes).sort().values,
            torch.tensor([-1.0, 0.0, 1.0]),
        )

    def test_quest_linear_accepts_effective_w1_58(self):
        layer = QuestLinear(
            in_features=4,
            out_features=2,
            w_bits=0,
            a_bits=16,
            block_size=4,
        )

        output = layer(torch.randn(3, 4))

        self.assertEqual(layer.weight_quantizer.n_levels, 3)
        self.assertEqual(output.shape, (3, 2))

    def test_unsupported_weight_width_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "effective W1.58"):
            QuestHadamardTrustQuantizer(bits=9, block_size=4)


if __name__ == "__main__":
    unittest.main()
