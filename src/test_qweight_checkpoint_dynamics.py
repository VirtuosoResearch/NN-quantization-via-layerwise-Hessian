from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch


sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_qweight_checkpoint_dynamics import (
    boundary_crossing_counts,
    central_transition_counts,
    compare_layer,
    finalize,
    quantize,
    summarize_boundary_crossings,
)


class TensorHandle:
    def __init__(self, tensors: dict[str, torch.Tensor]):
        self.tensors = tensors

    def get_tensor(self, key: str) -> torch.Tensor:
        return self.tensors[key]


class QWeightCheckpointDynamicsTests(unittest.TestCase):
    def _counts(
        self,
        weight_a: torch.Tensor,
        weight_b: torch.Tensor,
        bits: int,
        weight_quantizer: str = "auto",
    ):
        alpha = torch.ones(weight_a.shape[0], 1)
        code_a, _ = quantize(weight_a, alpha, bits, weight_quantizer)
        code_b, _ = quantize(weight_b, alpha, bits, weight_quantizer)
        return central_transition_counts(
            weight_a, weight_b, code_a, code_b, code_b, bits, weight_quantizer
        )

    def test_w1_zero_crossings_are_adjacent_central_code_flips(self):
        weight_a = torch.tensor([[-0.1, 0.1]])
        weight_b = torch.tensor([[0.1, -0.1]])

        counts = self._counts(weight_a, weight_b, bits=1)

        self.assertEqual(counts["latent_zero_crossings"], 2)
        self.assertEqual(counts["central_code_sign_flips"], 2)
        self.assertEqual(counts["central_adjacent_flips"], 2)
        self.assertEqual(counts["zero_crossings_without_code_change"], 0)
        self.assertEqual(counts["level_jump_sq_sum"], 2.0)

    def test_w2_keeps_the_zero_boundary(self):
        weight_a = torch.tensor([[-0.1, 0.1, -0.75]])
        weight_b = torch.tensor([[0.1, -0.1, 0.75]])

        counts = self._counts(weight_a, weight_b, bits=2)

        self.assertEqual(counts["central_code_sign_flips"], 3)
        self.assertEqual(counts["central_adjacent_flips"], 2)
        self.assertEqual(counts["level_jump_sq_sum"], 11.0)

    def test_w4_zero_bin_absorbs_latent_sign_crossings(self):
        weight_a = torch.tensor([[-0.1, 0.1, -0.6]])
        weight_b = torch.tensor([[0.1, -0.1, 0.6]])

        counts = self._counts(weight_a, weight_b, bits=4)

        self.assertEqual(counts["latent_zero_crossings"], 3)
        self.assertEqual(counts["central_code_sign_flips"], 1)
        self.assertEqual(counts["central_adjacent_flips"], 0)
        self.assertEqual(counts["zero_crossings_without_code_change"], 2)
        self.assertEqual(counts["zero_code_a"], 2)
        self.assertEqual(counts["zero_code_retained"], 2)

    def test_w1_central_flip_physical_q_energy(self):
        layer = "model.layers.0.self_attn.q_proj"
        handle_a = TensorHandle(
            {
                f"{layer}.weight": torch.tensor([[-0.1, 0.1]]),
                f"{layer}.weight_clip_val": torch.ones(1, 1),
            }
        )
        handle_b = TensorHandle(
            {
                f"{layer}.weight": torch.tensor([[0.1, -0.1]]),
                f"{layer}.weight_clip_val": torch.ones(1, 1),
            }
        )

        raw = compare_layer(handle_a, handle_b, layer, w_bits=1, device="cpu")
        metrics = finalize(raw, step_gap=1)

        # Each of the two W1 reconstructions jumps from -1 to +1 or vice versa.
        self.assertEqual(raw["central_flip_quantized_delta_sq"], 8.0)
        self.assertEqual(
            metrics["central_flip_quantized_delta_energy_per_weight"], 4.0
        )
        self.assertEqual(
            metrics[
                "fixed_clip_central_flip_quantized_delta_energy_per_weight"
            ],
            4.0,
        )

    def test_boundary_crossings_count_every_intervening_threshold(self):
        alpha = torch.ones(1, 1)
        cases = (
            (1, torch.tensor([[-0.1]]), torch.tensor([[0.1]]), 1),
            (0, torch.tensor([[-0.6]]), torch.tensor([[0.6]]), 2),
            (2, torch.tensor([[-0.75]]), torch.tensor([[0.75]]), 3),
            (4, torch.tensor([[-1.2]]), torch.tensor([[1.2]]), 2),
        )
        for bits, weight_a, weight_b, expected_crossings in cases:
            with self.subTest(bits=bits):
                code_a, _ = quantize(weight_a, alpha, bits)
                code_b, _ = quantize(weight_b, alpha, bits)
                records = boundary_crossing_counts(
                    code_a, code_b, code_b, bits
                )
                self.assertEqual(
                    sum(record["crossing_count"] for record in records),
                    expected_crossings,
                )

    def test_effective_boundary_count_tracks_crossing_concentration(self):
        records = [
            {
                "crossing_count": count,
                "upward_crossing_count": count,
                "downward_crossing_count": 0,
                "fixed_clip_crossing_count": count,
                "fixed_clip_upward_crossing_count": count,
                "fixed_clip_downward_crossing_count": 0,
                "is_nearest_to_zero": index < 2,
            }
            for index, count in enumerate((5, 5, 0))
        ]
        summary = summarize_boundary_crossings(records, numel=100, step_gap=10)
        self.assertEqual(summary["boundary_crossing_effective_count"], 2.0)
        self.assertEqual(summary["boundary_crossing_max_share"], 0.5)
        self.assertEqual(summary["boundary_crossing_nearest_zero_share"], 1.0)


if __name__ == "__main__":
    unittest.main()
