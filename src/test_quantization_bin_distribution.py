from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch


sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_quantization_bin_distribution import (
    boundary_alignment_statistics,
    normalized_bin_centers,
    normalized_decision_boundaries,
    quantization_coordinates,
    residual_moments,
)


class QuantizationBinDistributionTests(unittest.TestCase):
    def test_two_bit_centers_and_boundaries(self):
        weight = torch.tensor(
            [[-0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75]],
            dtype=torch.float32,
        )
        alpha = torch.ones(1, 1)
        latent, residual, boundary = quantization_coordinates(weight, alpha, 2)

        self.assertTrue(torch.equal(latent, weight))
        center_indices = torch.tensor([0, 2, 4, 6])
        boundary_indices = torch.tensor([1, 3, 5])
        self.assertTrue(
            torch.allclose(
                residual.index_select(1, center_indices), torch.zeros(1, 4)
            )
        )
        self.assertTrue(
            torch.allclose(
                boundary.index_select(1, center_indices), torch.full((1, 4), 0.5)
            )
        )
        self.assertTrue(
            torch.allclose(
                residual.index_select(1, boundary_indices).abs(),
                torch.full((1, 3), 0.5),
            )
        )
        self.assertTrue(
            torch.allclose(
                boundary.index_select(1, boundary_indices), torch.zeros(1, 3)
            )
        )

    def test_rowwise_alpha_is_removed_from_plot_coordinates(self):
        weight = torch.tensor([[0.25], [0.5]])
        alpha = torch.tensor([[1.0], [2.0]])
        latent, residual, boundary = quantization_coordinates(weight, alpha, 2)

        self.assertTrue(torch.allclose(latent, torch.full((2, 1), 0.25)))
        self.assertTrue(torch.allclose(residual, torch.zeros(2, 1)))
        self.assertTrue(torch.allclose(boundary, torch.full((2, 1), 0.5)))

    def test_saturated_residual_is_not_mislabeled_as_near_boundary(self):
        weight = torch.tensor([[0.99]])
        alpha = torch.ones(1, 1)
        _, residual, boundary = quantization_coordinates(weight, alpha, 2)

        self.assertAlmostEqual(float(residual.item()), -0.48, places=6)
        self.assertAlmostEqual(float(boundary.item()), 0.98, places=6)
        moments = residual_moments(residual, boundary)
        self.assertEqual(moments["boundary_within_0p05_qstep"], 0)

    def test_normalized_centers_match_large_qat_quantizers(self):
        self.assertEqual(normalized_bin_centers(1), [-1.0, 1.0])
        self.assertEqual(normalized_bin_centers(2), [-0.75, -0.25, 0.25, 0.75])
        self.assertEqual(normalized_bin_centers(3), [float(x) for x in range(-4, 4)])

    def test_zero_boundary_separates_w1_w2_from_w1p58_w4(self):
        self.assertEqual(normalized_decision_boundaries(1), [0.0])
        self.assertEqual(
            normalized_decision_boundaries(0), [-1.0 / 3.0, 1.0 / 3.0]
        )
        self.assertEqual(normalized_decision_boundaries(2), [-0.5, 0.0, 0.5])
        self.assertNotIn(0.0, normalized_decision_boundaries(4))

    def test_boundary_density_uses_qstep_scaled_bandwidth(self):
        # W2 has qstep/alpha=0.5.  At threshold 0.1, the +/-0.04 values are
        # assigned to the central boundary and +/-0.2 are outside its window.
        latent = torch.tensor([[-0.2, -0.04, 0.04, 0.2]])
        summary, records = boundary_alignment_statistics(latent, 2)
        self.assertTrue(summary["zero_is_decision_boundary"])
        self.assertFalse(summary["zero_is_bin_center"])
        self.assertEqual(summary["fraction_in_zero_cell"], 0.0)
        self.assertEqual(summary["zero_to_nearest_boundary_qstep"], 0.0)
        central = next(
            row
            for row in records
            if row["is_zero_boundary"] and row["threshold_qstep"] == 0.1
        )
        self.assertEqual(central["count"], 2)
        self.assertAlmostEqual(central["fraction_of_weights"], 0.5)

    def test_w1p58_zero_cell_contains_central_latent_mass(self):
        latent = torch.tensor([[-0.4, -0.2, 0.0, 0.2, 0.4]])
        summary, _ = boundary_alignment_statistics(latent, 0)
        self.assertFalse(summary["zero_is_decision_boundary"])
        self.assertTrue(summary["zero_is_bin_center"])
        self.assertAlmostEqual(summary["fraction_in_zero_cell"], 3.0 / 5.0)


if __name__ == "__main__":
    unittest.main()
