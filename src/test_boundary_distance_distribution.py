from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import torch


sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_boundary_distance_distribution import (
    DEFAULT_DISTANCE_EDGES,
    bin_distances,
    finalize_bins,
    parse_distance_edges,
)
from analyze_quantization_bin_distribution import (
    quantization_coordinates,
    step_over_alpha,
)
from large_qat.quantization_scheme import LSQ, STRETCHED_ELASTIC


class StaticBoundaryDistanceDistributionTest(unittest.TestCase):
    def test_default_bins_have_width_point_one(self) -> None:
        edges = parse_distance_edges(DEFAULT_DISTANCE_EDGES)
        self.assertEqual(len(edges), 12)
        for left, right in zip(edges[:-2], edges[1:-1]):
            self.assertTrue(math.isclose(right - left, 0.1))
        self.assertEqual(edges[-2], 1.0)
        self.assertTrue(math.isinf(edges[-1]))

    def test_distance_matches_quantizer_decision_boundaries(self) -> None:
        alpha = torch.full((3,), 2.0)
        cases = (
            (1, LSQ, [-0.4, 0.0, 0.6], [0.2, 0.0, 0.3]),
            (2, STRETCHED_ELASTIC, [-1.5, 0.2, 1.6], [0.25, 0.1, 0.3]),
            (4, LSQ, [-0.4, 0.4, 2.4], [0.3, 0.3, 0.3]),
        )
        for bits, quantizer, weights, expected in cases:
            _, _, distance_over_qstep = quantization_coordinates(
                torch.tensor(weights), alpha, bits, quantizer
            )
            distance = distance_over_qstep * step_over_alpha(bits, quantizer)
            self.assertTrue(torch.allclose(distance, torch.tensor(expected)))

    def test_left_closed_bins_and_cdf(self) -> None:
        edges = (0.0, 0.1, 0.5, math.inf)
        raw, nonfinite = bin_distances(
            torch.tensor([0.0, 0.099, 0.1, 0.5, 2.0, float("nan")]),
            edges,
        )
        rows = finalize_bins(raw, edges)

        self.assertEqual(nonfinite, 1)
        self.assertEqual([row["coordinate_count"] for row in rows], [2, 1, 2])
        self.assertEqual(
            [row["cumulative_coordinate_fraction"] for row in rows],
            [0.4, 0.6, 1.0],
        )
        self.assertTrue(
            math.isclose(
                sum(float(row["coordinate_fraction"]) for row in rows), 1.0
            )
        )

    def test_edge_validation(self) -> None:
        self.assertEqual(
            parse_distance_edges("0, .1, 1, inf"),
            (0.0, 0.1, 1.0, math.inf),
        )
        with self.assertRaises(ValueError):
            parse_distance_edges("0.1,1,inf")
        with self.assertRaises(ValueError):
            parse_distance_edges("0,1,0.5,inf")


if __name__ == "__main__":
    unittest.main()
