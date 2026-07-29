from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import torch


sys.path.insert(0, str(Path(__file__).resolve().parent))

from large_qat.boundary_update_distribution import (
    _BoundarySnapshot,
    _compare_snapshot,
    _finalize_bins,
    parse_boundary_distance_edges,
)


def _snapshot(
    weight: list[float],
    code: list[int],
    distance: list[float],
) -> _BoundarySnapshot:
    weight_tensor = torch.tensor(weight, dtype=torch.float32)
    return _BoundarySnapshot(
        represented_numel=8,
        weight=weight_tensor,
        alpha=torch.ones_like(weight_tensor),
        code=torch.tensor(code, dtype=torch.int8),
        qstep=torch.ones_like(weight_tensor),
        normalized_boundary_distance=torch.tensor(distance),
    )


class BoundaryUpdateDistributionTest(unittest.TestCase):
    def test_boundary_bins_are_left_closed_and_parameter_weighted(self) -> None:
        edges = (0.0, 0.1, 0.5, math.inf)
        before = _snapshot(
            [0.0, 0.0, 0.0, 0.0],
            [0, 0, 0, 0],
            [0.0, 0.099, 0.1, 0.7],
        )
        after = _snapshot(
            [1.0, 2.0, 3.0, 4.0],
            [0, 1, 0, 1],
            [0.0, 0.0, 0.0, 0.0],
        )

        rows = _finalize_bins(_compare_snapshot(before, after, edges), edges)

        self.assertEqual(
            [row["represented_coordinate_count"] for row in rows], [4, 2, 2]
        )
        self.assertEqual(rows[0]["mean_abs_delta_w"], 1.5)
        self.assertEqual(rows[0]["boundary_crossing_rate"], 0.5)
        self.assertEqual(rows[1]["mean_abs_delta_w"], 3.0)
        self.assertEqual(rows[2]["mean_abs_delta_w"], 4.0)
        self.assertEqual(
            sum(float(row["coordinate_fraction"]) for row in rows), 1.0
        )
        self.assertTrue(
            math.isclose(
                sum(float(row["update_energy_fraction"]) for row in rows),
                1.0,
            )
        )

    def test_parse_boundary_distance_edges(self) -> None:
        self.assertEqual(
            parse_boundary_distance_edges("0, .1, 1, inf"),
            (0.0, 0.1, 1.0, math.inf),
        )
        with self.assertRaises(ValueError):
            parse_boundary_distance_edges("0.1,1,inf")
        with self.assertRaises(ValueError):
            parse_boundary_distance_edges("0,1,0.5,inf")


if __name__ == "__main__":
    unittest.main()
