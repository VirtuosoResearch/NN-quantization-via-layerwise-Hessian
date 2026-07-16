from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_quantization_hessian_relation import (
    build_coupling_table,
    identify_scope,
    paired_correlation,
    population_stats,
    spectrum_metrics,
)


class QuantizationHessianRelationTests(unittest.TestCase):
    def test_spectrum_metrics_recover_positive_and_negative_first_moments(self):
        metrics = spectrum_metrics(
            {
                "estimated_minimum_eigenvalue": -2.0,
                "estimated_maximum_eigenvalue": 6.0,
                "mean_eigenvalue": 0.2,
                "mean_absolute_eigenvalue": 1.0,
                "negative_spectral_mass": 0.2,
                "near_zero_spectral_mass": 0.5,
                "positive_spectral_mass": 0.3,
                "trace_estimate": 20.0,
                "hessian_frobenius_norm_estimate": 10.0,
            }
        )

        self.assertAlmostEqual(metrics["positive_curvature_moment"], 0.6)
        self.assertAlmostEqual(metrics["negative_curvature_moment_abs"], 0.4)
        self.assertAlmostEqual(
            metrics["positive_to_negative_curvature_moment_ratio"], 1.5
        )
        self.assertAlmostEqual(metrics["curvature_moment_asymmetry"], 0.2)
        self.assertAlmostEqual(metrics["positive_to_negative_edge_ratio"], 3.0)
        self.assertAlmostEqual(metrics["edge_asymmetry"], 0.5)

    def test_population_stats_use_layer_population_standard_deviation(self):
        stats = population_stats([1.0, 2.0, 3.0], "value")

        self.assertAlmostEqual(stats["value_mean"], 2.0)
        self.assertAlmostEqual(stats["value_std"], math.sqrt(2.0 / 3.0))
        self.assertAlmostEqual(stats["value_cv"], math.sqrt(2.0 / 3.0) / 2.0)

    def test_scope_is_inferred_from_selected_layer_names(self):
        scope_type, scope_name = identify_scope(
            [
                "model.layers.3.self_attn.q_proj",
                "model.layers.3.mlp.down_proj",
            ],
            "arbitrary-directory-name",
        )

        self.assertEqual(scope_type, "block")
        self.assertEqual(scope_name, "block-03")

    def test_correlations_report_perfect_monotonic_association(self):
        rows = [
            {"boundary": 1.0, "curvature": 2.0},
            {"boundary": 2.0, "curvature": 4.0},
            {"boundary": 3.0, "curvature": 6.0},
        ]

        result = paired_correlation(rows, "boundary", "curvature")

        self.assertEqual(result["n"], 3)
        self.assertAlmostEqual(result["pearson_r"], 1.0)
        self.assertAlmostEqual(result["spearman_r"], 1.0)

    def test_complete_scope_partition_reports_cross_scope_edge_excess(self):
        global_rows = [
            {
                "experiment": "experiment",
                "checkpoint_step": 10,
                "w_bits": 1,
                "estimated_minimum_eigenvalue": -5.0,
                "estimated_maximum_eigenvalue": 8.0,
            }
        ]
        scope_rows = [
            {
                "experiment": "experiment",
                "checkpoint_step": 10,
                "scope_type": "block",
                "scope_name": "block-00",
                "expected_scope_count": 2,
                "estimated_minimum_eigenvalue": -2.0,
                "estimated_maximum_eigenvalue": 3.0,
            },
            {
                "experiment": "experiment",
                "checkpoint_step": 10,
                "scope_type": "block",
                "scope_name": "block-01",
                "expected_scope_count": 2,
                "estimated_minimum_eigenvalue": -1.0,
                "estimated_maximum_eigenvalue": 6.0,
            },
        ]

        result = build_coupling_table(global_rows, scope_rows)[0]

        self.assertTrue(result["complete_partition"])
        self.assertAlmostEqual(result["negative_edge_coupling_excess"], 3.0)
        self.assertAlmostEqual(result["positive_edge_coupling_excess"], 2.0)


if __name__ == "__main__":
    unittest.main()
