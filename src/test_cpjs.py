from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch


sys.path.insert(0, str(Path(__file__).resolve().parent))

from algorithms.cpjs import CPJSGradientScaler, _layer_bin_width  # noqa: E402


class _TinyQuantizedLinear(torch.nn.Module):
    def __init__(self, in_features=2):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.arange(1, in_features + 1, dtype=torch.float32).unsqueeze(0)
        )
        self.weight_clip_val = torch.nn.Parameter(torch.ones(1, 1))
        self.w_bits = 2

    def quantized_weight(self):
        return self.weight


class _TinyModel(torch.nn.Module):
    def __init__(self, in_features=2):
        super().__init__()
        self.linear = _TinyQuantizedLinear(in_features)


class CPJSTests(unittest.TestCase):
    def test_binary_bin_width_is_two_alpha(self):
        model = _TinyModel()
        model.linear.w_bits = 1
        scaler = CPJSGradientScaler(model, gamma=1.0, group_size=2)
        self.assertEqual(_layer_bin_width(scaler.handles[0]).item(), 2.0)

    def test_second_step_scales_once_and_caches_raw_gradient(self):
        model = _TinyModel()
        scaler = CPJSGradientScaler(
            model, gamma=0.5, eps=1e-8, group_size=2, beta=0.9
        )

        model.linear.weight.grad = torch.tensor([[1.0, 0.0]])
        scaler.scale_before_clipping()
        torch.testing.assert_close(
            model.linear.weight.grad,
            torch.tensor([[1.0, 0.0]]),
        )

        # The optimizer hook must not apply CPJS twice after the explicit
        # pre-clipping call.
        scaler.optimizer_step_pre_hook()
        torch.testing.assert_close(
            model.linear.weight.grad,
            torch.tensor([[1.0, 0.0]]),
        )

        with torch.no_grad():
            model.linear.weight[0, 0] -= 0.1
        model.linear.weight.grad = torch.tensor([[0.9, 0.0]])
        scaler.scale_before_clipping()

        # delta_w=-0.1 and delta_g=-0.1 give kappa=1. For two-bit stretched
        # quantization a_b=alpha/2=0.5 and gamma=0.5. The layer L2 gradient
        # norm is 0.9, hence B=1-0.5*0.5/0.9=13/18.
        self.assertAlmostEqual(scaler.stats["cpjs/avg_kappa"], 1.0, places=4)
        self.assertAlmostEqual(scaler.stats["cpjs/avg_bl"], 13.0 / 18.0, places=4)
        torch.testing.assert_close(
            model.linear.weight.grad,
            torch.tensor([[0.65, 0.0]]),
            rtol=1e-5,
            atol=1e-6,
        )
        torch.testing.assert_close(
            scaler.state_dict()["previous"]["linear"]["grad"],
            torch.tensor([[0.9, 0.0]]),
        )

    def test_groups_get_independent_curvature_penalties(self):
        model = _TinyModel(in_features=4)
        scaler = CPJSGradientScaler(
            model,
            gamma=0.5,
            eps=1e-8,
            granularity="group",
            group_size=2,
            beta=0.9,
        )

        model.linear.weight.grad = torch.tensor([[1.0, 0.0, 1.0, 0.0]])
        scaler.scale_before_clipping()
        with torch.no_grad():
            model.linear.weight[0, 0] -= 0.1
            model.linear.weight[0, 2] -= 0.1
        model.linear.weight.grad = torch.tensor([[0.9, 0.0, 1.1, 0.0]])
        scaler.scale_before_clipping()

        # The first group has positive curvature and is damped. The second
        # has negative curvature, so max(0, kappa) leaves it unchanged.
        torch.testing.assert_close(
            model.linear.weight.grad,
            torch.tensor([[0.4, 0.0, 1.1, 0.0]]),
            rtol=1e-5,
            atol=1e-6,
        )
        self.assertAlmostEqual(
            scaler.stats["cpjs/negative_kappa_fraction"], 0.5, places=5
        )
        self.assertAlmostEqual(scaler.stats["cpjs/avg_kappa"], 0.0, places=5)
        self.assertAlmostEqual(
            scaler.stats["cpjs/avg_positive_kappa"], 0.5, places=4
        )
        self.assertAlmostEqual(scaler.stats["cpjs/zero_bl_fraction"], 0.0)

    def test_layer_uses_one_secant_for_the_whole_matrix(self):
        model = _TinyModel(in_features=4)
        scaler = CPJSGradientScaler(
            model, gamma=0.5, eps=1e-8, granularity="layer", group_size=2
        )

        model.linear.weight.grad = torch.tensor([[1.0, 0.0, 1.0, 0.0]])
        scaler.scale_before_clipping()
        with torch.no_grad():
            model.linear.weight[0, 0] -= 0.1
            model.linear.weight[0, 2] -= 0.1
        model.linear.weight.grad = torch.tensor([[0.9, 0.0, 1.1, 0.0]])
        scaler.scale_before_clipping()

        # The two group numerators have opposite signs and cancel at layer
        # granularity, so the one layer multiplier remains exactly one.
        torch.testing.assert_close(
            model.linear.weight.grad,
            torch.tensor([[0.9, 0.0, 1.1, 0.0]]),
        )
        self.assertAlmostEqual(scaler.stats["cpjs/avg_kappa"], 0.0, places=5)
        self.assertAlmostEqual(scaler.stats["cpjs/avg_bl"], 1.0, places=5)

    def test_layer_eps_uses_full_secant_scale(self):
        model = _TinyModel()
        scaler = CPJSGradientScaler(
            model, gamma=0.0, eps=1e-8, granularity="layer", group_size=2
        )

        model.linear.weight.grad = torch.tensor([[1.0, 0.0]])
        scaler.scale_before_clipping()
        previous_weight = model.linear.weight.detach().clone()
        previous_grad = torch.tensor([[1.0, 0.0]])
        with torch.no_grad():
            model.linear.weight[0, 0] += 1e-4
        model.linear.weight.grad = torch.tensor([[1.0001, 0.0]])
        current_weight = model.linear.weight.detach().clone()
        current_grad = model.linear.weight.grad.detach().clone()
        scaler.scale_before_clipping()

        delta_w = current_weight - previous_weight
        delta_g = current_grad - previous_grad
        expected = (delta_w * delta_g).sum() / (
            delta_w.square().sum() + 1e-8
        )
        self.assertAlmostEqual(
            scaler.stats["cpjs/avg_kappa"], expected.item(), places=5
        )

    def test_state_round_trip_uses_module_names(self):
        source_model = _TinyModel()
        source = CPJSGradientScaler(source_model, gamma=1.0, group_size=2)
        source_model.linear.weight.grad = torch.tensor([[1.0, 0.0]])
        source.scale_before_clipping()

        restored_model = _TinyModel()
        restored = CPJSGradientScaler(restored_model, gamma=1.0, group_size=2)
        restored.load_state_dict(source.state_dict())

        restored_state = restored.state_dict()["previous"]["linear"]
        torch.testing.assert_close(
            restored_state["weight"], source_model.linear.weight.detach()
        )
        torch.testing.assert_close(
            restored_state["grad"], torch.tensor([[1.0, 0.0]])
        )
        torch.testing.assert_close(
            restored_state["numerator"], torch.zeros(())
        )
        torch.testing.assert_close(
            restored_state["denominator"], torch.zeros(())
        )

    def test_rejects_invalid_hyperparameters(self):
        model = _TinyModel()
        with self.assertRaisesRegex(ValueError, "gamma"):
            CPJSGradientScaler(model, gamma=-1.0)
        with self.assertRaisesRegex(ValueError, "eps"):
            CPJSGradientScaler(model, gamma=1.0, eps=0.0)
        with self.assertRaisesRegex(ValueError, "group_size"):
            CPJSGradientScaler(model, gamma=1.0, group_size=0)
        with self.assertRaisesRegex(ValueError, "group_size"):
            CPJSGradientScaler(
                model, gamma=1.0, granularity="group", group_size=3
            )
        with self.assertRaisesRegex(ValueError, "beta"):
            CPJSGradientScaler(model, gamma=1.0, group_size=2, beta=1.0)
        with self.assertRaisesRegex(ValueError, "granularity"):
            CPJSGradientScaler(model, gamma=1.0, granularity="row")


if __name__ == "__main__":
    unittest.main()
