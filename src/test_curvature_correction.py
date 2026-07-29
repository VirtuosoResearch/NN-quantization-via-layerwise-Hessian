from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch


sys.path.insert(0, str(Path(__file__).resolve().parent))

from algorithms.curvature_correction import QuantizedCurvatureCorrector  # noqa: E402
from large_qat.models.utils_quant import QuantizeLinear  # noqa: E402


def _layer(baseline: str) -> QuantizeLinear:
    config = SimpleNamespace(
        a_bits=16,
        qat_baseline=baseline,
        aqg_sigma_step_ratio=0.25,
        aqg_gaussian_truncation=6.0,
        aqg_analytic_scale_response=True,
        weight_quantizer="lsq",
    )
    layer = QuantizeLinear(
        2,
        1,
        bias=False,
        w_bits=1,
        weight_layerwise=False,
        config=config,
    )
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[-0.1, 0.1]]))
        layer.weight_clip_val.fill_(1.0)
    # Keep the test focused on the weight-coordinate correction.  Production
    # use supports a trainable row-wise scale as well.
    layer.weight_clip_val.requires_grad_(False)
    return layer


class QuantizedCurvatureCorrectorTests(unittest.TestCase):
    def test_corrects_ste_and_aqg_without_changing_parameters_or_optimizer_state(self):
        input_ = torch.tensor([[1.0, 0.0]])
        target = torch.tensor([[1.0]])

        for baseline in ("ste", "aqg"):
            with self.subTest(baseline=baseline):
                layer = _layer(baseline)
                optimizer = torch.optim.AdamW(
                    [layer.weight], lr=0.25, betas=(0.9, 0.999), weight_decay=0.0
                )

                def loss_closure():
                    return (layer(input_) - target).square().sum()

                loss_closure().backward()
                original_weight = layer.weight.detach().clone()
                original_gradient = layer.weight.grad.detach().clone()
                original_optimizer_state = copy.deepcopy(optimizer.state_dict())

                corrector = QuantizedCurvatureCorrector(layer, optimizer)
                stats = corrector.correct(loss_closure)

                torch.testing.assert_close(layer.weight, original_weight)
                self.assertEqual(optimizer.state_dict(), original_optimizer_state)
                self.assertEqual(stats["curvature/refreshed"], 1.0)
                self.assertGreater(stats["curvature/code_change_fraction"], 0.0)
                self.assertGreater(stats["curvature/hvp_l2"], 0.0)
                self.assertLess(stats["curvature/predicted_loss_change"], 0.0)
                torch.testing.assert_close(
                    layer.weight.grad,
                    original_gradient * 0.5,
                    rtol=1e-5,
                    atol=1e-6,
                )

    def test_refresh_interval_leaves_non_refresh_gradient_unchanged(self):
        layer = _layer("ste")
        optimizer = torch.optim.AdamW([layer.weight], lr=0.25)
        input_ = torch.tensor([[1.0, 0.0]])
        target = torch.tensor([[1.0]])

        def loss_closure():
            return (layer(input_) - target).square().sum()

        corrector = QuantizedCurvatureCorrector(
            layer, optimizer, refresh_interval=2, start_step=1
        )
        loss_closure().backward()
        original_gradient = layer.weight.grad.detach().clone()
        stats = corrector.correct(loss_closure)

        self.assertEqual(stats["curvature/refreshed"], 0.0)
        torch.testing.assert_close(layer.weight.grad, original_gradient)

    def test_trainable_scale_is_proposed_and_corrected_without_mutation(self):
        layer = _layer("aqg")
        layer.weight_clip_val.requires_grad_(True)
        optimizer = torch.optim.AdamW(
            [layer.weight, layer.weight_clip_val], lr=0.25, weight_decay=0.0
        )
        input_ = torch.tensor([[1.0, 0.0]])
        target = torch.tensor([[1.0]])

        def loss_closure():
            return (layer(input_) - target).square().sum()

        loss_closure().backward()
        original_weight = layer.weight.detach().clone()
        original_scale = layer.weight_clip_val.detach().clone()
        original_scale_gradient = layer.weight_clip_val.grad.detach().clone()

        corrector = QuantizedCurvatureCorrector(layer, optimizer)
        stats = corrector.correct(loss_closure)

        torch.testing.assert_close(layer.weight, original_weight)
        torch.testing.assert_close(layer.weight_clip_val, original_scale)
        self.assertIsNotNone(layer.weight_clip_val.grad)
        self.assertFalse(
            torch.equal(layer.weight_clip_val.grad, original_scale_gradient)
        )
        self.assertGreater(stats["curvature/delta_q_l2"], 0.0)

    def test_requires_adamw(self):
        layer = _layer("ste")
        optimizer = torch.optim.SGD([layer.weight], lr=0.1)
        with self.assertRaisesRegex(TypeError, "requires torch.optim.AdamW"):
            QuantizedCurvatureCorrector(layer, optimizer)


if __name__ == "__main__":
    unittest.main()
