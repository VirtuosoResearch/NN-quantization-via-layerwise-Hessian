"""Isolated exploratory half-step grid-phase weight quantizer.

Nothing in the standard model-construction path imports this module.  It is
used only by ``large_counterfactual_main.py`` through the explicitly separate
replacement function in ``counterfactual_quantize_hf.py``.

The forward grid has the same number of reconstruction levels and the same
row-wise alpha/qstep as the native quantizer, but all centers are shifted by
exactly ``phase * qstep``, where phase must be -0.5 or +0.5.  This flips zero
between a reconstruction center and a decision boundary.  A finite codebook
becomes asymmetric at one endpoint, so the two mirror phases must be treated
as separate exploratory runs rather than silently pooled during training.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from ..quantization_scheme import STRETCHED_ELASTIC
from .utils_quant import QuantizeLinear


EXPERIMENT_KIND = "EXPLORATORY_COUNTERFACTUAL_GRID_PHASE"
ALLOWED_PHASES = (-0.5, 0.5)


@dataclass(frozen=True)
class CounterfactualGridDefinition:
    number_of_levels: int
    native_min_center: float
    native_max_center: float
    qstep_over_alpha: float
    native_clip_low: float
    native_clip_high: float
    native_grad_positive_scale: float

    def shifted_min_center(self, phase: float) -> float:
        return self.native_min_center + phase * self.qstep_over_alpha

    def shifted_max_center(self, phase: float) -> float:
        return self.native_max_center + phase * self.qstep_over_alpha

    def centers(self, phase: float) -> tuple[float, ...]:
        minimum = self.shifted_min_center(phase)
        return tuple(
            minimum + index * self.qstep_over_alpha
            for index in range(self.number_of_levels)
        )

    def boundaries(self, phase: float) -> tuple[float, ...]:
        centers = self.centers(phase)
        return tuple(
            0.5 * (left + right)
            for left, right in zip(centers[:-1], centers[1:])
        )


def validate_phase(phase: float) -> float:
    phase = float(phase)
    if not any(math.isclose(phase, allowed, abs_tol=1e-12) for allowed in ALLOWED_PHASES):
        raise ValueError(
            f"counterfactual grid phase must be one of {ALLOWED_PHASES}, got {phase}"
        )
    return phase


def grid_definition(w_bits: int, weight_quantizer: str) -> CounterfactualGridDefinition:
    """Describe the native finite grid without calling the native quantizer."""
    w_bits = int(w_bits)
    if w_bits == 1:
        return CounterfactualGridDefinition(
            number_of_levels=2,
            native_min_center=-1.0,
            native_max_center=1.0,
            qstep_over_alpha=2.0,
            native_clip_low=-1.0,
            native_clip_high=1.0,
            native_grad_positive_scale=1.0,
        )
    if weight_quantizer == STRETCHED_ELASTIC and w_bits == 0:
        return CounterfactualGridDefinition(
            number_of_levels=3,
            native_min_center=-2.0 / 3.0,
            native_max_center=2.0 / 3.0,
            qstep_over_alpha=2.0 / 3.0,
            native_clip_low=-(1.0 - 1e-2),
            native_clip_high=1.0 - 1e-2,
            native_grad_positive_scale=2.0 / 3.0,
        )
    if weight_quantizer == STRETCHED_ELASTIC and w_bits == 2:
        return CounterfactualGridDefinition(
            number_of_levels=4,
            native_min_center=-0.75,
            native_max_center=0.75,
            qstep_over_alpha=0.5,
            native_clip_low=-(1.0 - 1e-2),
            native_clip_high=1.0 - 1e-2,
            native_grad_positive_scale=0.75,
        )
    if w_bits in {0, 2, 3, 4}:
        qn = -1 if w_bits == 0 else -(2 ** (w_bits - 1))
        qp = 1 if w_bits == 0 else 2 ** (w_bits - 1) - 1
        return CounterfactualGridDefinition(
            number_of_levels=qp - qn + 1,
            native_min_center=float(qn),
            native_max_center=float(qp),
            qstep_over_alpha=1.0,
            native_clip_low=float(qn),
            native_clip_high=float(qp),
            native_grad_positive_scale=float(qp),
        )
    raise ValueError(f"Unsupported counterfactual w_bits={w_bits}")


def zero_topology(definition: CounterfactualGridDefinition, phase: float) -> str:
    centers = definition.centers(validate_phase(phase))
    boundaries = definition.boundaries(phase)
    if any(math.isclose(value, 0.0, abs_tol=1e-12) for value in centers):
        return "zero_center"
    if any(math.isclose(value, 0.0, abs_tol=1e-12) for value in boundaries):
        return "zero_boundary"
    raise ValueError("Half-step counterfactual has neither a zero center nor boundary")


def _quantized_normalized(
    normalized: torch.Tensor,
    definition: CounterfactualGridDefinition,
    phase: float,
) -> torch.Tensor:
    minimum = definition.shifted_min_center(phase)
    index = torch.round(
        (normalized - minimum) / definition.qstep_over_alpha
    ).clamp(0, definition.number_of_levels - 1)
    return minimum + index * definition.qstep_over_alpha


class CounterfactualHalfStepQuant(torch.autograd.Function):
    """STE/LSQ-style autograd for an explicitly shifted finite grid."""

    @staticmethod
    def forward(ctx, input_, alpha, w_bits, weight_layerwise, weight_quantizer, phase):
        phase = validate_phase(phase)
        definition = grid_definition(int(w_bits), str(weight_quantizer))
        eps = torch.tensor(1e-5, device=alpha.device, dtype=torch.float32)
        safe_alpha = torch.where(alpha > eps, alpha, eps)
        normalized = input_ / safe_alpha
        quantized_normalized = _quantized_normalized(normalized, definition, phase)

        elements_per_alpha = input_.numel() if weight_layerwise else input_.shape[-1]
        positive_scale = definition.native_grad_positive_scale
        grad_scale = (
            1.0 / math.sqrt(elements_per_alpha)
            if positive_scale == 0
            else 1.0 / math.sqrt(elements_per_alpha * positive_scale)
        )
        ctx.save_for_backward(input_, safe_alpha)
        ctx.other = (
            bool(weight_layerwise),
            definition,
            phase,
            grad_scale,
        )
        return quantized_normalized * safe_alpha

    @staticmethod
    def backward(ctx, grad_output):
        input_, alpha = ctx.saved_tensors
        weight_layerwise, definition, phase, grad_scale = ctx.other
        normalized = input_ / alpha
        quantized_normalized = _quantized_normalized(normalized, definition, phase)

        indicate_small = (normalized < definition.native_clip_low).to(grad_output.dtype)
        indicate_big = (normalized > definition.native_clip_high).to(grad_output.dtype)
        indicate_middle = 1.0 - indicate_small - indicate_big

        # Preserve the native STE support mask.  Only reconstruction-grid phase
        # changes; the native clipping interval and native LSQ grad scaling do not.
        grad_input = indicate_middle * grad_output
        scale_derivative = (
            indicate_small * definition.shifted_min_center(phase)
            + indicate_big * definition.shifted_max_center(phase)
            + indicate_middle * (-normalized + quantized_normalized)
        )
        grad_alpha_elementwise = scale_derivative * grad_output * grad_scale
        if weight_layerwise:
            grad_alpha = grad_alpha_elementwise.sum().unsqueeze(dim=0)
        else:
            grad_alpha = grad_alpha_elementwise.sum(dim=-1, keepdim=True)
        return grad_input, grad_alpha, None, None, None, None


class CounterfactualGridPhaseLinear(QuantizeLinear):
    """QuantizeLinear-compatible class reachable only from the isolated entry."""

    def __init__(self, *args, config=None, **kwargs):
        if config is None or not bool(
            getattr(config, "counterfactual_grid_phase_experiment", False)
        ):
            raise RuntimeError(
                "CounterfactualGridPhaseLinear requires the isolated "
                "counterfactual training entry"
            )
        super().__init__(*args, config=config, **kwargs)
        self.counterfactual_experiment_kind = EXPERIMENT_KIND
        self.counterfactual_grid_phase = validate_phase(
            getattr(config, "counterfactual_grid_phase")
        )
        definition = grid_definition(self.w_bits, self.weight_quantizer)
        self.counterfactual_zero_topology = zero_topology(
            definition, self.counterfactual_grid_phase
        )

    def _quantize_weight(self, weight, clip_val, dtype):
        if self.w_bits >= 16:
            raise ValueError("Counterfactual grid phase requires quantized weights")
        return CounterfactualHalfStepQuant.apply(
            weight,
            clip_val,
            self.w_bits,
            self.weight_layerwise,
            self.weight_quantizer,
            self.counterfactual_grid_phase,
        ).to(dtype)
