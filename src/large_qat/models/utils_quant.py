# coding=utf-8
# Copyright (c) Meta Platforms, Inc. and affiliates.

# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import math

import torch
import torch.nn as nn

from ..quantization_scheme import (
    STRETCHED_ELASTIC,
    infer_weight_quantizer,
)


_OPTIMAL_GAUSSIAN_SCALES = {
    1: 0.7978845587140913,
    2: 1.4935346200015913,
    3: 2.051068354131873,
    4: 2.513930578568423,
    5: 2.9160938834961225,
    6: 3.276597282593217,
    7: 3.6010497188221655,
    8: 3.884938678807525,
}

# For a Gaussian row, the MSE-optimal symmetric ternary reconstruction levels
# are approximately {-1.224 * RMS, 0, +1.224 * RMS}.  W0 in
# StretchedElasticQuant represents its nonzero levels as +/-2*alpha/3, so its
# learned alpha must be initialized 3/2 times larger than that output level.
STRETCHED_TERNARY_OUTPUT_OVER_RMS = 1.2240089519030855
STRETCHED_TERNARY_ALPHA_OVER_RMS = 1.5 * STRETCHED_TERNARY_OUTPUT_OVER_RMS


def stretched_ternary_alpha_from_weight(weight: torch.Tensor) -> torch.Tensor:
    """Return the rowwise W0 alpha that gives MSE-optimal ternary levels."""
    row_rms = torch.sqrt(torch.mean(weight.float().square(), dim=-1, keepdim=True))
    return (STRETCHED_TERNARY_ALPHA_OVER_RMS * row_rms).to(dtype=weight.dtype)


class ActivationSTEQuantizer(nn.Module):
    """Per-token symmetric activation fake quantization with identity STE."""

    def __init__(self, bits=16):
        super().__init__()
        self.bits = int(bits)
        if self.bits < 16 and self.bits not in _OPTIMAL_GAUSSIAN_SCALES:
            raise ValueError(
                f"Activation STE supports integer bit widths 1 through 8 or 16, got {bits}"
            )

    def forward(self, activation):
        if self.bits >= 16:
            return activation

        with torch.no_grad():
            rms = torch.sqrt(
                torch.mean(activation.float().square(), dim=-1, keepdim=True)
            )
            scale = (_OPTIMAL_GAUSSIAN_SCALES[self.bits] * rms).to(
                dtype=activation.dtype
            ) + 1e-8
            num_levels = 2**self.bits
            step = 2 * scale / (num_levels - 1)
            quantized = (
                torch.round(torch.clamp(activation, -scale, scale) / step + 0.5)
                * step
                - step / 2
            )

        return activation + (quantized - activation).detach()


class LsqBinaryTernaryExtension(torch.autograd.Function):
    """
    Modified from Learned Step-size Quantization.
    https://arxiv.org/abs/1902.08153
    """

    @staticmethod
    def forward(ctx, input, alpha, num_bits, layerwise):
        """
        :param input: input to be quantized
        :param alpha: the step size
        :param num_bits: quantization bits
        :param layerwise: rowwise quant
        :return: quantized output
        """
        ctx.num_bits = num_bits
        if num_bits >= 16:
            return input
        if num_bits == 1 or num_bits == 0:
            Qn = -1
            Qp = 1
        else:
            Qn = -(2 ** (num_bits - 1))
            Qp = 2 ** (num_bits - 1) - 1

        eps = torch.tensor(0.00001, device=alpha.device).float()

        alpha = torch.where(alpha > eps, alpha, eps)

        grad_scale = (
            1.0 / math.sqrt(input.numel())
            if not Qp
            else 1.0 / math.sqrt(input.numel() * Qp)
        )
        ctx.save_for_backward(input, alpha)
        ctx.other = grad_scale, Qn, Qp, layerwise
        if num_bits == 1:
            q_w = input.sign()
        else:
            q_w = (input / alpha).round().clamp(Qn, Qp)
        w_q = q_w * alpha
        return w_q

    @staticmethod
    def backward(ctx, grad_output):
        if ctx.num_bits >= 16:
            return grad_output, None, None, None

        input_, alpha = ctx.saved_tensors
        grad_scale, Qn, Qp, layerwise = ctx.other
        q_w = input_ / alpha
        indicate_small = (q_w < Qn).float()
        indicate_big = (q_w > Qp).float()
        indicate_middle = (
            1.0 - indicate_small - indicate_big
        )  # this is more cpu-friendly than torch.ones(input_.shape)
        if ctx.num_bits == 1:
            if layerwise:
                grad_alpha = (
                    ((input_.sign()) * grad_output * grad_scale).sum().unsqueeze(dim=0)
                )
            else:
                grad_alpha = (input_.sign()) * grad_output * grad_scale
                grad_alpha = torch.sum(grad_alpha, dim=-1, keepdim=True)
        else:
            if layerwise:
                grad_alpha = (
                    (
                        (
                            indicate_small * Qn
                            + indicate_big * Qp
                            + indicate_middle * (-q_w + q_w.round())
                        )
                        * grad_output
                        * grad_scale
                    )
                    .sum()
                    .unsqueeze(dim=0)
                )
            else:
                grad_alpha = (
                    (
                        indicate_small * Qn
                        + indicate_big * Qp
                        + indicate_middle * (-q_w + q_w.round())
                    )
                    * grad_output
                    * grad_scale
                )
                grad_alpha = torch.sum(grad_alpha, dim=-1, keepdim=True)

        grad_input = indicate_middle * grad_output
        return grad_input, grad_alpha, None, None


class StretchedElasticQuant(torch.autograd.Function):
    """
    Modified from Learned Step-size Quantization.
    https://arxiv.org/abs/1902.08153
    """

    @staticmethod
    def forward(ctx, input, alpha, num_bits, layerwise):
        """
        :param input: input to be quantized
        :param alpha: the step size
        :param num_bits: quantization bits
        :param layerwise: rowwise quant
        :return: quantized output
        """
        ctx.num_bits = num_bits
        if num_bits >= 16:
            return input
        eps = torch.tensor(0.00001, device=alpha.device).float()
        alpha = torch.where(alpha > eps, alpha, eps)

        clip_val = 1 - 1e-2
        if num_bits == 0:
            n_levels = 1.5
            shift = 0
            # clamp(input / alpha, +/-0.99) followed by round(1.5*x)
            # can only produce integer codes {-1, 0, 1}.  Therefore the
            # actual normalized reconstruction extrema are +/-1/1.5, not
            # +/-1.  Backward must use the same extrema as forward.
            Qp = 1.0 / n_levels
        elif num_bits == 1:
            # This class is not selected for repository W1 runs, but preserve
            # the sign quantizer branch's true extrema for direct callers.
            n_levels = 1.0
            shift = 0.5
            Qp = 1.0
        else:
            n_levels = 2 ** (num_bits - 1)
            shift = 0.5
            Qp = (n_levels - shift) / n_levels
        Qn = -Qp

        # alpha is scalar for layerwise quantization and has one value per
        # output row otherwise.  LSQ scaling must use the number of weights
        # represented by each alpha, not the size of the entire matrix.
        elements_per_alpha = input.numel() if layerwise else input.shape[-1]
        grad_scale = (
            1.0 / math.sqrt(elements_per_alpha)
            if not Qp
            else 1.0 / math.sqrt(elements_per_alpha * Qp)
        )
        ctx.save_for_backward(input, alpha)
        ctx.other = grad_scale, Qn, Qp, layerwise
        if num_bits == 1:
            q_w = input.sign()
        else:
            q_w = (
                torch.round(
                    torch.clamp(input / alpha, -clip_val, clip_val) * n_levels - shift
                )
                + shift
            ) / n_levels
        w_q = q_w * alpha
        return w_q

    @staticmethod
    def backward(ctx, grad_output):
        if ctx.num_bits >= 16:
            return grad_output, None, None, None

        input_, alpha = ctx.saved_tensors
        grad_scale, Qn, Qp, layerwise = ctx.other
        q_w = input_ / alpha
        clip_val = 1 - 1e-2
        if ctx.num_bits == 0:
            n_levels = 1.5
            shift = 0
        else:
            n_levels = 2 ** (ctx.num_bits - 1)
            shift = 0.5
        indicate_small = (q_w < -clip_val).float()
        indicate_big = (q_w > clip_val).float()
        indicate_middle = (
            1.0 - indicate_small - indicate_big
        )
        if ctx.num_bits == 1:
            if layerwise:
                grad_alpha = (
                    ((input_.sign()) * grad_output * grad_scale).sum().unsqueeze(dim=0)
                )
            else:
                grad_alpha = (input_.sign()) * grad_output * grad_scale
                grad_alpha = torch.sum(grad_alpha, dim=-1, keepdim=True)
        else:
            if layerwise:
                grad_alpha = (
                    (
                        (
                            indicate_small * Qn
                            + indicate_big * Qp
                            + indicate_middle
                            * (
                                -q_w
                                + (
                                    torch.round(
                                        torch.clamp(q_w, -clip_val, clip_val) * n_levels
                                        - shift
                                    )
                                    + shift
                                )
                                / n_levels
                            )
                        )
                        * grad_output
                        * grad_scale
                    )
                    .sum()
                    .unsqueeze(dim=0)
                )
            else:
                grad_alpha = (
                    (
                        indicate_small * Qn
                        + indicate_big * Qp
                        + indicate_middle
                        * (
                            -q_w
                            + (
                                torch.round(
                                    torch.clamp(q_w, -clip_val, clip_val) * n_levels
                                    - shift
                                )
                                + shift
                            )
                            / n_levels
                        )
                    )
                    * grad_output
                    * grad_scale
                )
                grad_alpha = torch.sum(grad_alpha, dim=-1, keepdim=True)

        grad_input = indicate_middle * grad_output
        return grad_input, grad_alpha, None, None


class AnalyticGaussianUniformQuant(torch.autograd.Function):
    """Hard uniform quantization with a Gaussian-smoothed analytic backward.

    The forward pass is identical to the repository's LSQ or stretched-elastic
    quantizer. The latent-weight and learned-scale backward responses can each
    use either the repository STE or the Gaussian-smoothed analytic Jacobian.

    ``sigma_step_ratio`` expresses the Gaussian standard deviation in units of
    one reconstruction-level spacing.  Boundary contributions farther than
    ``gaussian_truncation`` standard deviations are omitted.  This is important
    for W3/W4: the cost then depends on the local smoothing width rather than on
    every decision boundary in the quantizer.
    """

    @staticmethod
    def _uniform_spec(num_bits, quantizer_family):
        if quantizer_family == STRETCHED_ELASTIC:
            if num_bits == 0:
                return -2.0 / 3.0, 2.0 / 3.0, 3
            if num_bits == 1:
                return -1.0, 2.0, 2
            n_levels = 2 ** (num_bits - 1)
            return -1.0 + 0.5 / n_levels, 1.0 / n_levels, 2 * n_levels

        if num_bits == 1:
            return -1.0, 2.0, 2
        qn = -(2 ** (num_bits - 1))
        qp = 2 ** (num_bits - 1) - 1
        return float(qn), 1.0, qp - qn + 1

    @staticmethod
    def _hard_normalized(input_, alpha, num_bits, quantizer_family):
        normalized = input_ / alpha
        if quantizer_family == STRETCHED_ELASTIC:
            if num_bits == 0:
                n_levels = 1.5
                shift = 0.0
            elif num_bits == 1:
                return normalized.sign()
            else:
                n_levels = 2 ** (num_bits - 1)
                shift = 0.5
            return (
                torch.round(
                    torch.clamp(normalized, -(1 - 1e-2), 1 - 1e-2)
                    * n_levels
                    - shift
                )
                + shift
            ) / n_levels

        if num_bits == 1:
            return normalized.sign()
        qn = -(2 ** (num_bits - 1))
        qp = 2 ** (num_bits - 1) - 1
        return normalized.round().clamp(qn, qp)

    @staticmethod
    def forward(
        ctx,
        input_,
        alpha,
        num_bits,
        layerwise,
        quantizer_family,
        sigma_step_ratio,
        gaussian_truncation,
        weight_backward,
        scale_backward,
    ):
        ctx.num_bits = int(num_bits)
        if ctx.num_bits >= 16:
            return input_

        eps = torch.tensor(0.00001, device=alpha.device).float()
        alpha_safe = torch.where(alpha > eps, alpha, eps)
        normalized_hard = AnalyticGaussianUniformQuant._hard_normalized(
            input_, alpha_safe, ctx.num_bits, quantizer_family
        )
        ctx.save_for_backward(input_, alpha_safe)
        ctx.other = (
            bool(layerwise),
            quantizer_family,
            float(sigma_step_ratio),
            float(gaussian_truncation),
            str(weight_backward),
            str(scale_backward),
        )
        return normalized_hard * alpha_safe

    @staticmethod
    def _ste_responses(
        input_, alpha, num_bits, layerwise, quantizer_family
    ):
        """Return the repository STE responses before gradient reduction."""
        normalized = input_ / alpha
        if quantizer_family == STRETCHED_ELASTIC:
            clip_val = 1.0 - 1e-2
            if num_bits == 0:
                n_levels = 1.5
                shift = 0.0
                qp = 1.0 / n_levels
            elif num_bits == 1:
                n_levels = 1.0
                shift = 0.5
                qp = 1.0
            else:
                n_levels = 2 ** (num_bits - 1)
                shift = 0.5
                qp = (n_levels - shift) / n_levels
            qn = -qp
            elements_per_alpha = input_.numel() if layerwise else input_.shape[-1]
            grad_scale = 1.0 / math.sqrt(elements_per_alpha * qp)
            inside = (normalized >= -clip_val) & (normalized <= clip_val)
            weight_response = inside.to(dtype=normalized.dtype)
            if num_bits == 1:
                scale_response = input_.sign() * grad_scale
            else:
                hard_normalized = (
                    torch.round(
                        torch.clamp(normalized, -clip_val, clip_val)
                        * n_levels
                        - shift
                    )
                    + shift
                ) / n_levels
                scale_response = torch.where(
                    normalized < -clip_val,
                    torch.full_like(normalized, qn),
                    torch.where(
                        normalized > clip_val,
                        torch.full_like(normalized, qp),
                        -normalized + hard_normalized,
                    ),
                ) * grad_scale
            return weight_response, scale_response

        if num_bits in {0, 1}:
            qn, qp = -1, 1
        else:
            qn = -(2 ** (num_bits - 1))
            qp = 2 ** (num_bits - 1) - 1
        grad_scale = 1.0 / math.sqrt(input_.numel() * qp)
        inside = (normalized >= qn) & (normalized <= qp)
        weight_response = inside.to(dtype=normalized.dtype)
        if num_bits == 1:
            scale_response = input_.sign() * grad_scale
        else:
            scale_response = torch.where(
                normalized < qn,
                torch.full_like(normalized, float(qn)),
                torch.where(
                    normalized > qp,
                    torch.full_like(normalized, float(qp)),
                    -normalized + normalized.round(),
                ),
            ) * grad_scale
        return weight_response, scale_response

    @staticmethod
    def backward(ctx, grad_output):
        if ctx.num_bits >= 16:
            return grad_output, None, None, None, None, None, None, None, None

        input_, alpha = ctx.saved_tensors
        (
            layerwise,
            quantizer_family,
            sigma_step_ratio,
            gaussian_truncation,
            weight_backward,
            scale_backward,
        ) = ctx.other
        if weight_backward not in {"ste", "aqg"}:
            raise ValueError(f"Unknown AQG weight backward: {weight_backward}")
        if scale_backward not in {"ste", "aqg", "frozen"}:
            raise ValueError(f"Unknown AQG scale backward: {scale_backward}")
        c_min, level_step, level_count = AnalyticGaussianUniformQuant._uniform_spec(
            ctx.num_bits, quantizer_family
        )
        boundary_count = level_count - 1
        boundary_min = c_min + 0.5 * level_step

        # The response is dimensionless after sigma is expressed relative to
        # the quantization step.  Keep the calculation in the learned scale's
        # FP32 dtype: casting the scale to BF16 can move weights across a narrow
        # Gaussian boundary neighborhood and would also change the hard forward.
        normalized = input_ / alpha
        use_aqg_weight = weight_backward == "aqg"
        use_aqg_scale = scale_backward == "aqg"
        if not use_aqg_weight or scale_backward == "ste":
            ste_weight_response, ste_scale_response = (
                AnalyticGaussianUniformQuant._ste_responses(
                    input_, alpha, ctx.num_bits, layerwise, quantizer_family
                )
            )
        else:
            ste_weight_response = None
            ste_scale_response = None

        weight_response = (
            torch.zeros_like(normalized)
            if use_aqg_weight
            else ste_weight_response
        )
        if use_aqg_scale:
            hard_normalized = AnalyticGaussianUniformQuant._hard_normalized(
                input_, alpha, ctx.num_bits, quantizer_family
            )
            smoothed_normalized = hard_normalized.clone()
            scale_boundary_term = torch.zeros_like(normalized)
        else:
            smoothed_normalized = None
            scale_boundary_term = None

        if use_aqg_weight or use_aqg_scale:
            local_radius = max(
                1, int(math.ceil(gaussian_truncation * sigma_step_ratio))
            )
            evaluate_all = boundary_count <= 2 * local_radius + 1
            if evaluate_all:
                boundary_candidates = [
                    (float(index), True) for index in range(boundary_count)
                ]
            else:
                nearest_lower = torch.floor(
                    (normalized - boundary_min) / level_step
                )
                boundary_candidates = [
                    (nearest_lower + offset, False)
                    for offset in range(-local_radius, local_radius + 1)
                ]
        else:
            boundary_candidates = []

        inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
        inv_sqrt_2 = 1.0 / math.sqrt(2.0)
        for boundary_index, always_valid in boundary_candidates:
            if always_valid:
                boundary = boundary_min + boundary_index * level_step
                valid = None
            else:
                valid = (boundary_index >= 0) & (boundary_index < boundary_count)
                boundary = boundary_min + boundary_index * level_step
            z = (normalized - boundary) / (level_step * sigma_step_ratio)
            active = z.abs() <= gaussian_truncation
            if valid is not None:
                active = active & valid
            phi = torch.exp(-0.5 * z.square()) * inv_sqrt_2pi
            phi = torch.where(active, phi, torch.zeros_like(phi))
            if use_aqg_weight:
                weight_response.add_(phi, alpha=1.0 / sigma_step_ratio)

            if use_aqg_scale:
                cdf = 0.5 * (1.0 + torch.erf(z * inv_sqrt_2))
                hard_side = (z >= 0).to(dtype=cdf.dtype)
                cdf_correction = torch.where(
                    active, cdf - hard_side, torch.zeros_like(cdf)
                )
                smoothed_normalized.add_(cdf_correction, alpha=level_step)
                scale_boundary_term.add_(phi * boundary)

        grad_input = grad_output * weight_response
        if use_aqg_scale:
            scale_response = smoothed_normalized - (
                scale_boundary_term / sigma_step_ratio
            )
        elif scale_backward == "ste":
            scale_response = ste_scale_response
        else:
            scale_response = None

        if scale_response is not None:
            scale_contribution = grad_output * scale_response
            if layerwise:
                grad_alpha = scale_contribution.sum(
                    dtype=alpha.dtype
                ).reshape_as(alpha)
            else:
                grad_alpha = scale_contribution.sum(
                    dim=-1, keepdim=True, dtype=alpha.dtype
                )
        else:
            grad_alpha = None

        return grad_input, grad_alpha, None, None, None, None, None, None, None


class JacQuantWeightBackward(torch.autograd.Function):
    """Keep the hard forward value and replace the weight STE with group gains.

    ``hard_weight`` is quantized from a detached latent weight, so its backward
    path updates the learned scale only. The second input supplies the learned
    JacQuant surrogate gradient for the latent weight.
    """

    @staticmethod
    def forward(ctx, hard_weight, latent_weight, group_gain, group_size):
        del latent_weight
        ctx.save_for_backward(group_gain)
        ctx.group_size = int(group_size)
        return hard_weight

    @staticmethod
    def backward(ctx, grad_output):
        (group_gain,) = ctx.saved_tensors
        rows, columns = grad_output.shape
        group_count = group_gain.shape[1]
        if columns % ctx.group_size:
            padded_columns = group_count * ctx.group_size
            grouped = torch.nn.functional.pad(
                grad_output, (0, padded_columns - columns)
            ).reshape(rows, group_count, ctx.group_size)
            grad_weight = (
                grouped * group_gain.to(dtype=grouped.dtype).unsqueeze(-1)
            ).reshape(rows, padded_columns)[:, :columns]
        else:
            grouped = grad_output.reshape(rows, group_count, ctx.group_size)
            grad_weight = (
                grouped * group_gain.to(dtype=grouped.dtype).unsqueeze(-1)
            ).reshape_as(grad_output)
        return grad_output, grad_weight, None, None


class QuantizeLinear(nn.Linear):
    def __init__(
        self,
        *kargs,
        symmetric=True,
        bias=False,
        w_bits=16,
        weight_layerwise=False,
        config=None,
    ):
        super(QuantizeLinear, self).__init__(*kargs, bias=bias)
        self.w_bits = w_bits
        self.weight_quantizer = infer_weight_quantizer(
            {
                "w_bits": self.w_bits,
                "weight_quantizer": getattr(config, "weight_quantizer", None),
            }
        )
        self.weight_layerwise = weight_layerwise
        self.a_bits = int(getattr(config, "a_bits", 16))
        self.qat_baseline = getattr(config, "qat_baseline", None)
        self.aqg_sigma_step_ratio = float(
            getattr(config, "aqg_sigma_step_ratio", 0.25)
        )
        self.aqg_gaussian_truncation = float(
            getattr(config, "aqg_gaussian_truncation", 6.0)
        )
        self.aqg_analytic_scale_response = bool(
            getattr(config, "aqg_analytic_scale_response", True)
        )
        configured_weight_backward = getattr(
            config, "aqg_weight_backward", None
        )
        self.aqg_weight_backward = str(
            configured_weight_backward or "aqg"
        )
        configured_scale_backward = getattr(
            config, "aqg_scale_backward", None
        )
        self.aqg_scale_backward = str(
            configured_scale_backward
            if configured_scale_backward is not None
            else (
                "aqg" if self.aqg_analytic_scale_response else "frozen"
            )
        )
        if self.aqg_weight_backward not in {"ste", "aqg"}:
            raise ValueError(
                f"Unknown aqg_weight_backward: {self.aqg_weight_backward}"
            )
        if self.aqg_scale_backward not in {"ste", "aqg", "frozen"}:
            raise ValueError(
                f"Unknown aqg_scale_backward: {self.aqg_scale_backward}"
            )
        self.jacquant_group_size = int(
            getattr(config, "jacquant_group_size", 128)
        )
        if self.qat_baseline == "jacquant" and self.jacquant_group_size <= 0:
            raise ValueError("jacquant_group_size must be positive")
        self.activation_quantizer = (
            ActivationSTEQuantizer(self.a_bits)
            if self.qat_baseline in {"ste", "aqg", "jacquant", "qtrust"}
            and self.a_bits < 16
            else None
        )
        # params for weight quant
        if self.w_bits < 16:
            self.weight_clip_val = nn.Parameter(torch.Tensor(self.weight.shape[0], 1))
        if self.qat_baseline == "jacquant":
            group_count = math.ceil(self.weight.shape[1] / self.jacquant_group_size)
            self.register_buffer(
                "jacquant_group_gain",
                torch.ones(self.weight.shape[0], group_count, dtype=torch.float32),
                persistent=False,
            )

        self.noise_injection = False
        self.pre_quantization_noise = False
        self.post_quantization_noise = False
        self.initialize_noise = False
        self.noise_sigma_weights = 0.0
        self.noise_sigma_clipvals = 0.0
        self.trainable_noise_scale = False
        self._frozen_weight_noise = None
        self._frozen_clip_noise = None
        self._frozen_post_noise = None
        self._cached_post_sigma = None

        if config is not None:
            self._apply_noise_config(config)

    def _apply_noise_config(self, config):
        self._clear_noise_scale_state()
        self.noise_injection = getattr(config, "noise_injection", False)
        self.pre_quantization_noise = getattr(config, "pre_quantization_noise", False)
        self.post_quantization_noise = getattr(config, "post_quantization_noise", False)
        self.initialize_noise = getattr(config, "initialize_noise", False)
        self.noise_sigma_weights = float(getattr(config, "noise_sigma_weights", 0.0))
        self.noise_sigma_clipvals = float(getattr(config, "noise_sigma_clipvals", 0.0))
        self.trainable_noise_scale = getattr(config, "trainable_noise_scale", False)

        if not self.noise_injection:
            return

        weight_sigma_init = torch.tensor(self.noise_sigma_weights, dtype=torch.float32)
        clip_sigma_init = torch.tensor(self.noise_sigma_clipvals, dtype=torch.float32)
        if self.trainable_noise_scale:
            self.weight_noise_scale = nn.Parameter(weight_sigma_init)
            self.clip_noise_scale = nn.Parameter(clip_sigma_init)
        else:
            self.register_buffer("weight_noise_scale", weight_sigma_init, persistent=False)
            self.register_buffer("clip_noise_scale", clip_sigma_init, persistent=False)

    def _clear_noise_scale_state(self):
        for name in ("weight_noise_scale", "clip_noise_scale"):
            if name in self._parameters:
                del self._parameters[name]
            if name in self._buffers:
                del self._buffers[name]
            if name in self.__dict__:
                delattr(self, name)

    def reset_noise_buffers(self):
        self._frozen_weight_noise = None
        self._frozen_clip_noise = None
        self._frozen_post_noise = None
        self._cached_post_sigma = None

    def _get_sigma_tensor(self, attr, default, device, dtype):
        if attr is None:
            if default == 0.0:
                return None
            return torch.tensor(default, device=device, dtype=dtype)
        if isinstance(attr, torch.Tensor):
            return attr.to(device=device, dtype=dtype)
        return torch.tensor(float(default), device=device, dtype=dtype)

    def _maybe_apply_noise(self, tensor, sigma_tensor, frozen_attr_name):
        if tensor is None or sigma_tensor is None:
            return tensor
        if sigma_tensor.abs().item() == 0.0:
            return tensor

        if self.initialize_noise:
            frozen_noise = getattr(self, frozen_attr_name)
            if frozen_noise is None or frozen_noise.shape != tensor.shape:
                frozen_noise = torch.randn_like(tensor)
                setattr(self, frozen_attr_name, frozen_noise)
            noise = frozen_noise
        else:
            noise = torch.randn_like(tensor)

        return tensor + noise * sigma_tensor

    def hard_quantized_weight(self, weight, dtype=None):
        """Quantize an explicit latent weight without a surrogate backward."""

        return self._hard_quantize_weight(
            weight,
            getattr(self, "weight_clip_val", None),
            dtype or weight.dtype,
        )

    def _hard_quantize_weight(self, weight, clip_val, dtype):
        if self.w_bits >= 16:
            return weight.to(dtype)
        if self.qat_baseline == "aqg":
            return AnalyticGaussianUniformQuant.apply(
                weight,
                clip_val,
                self.w_bits,
                self.weight_layerwise,
                self.weight_quantizer,
                self.aqg_sigma_step_ratio,
                self.aqg_gaussian_truncation,
                self.aqg_weight_backward,
                self.aqg_scale_backward,
            ).to(dtype)
        if self.weight_quantizer == STRETCHED_ELASTIC:
            return StretchedElasticQuant.apply(
                weight,
                clip_val,
                self.w_bits,
                self.weight_layerwise,
            ).to(dtype)
        if 0 <= self.w_bits <= 4:
            return LsqBinaryTernaryExtension.apply(
                weight,
                clip_val,
                self.w_bits,
                self.weight_layerwise,
            ).to(dtype)
        raise NotImplementedError

    def _quantize_weight(self, weight, clip_val, dtype):
        if self.qat_baseline != "jacquant" or self.w_bits >= 16:
            return self._hard_quantize_weight(weight, clip_val, dtype)

        # Detaching only the latent input removes the quantizer's weight STE;
        # clip_val remains differentiable and keeps the baseline scale update.
        hard_weight = self._hard_quantize_weight(weight.detach(), clip_val, dtype)
        return JacQuantWeightBackward.apply(
            hard_weight,
            weight,
            self.jacquant_group_gain,
            self.jacquant_group_size,
        )

    def _prepare_quant_inputs(self, apply_noise: bool):
        weight = self.weight
        clip_val = getattr(self, "weight_clip_val", None)

        if (
            self.noise_injection
            and apply_noise
            and self.training
        ):
            device = weight.device
            dtype = weight.dtype
            weight_sigma = self._get_sigma_tensor(
                getattr(self, "weight_noise_scale", None),
                self.noise_sigma_weights,
                device,
                dtype,
            )
            clip_sigma = None
            if clip_val is not None:
                clip_sigma = self._get_sigma_tensor(
                    getattr(self, "clip_noise_scale", None),
                    self.noise_sigma_clipvals,
                    device,
                    clip_val.dtype,
                )

            if self.pre_quantization_noise:
                weight = self._maybe_apply_noise(weight, weight_sigma, "_frozen_weight_noise")
                if clip_val is not None:
                    clip_val = self._maybe_apply_noise(clip_val, clip_sigma, "_frozen_clip_noise")

            self._cached_post_sigma = weight_sigma
        else:
            self._cached_post_sigma = None

        return weight, clip_val

    def quantized_weight(self, dtype=None, apply_noise=False):
        weight, clip_val = self._prepare_quant_inputs(apply_noise)
        q_weight = self._quantize_weight(weight, clip_val, dtype or weight.dtype)
        if (
            self.noise_injection
            and apply_noise
            and self.training
            and self.post_quantization_noise
        ):
            sigma = self._cached_post_sigma
            if sigma is not None and sigma.abs().item() != 0.0:
                if self.initialize_noise:
                    post_noise = self._frozen_post_noise
                    if post_noise is None or post_noise.shape != q_weight.shape:
                        post_noise = torch.randn_like(q_weight)
                        self._frozen_post_noise = post_noise
                else:
                    post_noise = torch.randn_like(q_weight)
                q_weight = q_weight + post_noise * sigma.to(q_weight.dtype)
        return q_weight

    def forward(self, input_):
        if self.activation_quantizer is not None:
            input_ = self.activation_quantizer(input_)
        # quantize weight
        assert len(self.weight.size()) == 2
        weight = self.quantized_weight(dtype=input_.dtype, apply_noise=True)

        out = nn.functional.linear(input_, weight)
        if self.bias is not None:
            out += self.bias.view(1, -1).expand_as(out)

        return out
