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
        if num_bits == 1 or num_bits == 0:
            Qn = -1
            Qp = 1
        else:
            Qn = -(2 ** (num_bits - 1))
            Qp = 2 ** (num_bits - 1) - 1

        eps = torch.tensor(0.00001, device=alpha.device).float()
        alpha = torch.where(alpha > eps, alpha, eps)

        clip_val = 1 - 1e-2
        if num_bits == 0:
            n_levels = 1.5
            shift = 0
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
        self.activation_quantizer = (
            ActivationSTEQuantizer(self.a_bits)
            if getattr(config, "qat_baseline", None) == "ste" and self.a_bits < 16
            else None
        )
        # params for weight quant
        if self.w_bits < 16:
            self.weight_clip_val = nn.Parameter(torch.Tensor(self.weight.shape[0], 1))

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

    def _quantize_weight(self, weight, clip_val, dtype):
        if self.w_bits >= 16:
            return weight.to(dtype)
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
