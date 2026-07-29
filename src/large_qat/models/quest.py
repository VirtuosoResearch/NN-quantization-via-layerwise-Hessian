from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn


# MSE-optimal clipping scales for a standard Gaussian, copied from the
# official QuEST implementation (IST-DASLab/QuEST, ICML 2025).
OPTIMAL_GAUSSIAN_SCALES = {
    # The public W1.58 setting is encoded as w_bits=0 throughout this
    # repository. The official QuEST implementation lists this scale under
    # the more precise effective bit width 1.585 = log2(3).
    0: 1.2240089519030855,
    1: 0.7978845587140913,
    2: 1.4935346200015913,
    3: 2.051068354131873,
    4: 2.513930578568423,
    5: 2.9160938834961225,
    6: 3.276597282593217,
    7: 3.6010497188221655,
    8: 3.884938678807525,
}


class _FastHadamardWithDoubleBackward(torch.autograd.Function):
    """CUDA Hadamard transform whose backward remains differentiable.

    The third-party transform's backward invokes its raw CUDA extension. That
    is sufficient for first-order training, but it does not construct the graph
    required by a Hessian-vector product. A normalized Hadamard transform is
    linear and self-adjoint, so applying the same transform recursively gives
    its exact higher-order derivatives.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: float) -> torch.Tensor:
        from fast_hadamard_transform import hadamard_transform

        ctx.scale = float(scale)
        return hadamard_transform(x, scale=ctx.scale)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        grad_input = _FastHadamardWithDoubleBackward.apply(
            grad_output, ctx.scale
        )
        return grad_input, None


def _torch_hadamard_transform(x: torch.Tensor, block_size: int) -> torch.Tensor:
    """Differentiable CPU fallback for the normalized block Hadamard transform."""

    original_shape = x.shape
    transformed = x.reshape(-1, block_size)
    width = 1
    while width < block_size:
        transformed = transformed.reshape(-1, block_size // (2 * width), 2, width)
        left = transformed[:, :, 0, :]
        right = transformed[:, :, 1, :]
        transformed = torch.stack((left + right, left - right), dim=2).reshape(
            -1, block_size
        )
        width *= 2
    return (transformed * (block_size ** -0.5)).reshape(original_shape)


def block_hadamard_transform(x: torch.Tensor, block_size: int = 128) -> torch.Tensor:
    """Apply QuEST's normalized block-diagonal Hadamard transform."""

    if block_size <= 0 or block_size & (block_size - 1):
        raise ValueError(f"Hadamard block size must be a power of two, got {block_size}")
    if x.shape[-1] % block_size != 0:
        raise ValueError(
            f"QuEST requires the final dimension ({x.shape[-1]}) to be divisible "
            f"by the Hadamard block size ({block_size})"
        )

    blocks = x.reshape(-1, block_size)
    if blocks.is_cuda:
        try:
            import fast_hadamard_transform  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "QuEST CUDA training requires fast_hadamard_transform; install "
                "the repository requirements in the qat environment"
            ) from exc
        return _FastHadamardWithDoubleBackward.apply(
            blocks, block_size ** -0.5
        ).reshape_as(x)
    return _torch_hadamard_transform(x, block_size)


class QuestHadamardTrustQuantizer(nn.Module):
    """Official QuEST HalfHadamardTrustQuantizer without a dense H matrix."""

    def __init__(
        self,
        bits: int = 4,
        trust: Optional[float] = None,
        block_size: int = 128,
    ) -> None:
        super().__init__()
        if bits not in OPTIMAL_GAUSSIAN_SCALES:
            raise ValueError(
                "QuEST supports w_bits=0 (effective W1.58) or integer bit "
                f"widths 1 through 8, got {bits}"
            )
        self.bits = int(bits)
        self.n_levels = 3 if self.bits == 0 else 2**self.bits
        self.block_size = int(block_size)
        self.trust = (
            float(trust)
            if trust is not None
            else OPTIMAL_GAUSSIAN_SCALES[self.bits] / (self.n_levels - 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_had = block_hadamard_transform(x, self.block_size)
        with torch.no_grad():
            std = torch.sqrt(torch.mean(x_had.float().square(), dim=-1, keepdim=True))
            std = std.to(dtype=x_had.dtype)
            scale = OPTIMAL_GAUSSIAN_SCALES[self.bits] * std + 1e-8
            if self.bits == 0:
                # Three symmetric levels {-scale, 0, scale}; thresholds are
                # at +/- scale/2 and scale is Gaussian-MSE optimal.
                step = scale
                x_quant = (
                    torch.round(torch.clamp(x_had, -scale, scale) / step) * step
                )
            else:
                step = 2 * scale / (self.n_levels - 1)
                x_quant = (
                    torch.round(torch.clamp(x_had, -scale, scale) / step + 0.5)
                    * step
                    - step / 2
                )
            trust_mask = (torch.abs(x_quant - x_had) <= std * self.trust).to(
                x_had.dtype
            )

        # Forward value is x_quant; backward is the QuEST trust gradient.
        trusted = x_had * trust_mask
        return trusted + (x_quant - trusted).detach()


class QuestHadamardTransform(nn.Module):
    """Rotate an unquantized operand into QuEST's Hadamard basis."""

    def __init__(self, block_size: int = 128) -> None:
        super().__init__()
        self.block_size = int(block_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return block_hadamard_transform(x, self.block_size)


class QuestLinear(nn.Linear):
    """QuEST weight QAT with optional W/A Hadamard trust quantization.

    Activation bit widths 1 through 8 enable QuEST activation quantization;
    A16 only rotates activations into the weight quantizer's Hadamard basis,
    leaving their values unquantized and in the incoming floating-point dtype.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        w_bits: int = 4,
        a_bits: int = 4,
        block_size: int = 128,
        weight_trust: Optional[float] = None,
        activation_trust: Optional[float] = None,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias)
        self.w_bits = int(w_bits)
        self.a_bits = int(a_bits)
        self.weight_quantizer = QuestHadamardTrustQuantizer(
            bits=w_bits, trust=weight_trust, block_size=block_size
        )
        self.activation_quantizer = (
            QuestHadamardTransform(block_size=block_size)
            if self.a_bits == 16
            else QuestHadamardTrustQuantizer(
                bits=a_bits, trust=activation_trust, block_size=block_size
            )
        )

    def quantized_weight(self, dtype=None, apply_noise=False) -> torch.Tensor:
        del apply_noise
        weight = self.weight_quantizer(self.weight)
        return weight.to(dtype=dtype) if dtype is not None else weight

    def forward(self, input_: torch.Tensor) -> torch.Tensor:
        activation = self.activation_quantizer(input_)
        weight = self.quantized_weight(dtype=activation.dtype)
        return F.linear(activation, weight, self.bias)
