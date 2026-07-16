from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import torch

from large_qat.quantization_scheme import STRETCHED_ELASTIC, expected_weight_quantizer

from .adapters import QuantizedWeightHandle, iter_quantized_weight_handles


def _row_bin_width(handle: QuantizedWeightHandle) -> torch.Tensor:
    """Per-output-row quantization step size, matching utils_quant.py.

    Binary quantization has levels {-alpha, +alpha}, hence width 2*alpha.
    LsqBinaryTernaryExtension with w_bits in {2, 3, 4} rounds input / alpha to
    consecutive integers, so bins are alpha apart. StretchedElasticQuant with
    w_bits in {0, 2} divides by n_levels before rounding, so bins are
    alpha / n_levels apart.
    """
    module = handle.module
    w_bits = getattr(module, "w_bits", 16)
    weight_quantizer = getattr(
        module, "weight_quantizer", expected_weight_quantizer(w_bits)
    )
    clip_val = getattr(module, "weight_clip_val", None)
    if w_bits >= 16 or clip_val is None:
        return handle.weight.new_zeros(())
    # The quantizers clamp every learned alpha to 1e-5 before using it. Apply
    # the same clamp here so a temporarily non-positive clip parameter cannot
    # turn the curvature penalty into gradient amplification.
    alpha = clip_val.detach().float().clamp_min(1e-5)
    out_features = handle.weight.shape[0]
    if alpha.numel() == 1:
        alpha = alpha.reshape(1, 1).expand(out_features, 1)
    elif alpha.shape[0] == out_features:
        alpha = alpha.reshape(out_features, -1).mean(dim=1, keepdim=True)
    else:
        raise ValueError(
            f"Unsupported clip shape for {handle.name}: "
            f"weight={tuple(handle.weight.shape)}, clip={tuple(clip_val.shape)}"
        )
    if w_bits == 1:
        return 2.0 * alpha
    if weight_quantizer == STRETCHED_ELASTIC and w_bits in (0, 2):
        n_levels = 1.5 if w_bits == 0 else float(2 ** (w_bits - 1))
        return alpha / n_levels
    return alpha


def _layer_bin_width(handle: QuantizedWeightHandle) -> torch.Tensor:
    """Backward-compatible scalar summary of the per-row bin width."""
    return _row_bin_width(handle).mean()


class CPJSGradientScaler:
    """Layer- or group-wise curvature-penalized Jacobian surrogate.

    Layer-wise CPJS uses one raw secant estimate and one multiplier per weight
    matrix:

        kappa_l = (dW_l . dg_l) / (||dW_l||^2 + eps)
        B_l = max(0, 1 - gamma*a_b*max(0,kappa_l)/(||g_l||_2 + eps))

    Group-wise CPJS partitions every output row along the input dimension and
    smooths each group's numerator and denominator independently:

        N_g <- beta*N_g + (1-beta)*(dW_g . dg_g)
        D_g <- beta*D_g + (1-beta)*||dW_g||^2
        kappa_g = N_g / (D_g + eps)
        B_g = max(0, 1 - gamma*a_b*max(0,kappa_g)/(mean(abs(g_g))+eps))

    It needs no extra backward pass or second-order autograd graph. Persistent
    state consists of the previous weight/gradient plus the secant state for
    each layer or group.

    Call `scale_before_clipping` after gradient accumulation and before global
    gradient clipping. `optimizer_step_pre_hook` is a fallback for loops that
    disable clipping entirely.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        gamma: float,
        eps: float = 1e-8,
        granularity: str = "layer",
        group_size: int = 128,
        beta: float = 0.9,
        module_order: Optional[Sequence[str]] = None,
    ):
        handles = tuple(
            handle
            for handle in iter_quantized_weight_handles(model)
            if getattr(handle.module, "w_bits", 16) < 16
            and getattr(handle.module, "weight_clip_val", None) is not None
        )
        if not handles:
            raise ValueError(
                "CPJS requires quantized modules exposing w_bits and weight_clip_val"
            )
        if not math.isfinite(gamma) or gamma < 0:
            raise ValueError(f"CPJS gamma must be finite and non-negative, got {gamma}")
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError(f"CPJS eps must be finite and positive, got {eps}")
        if granularity not in {"layer", "group"}:
            raise ValueError(
                "CPJS granularity must be 'layer' or 'group', "
                f"got {granularity!r}"
            )
        if int(group_size) != group_size or group_size <= 0:
            raise ValueError(f"CPJS group_size must be a positive integer, got {group_size}")
        if not math.isfinite(beta) or not 0.0 < beta < 1.0:
            raise ValueError(f"CPJS beta must be finite and in (0, 1), got {beta}")

        invalid_shapes = []
        if granularity == "group":
            invalid_shapes = [
                f"{handle.name}:{tuple(handle.weight.shape)}"
                for handle in handles
                if handle.weight.ndim != 2
                or handle.weight.shape[1] % int(group_size) != 0
            ]
        if invalid_shapes:
            raise ValueError(
                f"CPJS group_size={group_size} must divide every quantized "
                "linear input dimension; incompatible modules: "
                + ", ".join(invalid_shapes[:5])
            )

        self.handles: List[QuantizedWeightHandle] = _ordered_handles(
            handles,
            module_order,
        )
        self.gamma = float(gamma)
        self.eps = float(eps)
        self.granularity = granularity
        self.group_size = int(group_size)
        self.beta = float(beta)
        self._prev_weight: Dict[int, torch.Tensor] = {}
        self._prev_grad: Dict[int, torch.Tensor] = {}
        self._ema_numerator: Dict[int, torch.Tensor] = {}
        self._ema_denominator: Dict[int, torch.Tensor] = {}
        self._skip_next_optimizer_pre_hook = False
        self.stats: Dict[str, float] = {
            "cpjs/avg_kappa": 0.0,
            "cpjs/avg_positive_kappa": 0.0,
            "cpjs/avg_bl": 1.0,
            "cpjs/min_bl": 1.0,
            "cpjs/zero_bl_fraction": 0.0,
            "cpjs/negative_kappa_fraction": 0.0,
        }

    @torch.no_grad()
    def scale_before_clipping(self) -> None:
        """Scale the current gradients before global norm clipping.

        The optimizer pre-hook remains registered as a fallback for training
        loops that disable gradient clipping. Tell that hook not to apply the
        same CPJS factor a second time for this optimizer step.
        """
        self._scale_gradients()
        self._skip_next_optimizer_pre_hook = True

    @torch.no_grad()
    def optimizer_step_pre_hook(self, *_args, **_kwargs) -> None:
        """Optimizer pre-hook fallback when no pre-clipping call was made."""
        if self._skip_next_optimizer_pre_hook:
            self._skip_next_optimizer_pre_hook = False
            return
        self._scale_gradients()

    def state_dict(self) -> Dict[str, Any]:
        previous: Dict[str, Dict[str, torch.Tensor]] = {}
        for handle in self.handles:
            key = id(handle.weight)
            prev_weight = self._prev_weight.get(key)
            prev_grad = self._prev_grad.get(key)
            if prev_weight is None or prev_grad is None:
                continue
            previous[handle.name] = {
                "weight": prev_weight.detach().cpu(),
                "grad": prev_grad.detach().cpu(),
                "numerator": self._ema_numerator[key].detach().cpu(),
                "denominator": self._ema_denominator[key].detach().cpu(),
            }
        return {
            "version": 3,
            "granularity": self.granularity,
            "group_size": self.group_size,
            "beta": self.beta,
            "previous": previous,
        }

    def load_state_dict(self, state: Optional[Dict[str, Any]]) -> None:
        if not state:
            return
        version = state.get("version")
        if version not in {1, 2, 3}:
            raise ValueError(f"Unsupported CPJS state version: {state.get('version')}")
        saved_granularity = (
            state.get("granularity")
            if version == 3
            else ("group" if version == 2 else "layer")
        )
        if saved_granularity != self.granularity:
            raise ValueError(
                "CPJS checkpoint granularity mismatch: "
                f"saved={saved_granularity}, current={self.granularity}"
            )
        if self.granularity == "group" and version >= 2:
            if state.get("group_size") != self.group_size:
                raise ValueError(
                    "CPJS checkpoint group-size mismatch: "
                    f"saved={state.get('group_size')}, current={self.group_size}"
                )
            if not math.isclose(float(state.get("beta")), self.beta):
                raise ValueError(
                    "CPJS checkpoint beta mismatch: "
                    f"saved={state.get('beta')}, current={self.beta}"
                )

        handles_by_name = {handle.name: handle for handle in self.handles}
        unexpected = sorted(set(state.get("previous", {})) - set(handles_by_name))
        if unexpected:
            raise ValueError(
                "CPJS checkpoint contains unknown quantized modules: "
                + ", ".join(unexpected[:5])
            )

        self._prev_weight.clear()
        self._prev_grad.clear()
        self._ema_numerator.clear()
        self._ema_denominator.clear()
        for name, tensors in state.get("previous", {}).items():
            handle = handles_by_name[name]
            weight = handle.weight
            prev_weight = tensors["weight"]
            prev_grad = tensors["grad"]
            if prev_weight.shape != weight.shape or prev_grad.shape != weight.shape:
                raise ValueError(
                    f"CPJS state shape mismatch for {name}: "
                    f"weight={tuple(weight.shape)}, "
                    f"cached_weight={tuple(prev_weight.shape)}, "
                    f"cached_grad={tuple(prev_grad.shape)}"
                )
            key = id(weight)
            state_shape = self._state_shape(weight)
            numerator = tensors.get("numerator")
            denominator = tensors.get("denominator")
            if version == 1:
                numerator = torch.zeros(state_shape, dtype=torch.float32)
                denominator = torch.zeros(state_shape, dtype=torch.float32)
            elif (
                numerator is None
                or denominator is None
                or numerator.shape != state_shape
                or denominator.shape != state_shape
            ):
                numerator_shape = (
                    None if numerator is None else tuple(numerator.shape)
                )
                denominator_shape = (
                    None if denominator is None else tuple(denominator.shape)
                )
                raise ValueError(
                    f"CPJS EMA state shape mismatch for {name}: "
                    f"expected={tuple(state_shape)}, numerator={numerator_shape}, "
                    f"denominator={denominator_shape}"
                )
            self._prev_weight[key] = prev_weight.to(
                device=weight.device, dtype=weight.dtype
            )
            self._prev_grad[key] = prev_grad.to(
                device=weight.device, dtype=weight.dtype
            )
            self._ema_numerator[key] = numerator.to(
                device=weight.device, dtype=torch.float32
            )
            self._ema_denominator[key] = denominator.to(
                device=weight.device, dtype=torch.float32
            )
        self._skip_next_optimizer_pre_hook = False

    def _state_shape(self, weight: torch.Tensor) -> torch.Size:
        if self.granularity == "layer":
            return torch.Size([])
        return torch.Size(
            (weight.shape[0], weight.shape[1] // self.group_size)
        )

    @torch.no_grad()
    def _scale_gradients(self) -> None:
        kappa_sum = None
        positive_kappa_sum = None
        bl_sum = None
        min_bl = None
        zero_bl_count = None
        negative_kappa_count = None
        unit_count = 0
        for handle in self.handles:
            weight = handle.weight
            grad = weight.grad
            if grad is None:
                continue

            key = id(weight)
            g_t = grad.detach()
            w_t = weight.detach()
            prev_weight = self._prev_weight.get(key)
            prev_grad = self._prev_grad.get(key)
            group_shape = None
            if self.granularity == "group":
                out_features, in_features = weight.shape
                group_shape = (
                    out_features,
                    in_features // self.group_size,
                    self.group_size,
                )

            if prev_weight is not None and prev_grad is not None:
                # Keep the persistent cache in the parameter dtype, but do the
                # cancellation-sensitive secant arithmetic and reductions in
                # FP32. In-place subtraction avoids an additional FP32 copy of
                # each cached tensor.
                delta_w = w_t.to(dtype=torch.float32, copy=True)
                delta_w.sub_(prev_weight)
                delta_g = g_t.to(dtype=torch.float32, copy=True)
                delta_g.sub_(prev_grad)
                if self.granularity == "layer":
                    secant_numerator = (delta_w * delta_g).sum()
                    secant_denominator = delta_w.square().sum()
                    # Preserve the original layer-wise behavior: use the
                    # current scalar secant pair directly. Aggregating the
                    # whole matrix already provides substantial noise
                    # cancellation, while EMA can retain a bad first pair.
                    numerator = secant_numerator
                    denominator = secant_denominator
                    self._ema_numerator[key] = numerator.detach().clone()
                    self._ema_denominator[key] = denominator.detach().clone()
                else:
                    delta_w = delta_w.reshape(group_shape)
                    delta_g = delta_g.reshape(group_shape)
                    secant_numerator = (delta_w * delta_g).sum(dim=-1)
                    secant_denominator = delta_w.square().sum(dim=-1)
                    numerator = self._ema_numerator[key]
                    denominator = self._ema_denominator[key]
                    numerator.mul_(self.beta).add_(
                        secant_numerator, alpha=1.0 - self.beta
                    )
                    denominator.mul_(self.beta).add_(
                        secant_denominator, alpha=1.0 - self.beta
                    )
                kappa = numerator / (denominator + self.eps)
            else:
                state_shape = self._state_shape(weight)
                self._ema_numerator[key] = torch.zeros(
                    state_shape, device=w_t.device, dtype=torch.float32
                )
                self._ema_denominator[key] = torch.zeros(
                    state_shape, device=w_t.device, dtype=torch.float32
                )
                kappa = self._ema_numerator[key]

            if self.granularity == "layer":
                gradient_scale = torch.linalg.vector_norm(g_t.float())
                a_b = _layer_bin_width(handle)
            else:
                grad_groups = g_t.reshape(group_shape)
                gradient_scale = grad_groups.float().abs().mean(dim=-1)
                a_b = _row_bin_width(handle)
            positive_kappa = kappa.clamp_min(0.0)
            b_g = torch.clamp(
                1.0
                - self.gamma
                * a_b
                * positive_kappa
                / (gradient_scale + self.eps),
                min=0.0,
                max=1.0,
            )

            # Cache the pre-update weight and the raw (pre-scaling) gradient
            # for next step's secant estimate; clone before the in-place
            # scale below mutates `grad` (and therefore `g_t`, its view).
            self._prev_weight[key] = w_t.clone()
            self._prev_grad[key] = g_t.clone()

            if self.granularity == "layer":
                grad.mul_(b_g.to(dtype=grad.dtype))
            else:
                grad_groups.mul_(b_g.unsqueeze(-1).to(dtype=grad.dtype))

            layer_kappa_sum = kappa.sum()
            layer_positive_kappa_sum = positive_kappa.sum()
            layer_bl_sum = b_g.sum()
            layer_min_bl = b_g.min()
            layer_zero_count = (b_g == 0).sum()
            layer_negative_count = (kappa < 0).sum()
            kappa_sum = (
                layer_kappa_sum if kappa_sum is None else kappa_sum + layer_kappa_sum
            )
            positive_kappa_sum = (
                layer_positive_kappa_sum
                if positive_kappa_sum is None
                else positive_kappa_sum + layer_positive_kappa_sum
            )
            bl_sum = layer_bl_sum if bl_sum is None else bl_sum + layer_bl_sum
            min_bl = (
                layer_min_bl
                if min_bl is None
                else torch.minimum(min_bl, layer_min_bl)
            )
            zero_bl_count = (
                layer_zero_count
                if zero_bl_count is None
                else zero_bl_count + layer_zero_count
            )
            negative_kappa_count = (
                layer_negative_count
                if negative_kappa_count is None
                else negative_kappa_count + layer_negative_count
            )
            unit_count += b_g.numel()

        if unit_count:
            (
                avg_kappa,
                avg_positive_kappa,
                avg_bl,
                min_bl_value,
                zero_fraction,
                negative_fraction,
            ) = (
                torch.stack(
                    (
                        kappa_sum / unit_count,
                        positive_kappa_sum / unit_count,
                        bl_sum / unit_count,
                        min_bl,
                        zero_bl_count / unit_count,
                        negative_kappa_count / unit_count,
                    )
                )
                .cpu()
                .tolist()
            )
            self.stats = {
                "cpjs/avg_kappa": avg_kappa,
                "cpjs/avg_positive_kappa": avg_positive_kappa,
                "cpjs/avg_bl": avg_bl,
                "cpjs/min_bl": min_bl_value,
                "cpjs/zero_bl_fraction": zero_fraction,
                "cpjs/negative_kappa_fraction": negative_fraction,
            }
        else:
            self.stats = {
                "cpjs/avg_kappa": 0.0,
                "cpjs/avg_positive_kappa": 0.0,
                "cpjs/avg_bl": 1.0,
                "cpjs/min_bl": 1.0,
                "cpjs/zero_bl_fraction": 0.0,
                "cpjs/negative_kappa_fraction": 0.0,
            }


def _ordered_handles(handles, module_order: Optional[Sequence[str]]):
    if not module_order:
        return handles

    rank = {name: idx for idx, name in enumerate(module_order)}
    return tuple(
        sorted(handles, key=lambda handle: (rank.get(handle.name, len(rank)), handle.name))
    )
