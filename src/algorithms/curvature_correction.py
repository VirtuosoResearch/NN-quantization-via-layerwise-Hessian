"""Quantized-weight-space curvature correction for STE or AQG training.

This module is deliberately independent of the QAT baseline.  It reads the
gradients already produced by STE, AQG, or another surrogate, constructs a
non-mutating AdamW proposal, and measures the proposal's *actual* hard-
quantized displacement.  A fresh loss closure then provides one Hessian-vector
product in explicit quantized-weight coordinates.

The corrected quantized-weight gradient is

    g_bar = g_q + correction_coefficient * (H_q @ delta_q + damping * delta_q)

with ``correction_coefficient=0.5`` giving the local-quadratic path-average
gradient.  The module maps ``g_bar`` back to latent weights and learned scales
through each module's existing quantizer VJP.  Consequently, selecting STE or
AQG remains the responsibility of the quantizer itself.

Typical use in a custom training loop is::

    optimizer.zero_grad(set_to_none=True)
    loss = loss_closure()
    loss.backward()                       # existing STE or AQG backward
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)  # predictor
    stats = corrector.correct(loss_closure)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    optimizer.step()

``loss_closure`` must deterministically recompute the same scalar training loss
on the same minibatch without calling ``backward``.  Gradients must be unscaled
before ``correct`` is called.  The module changes only gradients; it never
advances optimizer or scheduler state.

If gradient clipping is enabled, clip once before ``correct`` so that the
AdamW proposal uses the same clipped first-order gradient, then clip the
corrected gradient again before the real optimizer step.  HVP evaluation also
requires model operators with double-backward support; fused attention kernels
may need to be replaced by their eager implementation.
"""

from __future__ import annotations

import math
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, Iterator, Mapping, Optional, Sequence

import torch

from .adapters import QuantizedWeightHandle, iter_quantized_weight_handles


LossClosure = Callable[[], torch.Tensor]


@dataclass(frozen=True)
class _LayerState:
    handle: QuantizedWeightHandle
    scale: torch.nn.Parameter


def _inner_optimizer(optimizer: torch.optim.Optimizer) -> torch.optim.Optimizer:
    """Return the torch optimizer wrapped by Accelerate, if present."""

    inner = getattr(optimizer, "optimizer", optimizer)
    if not isinstance(inner, torch.optim.Optimizer):
        raise TypeError("Expected a torch optimizer or an Accelerate optimizer wrapper")
    return inner


def _scalar_float(value: object, name: str) -> float:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(f"AdamW {name} must be scalar")
        value = value.detach().item()
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"AdamW {name} must be finite, got {result}")
    return result


class _AdamWProposal:
    """Evaluate the next AdamW parameter value without mutating optimizer state."""

    def __init__(self, optimizer: torch.optim.Optimizer):
        self.optimizer = _inner_optimizer(optimizer)
        if not isinstance(self.optimizer, torch.optim.AdamW):
            raise TypeError(
                "QuantizedCurvatureCorrector currently requires torch.optim.AdamW "
                "so its non-mutating proposal matches the real optimizer step"
            )

        self.group_by_parameter_id: Dict[int, Mapping[str, object]] = {}
        for group in self.optimizer.param_groups:
            for parameter in group["params"]:
                key = id(parameter)
                if key in self.group_by_parameter_id:
                    raise ValueError("An AdamW parameter appears in more than one group")
                self.group_by_parameter_id[key] = group

    @torch.no_grad()
    def candidate(self, parameter: torch.nn.Parameter) -> torch.Tensor:
        """Return AdamW's proposed next value while leaving all state unchanged."""

        group = self.group_by_parameter_id.get(id(parameter))
        gradient = parameter.grad
        if group is None or gradient is None or not parameter.requires_grad:
            return parameter.detach().clone(memory_format=torch.preserve_format)
        if gradient.is_sparse:
            raise RuntimeError("AdamW curvature proposals do not support sparse gradients")
        if parameter.is_complex():
            raise RuntimeError("AdamW curvature proposals do not support complex parameters")

        gradient = gradient.detach()
        if bool(group.get("maximize", False)):
            gradient = -gradient

        beta1, beta2 = group["betas"]
        beta1 = _scalar_float(beta1, "beta1")
        beta2 = _scalar_float(beta2, "beta2")
        learning_rate = _scalar_float(group["lr"], "learning rate")
        weight_decay = _scalar_float(group.get("weight_decay", 0.0), "weight decay")
        epsilon = _scalar_float(group.get("eps", 1e-8), "epsilon")

        state = self.optimizer.state.get(parameter, {})
        step = _scalar_float(state.get("step", 0.0), "step") + 1.0
        exp_avg = state.get("exp_avg")
        exp_avg_sq = state.get("exp_avg_sq")
        if exp_avg is None:
            exp_avg = torch.zeros_like(parameter, memory_format=torch.preserve_format)
        if exp_avg_sq is None:
            exp_avg_sq = torch.zeros_like(parameter, memory_format=torch.preserve_format)

        next_exp_avg = exp_avg.detach().mul(beta1).add(
            gradient, alpha=1.0 - beta1
        )
        next_exp_avg_sq = exp_avg_sq.detach().mul(beta2).addcmul(
            gradient, gradient, value=1.0 - beta2
        )

        bias_correction1 = 1.0 - beta1**step
        bias_correction2 = 1.0 - beta2**step
        if bias_correction1 <= 0.0 or bias_correction2 <= 0.0:
            raise RuntimeError("Invalid AdamW bias correction")

        if bool(group.get("amsgrad", False)):
            max_exp_avg_sq = state.get("max_exp_avg_sq")
            if max_exp_avg_sq is None:
                max_exp_avg_sq = torch.zeros_like(
                    parameter, memory_format=torch.preserve_format
                )
            denominator_state = torch.maximum(
                max_exp_avg_sq.detach(), next_exp_avg_sq
            )
        else:
            denominator_state = next_exp_avg_sq

        denominator = denominator_state.sqrt().div(math.sqrt(bias_correction2))
        denominator.add_(epsilon)
        step_size = learning_rate / bias_correction1

        candidate = parameter.detach().clone(memory_format=torch.preserve_format)
        candidate.mul_(1.0 - learning_rate * weight_decay)
        candidate.addcdiv_(next_exp_avg, denominator, value=-step_size)
        return candidate


@contextmanager
def _override_quantized_weights(
    replacements: Sequence[tuple[torch.nn.Module, torch.Tensor]],
) -> Iterator[None]:
    """Temporarily replace quantized_weight() results without changing parameters."""

    saved = []
    try:
        for module, replacement in replacements:
            had_instance_override = "quantized_weight" in module.__dict__
            previous = module.__dict__.get("quantized_weight")

            def override(*_args, replacement=replacement, **_kwargs):
                return replacement

            module.quantized_weight = override
            saved.append((module, had_instance_override, previous))
        yield
    finally:
        for module, had_instance_override, previous in reversed(saved):
            if had_instance_override:
                module.__dict__["quantized_weight"] = previous
            else:
                del module.__dict__["quantized_weight"]


def _validate_scalar_loss(loss: torch.Tensor) -> None:
    if not isinstance(loss, torch.Tensor):
        raise TypeError("loss_closure must return a torch.Tensor")
    if loss.numel() != 1:
        raise ValueError(
            f"loss_closure must return a scalar tensor, got shape {tuple(loss.shape)}"
        )
    if not loss.requires_grad:
        raise ValueError("loss_closure returned a tensor that does not require gradients")


def _zeros_for_none(
    values: Sequence[Optional[torch.Tensor]],
    references: Sequence[torch.Tensor],
) -> tuple[torch.Tensor, ...]:
    return tuple(
        torch.zeros_like(reference) if value is None else value
        for value, reference in zip(values, references)
    )


def _sum_products(
    left: Sequence[torch.Tensor], right: Sequence[torch.Tensor]
) -> torch.Tensor:
    if len(left) != len(right) or not left:
        raise ValueError("Expected two non-empty tensor sequences of equal length")
    total = (left[0] * right[0]).sum()
    for left_tensor, right_tensor in zip(left[1:], right[1:]):
        total = total + (left_tensor * right_tensor).sum()
    return total


def _distributed_average_(tensor: torch.Tensor) -> torch.Tensor:
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return tensor
    torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.SUM)
    tensor.div_(torch.distributed.get_world_size())
    return tensor


class QuantizedCurvatureCorrector:
    """Apply a q-space Hessian correction before an AdamW optimizer step.

    The module is baseline-independent: the existing quantizer backward maps
    the corrected q-space gradient through either STE or AQG.  ``correct`` must
    be called after the ordinary backward pass has populated parameter
    gradients and before ``optimizer.step``.  If clipping is enabled, see the
    module-level call order above.

    The implementation targets the large-QAT quantized linear interface.  Each
    selected module must expose ``weight``, ``weight_clip_val``,
    ``quantized_weight``, and ``_hard_quantize_weight``.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        *,
        correction_coefficient: float = 0.5,
        damping: float = 0.0,
        refresh_interval: int = 1,
        start_step: int = 0,
        module_names: Optional[Iterable[str]] = None,
        synchronize_distributed: bool = True,
    ) -> None:
        if not math.isfinite(correction_coefficient):
            raise ValueError("correction_coefficient must be finite")
        if not math.isfinite(damping) or damping < 0.0:
            raise ValueError("damping must be finite and non-negative")
        if int(refresh_interval) != refresh_interval or refresh_interval <= 0:
            raise ValueError("refresh_interval must be a positive integer")
        if int(start_step) != start_step or start_step < 0:
            raise ValueError("start_step must be a non-negative integer")

        requested_names = None if module_names is None else set(module_names)
        layers = []
        found_names = set()
        for handle in iter_quantized_weight_handles(model):
            if requested_names is not None and handle.name not in requested_names:
                continue
            module = handle.module
            scale = getattr(module, "weight_clip_val", None)
            hard_quantize = getattr(module, "_hard_quantize_weight", None)
            if int(getattr(module, "w_bits", 16)) >= 16:
                continue
            if not isinstance(scale, torch.nn.Parameter) or not callable(hard_quantize):
                continue
            layers.append(_LayerState(handle=handle, scale=scale))
            found_names.add(handle.name)

        if requested_names is not None:
            missing = sorted(requested_names - found_names)
            if missing:
                raise ValueError(
                    "Requested curvature modules were not compatible quantized layers: "
                    + ", ".join(missing)
                )
        if not layers:
            raise ValueError(
                "QuantizedCurvatureCorrector found no compatible quantized layers"
            )

        self.model = model
        self.optimizer = optimizer
        self.layers = tuple(layers)
        self.correction_coefficient = float(correction_coefficient)
        self.damping = float(damping)
        self.refresh_interval = int(refresh_interval)
        self.start_step = int(start_step)
        self.synchronize_distributed = bool(synchronize_distributed)
        self.step_index = 0
        self.stats: Dict[str, float] = {}
        self._proposal = _AdamWProposal(optimizer)

    def state_dict(self) -> Dict[str, object]:
        return {"version": 1, "step_index": self.step_index}

    def load_state_dict(self, state: Optional[Mapping[str, object]]) -> None:
        if not state:
            return
        if int(state.get("version", 1)) != 1:
            raise ValueError(
                f"Unsupported curvature-correction state version: {state.get('version')}"
            )
        step_index = int(state.get("step_index", 0))
        if step_index < 0:
            raise ValueError("Curvature-correction step_index must be non-negative")
        self.step_index = step_index

    def _is_refresh_step(self) -> bool:
        return self.step_index >= self.start_step and (
            (self.step_index - self.start_step) % self.refresh_interval == 0
        )

    @torch.no_grad()
    def _candidate_quantized_weights(
        self,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
        current = []
        candidate = []
        for layer in self.layers:
            handle = layer.handle
            handle.reset_noise()
            q_current = handle.quantized_weight().detach()
            candidate_weight = self._proposal.candidate(handle.weight)
            candidate_scale = self._proposal.candidate(layer.scale)
            q_candidate = handle.module._hard_quantize_weight(
                candidate_weight,
                candidate_scale,
                handle.weight.dtype,
            ).detach()
            if q_current.shape != q_candidate.shape:
                raise RuntimeError(
                    f"Candidate quantized shape mismatch for {handle.name}: "
                    f"current={tuple(q_current.shape)}, "
                    f"candidate={tuple(q_candidate.shape)}"
                )
            current.append(q_current)
            candidate.append(q_candidate)
        return tuple(current), tuple(candidate)

    def _quantized_hvp(
        self,
        loss_closure: LossClosure,
        current: Sequence[torch.Tensor],
        directions: Sequence[torch.Tensor],
    ) -> tuple[
        tuple[torch.Tensor, ...],
        tuple[torch.Tensor, ...],
        torch.Tensor,
    ]:
        q_leaves = tuple(q.detach().clone().requires_grad_(True) for q in current)
        replacements = tuple(
            (layer.handle.module, q_leaf)
            for layer, q_leaf in zip(self.layers, q_leaves)
        )
        no_sync = getattr(self.model, "no_sync", None)
        synchronization_context = no_sync() if callable(no_sync) else nullcontext()
        # autograd.grad targets explicit q leaves rather than DDP parameters.
        # no_sync prevents this auxiliary forward from opening an unfinished
        # reducer iteration; corrected latent gradients are synchronized below.
        with _override_quantized_weights(replacements), synchronization_context:
            loss = loss_closure()
            _validate_scalar_loss(loss)
            loss = loss.reshape(())
            raw_gradients = torch.autograd.grad(
                loss,
                q_leaves,
                create_graph=True,
                retain_graph=True,
                allow_unused=True,
            )
            gradients = _zeros_for_none(raw_gradients, q_leaves)
            directional_gradient = _sum_products(gradients, directions)
            if directional_gradient.requires_grad:
                raw_hvp = torch.autograd.grad(
                    directional_gradient,
                    q_leaves,
                    create_graph=False,
                    retain_graph=False,
                    allow_unused=True,
                )
                hvp = _zeros_for_none(raw_hvp, q_leaves)
            else:
                hvp = tuple(torch.zeros_like(q_leaf) for q_leaf in q_leaves)
        return gradients, hvp, loss.detach()

    def _map_to_latent_gradients(
        self, corrected_q_gradients: Sequence[torch.Tensor]
    ) -> Dict[int, tuple[torch.nn.Parameter, torch.Tensor]]:
        accumulated: Dict[int, tuple[torch.nn.Parameter, torch.Tensor]] = {}
        for layer, corrected_q_gradient in zip(
            self.layers, corrected_q_gradients
        ):
            handle = layer.handle
            handle.reset_noise()
            q_surrogate = handle.quantized_weight()
            inputs = [handle.weight]
            if layer.scale.requires_grad:
                inputs.append(layer.scale)
            mapped = torch.autograd.grad(
                q_surrogate,
                inputs,
                grad_outputs=corrected_q_gradient.to(dtype=q_surrogate.dtype),
                create_graph=False,
                retain_graph=False,
                allow_unused=True,
            )
            for parameter, gradient in zip(inputs, mapped):
                if gradient is None:
                    raise RuntimeError(
                        f"The quantizer VJP returned no gradient for {handle.name}"
                    )
                key = id(parameter)
                detached = gradient.detach().to(dtype=parameter.dtype)
                if key in accumulated:
                    saved_parameter, saved_gradient = accumulated[key]
                    accumulated[key] = (saved_parameter, saved_gradient + detached)
                else:
                    accumulated[key] = (parameter, detached)
        return accumulated

    def correct(self, loss_closure: LossClosure) -> Dict[str, float]:
        """Replace quantized weight/scale gradients with curvature-corrected ones.

        Existing gradients are left unchanged on non-refresh steps.  On refresh
        steps, the method performs a non-mutating AdamW proposal, one additional
        loss forward, one q-space HVP, and quantizer VJPs.  Call it only after
        gradients have been unscaled.  If clipping is enabled, clip the base
        gradient before this call and the corrected gradient after it.
        """

        if not self._is_refresh_step():
            self.step_index += 1
            self.stats = {
                "curvature/refreshed": 0.0,
                "curvature/step": float(self.step_index - 1),
            }
            return dict(self.stats)

        missing_gradients = [
            layer.handle.name
            for layer in self.layers
            if layer.handle.weight.requires_grad and layer.handle.weight.grad is None
        ]
        if missing_gradients:
            raise RuntimeError(
                "Curvature correction must run after the ordinary backward pass; "
                "missing weight gradients for: " + ", ".join(missing_gradients[:5])
            )

        current, candidate = self._candidate_quantized_weights()
        directions = tuple(
            (candidate_q - current_q).detach()
            for current_q, candidate_q in zip(current, candidate)
        )
        changed = sum(
            torch.count_nonzero(direction.detach()) for direction in directions
        )
        element_count = sum(direction.numel() for direction in directions)
        if int(changed.item()) == 0:
            self.stats = {
                "curvature/refreshed": 1.0,
                "curvature/step": float(self.step_index),
                "curvature/loss": float("nan"),
                "curvature/first_order": 0.0,
                "curvature/quadratic": 0.0,
                "curvature/predicted_loss_change": 0.0,
                "curvature/delta_q_l2": 0.0,
                "curvature/hvp_l2": 0.0,
                "curvature/correction_l2": 0.0,
                "curvature/code_change_fraction": 0.0,
                "curvature/layer_count": float(len(self.layers)),
            }
            self.step_index += 1
            return dict(self.stats)

        gradients, hvp, loss = self._quantized_hvp(
            loss_closure, current, directions
        )
        damped_hvp = tuple(
            hvp_tensor.detach() + self.damping * direction
            for hvp_tensor, direction in zip(hvp, directions)
        )
        corrected_q_gradients = tuple(
            gradient.detach()
            + self.correction_coefficient * damped_hvp_tensor
            for gradient, damped_hvp_tensor in zip(gradients, damped_hvp)
        )
        mapped_gradients = self._map_to_latent_gradients(corrected_q_gradients)

        if self.synchronize_distributed:
            for _parameter, gradient in mapped_gradients.values():
                _distributed_average_(gradient)

        # Assign only after every expensive operation succeeds.  A failed HVP
        # therefore leaves the ordinary STE/AQG gradients intact.
        for parameter, gradient in mapped_gradients.values():
            parameter.grad = gradient

        first_order = _sum_products(
            tuple(gradient.detach() for gradient in gradients), directions
        ).detach()
        quadratic_twice = _sum_products(directions, tuple(h.detach() for h in hvp))
        direction_norm_sq = sum(
            direction.detach().float().square().sum() for direction in directions
        )
        hvp_norm_sq = sum(
            hvp_tensor.detach().float().square().sum() for hvp_tensor in hvp
        )
        correction_norm_sq = sum(
            (
                self.correction_coefficient * damped_hvp_tensor.detach().float()
            ).square().sum()
            for damped_hvp_tensor in damped_hvp
        )
        scalar_stats = torch.stack(
            (
                loss.float(),
                first_order.float(),
                quadratic_twice.float(),
                direction_norm_sq.float(),
                hvp_norm_sq.float(),
                correction_norm_sq.float(),
                changed.to(dtype=torch.float32),
            )
        )
        if self.synchronize_distributed:
            _distributed_average_(scalar_stats)
        (
            loss_value,
            first_order_value,
            quadratic_twice_value,
            direction_norm_sq_value,
            hvp_norm_sq_value,
            correction_norm_sq_value,
            changed_value,
        ) = (float(value.item()) for value in scalar_stats)

        quadratic_value = 0.5 * quadratic_twice_value
        self.stats = {
            "curvature/refreshed": 1.0,
            "curvature/step": float(self.step_index),
            "curvature/loss": loss_value,
            "curvature/first_order": first_order_value,
            "curvature/quadratic": quadratic_value,
            "curvature/predicted_loss_change": first_order_value + quadratic_value,
            "curvature/delta_q_l2": math.sqrt(max(0.0, direction_norm_sq_value)),
            "curvature/hvp_l2": math.sqrt(max(0.0, hvp_norm_sq_value)),
            "curvature/correction_l2": math.sqrt(
                max(0.0, correction_norm_sq_value)
            ),
            "curvature/code_change_fraction": changed_value / max(1, element_count),
            "curvature/layer_count": float(len(self.layers)),
        }
        self.step_index += 1
        return dict(self.stats)


__all__ = ["QuantizedCurvatureCorrector"]
