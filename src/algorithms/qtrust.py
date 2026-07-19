from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional

import torch

from .adapters import QuantizedWeightHandle, iter_quantized_weight_handles


_STRETCHED_ELASTIC = "stretched_elastic"


@dataclass
class _TrustRegionLayer:
    handle: QuantizedWeightHandle
    alpha: torch.nn.Parameter
    flat_indices: torch.Tensor
    row_indices: torch.Tensor
    reference_energy_ratio: Optional[float] = None
    old_weight: Optional[torch.Tensor] = None
    old_alpha: Optional[torch.Tensor] = None
    old_sampled_qweight: Optional[torch.Tensor] = None


def _sample_indices(numel: int, count: int, device: torch.device) -> torch.Tensor:
    if count <= 0 or count >= numel:
        return torch.arange(numel, device=device, dtype=torch.long)
    # An evenly spaced fixed support avoids allocating randperm(numel) for the
    # largest LLM matrices and makes checkpoint resumes exactly reproducible.
    indices = torch.div(
        torch.arange(count, device=device, dtype=torch.long) * numel,
        count,
        rounding_mode="floor",
    )
    return indices.clamp_max(numel - 1)


def _sample_alpha(alpha: torch.Tensor, row_indices: torch.Tensor) -> torch.Tensor:
    flat = alpha.reshape(-1)
    if flat.numel() == 1:
        return flat.expand_as(row_indices)
    if int(row_indices.max().item()) >= flat.numel():
        raise ValueError(
            "Quantized-weight trust region expected one scale per output row, "
            f"but received alpha shape {tuple(alpha.shape)} for sampled row "
            f"{int(row_indices.max().item())}."
        )
    return flat.index_select(0, row_indices)


def _sampled_quantized_weight(
    weight: torch.Tensor,
    alpha: torch.Tensor,
    w_bits: int,
    weight_quantizer: str,
) -> torch.Tensor:
    """Quantize sampled coordinates with the repository's exact forward rules."""

    weight = weight.float()
    alpha = alpha.float().clamp_min(1e-5)
    if w_bits >= 16:
        return weight

    if weight_quantizer == _STRETCHED_ELASTIC:
        if w_bits == 1:
            return weight.sign() * alpha
        clip_val = 1.0 - 1e-2
        if w_bits == 0:
            n_levels = 1.5
            shift = 0.0
        else:
            n_levels = float(2 ** (w_bits - 1))
            shift = 0.5
        reconstruction = (
            torch.round(
                torch.clamp(weight / alpha, -clip_val, clip_val) * n_levels
                - shift
            )
            + shift
        ) / n_levels
        return reconstruction * alpha

    if w_bits in {0, 1}:
        return weight.sign() * alpha
    qn = -(2 ** (w_bits - 1))
    qp = 2 ** (w_bits - 1) - 1
    reconstruction = torch.round(weight / alpha).clamp(qn, qp)
    return reconstruction * alpha


class QuantizedWeightTrustRegion:
    """Post-AdamW trust region on the actual quantized-weight displacement.

    AdamW first proposes updates to both latent weights and learned scales.  A
    fixed sample from every quantized matrix then evaluates

        Q_{alpha_new}(W_new) - Q_{alpha_old}(W_old).

    After a short unmodified calibration window, each layer keeps the largest
    backtracking factor whose sampled quantized-update energy does not exceed
    ``tolerance * reference_ratio * proposed_effective_W_energy``.  The same
    factor is applied jointly to that layer's W and alpha update, so the first
    implementation does not assume whether code motion or scale motion is the
    dominant path.

    The optimizer moments retain the full AdamW proposal; only the parameter
    displacement written for the current step is shortened, analogous to
    post-step parameter-update clipping.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        samples_per_layer: int = 8192,
        calibration_steps: int = 100,
        tolerance: float = 2.0,
        ema_decay: float = 0.95,
        backtrack_factor: float = 0.5,
        max_backtracks: int = 7,
        eps: float = 1e-30,
    ):
        if samples_per_layer < 0:
            raise ValueError("qtrust_samples_per_layer must be non-negative")
        if calibration_steps <= 0:
            raise ValueError("qtrust_calibration_steps must be positive")
        if not math.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("qtrust_tolerance must be finite and positive")
        if not math.isfinite(ema_decay) or not 0 <= ema_decay < 1:
            raise ValueError("qtrust_ema_decay must be in [0, 1)")
        if not math.isfinite(backtrack_factor) or not 0 < backtrack_factor < 1:
            raise ValueError("qtrust_backtrack_factor must be in (0, 1)")
        if max_backtracks <= 0:
            raise ValueError("qtrust_max_backtracks must be positive")

        self.samples_per_layer = int(samples_per_layer)
        self.calibration_steps = int(calibration_steps)
        self.tolerance = float(tolerance)
        self.ema_decay = float(ema_decay)
        self.backtrack_factor = float(backtrack_factor)
        self.max_backtracks = int(max_backtracks)
        self.eps = float(eps)
        self.observed_steps = 0
        self.layers = []

        for handle in iter_quantized_weight_handles(model):
            alpha = getattr(handle.module, "weight_clip_val", None)
            w_bits = int(getattr(handle.module, "w_bits", 16))
            if not isinstance(alpha, torch.nn.Parameter) or w_bits >= 16:
                continue
            flat_indices = _sample_indices(
                handle.weight.numel(),
                self.samples_per_layer,
                handle.weight.device,
            )
            row_indices = torch.div(
                flat_indices,
                handle.weight.shape[-1],
                rounding_mode="floor",
            )
            self.layers.append(
                _TrustRegionLayer(
                    handle=handle,
                    alpha=alpha,
                    flat_indices=flat_indices,
                    row_indices=row_indices,
                )
            )

        if not self.layers:
            raise ValueError(
                "Quantized-weight trust region found no trainable quantized layers."
            )

        self.stats: Dict[str, float] = {}
        inner_optimizer = getattr(optimizer, "optimizer", optimizer)
        self._pre_hook_handle = inner_optimizer.register_step_pre_hook(
            self.optimizer_step_pre_hook
        )
        self._post_hook_handle = inner_optimizer.register_step_post_hook(
            self.optimizer_step_post_hook
        )

    def state_dict(self) -> Dict[str, object]:
        return {
            "version": 1,
            "observed_steps": self.observed_steps,
            "reference_energy_ratios": {
                layer.handle.name: layer.reference_energy_ratio
                for layer in self.layers
                if layer.reference_energy_ratio is not None
            },
            "stats": self.stats,
        }

    def load_state_dict(self, state: Dict[str, object]) -> None:
        if int(state.get("version", 1)) != 1:
            raise ValueError(
                "Unsupported quantized-weight trust-region state version: "
                f"{state.get('version')}"
            )
        self.observed_steps = int(state.get("observed_steps", 0))
        references = state.get("reference_energy_ratios", {})
        if not isinstance(references, dict):
            raise ValueError("Invalid qtrust reference_energy_ratios state")
        for layer in self.layers:
            value = references.get(layer.handle.name)
            if value is not None:
                layer.reference_energy_ratio = float(value)
        self.stats = {
            str(key): float(value)
            for key, value in dict(state.get("stats", {})).items()
        }

    @torch.no_grad()
    def optimizer_step_pre_hook(self, optimizer, args, kwargs):
        for layer in self.layers:
            if layer.old_weight is not None:
                raise RuntimeError(
                    "qtrust optimizer pre-hook ran twice without a post-hook"
                )
            weight = layer.handle.weight
            alpha = layer.alpha
            layer.old_weight = weight.detach().clone(
                memory_format=torch.preserve_format
            )
            layer.old_alpha = alpha.detach().clone(
                memory_format=torch.preserve_format
            )
            sampled_weight = layer.old_weight.reshape(-1).index_select(
                0, layer.flat_indices
            )
            sampled_alpha = _sample_alpha(layer.old_alpha, layer.row_indices)
            layer.old_sampled_qweight = _sampled_quantized_weight(
                sampled_weight,
                sampled_alpha,
                int(getattr(layer.handle.module, "w_bits")),
                str(getattr(layer.handle.module, "weight_quantizer")),
            )

    def _candidate_metrics(
        self,
        layer: _TrustRegionLayer,
        new_sampled_weight: torch.Tensor,
        new_sampled_alpha: torch.Tensor,
        factor: float,
    ) -> tuple[float, float]:
        old_weight = layer.old_weight.reshape(-1).index_select(
            0, layer.flat_indices
        )
        old_alpha = _sample_alpha(layer.old_alpha, layer.row_indices)
        candidate_weight = (
            old_weight.float()
            + factor * (new_sampled_weight.float() - old_weight.float())
        ).to(dtype=layer.handle.weight.dtype).float()
        candidate_alpha = (
            old_alpha.float()
            + factor * (new_sampled_alpha.float() - old_alpha.float())
        ).to(dtype=layer.alpha.dtype).float()
        candidate_qweight = _sampled_quantized_weight(
            candidate_weight,
            candidate_alpha,
            int(getattr(layer.handle.module, "w_bits")),
            str(getattr(layer.handle.module, "weight_quantizer")),
        )
        q_energy = float(
            (candidate_qweight - layer.old_sampled_qweight)
            .double()
            .square()
            .mean()
            .item()
        )
        w_energy = float(
            (candidate_weight - old_weight.float())
            .double()
            .square()
            .mean()
            .item()
        )
        return q_energy, w_energy

    @torch.no_grad()
    def optimizer_step_post_hook(self, optimizer, args, kwargs):
        calibration = self.observed_steps < self.calibration_steps
        represented = 0.0
        proposed_q_sum = 0.0
        accepted_q_sum = 0.0
        proposed_w_sum = 0.0
        accepted_w_sum = 0.0
        reference_sum = 0.0
        clipped_layers = 0
        factor_sum = 0.0

        factors = [
            self.backtrack_factor**index
            for index in range(self.max_backtracks)
        ]
        factors.append(0.0)

        try:
            for layer in self.layers:
                if (
                    layer.old_weight is None
                    or layer.old_alpha is None
                    or layer.old_sampled_qweight is None
                ):
                    raise RuntimeError(
                        "qtrust post-hook is missing its pre-step snapshot"
                    )
                weight = layer.handle.weight
                alpha = layer.alpha
                new_sampled_weight = weight.detach().reshape(-1).index_select(
                    0, layer.flat_indices
                )
                new_sampled_alpha = _sample_alpha(
                    alpha.detach(), layer.row_indices
                )
                proposed_q_energy, proposed_w_energy = self._candidate_metrics(
                    layer,
                    new_sampled_weight,
                    new_sampled_alpha,
                    1.0,
                )
                ratio = proposed_q_energy / max(proposed_w_energy, self.eps)

                if calibration:
                    if math.isfinite(ratio):
                        if layer.reference_energy_ratio is None:
                            layer.reference_energy_ratio = ratio
                        else:
                            layer.reference_energy_ratio = (
                                self.ema_decay * layer.reference_energy_ratio
                                + (1.0 - self.ema_decay) * ratio
                            )
                    chosen_factor = 1.0
                    accepted_q_energy = proposed_q_energy
                    accepted_w_energy = proposed_w_energy
                else:
                    if layer.reference_energy_ratio is None:
                        raise RuntimeError(
                            "qtrust calibration ended without a finite reference "
                            f"ratio for {layer.handle.name}"
                        )
                    budget = (
                        self.tolerance
                        * layer.reference_energy_ratio
                        * proposed_w_energy
                    )
                    chosen_factor = 0.0
                    accepted_q_energy = 0.0
                    accepted_w_energy = 0.0
                    for factor in factors:
                        candidate_q, candidate_w = self._candidate_metrics(
                            layer,
                            new_sampled_weight,
                            new_sampled_alpha,
                            factor,
                        )
                        if candidate_q <= budget + self.eps:
                            chosen_factor = factor
                            accepted_q_energy = candidate_q
                            accepted_w_energy = candidate_w
                            break

                    if chosen_factor < 1.0:
                        clipped_layers += 1
                        weight.sub_(layer.old_weight).mul_(chosen_factor).add_(
                            layer.old_weight
                        )
                        alpha.sub_(layer.old_alpha).mul_(chosen_factor).add_(
                            layer.old_alpha
                        )
                        layer.handle.reset_noise()

                count = float(weight.numel())
                represented += count
                proposed_q_sum += proposed_q_energy * count
                accepted_q_sum += accepted_q_energy * count
                proposed_w_sum += proposed_w_energy * count
                accepted_w_sum += accepted_w_energy * count
                reference_sum += float(layer.reference_energy_ratio or 0.0) * count
                factor_sum += chosen_factor
        finally:
            for layer in self.layers:
                layer.old_weight = None
                layer.old_alpha = None
                layer.old_sampled_qweight = None

        self.observed_steps += 1
        proposed_q = proposed_q_sum / max(represented, 1.0)
        accepted_q = accepted_q_sum / max(represented, 1.0)
        proposed_w = proposed_w_sum / max(represented, 1.0)
        accepted_w = accepted_w_sum / max(represented, 1.0)
        self.stats = {
            "qtrust/calibrating": float(calibration),
            "qtrust/observed_steps": float(self.observed_steps),
            "qtrust/clipped_layer_fraction": clipped_layers / len(self.layers),
            "qtrust/mean_step_scale": factor_sum / len(self.layers),
            "qtrust/proposed_q_update_energy": proposed_q,
            "qtrust/accepted_q_update_energy": accepted_q,
            "qtrust/proposed_effective_w_update_energy": proposed_w,
            "qtrust/accepted_effective_w_update_energy": accepted_w,
            "qtrust/proposed_rms_ratio": math.sqrt(
                proposed_q / max(proposed_w, self.eps)
            ),
            "qtrust/accepted_rms_ratio": math.sqrt(
                accepted_q / max(accepted_w, self.eps)
            ),
            "qtrust/reference_energy_ratio": reference_sum
            / max(represented, 1.0),
        }

    def step(self) -> Dict[str, float]:
        # The optimizer post-hook has already applied the trust region.
        return dict(self.stats)
