from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch

from algorithms.adapters import iter_quantized_weight_handles
from .quantization_scheme import STRETCHED_ELASTIC, expected_weight_quantizer


SMALL_UPDATE_THRESHOLDS = (0.01, 0.1, 1.0)


@dataclass
class _SampledLayer:
    represented_numel: int
    w_bits: int
    weight_quantizer: str
    weight: torch.Tensor
    alpha: torch.Tensor
    quantized_weight: torch.Tensor
    code: torch.Tensor
    quantization_step: torch.Tensor
    boundary_distance: torch.Tensor


@dataclass
class _LayerTransitionHistory:
    """Per-sampled-weight history needed for Nagel-style oscillations.

    A transition is an oscillation event only when its direction is opposite to
    the direction of that weight's previous nonzero integer-code transition.
    Keeping this state separate from ``_SampledLayer`` makes the ordinary
    adjacent-snapshot comparison independent of the length of the trace.
    """

    last_direction: torch.Tensor
    last_origin_code: torch.Tensor
    last_change_step: torch.Tensor
    transition_count: torch.Tensor
    reversal_count: torch.Tensor
    exact_flipback_count: torch.Tensor
    oscillation_ema: torch.Tensor


class QWeightJumpTracker:
    """Measure Q(W) jumps between adjacent retained optimizer steps."""

    prefix = "qweight_jump"

    def __init__(
        self,
        model: torch.nn.Module,
        samples_per_layer: int,
        include_regex: Optional[str],
        log_by_layer: bool,
        output_file: str,
        oscillation_ema_decay: float = 0.99,
        oscillation_threshold: float = 0.005,
    ) -> None:
        self.model = model
        self.samples_per_layer = samples_per_layer
        self.include = re.compile(include_regex) if include_regex else None
        self.log_by_layer = log_by_layer
        self.output_file = Path(output_file)
        if not 0.0 <= oscillation_ema_decay < 1.0:
            raise ValueError("oscillation_ema_decay must be in [0, 1)")
        if oscillation_threshold < 0.0:
            raise ValueError("oscillation_threshold must be non-negative")
        self.oscillation_ema_decay = float(oscillation_ema_decay)
        self.oscillation_threshold = float(oscillation_threshold)
        self.previous: Optional[dict[str, _SampledLayer]] = None
        self.previous_step: Optional[int] = None
        self.history: dict[str, _LayerTransitionHistory] = {}

    @torch.no_grad()
    def capture(self, step: int) -> dict[str, float]:
        current = self._snapshot()
        if self.previous is None:
            self.previous = current
            self.previous_step = step
            self.history = {
                name: _new_transition_history(snapshot.weight.numel())
                for name, snapshot in current.items()
            }
            self._write(
                {
                    "step": step,
                    "baseline": True,
                    "oscillation_definition": (
                        "current nonzero integer-code change has direction "
                        "opposite to the same weight's previous nonzero change"
                    ),
                    "oscillation_ema_decay": self.oscillation_ema_decay,
                    "oscillation_threshold": self.oscillation_threshold,
                    "sampled_weights": sum(x.weight.numel() for x in current.values()),
                    "represented_weights": sum(
                        x.represented_numel for x in current.values()
                    ),
                }
            )
            return {}

        global_raw = _empty_raw()
        layer_metrics = {}
        quantile_values = {"dq_over_dw": [], "dw_over_qstep": []}
        quantile_weights = {"dq_over_dw": [], "dw_over_qstep": []}
        for name, now in current.items():
            before = self.previous.get(name)
            if before is None or before.weight.shape != now.weight.shape:
                continue
            history = self.history.get(name)
            if history is None or history.last_direction.numel() != now.weight.numel():
                history = _new_transition_history(now.weight.numel())
                self.history[name] = history
            raw, values = _compare_layer(
                before,
                now,
                history,
                step=step,
                oscillation_ema_decay=self.oscillation_ema_decay,
                oscillation_threshold=self.oscillation_threshold,
            )
            _add_raw(global_raw, raw)
            layer_metrics[name] = _finalize(raw)
            expansion = now.represented_numel / max(1, now.weight.numel())
            for key, tensor in values.items():
                if tensor.numel() == 0:
                    continue
                quantile_values[key].append(tensor)
                quantile_weights[key].append(
                    torch.full_like(tensor, expansion, dtype=torch.float64)
                )

        metrics = _finalize(global_raw)
        for key in quantile_values:
            if quantile_values[key]:
                values = torch.cat(quantile_values[key])
                weights = torch.cat(quantile_weights[key])
                metrics[f"transition_median_{key}"] = _weighted_median(
                    values, weights
                )

        record = {
            "step": step,
            "steps_since_snapshot": (
                step - self.previous_step if self.previous_step is not None else 0
            ),
            "oscillation_ema_decay": self.oscillation_ema_decay,
            "oscillation_threshold": self.oscillation_threshold,
            **metrics,
        }
        if self.log_by_layer:
            record["layers"] = layer_metrics
        self._write(record)
        self.previous = current
        self.previous_step = step
        return {
            f"{self.prefix}/{key}": value
            for key, value in metrics.items()
            if isinstance(value, (int, float))
        }

    def _snapshot(self) -> dict[str, _SampledLayer]:
        snapshots = {}
        for handle in iter_quantized_weight_handles(self.model):
            if self.include and not self.include.search(handle.name):
                continue
            module = handle.module
            w_bits = int(getattr(module, "w_bits"))
            weight_quantizer = str(
                getattr(module, "weight_quantizer", expected_weight_quantizer(w_bits))
            )
            weight = handle.weight.detach()
            indices = _sample_indices(
                weight.numel(), self.samples_per_layer, weight.device
            )
            sampled_weight = weight.reshape(-1).index_select(0, indices).float()
            rows = torch.div(indices, weight.shape[1], rounding_mode="floor")
            alpha = (
                module.weight_clip_val.detach()
                .reshape(-1)
                .index_select(0, rows)
                .float()
                .clamp_min(1e-5)
            )
            code, q_weight, q_step, boundary = _sampled_quantizer_state(
                sampled_weight, alpha, w_bits, weight_quantizer
            )
            snapshots[handle.name] = _SampledLayer(
                represented_numel=weight.numel(),
                w_bits=w_bits,
                weight_quantizer=weight_quantizer,
                weight=sampled_weight.cpu(),
                alpha=alpha.cpu(),
                quantized_weight=q_weight.cpu(),
                code=code.cpu(),
                quantization_step=q_step.cpu(),
                boundary_distance=boundary.cpu(),
            )
        if not snapshots:
            raise RuntimeError("No quantized modules matched qweight_jump_include_regex")
        return snapshots

    def _write(self, record: dict) -> None:
        self.output_file.parent.mkdir(parents=True, exist_ok=True)
        with self.output_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")


def _sample_indices(numel: int, limit: int, device: torch.device) -> torch.Tensor:
    if limit == 0 or numel <= limit:
        return torch.arange(numel, device=device)
    return torch.div(
        torch.arange(limit, device=device, dtype=torch.int64) * numel + numel // 2,
        limit,
        rounding_mode="floor",
    )


def _sampled_quantizer_state(weight, alpha, w_bits, weight_quantizer=None):
    if weight_quantizer is None:
        weight_quantizer = expected_weight_quantizer(w_bits)
    normalized = weight / alpha
    if w_bits == 1:
        code = weight.sign().to(torch.int8)
        q_step = 2.0 * alpha
        q_weight = code.float() * alpha
        boundary = weight.abs()
    elif weight_quantizer == STRETCHED_ELASTIC and w_bits in {0, 2}:
        n_levels = 1.5 if w_bits == 0 else float(2 ** (w_bits - 1))
        shift = 0.0 if w_bits == 0 else 0.5
        code = torch.round(
            torch.clamp(normalized, -(1 - 1e-2), 1 - 1e-2) * n_levels
            - shift
        ).to(torch.int8)
        q_step = alpha / n_levels
        q_weight = (code.float() + shift) * q_step
        if w_bits == 0:
            normalized_boundary = torch.minimum(
                (normalized + 1.0 / 3.0).abs(),
                (normalized - 1.0 / 3.0).abs(),
            )
        else:
            normalized_boundary = torch.minimum(
                normalized.abs(),
                torch.minimum((normalized + 0.5).abs(), (normalized - 0.5).abs()),
            )
        boundary = normalized_boundary * alpha
    elif w_bits in {0, 2, 3, 4}:
        qn = -1 if w_bits == 0 else -(2 ** (w_bits - 1))
        qp = 1 if w_bits == 0 else 2 ** (w_bits - 1) - 1
        code = torch.round(normalized).clamp(qn, qp).to(torch.int8)
        q_step = alpha
        q_weight = code.float() * alpha
        nearest = (torch.round(normalized - 0.5) + 0.5).clamp(
            qn + 0.5, qp - 0.5
        )
        boundary = (normalized - nearest).abs() * alpha
    else:
        raise ValueError(f"Unsupported w_bits={w_bits}")
    return code, q_weight, q_step, boundary


def _empty_raw():
    raw = {
        "represented_weights": 0.0,
        "sampled_weights": 0,
        "transitions": 0.0,
        "fixed_alpha_transitions": 0.0,
        "alpha_induced_code_disagreements": 0.0,
        "alpha_delta_sq": 0.0,
        "abs_dw_all": 0.0,
        "dw_sq_all": 0.0,
        "abs_dq_all": 0.0,
        "dq_sq_all": 0.0,
        "abs_dw_transition": 0.0,
        "abs_dq_transition": 0.0,
        "abs_code_step_transition": 0.0,
        "prior_boundary_transition": 0.0,
        "prior_boundary_over_qstep_transition": 0.0,
        "dq_over_dw_transition": 0.0,
        "dw_over_qstep_transition": 0.0,
        "adjacent_transitions": 0.0,
        "direction_history_comparisons": 0.0,
        "reversal_events": 0.0,
        "exact_flipback_events": 0.0,
        "immediate_reversal_events": 0.0,
        "steps_since_previous_transition": 0.0,
        "history_weights_with_transition": 0.0,
        "history_weights_with_reversal": 0.0,
        "history_transition_events": 0.0,
        "history_direction_comparisons": 0.0,
        "history_reversal_events": 0.0,
        "history_exact_flipback_events": 0.0,
        "oscillation_ema_sum": 0.0,
        "oscillating_weights": 0.0,
    }
    for threshold in SMALL_UPDATE_THRESHOLDS:
        raw[f"dw_lt_{_suffix(threshold)}_qstep_transition"] = 0.0
    return raw


def _new_transition_history(numel: int) -> _LayerTransitionHistory:
    return _LayerTransitionHistory(
        last_direction=torch.zeros(numel, dtype=torch.int8),
        last_origin_code=torch.zeros(numel, dtype=torch.int8),
        last_change_step=torch.full((numel,), -1, dtype=torch.int64),
        transition_count=torch.zeros(numel, dtype=torch.int32),
        reversal_count=torch.zeros(numel, dtype=torch.int32),
        exact_flipback_count=torch.zeros(numel, dtype=torch.int32),
        oscillation_ema=torch.zeros(numel, dtype=torch.float32),
    )


def _compare_layer(
    before: _SampledLayer,
    now: _SampledLayer,
    history: _LayerTransitionHistory,
    *,
    step: int,
    oscillation_ema_decay: float,
    oscillation_threshold: float,
):
    raw = _empty_raw()
    expansion = now.represented_numel / max(1, now.weight.numel())
    dw = (now.weight - before.weight).abs()
    dq = (now.quantized_weight - before.quantized_weight).abs()
    signed_code_delta = now.code.to(torch.int16) - before.code.to(torch.int16)
    code_delta = signed_code_delta.abs()
    # Binary codes are {-1, +1}; their integer difference is two although they
    # are adjacent members of the binary codebook.
    code_step_delta = code_delta.to(torch.float32)
    if before.w_bits == 1:
        code_step_delta = code_step_delta / 2.0
    fixed_code, _, _, _ = _sampled_quantizer_state(
        now.weight, before.alpha, before.w_bits, before.weight_quantizer
    )
    fixed_code_delta = (
        fixed_code.to(torch.int16) - before.code.to(torch.int16)
    ).abs()
    changed = code_delta != 0
    changed_count = int(torch.count_nonzero(changed).item())
    represented_transitions = changed_count * expansion

    direction = torch.sign(signed_code_delta).to(torch.int8)
    has_direction_history = history.transition_count > 0
    comparable = changed & has_direction_history
    reversal = comparable & (direction != history.last_direction)
    exact_flipback = reversal & (now.code == history.last_origin_code)
    immediate_reversal = reversal & (history.last_change_step == step - 1)
    comparable_count = int(torch.count_nonzero(comparable).item())
    reversal_count = int(torch.count_nonzero(reversal).item())

    raw["represented_weights"] = float(now.represented_numel)
    raw["sampled_weights"] = now.weight.numel()
    raw["transitions"] = represented_transitions
    raw["fixed_alpha_transitions"] = (
        int(torch.count_nonzero(fixed_code_delta).item()) * expansion
    )
    raw["alpha_induced_code_disagreements"] = (
        int(torch.count_nonzero(now.code != fixed_code).item()) * expansion
    )
    raw["alpha_delta_sq"] = (
        float(torch.sum((now.alpha - before.alpha).square()).item()) * expansion
    )
    raw["adjacent_transitions"] = (
        int(torch.count_nonzero(changed & (code_step_delta == 1)).item()) * expansion
    )
    raw["direction_history_comparisons"] = comparable_count * expansion
    raw["reversal_events"] = reversal_count * expansion
    raw["exact_flipback_events"] = (
        int(torch.count_nonzero(exact_flipback).item()) * expansion
    )
    raw["immediate_reversal_events"] = (
        int(torch.count_nonzero(immediate_reversal).item()) * expansion
    )
    if comparable_count:
        raw["steps_since_previous_transition"] = (
            float((step - history.last_change_step[comparable]).sum().item())
            * expansion
        )
    raw["abs_dw_all"] = float(dw.sum().item()) * expansion
    raw["dw_sq_all"] = float(torch.sum(dw.square()).item()) * expansion
    raw["abs_dq_all"] = float(dq.sum().item()) * expansion
    raw["dq_sq_all"] = float(torch.sum(dq.square()).item()) * expansion
    # Paper-style frequency: every retained optimizer step contributes either a
    # direction-reversal event (1) or no event (0) to each weight's EMA.
    history.oscillation_ema.mul_(oscillation_ema_decay).add_(
        reversal.to(torch.float32), alpha=1.0 - oscillation_ema_decay
    )
    history.transition_count[changed] += 1
    history.reversal_count[reversal] += 1
    history.exact_flipback_count[exact_flipback] += 1
    history.last_origin_code[changed] = before.code[changed]
    history.last_direction[changed] = direction[changed]
    history.last_change_step[changed] = step

    history_comparisons = torch.clamp(history.transition_count - 1, min=0)
    raw["history_weights_with_transition"] = (
        int(torch.count_nonzero(history.transition_count).item()) * expansion
    )
    raw["history_weights_with_reversal"] = (
        int(torch.count_nonzero(history.reversal_count).item()) * expansion
    )
    raw["history_transition_events"] = (
        float(history.transition_count.sum().item()) * expansion
    )
    raw["history_direction_comparisons"] = (
        float(history_comparisons.sum().item()) * expansion
    )
    raw["history_reversal_events"] = (
        float(history.reversal_count.sum().item()) * expansion
    )
    raw["history_exact_flipback_events"] = (
        float(history.exact_flipback_count.sum().item()) * expansion
    )
    raw["oscillation_ema_sum"] = (
        float(history.oscillation_ema.sum().item()) * expansion
    )
    raw["oscillating_weights"] = (
        int(torch.count_nonzero(history.oscillation_ema > oscillation_threshold).item())
        * expansion
    )

    values = {"dq_over_dw": torch.empty(0), "dw_over_qstep": torch.empty(0)}
    if changed_count == 0:
        return raw, values

    dw_changed = dw[changed]
    dq_changed = dq[changed]
    q_step = before.quantization_step[changed]
    dq_over_dw = dq_changed / (dw_changed + 1e-12)
    dw_over_qstep = dw_changed / (q_step + 1e-12)
    raw["abs_dw_transition"] = float(dw_changed.sum().item()) * expansion
    raw["abs_dq_transition"] = float(dq_changed.sum().item()) * expansion
    raw["abs_code_step_transition"] = (
        float(code_step_delta[changed].sum().item()) * expansion
    )
    raw["prior_boundary_transition"] = (
        float(before.boundary_distance[changed].sum().item()) * expansion
    )
    raw["prior_boundary_over_qstep_transition"] = float(
        (before.boundary_distance[changed] / (q_step + 1e-12)).sum().item()
    ) * expansion
    raw["dq_over_dw_transition"] = float(dq_over_dw.sum().item()) * expansion
    raw["dw_over_qstep_transition"] = float(dw_over_qstep.sum().item()) * expansion
    for threshold in SMALL_UPDATE_THRESHOLDS:
        raw[f"dw_lt_{_suffix(threshold)}_qstep_transition"] = (
            int(torch.count_nonzero(dw_over_qstep < threshold).item()) * expansion
        )
    values = {
        "dq_over_dw": dq_over_dw.to(torch.float64),
        "dw_over_qstep": dw_over_qstep.to(torch.float64),
    }
    return raw, values


def _add_raw(total, layer):
    for key in total:
        total[key] += layer[key]


def _finalize(raw):
    represented = max(1.0, raw["represented_weights"])
    transitions = max(1.0, raw["transitions"])
    comparisons = max(1.0, raw["direction_history_comparisons"])
    history_comparisons = max(1.0, raw["history_direction_comparisons"])
    metrics = {
        "represented_weights": int(raw["represented_weights"]),
        "sampled_weights": int(raw["sampled_weights"]),
        "estimated_transition_count": raw["transitions"],
        "transition_rate": raw["transitions"] / represented,
        "fixed_alpha_transition_rate": raw["fixed_alpha_transitions"]
        / represented,
        "alpha_induced_code_disagreement_rate": raw[
            "alpha_induced_code_disagreements"
        ]
        / represented,
        "alpha_delta_rms": math.sqrt(raw["alpha_delta_sq"] / represented),
        "mean_abs_dw_all": raw["abs_dw_all"] / represented,
        "rms_dw_all": math.sqrt(raw["dw_sq_all"] / represented),
        "mean_abs_dq_all": raw["abs_dq_all"] / represented,
        "rms_dq_all": math.sqrt(raw["dq_sq_all"] / represented),
        "q_to_w_rms_ratio": math.sqrt(raw["dq_sq_all"])
        / (math.sqrt(raw["dw_sq_all"]) + 1e-12),
        "transition_mean_abs_dw": raw["abs_dw_transition"] / transitions,
        "transition_mean_abs_dq": raw["abs_dq_transition"] / transitions,
        "transition_mean_abs_code_step": raw["abs_code_step_transition"]
        / transitions,
        "transition_mean_prior_boundary_distance": raw[
            "prior_boundary_transition"
        ]
        / transitions,
        "transition_mean_prior_boundary_over_qstep": raw[
            "prior_boundary_over_qstep_transition"
        ]
        / transitions,
        "transition_mean_dq_over_dw": raw["dq_over_dw_transition"] / transitions,
        "transition_mean_dw_over_qstep": raw["dw_over_qstep_transition"]
        / transitions,
        "adjacent_transition_fraction": raw["adjacent_transitions"] / transitions,
        "estimated_direction_history_comparison_count": raw[
            "direction_history_comparisons"
        ],
        "direction_history_coverage": raw["direction_history_comparisons"]
        / transitions,
        "estimated_reversal_event_count": raw["reversal_events"],
        "reversal_rate_all_weights": raw["reversal_events"] / represented,
        "reversal_fraction_of_transitions": raw["reversal_events"] / transitions,
        "reversal_fraction_given_direction_history": raw["reversal_events"]
        / comparisons,
        "exact_flipback_fraction_given_direction_history": raw[
            "exact_flipback_events"
        ]
        / comparisons,
        "immediate_reversal_fraction_given_direction_history": raw[
            "immediate_reversal_events"
        ]
        / comparisons,
        "mean_steps_since_previous_transition": raw[
            "steps_since_previous_transition"
        ]
        / comparisons,
        "cumulative_fraction_weights_ever_transitioned": raw[
            "history_weights_with_transition"
        ]
        / represented,
        "cumulative_fraction_weights_ever_reversed": raw[
            "history_weights_with_reversal"
        ]
        / represented,
        "cumulative_estimated_transition_count": raw["history_transition_events"],
        "cumulative_estimated_direction_comparison_count": raw[
            "history_direction_comparisons"
        ],
        "cumulative_estimated_reversal_count": raw["history_reversal_events"],
        "cumulative_reversal_fraction_given_direction_history": raw[
            "history_reversal_events"
        ]
        / history_comparisons,
        "cumulative_exact_flipback_fraction_given_direction_history": raw[
            "history_exact_flipback_events"
        ]
        / history_comparisons,
        "mean_oscillation_ema": raw["oscillation_ema_sum"] / represented,
        "oscillating_weight_fraction_ema": raw["oscillating_weights"]
        / represented,
    }
    for threshold in SMALL_UPDATE_THRESHOLDS:
        metrics[f"transition_fraction_dw_lt_{_suffix(threshold)}_qstep"] = (
            raw[f"dw_lt_{_suffix(threshold)}_qstep_transition"] / transitions
        )
    return metrics


def _weighted_median(values: torch.Tensor, weights: torch.Tensor) -> float:
    order = torch.argsort(values)
    sorted_values = values[order]
    cumulative = torch.cumsum(weights[order], dim=0)
    index = torch.searchsorted(cumulative, cumulative[-1] * 0.5)
    return float(sorted_values[min(int(index), sorted_values.numel() - 1)].item())


def _suffix(value: float) -> str:
    return f"{value:g}".replace(".", "p")
