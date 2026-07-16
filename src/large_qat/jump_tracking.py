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
    ) -> None:
        self.model = model
        self.samples_per_layer = samples_per_layer
        self.include = re.compile(include_regex) if include_regex else None
        self.log_by_layer = log_by_layer
        self.output_file = Path(output_file)
        self.previous: Optional[dict[str, _SampledLayer]] = None

    @torch.no_grad()
    def capture(self, step: int) -> dict[str, float]:
        current = self._snapshot()
        if self.previous is None:
            self.previous = current
            self._write(
                {
                    "step": step,
                    "baseline": True,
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
            raw, values = _compare_layer(before, now)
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

        record = {"step": step, **metrics}
        if self.log_by_layer:
            record["layers"] = layer_metrics
        self._write(record)
        self.previous = current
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
    }
    for threshold in SMALL_UPDATE_THRESHOLDS:
        raw[f"dw_lt_{_suffix(threshold)}_qstep_transition"] = 0.0
    return raw


def _compare_layer(before: _SampledLayer, now: _SampledLayer):
    raw = _empty_raw()
    expansion = now.represented_numel / max(1, now.weight.numel())
    dw = (now.weight - before.weight).abs()
    dq = (now.quantized_weight - before.quantized_weight).abs()
    code_delta = (now.code.to(torch.int16) - before.code.to(torch.int16)).abs()
    fixed_code, _, _, _ = _sampled_quantizer_state(
        now.weight, before.alpha, before.w_bits, before.weight_quantizer
    )
    fixed_code_delta = (
        fixed_code.to(torch.int16) - before.code.to(torch.int16)
    ).abs()
    changed = code_delta != 0
    changed_count = int(torch.count_nonzero(changed).item())
    represented_transitions = changed_count * expansion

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
    raw["abs_dw_all"] = float(dw.sum().item()) * expansion
    raw["dw_sq_all"] = float(torch.sum(dw.square()).item()) * expansion
    raw["abs_dq_all"] = float(dq.sum().item()) * expansion
    raw["dq_sq_all"] = float(torch.sum(dq.square()).item()) * expansion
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
        float(code_delta[changed].float().sum().item()) * expansion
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
