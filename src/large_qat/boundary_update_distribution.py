from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch

from algorithms.adapters import iter_quantized_weight_handles

from .jump_tracking import _sample_indices, _sampled_quantizer_state
from .quantization_scheme import expected_weight_quantizer


DEFAULT_BOUNDARY_DISTANCE_EDGES = "0,0.05,0.1,0.2,0.4,0.8,inf"


def parse_boundary_distance_edges(value: str) -> tuple[float, ...]:
    """Parse left-closed boundary-distance bins in normalized-weight units."""

    pieces = [piece.strip().lower() for piece in value.split(",")]
    if any(not piece for piece in pieces):
        raise ValueError("boundary distance bin edges must be comma separated")
    edges = tuple(
        math.inf if piece in {"inf", "+inf", "infinity"} else float(piece)
        for piece in pieces
    )
    if len(edges) < 2:
        raise ValueError("at least two boundary distance bin edges are required")
    if edges[0] != 0.0:
        raise ValueError("the first boundary distance bin edge must be zero")
    if not math.isinf(edges[-1]) or edges[-1] < 0.0:
        raise ValueError("the last boundary distance bin edge must be +inf")
    if any(not math.isfinite(edge) for edge in edges[:-1]):
        raise ValueError("only the final boundary distance bin edge may be infinite")
    if any(right <= left for left, right in zip(edges[:-1], edges[1:])):
        raise ValueError("boundary distance bin edges must be strictly increasing")
    return edges


@dataclass
class _BoundarySnapshot:
    represented_numel: int
    weight: torch.Tensor
    alpha: torch.Tensor
    code: torch.Tensor
    qstep: torch.Tensor
    normalized_boundary_distance: torch.Tensor


def _empty_bin_raw() -> dict[str, float]:
    return {
        "represented_coordinate_count": 0.0,
        "sampled_coordinate_count": 0.0,
        "sum_normalized_boundary_distance": 0.0,
        "sum_delta_w": 0.0,
        "sum_abs_delta_w": 0.0,
        "sum_squared_delta_w": 0.0,
        "sum_delta_w_over_qstep": 0.0,
        "sum_abs_delta_w_over_qstep": 0.0,
        "sum_squared_delta_w_over_qstep": 0.0,
        "represented_crossing_count": 0.0,
    }


def _add_bin_raw(target: dict[str, float], source: dict[str, float]) -> None:
    for key, value in source.items():
        target[key] += value


def _bin_label(lower: float, upper: float) -> str:
    upper_text = "inf" if math.isinf(upper) else f"{upper:g}"
    return f"[{lower:g},{upper_text})"


def _finalize_bins(
    raw_bins: list[dict[str, float]], edges: tuple[float, ...]
) -> list[dict[str, float | str | None]]:
    total_coordinates = sum(
        row["represented_coordinate_count"] for row in raw_bins
    )
    total_update_energy = sum(row["sum_squared_delta_w"] for row in raw_bins)
    rows = []
    for index, raw in enumerate(raw_bins):
        represented = raw["represented_coordinate_count"]
        rows.append(
            {
                "bin_index": index,
                "bin": _bin_label(edges[index], edges[index + 1]),
                "distance_lower": edges[index],
                "distance_upper": (
                    None if math.isinf(edges[index + 1]) else edges[index + 1]
                ),
                **raw,
                "coordinate_fraction": (
                    represented / total_coordinates if total_coordinates else 0.0
                ),
                "mean_normalized_boundary_distance": (
                    raw["sum_normalized_boundary_distance"] / represented
                    if represented
                    else None
                ),
                "mean_delta_w": (
                    raw["sum_delta_w"] / represented if represented else None
                ),
                "mean_abs_delta_w": (
                    raw["sum_abs_delta_w"] / represented if represented else None
                ),
                "rms_delta_w": (
                    math.sqrt(raw["sum_squared_delta_w"] / represented)
                    if represented
                    else None
                ),
                "mean_delta_w_over_qstep": (
                    raw["sum_delta_w_over_qstep"] / represented
                    if represented
                    else None
                ),
                "mean_abs_delta_w_over_qstep": (
                    raw["sum_abs_delta_w_over_qstep"] / represented
                    if represented
                    else None
                ),
                "rms_delta_w_over_qstep": (
                    math.sqrt(
                        raw["sum_squared_delta_w_over_qstep"] / represented
                    )
                    if represented
                    else None
                ),
                "update_energy_fraction": (
                    raw["sum_squared_delta_w"] / total_update_energy
                    if total_update_energy
                    else 0.0
                ),
                "boundary_crossing_rate": (
                    raw["represented_crossing_count"] / represented
                    if represented
                    else None
                ),
            }
        )
    return rows


def _compare_snapshot(
    before: _BoundarySnapshot,
    after: _BoundarySnapshot,
    edges: tuple[float, ...],
) -> list[dict[str, float]]:
    if before.weight.shape != after.weight.shape:
        raise ValueError("boundary snapshots have different sampled shapes")
    expansion = before.represented_numel / max(1, before.weight.numel())
    delta_w = after.weight - before.weight
    delta_over_qstep = delta_w / before.qstep.clamp_min(1e-12)
    crossing = after.code != before.code
    raw_bins = [_empty_bin_raw() for _ in range(len(edges) - 1)]
    distance = before.normalized_boundary_distance
    for index, (lower, upper) in enumerate(zip(edges[:-1], edges[1:])):
        selected = distance >= lower
        if not math.isinf(upper):
            selected = selected & (distance < upper)
        count = int(torch.count_nonzero(selected).item())
        if count == 0:
            continue
        selected_delta = delta_w[selected]
        selected_scaled = delta_over_qstep[selected]
        raw = raw_bins[index]
        raw["represented_coordinate_count"] = count * expansion
        raw["sampled_coordinate_count"] = float(count)
        raw["sum_normalized_boundary_distance"] = (
            float(distance[selected].sum(dtype=torch.float64).item()) * expansion
        )
        raw["sum_delta_w"] = (
            float(selected_delta.sum(dtype=torch.float64).item()) * expansion
        )
        raw["sum_abs_delta_w"] = (
            float(selected_delta.abs().sum(dtype=torch.float64).item()) * expansion
        )
        raw["sum_squared_delta_w"] = (
            float(selected_delta.square().sum(dtype=torch.float64).item()) * expansion
        )
        raw["sum_delta_w_over_qstep"] = (
            float(selected_scaled.sum(dtype=torch.float64).item()) * expansion
        )
        raw["sum_abs_delta_w_over_qstep"] = (
            float(selected_scaled.abs().sum(dtype=torch.float64).item()) * expansion
        )
        raw["sum_squared_delta_w_over_qstep"] = (
            float(selected_scaled.square().sum(dtype=torch.float64).item())
            * expansion
        )
        raw["represented_crossing_count"] = (
            int(torch.count_nonzero(crossing[selected]).item()) * expansion
        )
    return raw_bins


class BoundaryUpdateDistributionTracker:
    """Bin real latent-weight updates by pre-update boundary distance.

    For a sampled coordinate, the binning variable is exactly

        d = min_j |W / alpha - m_j|,

    where ``m_j`` are the finite decision boundaries of the configured hard
    quantizer. The snapshot retained at step ``t`` supplies the distance and
    qstep; the next snapshot supplies the real optimizer update ``W[t+1]-W[t]``.
    """

    prefix = "boundary_update"

    def __init__(
        self,
        model: torch.nn.Module,
        samples_per_layer: int,
        include_regex: Optional[str],
        log_by_layer: bool,
        output_file: str,
        distance_edges: str = DEFAULT_BOUNDARY_DISTANCE_EDGES,
    ) -> None:
        self.model = model
        self.samples_per_layer = int(samples_per_layer)
        self.include = re.compile(include_regex) if include_regex else None
        self.log_by_layer = bool(log_by_layer)
        self.output_file = Path(output_file)
        self.edges = parse_boundary_distance_edges(distance_edges)
        self.previous: Optional[dict[str, _BoundarySnapshot]] = None
        self.previous_step: Optional[int] = None

    @torch.no_grad()
    def capture(self, step: int) -> dict[str, float]:
        current = self._snapshot()
        if self.previous is None:
            self.previous = current
            self.previous_step = int(step)
            self._write(
                {
                    "format_version": 1,
                    "step": int(step),
                    "baseline": True,
                    "distance_definition": "d=min_j|W/alpha-m_j|",
                    "distance_unit": "normalized latent-weight coordinate W/alpha",
                    "update_definition": "DeltaW=W_after_optimizer_step-W_before_optimizer_step",
                    "distance_edges": list(self.edges[:-1]) + ["inf"],
                    "sampled_coordinates": sum(
                        snapshot.weight.numel() for snapshot in current.values()
                    ),
                    "represented_coordinates": sum(
                        snapshot.represented_numel for snapshot in current.values()
                    ),
                }
            )
            return {}

        global_raw = [_empty_bin_raw() for _ in range(len(self.edges) - 1)]
        layers = {}
        for name, after in current.items():
            before = self.previous.get(name)
            if before is None:
                continue
            layer_raw = _compare_snapshot(before, after, self.edges)
            for global_bin, layer_bin in zip(global_raw, layer_raw):
                _add_bin_raw(global_bin, layer_bin)
            if self.log_by_layer:
                layers[name] = _finalize_bins(layer_raw, self.edges)
        global_bins = _finalize_bins(global_raw, self.edges)
        record = {
            "format_version": 1,
            "step": int(step),
            "previous_step": self.previous_step,
            "steps_since_snapshot": (
                int(step) - self.previous_step
                if self.previous_step is not None
                else None
            ),
            "baseline": False,
            "distance_definition": "d=min_j|W/alpha-m_j|",
            "distance_unit": "normalized latent-weight coordinate W/alpha",
            "distance_edges": list(self.edges[:-1]) + ["inf"],
            "global_bins": global_bins,
        }
        if self.log_by_layer:
            record["layers"] = layers
        self._write(record)
        self.previous = current
        self.previous_step = int(step)

        stats: dict[str, float] = {}
        for row in global_bins:
            index = int(row["bin_index"])
            value = row["mean_abs_delta_w_over_qstep"]
            if value is not None:
                stats[f"{self.prefix}/bin_{index}_mean_abs_dw_over_qstep"] = float(
                    value
                )
        return stats

    def _snapshot(self) -> dict[str, _BoundarySnapshot]:
        snapshots = {}
        for handle in iter_quantized_weight_handles(self.model):
            if self.include and self.include.search(handle.name) is None:
                continue
            module = handle.module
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
            w_bits = int(module.w_bits)
            quantizer = str(
                getattr(module, "weight_quantizer", expected_weight_quantizer(w_bits))
            )
            code, _, qstep, boundary_distance = _sampled_quantizer_state(
                sampled_weight, alpha, w_bits, quantizer
            )
            snapshots[handle.name] = _BoundarySnapshot(
                represented_numel=weight.numel(),
                weight=sampled_weight.cpu(),
                alpha=alpha.cpu(),
                code=code.cpu(),
                qstep=qstep.cpu(),
                normalized_boundary_distance=(boundary_distance / alpha).cpu(),
            )
        if not snapshots:
            raise RuntimeError(
                "No quantized modules matched boundary_update_include_regex"
            )
        return snapshots

    def _write(self, record: dict) -> None:
        self.output_file.parent.mkdir(parents=True, exist_ok=True)
        with self.output_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
