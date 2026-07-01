from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

import torch

from algorithms.adapters import iter_quantized_weight_handles
from models.quantization.base_linear import OPTIMAL_GAUSSIAN_SCALES


ModelMeasurement = Callable[[torch.nn.Module], float | Mapping[str, float]]


MODEL_MEASUREMENTS: dict[str, ModelMeasurement] = {
    "grad_norm": lambda model: gradient_l2_norm(model),
    "q_weight_l2_distance": lambda model: quantized_weight_l2_distance_measurements(model),
    "weight_l2_norm": lambda model: weight_l2_norm_measurements(model),
    "weight_std": lambda model: weight_std_measurements(model),
    "weight_kurtosis": lambda model: weight_kurtosis_measurements(model),
}
DEFAULT_MODEL_MEASUREMENTS = ("grad_norm", "q_weight_l2_distance")
WEIGHT_DISTRIBUTION_MEASUREMENTS = ("weight_l2_norm", "weight_std", "weight_kurtosis")


def measure_model(
    model: torch.nn.Module,
    names: tuple[str, ...] = DEFAULT_MODEL_MEASUREMENTS,
) -> dict[str, float]:
    """Measure the current in-memory model state.

    Keeping this API model-only makes it usable from training and from later
    checkpoint tooling after the caller reconstructs and loads a model.
    """

    unknown_names = set(names) - MODEL_MEASUREMENTS.keys()
    if unknown_names:
        raise ValueError(f"Unknown model measurements: {sorted(unknown_names)}")

    measurements = {}
    for name in names:
        value = MODEL_MEASUREMENTS[name](model)
        if isinstance(value, Mapping):
            measurements.update(value)
        else:
            measurements[name] = value
    return measurements


@torch.no_grad()
def gradient_l2_norm(model: torch.nn.Module) -> float:
    norm_squares = [
        torch.linalg.vector_norm(parameter.grad.detach().float()).square()
        for parameter in model.parameters()
        if parameter.grad is not None
    ]
    return _global_l2_norm(norm_squares)


@torch.no_grad()
def quantized_weight_l2_distance(model: torch.nn.Module) -> float:
    norm_squares = [
        norm_square
        for _, norm_square in _quantized_weight_l2_distance_norm_squares(model)
    ]
    return _global_l2_norm(norm_squares)


@torch.no_grad()
def quantized_weight_l2_distances_by_layer(model: torch.nn.Module) -> dict[str, float]:
    return {
        _layer_measurement_name(layer_name, layer_idx): norm_square.sqrt().item()
        for layer_idx, (layer_name, norm_square) in enumerate(
            _quantized_weight_l2_distance_norm_squares(model)
        )
    }


@torch.no_grad()
def quantized_weight_l2_distance_measurements(
    model: torch.nn.Module,
) -> dict[str, float]:
    norm_squares_by_layer = list(_quantized_weight_l2_distance_norm_squares(model))
    measurements = {
        "q_weight_l2_distance": _global_l2_norm(
            [norm_square for _, norm_square in norm_squares_by_layer]
        )
    }
    measurements.update(
        {
            (
                "q_weight_l2_distance_by_layer/"
                f"{_layer_measurement_name(layer_name, layer_idx)}"
            ): norm_square.sqrt().item()
            for layer_idx, (layer_name, norm_square) in enumerate(norm_squares_by_layer)
        }
    )
    return measurements


def _quantized_weight_l2_distance_norm_squares(
    model: torch.nn.Module,
) -> list[tuple[str, torch.Tensor]]:
    norm_squares = []
    for handle in iter_quantized_weight_handles(model):
        diff = (
            handle.quantized_weight().detach().float()
            - handle.weight.detach().float()
        )
        norm_squares.append((handle.name, torch.linalg.vector_norm(diff).square()))
    return norm_squares


def _layer_measurement_name(layer_name: str, layer_idx: int) -> str:
    if layer_name:
        return layer_name
    return f"layer_{layer_idx}"


def _global_l2_norm(norm_squares: list[torch.Tensor]) -> float:
    if not norm_squares:
        return 0.0

    total = torch.stack([norm_square.cpu() for norm_square in norm_squares]).sum()
    return total.sqrt().item()


def _iter_quantized_weight_tensors(
    model: torch.nn.Module,
) -> list[tuple[str, torch.Tensor]]:
    return [
        (handle.name, handle.weight.detach().float())
        for handle in iter_quantized_weight_handles(model)
    ]


@torch.no_grad()
def weight_l2_norm_measurements(model: torch.nn.Module) -> dict[str, float]:
    weights_by_layer = _iter_quantized_weight_tensors(model)
    norm_squares = [
        torch.linalg.vector_norm(weight).square()
        for _, weight in weights_by_layer
    ]
    measurements = {"weight_l2_norm": _global_l2_norm(norm_squares)}
    measurements.update(
        {
            f"weight_l2_norm_by_layer/{_layer_measurement_name(name, idx)}": norm.sqrt().item()
            for idx, ((name, _), norm) in enumerate(
                zip(weights_by_layer, norm_squares)
            )
        }
    )
    return measurements


@torch.no_grad()
def weight_std_measurements(model: torch.nn.Module) -> dict[str, float]:
    weights_by_layer = _iter_quantized_weight_tensors(model)
    if not weights_by_layer:
        return {"weight_std": 0.0}

    layer_stds = [weight.std(unbiased=False).item() for _, weight in weights_by_layer]
    global_std = torch.cat(
        [weight.reshape(-1) for _, weight in weights_by_layer]
    ).std(unbiased=False).item()
    measurements = {"weight_std": global_std}
    measurements.update(
        {
            f"weight_std_by_layer/{_layer_measurement_name(name, idx)}": layer_std
            for idx, ((name, _), layer_std) in enumerate(
                zip(weights_by_layer, layer_stds)
            )
        }
    )
    return measurements


@torch.no_grad()
def _excess_kurtosis(values: torch.Tensor) -> float:
    centered = values - values.mean()
    variance = centered.square().mean()
    if variance.item() <= 0.0:
        return 0.0
    fourth_moment = centered.pow(4).mean()
    return (fourth_moment / variance.square() - 3.0).item()


@torch.no_grad()
def weight_kurtosis_measurements(model: torch.nn.Module) -> dict[str, float]:
    weights_by_layer = _iter_quantized_weight_tensors(model)
    if not weights_by_layer:
        return {"weight_kurtosis": 0.0}

    layer_kurtoses = [
        _excess_kurtosis(weight.reshape(-1)) for _, weight in weights_by_layer
    ]
    global_kurtosis = _excess_kurtosis(
        torch.cat([weight.reshape(-1) for _, weight in weights_by_layer])
    )
    measurements = {"weight_kurtosis": global_kurtosis}
    measurements.update(
        {
            f"weight_kurtosis_by_layer/{_layer_measurement_name(name, idx)}": layer_kurt
            for idx, ((name, _), layer_kurt) in enumerate(
                zip(weights_by_layer, layer_kurtoses)
            )
        }
    )
    return measurements


@dataclass(frozen=True)
class QuantizedWeightSnapshot:
    name: str
    weight: torch.Tensor
    quantized_weight: torch.Tensor
    code: torch.Tensor


@dataclass
class TrainingMeasurements:
    model: torch.nn.Module
    interval: int
    names: tuple[str, ...] = DEFAULT_MODEL_MEASUREMENTS
    prefix: str = "measurements"
    measure_code_transitions: bool = False

    @classmethod
    def from_config(
        cls, model: torch.nn.Module, cfg, process_enabled: bool = True
    ) -> "TrainingMeasurements":
        if not process_enabled or not getattr(cfg, "measure_training", False):
            return DisabledTrainingMeasurements()

        interval = getattr(cfg, "measurement_interval", None)
        if interval is None:
            interval = getattr(cfg, "log_interval", 0)
        if getattr(cfg, "measure_code_transitions", False):
            return CodeTransitionTrainingMeasurements(model=model, interval=interval)

        names = DEFAULT_MODEL_MEASUREMENTS
        if getattr(cfg, "measure_weight_stats", False):
            names = names + WEIGHT_DISTRIBUTION_MEASUREMENTS
        return cls(
            model=model,
            interval=interval,
            names=names,
        )

    def step(self, iteration: int) -> dict[str, float]:
        if self.interval <= 0:
            return {}

        transition_measurements = self._measure_code_transition_step()
        if iteration % self.interval != 0:
            return {}

        measurements = {
            f"{self.prefix}/{name}": value
            for name, value in measure_model(self.model, self.names).items()
        }
        measurements.update(
            {
                f"{self.prefix}/{name}": value
                for name, value in transition_measurements.items()
            }
        )
        return measurements

    def _measure_code_transition_step(self) -> dict[str, float]:
        return {}

    @staticmethod
    def format_log(measurements: Mapping[str, float]) -> str:
        if not measurements:
            return ""

        skip_suffixes = (
            "/q_weight_l2_distance_by_layer/",
            "/weight_l2_norm_by_layer/",
            "/weight_std_by_layer/",
            "/weight_kurtosis_by_layer/",
        )
        values = " ".join(
            f"{name.rsplit('/', maxsplit=1)[-1]}={value:.2e}"
            for name, value in measurements.items()
            if not any(suffix in name for suffix in skip_suffixes)
        )
        if not values:
            return ""
        return f" {values}"


class CodeTransitionTrainingMeasurements(TrainingMeasurements):
    def __init__(
        self,
        model: torch.nn.Module,
        interval: int,
        names: tuple[str, ...] = DEFAULT_MODEL_MEASUREMENTS,
        prefix: str = "measurements",
    ):
        super().__init__(
            model=model,
            interval=interval,
            names=names,
            prefix=prefix,
            measure_code_transitions=True,
        )
        self._previous_snapshots = _snapshot_quantized_weights(model)

    def _measure_code_transition_step(self) -> dict[str, float]:
        current_snapshots = _snapshot_quantized_weights(self.model)
        measurements = _code_transition_measurements(
            self._previous_snapshots, current_snapshots
        )
        self._previous_snapshots = current_snapshots
        return measurements


@torch.no_grad()
def _snapshot_quantized_weights(
    model: torch.nn.Module,
) -> list[QuantizedWeightSnapshot]:
    snapshots = []
    for handle in iter_quantized_weight_handles(model):
        weight = handle.weight.detach().float()
        quantized_weight = handle.quantized_weight().detach().float()
        snapshots.append(
            QuantizedWeightSnapshot(
                name=handle.name,
                weight=weight.cpu().clone(),
                quantized_weight=quantized_weight.cpu().clone(),
                code=_quantization_code(handle.module, weight, quantized_weight)
                .cpu()
                .clone(),
            )
        )
    return snapshots


def _code_transition_measurements(
    previous_snapshots: list[QuantizedWeightSnapshot],
    current_snapshots: list[QuantizedWeightSnapshot],
) -> dict[str, float]:
    if not previous_snapshots or not current_snapshots:
        return {}

    previous_by_name = {snapshot.name: snapshot for snapshot in previous_snapshots}
    changed_entries = 0
    total_entries = 0
    quantized_delta_norm_squares = []
    weight_delta_norm_squares = []

    for current in current_snapshots:
        previous = previous_by_name.get(current.name)
        if previous is None:
            continue

        current_code = current.code
        previous_code = previous.code
        if current_code.shape != previous_code.shape:
            continue

        changed_entries += torch.count_nonzero(current_code != previous_code).item()
        total_entries += current_code.numel()
        quantized_delta_norm_squares.append(
            torch.linalg.vector_norm(
                current.quantized_weight - previous.quantized_weight
            ).square()
        )
        weight_delta_norm_squares.append(
            torch.linalg.vector_norm(current.weight - previous.weight).square()
        )

    if total_entries == 0 or not weight_delta_norm_squares:
        return {}

    quantized_delta = _global_l2_norm(quantized_delta_norm_squares)
    weight_delta = _global_l2_norm(weight_delta_norm_squares)
    deur = quantized_delta / (weight_delta + 1e-12)
    return {
        "code_transition_rate": changed_entries / total_entries,
        "deployment_effective_update_ratio": deur,
        "intra_cell_waste_ratio": 1.0 - min(max(deur, 0.0), 1.0),
    }


def _quantization_code(
    module: torch.nn.Module,
    weight: torch.Tensor,
    quantized_weight: torch.Tensor,
) -> torch.Tensor:
    quantizer = getattr(module, "weight_quantizer", None)
    if quantizer is None:
        return quantized_weight

    if quantizer.__class__.__name__.lower().startswith(("hadamard", "halfhadamard")):
        return quantized_weight

    levels = getattr(quantizer, "levels", None)
    if levels is not None:
        std = torch.sqrt(torch.mean(weight**2, dim=-1, keepdim=True)) + 1e-8
        normalized = weight / std
        distances = torch.abs(normalized.unsqueeze(-1) - levels.to(weight.device))
        return torch.argmin(distances, dim=-1)

    bits = getattr(quantizer, "bits", None)
    n_levels = getattr(quantizer, "n_levels", None)
    if bits not in OPTIMAL_GAUSSIAN_SCALES or n_levels is None:
        return quantized_weight

    scale = (
        OPTIMAL_GAUSSIAN_SCALES[bits]
        * torch.sqrt(torch.mean(weight**2, dim=-1, keepdim=True))
        + 1e-8
    )
    centered = getattr(quantizer, "centered", True)
    if centered:
        step = 2 * scale / (n_levels - 1)
        clipped = torch.clamp(weight, -scale, scale)
        return torch.round(clipped / step + 0.5)

    step = 2 * scale / n_levels
    clipped = torch.clamp(weight, -scale * (n_levels - 2) / n_levels, scale)
    return torch.round(clipped / step)


class DisabledTrainingMeasurements(TrainingMeasurements):
    def __init__(self):
        pass

    def step(self, iteration: int) -> dict[str, float]:
        return {}
