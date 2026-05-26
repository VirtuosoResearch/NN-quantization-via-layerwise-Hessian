from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

import torch

from algorithms.adapters import iter_quantized_weight_handles


ModelMeasurement = Callable[[torch.nn.Module], float | Mapping[str, float]]


MODEL_MEASUREMENTS: dict[str, ModelMeasurement] = {
    "grad_norm": lambda model: gradient_l2_norm(model),
    "q_weight_l2_distance": lambda model: quantized_weight_l2_distance_measurements(model),
}
DEFAULT_MODEL_MEASUREMENTS = tuple(MODEL_MEASUREMENTS)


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


@dataclass(frozen=True)
class TrainingMeasurements:
    model: torch.nn.Module
    interval: int
    names: tuple[str, ...] = DEFAULT_MODEL_MEASUREMENTS
    prefix: str = "measurements"

    @classmethod
    def from_config(
        cls, model: torch.nn.Module, cfg, process_enabled: bool = True
    ) -> "TrainingMeasurements":
        if not process_enabled or not getattr(cfg, "measure_training", False):
            return DisabledTrainingMeasurements()

        interval = getattr(cfg, "measurement_interval", None)
        if interval is None:
            interval = getattr(cfg, "log_interval", 0)
        return cls(model=model, interval=interval)

    def step(self, iteration: int) -> dict[str, float]:
        if self.interval <= 0 or iteration % self.interval != 0:
            return {}

        return {
            f"{self.prefix}/{name}": value
            for name, value in measure_model(self.model, self.names).items()
        }

    @staticmethod
    def format_log(measurements: Mapping[str, float]) -> str:
        if not measurements:
            return ""

        values = " ".join(
            f"{name.rsplit('/', maxsplit=1)[-1]}={value:.2e}"
            for name, value in measurements.items()
            if "/q_weight_l2_distance_by_layer/" not in name
        )
        if not values:
            return ""
        return f" {values}"


class DisabledTrainingMeasurements(TrainingMeasurements):
    def __init__(self):
        pass

    def step(self, iteration: int) -> dict[str, float]:
        return {}
