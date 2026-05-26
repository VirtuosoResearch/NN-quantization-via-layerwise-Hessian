from __future__ import annotations

from typing import Dict, Optional, Sequence

import torch
from torch import Tensor
from torch.optim import Optimizer
from torch.optim.optimizer import _get_value

from .adapters import QuantizedWeightHandle, iter_quantized_weight_handles


class CAGECorrection:
    """Post-step correction that pulls QAT weights toward Q(weight)."""

    def __init__(
        self,
        model: torch.nn.Module,
        optimizers: Sequence[Optimizer],
        lambda_base: float,
        total_steps: int,
        silence_ratio: float = 0.9,
        schedule: str = "linear_ramp",
    ):
        if not 0.0 <= silence_ratio < 1.0:
            raise ValueError("cage_silence_ratio must be in [0, 1)")
        if total_steps <= 0:
            raise ValueError("total_steps must be positive for CAGE")

        self.handles = tuple(iter_quantized_weight_handles(model))
        self.handles_by_id = {id(handle.weight): handle for handle in self.handles}
        self.optimizers = list(optimizers)
        self.lambda_base = float(lambda_base)
        self.total_steps = int(total_steps)
        self.silence_ratio = float(silence_ratio)
        self.schedule = schedule
        self.step_count = 0
        self.stats: Dict[str, float] = {
            "cage/lambda": 0.0,
            "cage/applied_params": 0.0,
            "cage/avg_error_norm": 0.0,
        }

    def state_dict(self) -> Dict[str, object]:
        return {
            "step_count": self.step_count,
            "stats": self.stats,
        }

    def load_state_dict(self, state: Dict[str, object]) -> None:
        self.step_count = int(state.get("step_count", 0))
        self.stats = dict(state.get("stats", self.stats))

    @staticmethod
    def _parameter_quantizer(parameter: Tensor) -> Optional[Tensor]:
        quantizer = getattr(parameter, "quantizer", None)
        if quantizer is None:
            return None
        return quantizer(parameter)

    def _quantized_parameter(
        self,
        parameter: Tensor,
        handle: Optional[QuantizedWeightHandle],
    ) -> Optional[Tensor]:
        if handle is not None:
            return handle.quantized_weight()
        return self._parameter_quantizer(parameter)

    def _scheduled_lambda(self) -> float:
        progress = self.step_count / self.total_steps
        if progress <= self.silence_ratio:
            return 0.0
        if self.schedule == "constant":
            return self.lambda_base
        if self.schedule != "linear_ramp":
            raise ValueError(f"Unknown CAGE schedule: {self.schedule}")

        ramp = (progress - self.silence_ratio) / max(1e-12, 1.0 - self.silence_ratio)
        return self.lambda_base * max(0.0, min(1.0, ramp))

    @torch.no_grad()
    def step(self) -> Dict[str, float]:
        self.step_count += 1
        lam = self._scheduled_lambda()
        error_norm_sum = 0.0
        applied_params = 0

        if lam:
            for optimizer in self.optimizers:
                for group in optimizer.param_groups:
                    lr = _get_value(group.get("lr", 0.0))
                    for parameter in group["params"]:
                        handle = self.handles_by_id.get(id(parameter))
                        q_parameter = self._quantized_parameter(parameter, handle)
                        if q_parameter is None:
                            continue
                        error = parameter - q_parameter
                        parameter.add_(error, alpha=-lr * lam)
                        error_norm_sum += float(error.norm().item())
                        applied_params += 1

        self.stats = {
            "cage/lambda": lam,
            "cage/applied_params": float(applied_params),
            "cage/avg_error_norm": error_norm_sum / max(1, applied_params),
        }
        return self.stats
