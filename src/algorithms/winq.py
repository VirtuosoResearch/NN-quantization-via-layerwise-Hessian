from __future__ import annotations

from typing import Dict, Optional, Sequence

import torch

from .adapters import iter_quantized_weight_handles


class WinQReinitializer:
    """Periodic interpolation W <- alpha * W + (1 - alpha) * Q(W)."""

    def __init__(
        self,
        model: torch.nn.Module,
        every: int,
        alpha: float,
        module_order: Optional[Sequence[str]] = None,
    ):
        if every <= 0:
            raise ValueError("winq_reinit_steps must be positive")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("winq_reinit_alpha must be in [0, 1]")

        self.handles = _ordered_handles(
            tuple(iter_quantized_weight_handles(model)),
            module_order,
        )
        self.every = int(every)
        self.alpha = float(alpha)
        self.step_count = 0
        self.stats: Dict[str, float] = {
            "winq/reinitialized_linears": 0.0,
            "winq/avg_reinit_error_norm": 0.0,
        }

    def state_dict(self) -> Dict[str, object]:
        return {
            "step_count": self.step_count,
            "stats": self.stats,
        }

    def load_state_dict(self, state: Dict[str, object]) -> None:
        self.step_count = int(state.get("step_count", 0))
        self.stats = dict(state.get("stats", self.stats))

    @torch.no_grad()
    def interpolate(self) -> Dict[str, float]:
        """Interpolate all latent weights towards their quantized values once."""
        error_norm_sum = 0.0
        for handle in self.handles:
            q_weight = handle.quantized_weight()
            error_norm_sum += float((handle.weight - q_weight).norm().item())
            handle.weight.mul_(self.alpha).add_(q_weight, alpha=1.0 - self.alpha)
            handle.reset_noise()

        self.stats = {
            "winq/reinitialized_linears": float(len(self.handles)),
            "winq/avg_reinit_error_norm": error_norm_sum / max(1, len(self.handles)),
        }
        return self.stats

    @torch.no_grad()
    def step(self) -> Dict[str, float]:
        self.step_count += 1
        if self.step_count % self.every:
            self.stats = {
                "winq/reinitialized_linears": 0.0,
                "winq/avg_reinit_error_norm": 0.0,
            }
            return self.stats

        return self.interpolate()


def _ordered_handles(handles, module_order: Optional[Sequence[str]]):
    if not module_order:
        return handles

    rank = {name: idx for idx, name in enumerate(module_order)}
    return tuple(
        sorted(handles, key=lambda handle: (rank.get(handle.name, len(rank)), handle.name))
    )
