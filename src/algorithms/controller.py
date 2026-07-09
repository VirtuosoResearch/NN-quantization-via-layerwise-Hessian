from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
from torch.optim import Optimizer

from .adapters import configure_small_model_winq_noise
from .cage import CAGECorrection
from .winq import WinQReinitializer


@dataclass
class QATAlgorithmController:
    cage: Optional[CAGECorrection] = None
    winq: Optional[WinQReinitializer] = None

    def state_dict(self) -> Dict[str, Any]:
        return {
            "cage": None if self.cage is None else self.cage.state_dict(),
            "winq": None if self.winq is None else self.winq.state_dict(),
        }

    def load_state_dict(self, state: Optional[Dict[str, Any]]) -> None:
        if not state:
            return
        if self.cage is not None and state.get("cage") is not None:
            self.cage.load_state_dict(state["cage"])
        if self.winq is not None and state.get("winq") is not None:
            self.winq.load_state_dict(state["winq"])

    def step(self) -> Dict[str, float]:
        stats: Dict[str, float] = {}
        if self.cage is not None:
            stats.update(self.cage.step())
        if self.winq is not None:
            stats.update(self.winq.step())
        return stats


def make_qat_algorithm_controller(
    model: torch.nn.Module,
    optimizer: Optimizer,
    cfg: Any,
    total_steps: Optional[int] = None,
    configure_small_noise: bool = True,
) -> QATAlgorithmController:
    """Create shared post-step QAT algorithms for either training stack."""

    baseline = cfg.qat_baseline
    if baseline == "cage":
        return QATAlgorithmController(
            cage=CAGECorrection(
                model=model,
                optimizers=[optimizer],
                lambda_base=cfg.cage_lambda,
                total_steps=total_steps or cfg.iterations,
                silence_ratio=cfg.cage_silence_ratio,
                schedule=cfg.cage_schedule,
            )
        )

    if baseline == "winq":
        if configure_small_noise:
            configure_small_model_winq_noise(
                model,
                sigma=cfg.winq_noise_sigma,
                location=cfg.winq_noise_location,
                freeze=cfg.winq_freeze_noise,
            )
        return QATAlgorithmController(
            winq=WinQReinitializer(
                model=model,
                every=cfg.winq_reinit_steps,
                alpha=cfg.winq_reinit_alpha,
                module_order=getattr(cfg, "layerwise_qat_order_modules", None),
            )
        )

    # lotion/rat need no post-step hooks: LOTION's penalty is added to the
    # loss in the training loop, RAT lives entirely in its quantizer.
    if baseline not in {"ste", "quest", "lotion", "rat"}:
        raise ValueError(f"Unknown QAT baseline: {baseline}")
    return QATAlgorithmController()
