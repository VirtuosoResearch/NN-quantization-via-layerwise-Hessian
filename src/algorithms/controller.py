from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
from torch.optim import Optimizer

from .adapters import configure_small_model_winq_noise
from .cage import CAGECorrection
from .cpjs import CPJSGradientScaler
from .jacquant import JacQuantProbe
from .qtrust import QuantizedWeightTrustRegion
from .winq import WinQReinitializer


@dataclass
class QATAlgorithmController:
    cage: Optional[CAGECorrection] = None
    winq: Optional[WinQReinitializer] = None
    cpjs: Optional[CPJSGradientScaler] = None
    jacquant: Optional[JacQuantProbe] = None
    qtrust: Optional[QuantizedWeightTrustRegion] = None

    def state_dict(self) -> Dict[str, Any]:
        return {
            "cage": None if self.cage is None else self.cage.state_dict(),
            "winq": None if self.winq is None else self.winq.state_dict(),
            "cpjs": None if self.cpjs is None else self.cpjs.state_dict(),
            "jacquant": None if self.jacquant is None else self.jacquant.state_dict(),
            "qtrust": None if self.qtrust is None else self.qtrust.state_dict(),
        }

    def load_state_dict(self, state: Optional[Dict[str, Any]]) -> None:
        if not state:
            return
        if self.cage is not None and state.get("cage") is not None:
            self.cage.load_state_dict(state["cage"])
        if self.winq is not None and state.get("winq") is not None:
            self.winq.load_state_dict(state["winq"])
        if self.cpjs is not None and state.get("cpjs") is not None:
            self.cpjs.load_state_dict(state["cpjs"])
        if self.jacquant is not None and state.get("jacquant") is not None:
            self.jacquant.load_state_dict(state["jacquant"])
        if self.qtrust is not None and state.get("qtrust") is not None:
            self.qtrust.load_state_dict(state["qtrust"])

    def before_gradient_clipping(self) -> None:
        if self.cpjs is not None:
            self.cpjs.scale_before_clipping()

    def step(self) -> Dict[str, float]:
        stats: Dict[str, float] = {}
        if self.cage is not None:
            stats.update(self.cage.step())
        if self.winq is not None:
            stats.update(self.winq.step())
        if self.cpjs is not None:
            # CPJS already scaled this step's gradients before global clipping,
            # or through its optimizer pre-hook fallback when clipping is off.
            stats.update(self.cpjs.stats)
        if self.jacquant is not None:
            stats.update(self.jacquant.step())
        if self.qtrust is not None:
            stats.update(self.qtrust.step())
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

    if baseline == "cpjs":
        cpjs = CPJSGradientScaler(
            model=model,
            gamma=cfg.cpjs_gamma,
            eps=cfg.cpjs_eps,
            granularity=cfg.cpjs_granularity,
            group_size=cfg.cpjs_group_size,
            beta=cfg.cpjs_beta,
            module_order=getattr(cfg, "layerwise_qat_order_modules", None),
        )
        # accelerate.AcceleratedOptimizer wraps the real torch optimizer and
        # calls `self.optimizer.step(...)` directly, bypassing its own (never
        # initialized) pre-hook machinery; register on the wrapped optimizer
        # instead so the hook actually fires.
        inner_optimizer = getattr(optimizer, "optimizer", optimizer)
        inner_optimizer.register_step_pre_hook(cpjs.optimizer_step_pre_hook)
        return QATAlgorithmController(cpjs=cpjs)

    if baseline == "jacquant":
        return QATAlgorithmController(
            jacquant=JacQuantProbe(
                model=model,
                group_size=cfg.jacquant_group_size,
                update_interval=cfg.jacquant_update_interval,
                probe_sigma=cfg.jacquant_probe_sigma,
                beta=cfg.jacquant_beta,
                eps=cfg.jacquant_eps,
                seed=getattr(cfg, "seed", 0),
            )
        )

    if baseline == "qtrust":
        return QATAlgorithmController(
            qtrust=QuantizedWeightTrustRegion(
                model=model,
                optimizer=optimizer,
                samples_per_layer=cfg.qtrust_samples_per_layer,
                calibration_steps=cfg.qtrust_calibration_steps,
                tolerance=cfg.qtrust_tolerance,
                ema_decay=cfg.qtrust_ema_decay,
                backtrack_factor=cfg.qtrust_backtrack_factor,
                max_backtracks=cfg.qtrust_max_backtracks,
            )
        )

    if baseline not in {"ste", "quest", "aqg"}:
        raise ValueError(f"Unknown QAT baseline: {baseline}")
    return QATAlgorithmController()
