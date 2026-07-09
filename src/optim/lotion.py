"""LOTION Gauss-Newton penalty (Kwun et al. 2025, arXiv:2510.08757).

    L_GN(w) = L(w) + (lam / 2) * sum_i g_ii * s_B(i)^2 * Delta_i (1 - Delta_i)

- g_ii: empirical Fisher diagonal from Adam's exp_avg_sq (bias-corrected),
  as suggested in the paper. Requires an Adam-family optimizer; with SGD the
  penalty is silently zero.
- s_B(i): per-row quantization step of the eval-time RTN grid (the block
  B(i) is the weight row, matching STEQuantizer's per-row scale).
- Delta_i: fractional position of w_i between its two adjacent grid points.
  The centered grid has points at (m - 1/2) * step, so Delta = frac(w/step + 1/2).
- Clipped coordinates (|w| > scale) round deterministically under stochastic
  rounding, so their variance contribution is masked to zero.

The penalty depends only on (w, optimizer state), not on data, so it is
computed once per optimizer step (not per gradient-accumulation microstep)
and backpropagated separately. g_ii and the step size are detached; the
gradient flows only through Delta(1 - Delta), which is piecewise linear in w.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from algorithms.adapters import iter_quantized_weight_handles
from models.quantization.base_linear import LOTIONQuantizer
from optim.nso_aux import _unwrap_model


def _iter_lotion_layers(model: nn.Module):
    for handle in iter_quantized_weight_handles(_unwrap_model(model)):
        quantizer = getattr(handle.module, "weight_quantizer", None)
        if isinstance(quantizer, LOTIONQuantizer):
            yield handle, quantizer


def compute_lotion_penalty(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    lam: float,
    beta2: float,
) -> torch.Tensor:
    total = None
    for handle, quantizer in _iter_lotion_layers(model):
        w = handle.weight
        state = opt.state.get(w)
        if not state or "exp_avg_sq" not in state:
            continue
        t = state.get("step", 0)
        t = float(t.item() if torch.is_tensor(t) else t)
        if t <= 0:
            continue
        g = (state["exp_avg_sq"] / (1.0 - beta2**t)).detach().float()

        w32 = w.float()
        with torch.no_grad():
            scale, step = quantizer.scale_and_step(w32)
            mask = (w32.abs() <= scale).float()
        u = w32 / step + 0.5
        delta = u - torch.floor(u)
        var = (step**2) * delta * (1.0 - delta) * mask
        layer_term = 0.5 * (g * var).sum()
        total = layer_term if total is None else total + layer_term

    if total is None:
        return torch.zeros((), device=next(model.parameters()).device)
    return lam * total
