from __future__ import annotations

import math
import zlib
from typing import Any, Dict, List, Optional

import torch

from .adapters import QuantizedWeightHandle, iter_quantized_weight_handles


class JacQuantProbe:
    """Learn the group-wise JacQuant-Base surrogate with Gaussian probes.

    The quantized linear owns and applies the surrogate in its autograd path.
    This class only performs the intermittent probe/least-squares update from
    Eq. (3) of JacQuant and serializes the resulting per-group gains. It is the
    non-variance-reduced Probe baseline described in Appendix E of the paper.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        group_size: int = 128,
        update_interval: int = 100,
        probe_sigma: float = 1e-3,
        beta: float = 0.9,
        eps: float = 1e-8,
        seed: int = 0,
    ) -> None:
        self.group_size = int(group_size)
        self.update_interval = int(update_interval)
        self.probe_sigma = float(probe_sigma)
        self.beta = float(beta)
        self.eps = float(eps)
        self.seed = int(seed)
        if self.group_size <= 0:
            raise ValueError("JacQuant group_size must be positive")
        if self.update_interval <= 0:
            raise ValueError("JacQuant update_interval must be positive")
        if not math.isfinite(self.probe_sigma) or self.probe_sigma <= 0:
            raise ValueError("JacQuant probe_sigma must be finite and positive")
        if not math.isfinite(self.beta) or not 0 < self.beta <= 1:
            raise ValueError("JacQuant beta must be finite and in (0, 1]")
        if not math.isfinite(self.eps) or self.eps <= 0:
            raise ValueError("JacQuant eps must be finite and positive")
        self.step_count = 0
        self.refresh_count = 0

        self.handles: List[QuantizedWeightHandle] = []
        for handle in iter_quantized_weight_handles(model):
            module = handle.module
            gain = getattr(module, "jacquant_group_gain", None)
            hard_quantize = getattr(module, "hard_quantized_weight", None)
            module_group_size = getattr(module, "jacquant_group_size", None)
            if not isinstance(gain, torch.Tensor) or not callable(hard_quantize):
                continue
            if handle.weight.ndim != 2:
                raise ValueError(
                    f"JacQuant requires matrix weights, but {handle.name} has "
                    f"shape {tuple(handle.weight.shape)}."
                )
            if int(module_group_size) != self.group_size:
                raise ValueError(
                    f"JacQuant group-size mismatch for {handle.name}: "
                    f"module={module_group_size}, controller={self.group_size}."
                )
            expected_gain_shape = (
                handle.weight.shape[0],
                math.ceil(handle.weight.shape[1] / self.group_size),
            )
            if tuple(gain.shape) != expected_gain_shape:
                raise ValueError(
                    f"JacQuant gain shape mismatch for {handle.name}: "
                    f"gain={tuple(gain.shape)}, expected={expected_gain_shape}."
                )
            self.handles.append(handle)

        if not self.handles:
            raise ValueError(
                "JacQuant found no compatible quantized weights. The large-model "
                "path requires QuantizeLinear modules configured with "
                "--qat_baseline jacquant."
            )
        self.stats = self._summarize(refreshed=False)

    @torch.no_grad()
    def step(self) -> Dict[str, float]:
        self.step_count += 1
        refreshed = self.step_count % self.update_interval == 0
        if refreshed:
            self._refresh()
            self.refresh_count += 1
        self.stats = self._summarize(refreshed=refreshed)
        return self.stats

    @torch.no_grad()
    def _refresh(self) -> None:
        for handle in self.handles:
            module = handle.module
            weight = handle.weight.detach()
            gain = module.jacquant_group_gain
            generator = torch.Generator(device=weight.device)
            generator.manual_seed(self._probe_seed(handle.name))
            delta = torch.randn(
                weight.shape,
                generator=generator,
                device=weight.device,
                dtype=weight.dtype,
            ).mul_(self.probe_sigma)

            q_base = module.hard_quantized_weight(weight, dtype=weight.dtype)
            q_probe = module.hard_quantized_weight(
                weight + delta, dtype=weight.dtype
            )
            delta_q = q_probe.sub_(q_base)
            numerator = self._group_sum(delta_q.float() * delta.float())
            denominator = self._group_sum(delta.float().square()).add_(self.eps)
            estimate = numerator.div_(denominator).clamp_(0.0, 1.0)
            gain.mul_(1.0 - self.beta).add_(
                estimate.to(device=gain.device, dtype=gain.dtype), alpha=self.beta
            )

    def _probe_seed(self, module_name: str) -> int:
        # All DDP ranks receive the same probe without an extra collective.
        name_crc = zlib.crc32(module_name.encode("utf-8"))
        return (self.seed + 1_000_003 * self.refresh_count + name_crc) % (2**63 - 1)

    def _group_sum(self, tensor: torch.Tensor) -> torch.Tensor:
        rows, columns = tensor.shape
        group_count = math.ceil(columns / self.group_size)
        if columns % self.group_size:
            padded_columns = group_count * self.group_size
            tensor = torch.nn.functional.pad(tensor, (0, padded_columns - columns))
        return tensor.reshape(rows, group_count, self.group_size).sum(dim=-1)

    @torch.no_grad()
    def _summarize(self, *, refreshed: bool) -> Dict[str, float]:
        gain_sum = 0.0
        gain_count = 0
        gain_min = 1.0
        damped_count = 0
        for handle in self.handles:
            gain = handle.module.jacquant_group_gain.detach().float()
            gain_sum += gain.sum().item()
            gain_count += gain.numel()
            gain_min = min(gain_min, gain.min().item())
            damped_count += (gain < 1.0 - 1e-6).sum().item()
        return {
            "jacquant/mean_gain": gain_sum / max(gain_count, 1),
            "jacquant/min_gain": gain_min,
            "jacquant/damped_group_fraction": damped_count / max(gain_count, 1),
            "jacquant/refreshed": float(refreshed),
            "jacquant/refresh_count": float(self.refresh_count),
        }

    def state_dict(self) -> Dict[str, Any]:
        return {
            "version": 1,
            "step_count": self.step_count,
            "refresh_count": self.refresh_count,
            "group_size": self.group_size,
            "update_interval": self.update_interval,
            "probe_sigma": self.probe_sigma,
            "beta": self.beta,
            "eps": self.eps,
            "seed": self.seed,
            "group_gains": {
                handle.name: handle.module.jacquant_group_gain.detach().cpu()
                for handle in self.handles
            },
        }

    @torch.no_grad()
    def load_state_dict(self, state: Optional[Dict[str, Any]]) -> None:
        if not state:
            return
        if state.get("version") != 1:
            raise ValueError(
                f"Unsupported JacQuant state version: {state.get('version')}"
            )
        expected = {
            "group_size": self.group_size,
            "update_interval": self.update_interval,
            "probe_sigma": self.probe_sigma,
            "beta": self.beta,
            "eps": self.eps,
            "seed": self.seed,
        }
        for key, value in expected.items():
            saved = state.get(key)
            if isinstance(value, float):
                matches = saved is not None and math.isclose(
                    float(saved), value, rel_tol=0.0, abs_tol=1e-15
                )
            else:
                matches = saved == value
            if not matches:
                raise ValueError(
                    f"JacQuant checkpoint {key} mismatch: saved={saved}, "
                    f"requested={value}."
                )

        saved_gains = state.get("group_gains", {})
        expected_names = {handle.name for handle in self.handles}
        if set(saved_gains) != expected_names:
            missing = sorted(expected_names - set(saved_gains))
            extra = sorted(set(saved_gains) - expected_names)
            raise ValueError(
                "JacQuant checkpoint module mismatch: "
                f"missing={missing}, extra={extra}."
            )
        for handle in self.handles:
            gain = handle.module.jacquant_group_gain
            saved_gain = saved_gains[handle.name]
            if tuple(saved_gain.shape) != tuple(gain.shape):
                raise ValueError(
                    f"JacQuant gain shape mismatch for {handle.name}: "
                    f"saved={tuple(saved_gain.shape)}, current={tuple(gain.shape)}."
                )
            gain.copy_(saved_gain.to(device=gain.device, dtype=gain.dtype))
        self.step_count = int(state.get("step_count", 0))
        self.refresh_count = int(state.get("refresh_count", 0))
        self.stats = self._summarize(refreshed=False)
