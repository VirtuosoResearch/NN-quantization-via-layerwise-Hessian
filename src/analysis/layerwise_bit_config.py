from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, Optional

import torch

from algorithms.adapters import iter_quantized_weight_handles


def load_bit_config(path: str) -> Dict:
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def bits_by_module(config: Dict) -> Dict[str, int]:
    if "modules" in config:
        return {item["name"]: int(item["bits"]) for item in config["modules"]}
    if "blocks" in config:
        return {item["name"]: int(item["bits"]) for item in config["blocks"]}
    return {name: int(bits) for name, bits in config.get("bits_by_module", {}).items()}


def apply_layerwise_bit_config(
    model: torch.nn.Module,
    bit_config_path: Optional[str],
    *,
    strict: bool = False,
) -> Dict[str, object]:
    if not bit_config_path:
        return {"path": None, "applied": 0, "missing": []}

    config = load_bit_config(bit_config_path)
    requested = bits_by_module(config)
    applied = 0
    seen = set()
    for handle in iter_quantized_weight_handles(model):
        if handle.name not in requested:
            continue
        _set_module_bits(handle.module, requested[handle.name])
        seen.add(handle.name)
        applied += 1

    missing = sorted(set(requested) - seen)
    if strict and missing:
        raise ValueError(f"Missing modules from bit config: {missing[:10]}")
    if missing:
        print(f"[layerwise] warning: {len(missing)} bit-config modules were not found")
    print(f"[layerwise] applied bit config to {applied} modules from {bit_config_path}")
    return {"path": bit_config_path, "applied": applied, "missing": missing}


def module_bits(model: torch.nn.Module) -> Dict[str, int]:
    out = {}
    for handle in iter_quantized_weight_handles(model):
        bits = _get_module_bits(handle.module)
        if bits is not None:
            out[handle.name] = int(bits)
    return out


def _get_module_bits(module: torch.nn.Module) -> Optional[int]:
    if hasattr(module, "w_bits"):
        return int(getattr(module, "w_bits"))
    quantizer = getattr(module, "weight_quantizer", None)
    if quantizer is not None and hasattr(quantizer, "bits"):
        return int(getattr(quantizer, "bits"))
    return None


def _set_module_bits(module: torch.nn.Module, bits: int) -> None:
    if hasattr(module, "w_bits"):
        module.w_bits = int(bits)
    quantizer = getattr(module, "weight_quantizer", None)
    if quantizer is not None and hasattr(quantizer, "bits"):
        quantizer.bits = int(bits)
        if hasattr(quantizer, "n_levels"):
            quantizer.n_levels = 2 ** int(bits)
        if hasattr(quantizer, "levels") and callable(
            getattr(quantizer, "_compute_gaussian_levels", None)
        ):
            levels = quantizer._compute_gaussian_levels()
            quantizer.levels = torch.as_tensor(
                levels,
                dtype=quantizer.levels.dtype,
                device=quantizer.levels.device,
            )
