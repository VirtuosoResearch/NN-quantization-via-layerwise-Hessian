"""Apply per-module bit widths from allocation JSON during QAT."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import torch

from algorithms.adapters import iter_quantized_weight_handles

from .module_utils import get_module_bits, set_module_bits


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
        set_module_bits(handle.module, requested[handle.name])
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
        bits = get_module_bits(handle.module)
        if bits is not None:
            out[handle.name] = int(bits)
    return out


def load_layerwise_qat_order(args):
    order_path = args.layerwise_qat_order or args.layerwise_bit_config
    if not order_path:
        return None

    payload = load_bit_config(order_path)
    order = payload.get("qat_order")
    if order is None and "modules" in payload:
        modules = payload["modules"]
        if modules and all("qat_order_rank" in item for item in modules):
            order = [
                item["name"]
                for item in sorted(modules, key=lambda item: int(item["qat_order_rank"]))
            ]
    if order is None:
        return None
    return [str(name) for name in order]


def apply_layerwise_training_config(model, args) -> None:
    if args.layerwise_bit_config is None and args.layerwise_qat_order is None:
        args.layerwise_bit_summary = None
        args.layerwise_qat_order_modules = None
        return

    args.layerwise_bit_summary = apply_layerwise_bit_config(
        model,
        args.layerwise_bit_config,
        strict=args.layerwise_bit_config_strict,
    )
    args.layerwise_qat_order_modules = load_layerwise_qat_order(args)
    if args.layerwise_qat_order_modules:
        print(
            "[layerwise] loaded QAT order for "
            f"{len(args.layerwise_qat_order_modules)} modules"
        )
