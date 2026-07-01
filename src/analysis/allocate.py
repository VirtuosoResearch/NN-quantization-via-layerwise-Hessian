"""Dynamic programming (DP) mixed-precision bit allocation and QAT order from layerwise scores."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from config.layerwise import DEFAULT_QAT_ORDER


def allocate_bits_dp(
    *,
    records: List[Dict],
    bit_set: List[int],
    target_total_bits: int,
    score_name: str,
) -> Tuple[Dict[str, Dict], int]:
    by_module = _records_by_module_and_bit(records)
    states: Dict[int, Tuple[float, Dict[str, Dict]]] = {0: (0.0, {})}
    for name, by_bit in by_module.items():
        new_states: Dict[int, Tuple[float, Dict[str, Dict]]] = {}
        for budget_used, (cost, partial) in states.items():
            for bits in bit_set:
                rec = by_bit.get(bits)
                if rec is None:
                    rec = _nearest_record(by_bit, bits)
                nbits = budget_used + int(rec["numel"]) * int(bits)
                if nbits > target_total_bits:
                    continue
                omega = module_omega(rec, score_name)
                new_cost = cost + omega
                prev = new_states.get(nbits)
                if prev is None or new_cost < prev[0]:
                    new_states[nbits] = (
                        new_cost,
                        {**partial, name: {**rec, "bits": bits, "omega": omega}},
                    )
        if not new_states:
            raise RuntimeError(f"DP failed for module {name}; budget too tight.")
        states = new_states
    best_budget, (_, allocation) = min(states.items(), key=lambda item: (item[1][0], -item[0]))
    return allocation, int(best_budget)


def build_qat_order(
    allocation: Dict[str, Dict],
    *,
    order: str = DEFAULT_QAT_ORDER,
) -> List[Dict]:
    modules = _build_modules(allocation)
    reverse = order == "omega_desc"
    modules.sort(key=lambda row: (float(row["omega"]), row["name"]), reverse=reverse)
    for rank, row in enumerate(modules, start=1):
        row["qat_order_rank"] = rank
    return modules


def module_omega(record: Dict, score_name: str) -> float:
    if score_name == "two_point":
        score_name = "two_point_omega"
    if score_name == "auto":
        for key in ("two_point_omega", "loss_damage", "score"):
            value = _finite(record.get(key))
            if value is not None:
                return value
        return 0.0
    value = _finite(record.get(score_name))
    return 0.0 if value is None else value


def weighted_average_bits(modules: List[Dict]) -> Optional[float]:
    total_params = sum(int(row["numel"]) for row in modules)
    if total_params <= 0:
        return None
    return sum(int(row["numel"]) * int(row["bits"]) for row in modules) / total_params


def _finite(value) -> Optional[float]:
    if value is None or value == "":
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _records_by_module_and_bit(records: List[Dict]) -> Dict[str, Dict[int, Dict]]:
    out: Dict[str, Dict[int, Dict]] = {}
    for record in records:
        if record.get("error"):
            continue
        name = record["name"]
        bits = int(float(record["bits"]))
        out.setdefault(name, {})[bits] = record
    return out


def _nearest_record(by_bit: Dict[int, Dict], bits: int) -> Dict:
    if not by_bit:
        raise ValueError("No records available for module")
    nearest = min(by_bit, key=lambda existing: abs(existing - bits))
    rec = dict(by_bit[nearest])
    rec["bits"] = bits
    return rec


def base_module_records(records: List[Dict]) -> List[Dict]:
    seen = set()
    out = []
    for record in records:
        name = record["name"]
        if name in seen:
            continue
        seen.add(name)
        out.append(record)
    return out


def _build_modules(allocation: Dict[str, Dict]) -> List[Dict]:
    rows = []
    for name, rec in allocation.items():
        rows.append({
            "name": name,
            "bits": int(rec["bits"]),
            "numel": int(rec["numel"]),
            "shape": rec.get("shape"),
            "omega": float(rec.get("omega", 0.0)),
            "two_point_omega": rec.get("two_point_omega"),
            "loss_damage": rec.get("loss_damage"),
        })
    return rows
