from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def parse_args():
    parser = argparse.ArgumentParser(description="Allocate mixed precision bits from layerwise analysis output.")
    parser.add_argument("--analysis-json", required=True)
    parser.add_argument("--bits", default="2,3,4,6,8")
    parser.add_argument("--target-avg-bits", type=float, default=None)
    parser.add_argument("--target-total-bits", type=int, default=None)
    parser.add_argument("--score", default="auto", choices=[
        "auto",
        "quant_delta_l2",
        "loss_damage",
        "directional_q",
        "grad_dot_delta",
        "taylor2",
        "score",
    ])
    parser.add_argument("--order", default="omega_desc", choices=["omega_desc", "omega_asc"])
    parser.add_argument("--out-bit-config", required=True)
    parser.add_argument("--out-order", default=None)
    parser.add_argument("--out-csv", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    records = _load_records(args.analysis_json)
    bit_set = [int(item.strip()) for item in args.bits.split(",") if item.strip()]
    if not bit_set:
        raise ValueError("--bits is empty")

    target_total_bits = args.target_total_bits
    if target_total_bits is None:
        if args.target_avg_bits is None:
            raise ValueError("Set --target-total-bits or --target-avg-bits")
        base_records = _base_module_records(records)
        total_params = sum(int(row["numel"]) for row in base_records)
        target_total_bits = int(total_params * float(args.target_avg_bits))

    allocation, used_bits = allocate_bits_dp(
        records=records,
        bit_set=bit_set,
        target_total_bits=int(target_total_bits),
        score_name=args.score,
    )
    modules = _build_modules(allocation)
    reverse = args.order == "omega_desc"
    modules.sort(key=lambda row: (float(row["omega"]), row["name"]), reverse=reverse)
    for rank, row in enumerate(modules, start=1):
        row["qat_order_rank"] = rank

    payload = {
        "analysis_json": args.analysis_json,
        "allocator": "dp_non_greedy",
        "score": args.score,
        "bits_set": bit_set,
        "target_total_bits": int(target_total_bits),
        "budget_used_bits": int(used_bits),
        "budget_utilization": float(used_bits) / max(int(target_total_bits), 1),
        "avg_bits": weighted_average_bits(modules),
        "order": args.order,
        "modules": modules,
        "qat_order": [row["name"] for row in modules],
    }
    _write_json(payload, args.out_bit_config)
    if args.out_order:
        _write_json({"order": args.order, "qat_order": payload["qat_order"]}, args.out_order)
    if args.out_csv:
        _write_csv(modules, args.out_csv)
    print(f"[layerwise] wrote bit config {args.out_bit_config}")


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
                omega = _omega(rec, score_name)
                new_cost = cost + omega
                prev = new_states.get(nbits)
                if prev is None or new_cost < prev[0]:
                    new_states[nbits] = (new_cost, {**partial, name: {**rec, "bits": bits, "omega": omega}})
        if not new_states:
            raise RuntimeError(f"DP failed for module {name}; budget too tight.")
        states = new_states
    best_budget, (_, allocation) = min(states.items(), key=lambda item: (item[1][0], -item[0]))
    return allocation, int(best_budget)


def weighted_average_bits(modules: List[Dict]) -> Optional[float]:
    total_params = sum(int(row["numel"]) for row in modules)
    if total_params <= 0:
        return None
    return sum(int(row["numel"]) * int(row["bits"]) for row in modules) / total_params


def _omega(record: Dict, score_name: str) -> float:
    if score_name == "auto":
        for key in ("directional_q", "loss_damage", "quant_delta_l2", "score"):
            value = _finite(record.get(key))
            if value is not None:
                return value
        return 0.0
    if score_name == "taylor2":
        first = _finite(record.get("grad_dot_delta")) or 0.0
        second = _finite(record.get("directional_q")) or 0.0
        return first + 0.5 * second
    value = _finite(record.get(score_name))
    return 0.0 if value is None else value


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


def _base_module_records(records: List[Dict]) -> List[Dict]:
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
            "quant_delta_l2": rec.get("quant_delta_l2"),
            "loss_damage": rec.get("loss_damage"),
            "directional_q": rec.get("directional_q"),
            "grad_dot_delta": rec.get("grad_dot_delta"),
        })
    return rows


def _load_records(path: str) -> List[Dict]:
    with Path(path).open(encoding="utf-8") as handle:
        payload = json.load(handle)
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError(f"Missing records list in {path}")
    return records


def _write_json(payload: Dict, path: str) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def _write_csv(rows: List[Dict], path: str) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()

