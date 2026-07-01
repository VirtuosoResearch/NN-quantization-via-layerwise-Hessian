"""Shared JSON/CSV I/O for layerwise analysis artifacts."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Union

PathLike = Union[str, Path]


def load_analysis_records(path: PathLike) -> List[Dict]:
    with Path(path).open(encoding="utf-8") as handle:
        payload = json.load(handle)
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError(f"Missing records list in {path}")
    return records


def write_json(payload: Dict, path: PathLike) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return out


def write_csv(rows: List[Dict], path: PathLike) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(rows)
    return out
