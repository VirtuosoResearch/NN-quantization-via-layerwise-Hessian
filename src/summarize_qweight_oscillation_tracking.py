from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect continuous-step Q(W) oscillation summaries."
    )
    parser.add_argument("--results_root", required=True)
    parser.add_argument("--output_csv", default=None)
    args = parser.parse_args()

    results_root = Path(args.results_root)
    rows = []
    for path in sorted(results_root.rglob("qweight_oscillation_summary.json")):
        with path.open("r", encoding="utf-8") as handle:
            row = json.load(handle)
        relative = path.relative_to(results_root)
        parts = relative.parts
        row = {
            "experiment": parts[0] if len(parts) >= 3 else "",
            "checkpoint": parts[1] if len(parts) >= 3 else "",
            **row,
            "summary_file": str(path),
        }
        rows.append(row)

    if not rows:
        raise ValueError(f"No qweight_oscillation_summary.json under {results_root}")

    output_csv = Path(args.output_csv or results_root / "oscillation_tracking_overview.csv")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} runs to {output_csv}")


if __name__ == "__main__":
    main()
