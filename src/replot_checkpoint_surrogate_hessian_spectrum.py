"""Replot existing SLQ nodes without recomputing Hessian-vector products."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch

from analyze_checkpoint_surrogate_hessian_spectrum import plot_spectrum


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a smoothed Hessian spectral-density plot from saved SLQ CSV."
    )
    parser.add_argument("result_dirs", nargs="+", type=Path)
    return parser.parse_args()


def load_nodes(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    nodes = []
    weights = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            # Accept both the clearer current name and legacy results already
            # produced with the internal Lanczos term "Ritz value".
            value = row.get("estimated_eigenvalue", row.get("ritz_value"))
            if value is None:
                raise ValueError(f"No eigenvalue column in {path}")
            nodes.append(float(value))
            weights.append(float(row["weight"]))
    if not nodes:
        raise ValueError(f"No SLQ nodes in {path}")
    return torch.tensor(nodes, dtype=torch.float64), torch.tensor(
        weights, dtype=torch.float64
    )


def main() -> None:
    args = parse_args()
    for raw_dir in args.result_dirs:
        result_dir = raw_dir.expanduser().resolve()
        csv_path = result_dir / "surrogate_hessian_slq_nodes.csv"
        json_path = result_dir / "surrogate_hessian_slq.json"
        if not csv_path.is_file():
            raise FileNotFoundError(csv_path)
        nodes, weights = load_nodes(csv_path)
        checkpoint_name = result_dir.parent.name
        qat_baseline = "QAT"
        if json_path.is_file():
            with json_path.open(encoding="utf-8") as handle:
                result = json.load(handle)
            checkpoint_name = Path(result["checkpoint"]).name
            qat_baseline = str(result.get("qat_baseline", "QAT")).upper()
        plot_path = result_dir / "surrogate_hessian_slq.png"
        bandwidth = plot_spectrum(
            plot_path,
            nodes,
            weights,
            title=f"{checkpoint_name} {qat_baseline} surrogate Hessian spectrum",
        )
        print(f"Wrote {plot_path} (Gaussian bandwidth={bandwidth:.6g})")


if __name__ == "__main__":
    main()
