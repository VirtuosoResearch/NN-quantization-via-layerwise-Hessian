from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Optional, Tuple


BENCHMARK_DATASETS: Tuple[Tuple[str, Optional[str]], ...] = (
    ("Salesforce/wikitext", "wikitext-2-raw-v1"),
    ("allenai/ai2_arc", "ARC-Easy"),
    ("allenai/ai2_arc", "ARC-Challenge"),
    ("aps/super_glue", "boolq"),
    ("baber/piqa", None),
    # The upstream allenai/social_i_qa repository still uses a dataset loading
    # script, which datasets>=4 no longer supports.  This mirror provides the
    # same schema and splits as Parquet files.
    ("baber/social_i_qa", None),
    ("Rowan/hellaswag", None),
    ("allenai/openbookqa", "main"),
    ("allenai/winogrande", "winogrande_xl"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Populate or verify the local Hugging Face cache used by the "
            "large-model benchmark evaluation."
        )
    )
    parser.add_argument("--cache_dir", required=True)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Require every dataset configuration to load from local cache.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cache_dir = Path(args.cache_dir).expanduser().resolve()
    os.environ["HF_HOME"] = str(cache_dir)
    os.environ["HF_HUB_CACHE"] = str(cache_dir / "hub")
    os.environ["HF_DATASETS_CACHE"] = str(cache_dir / "datasets")
    os.environ["HF_HUB_OFFLINE"] = "1" if args.offline else "0"
    os.environ["HF_DATASETS_OFFLINE"] = "1" if args.offline else "0"

    from datasets import load_dataset

    mode = "offline verification" if args.offline else "download"
    for dataset_path, dataset_name in BENCHMARK_DATASETS:
        label = (
            f"{dataset_path}/{dataset_name}"
            if dataset_name is not None
            else dataset_path
        )
        print(f"[{mode}] {label}", flush=True)
        kwargs = {
            "path": dataset_path,
            "name": dataset_name,
            "cache_dir": str(cache_dir / "datasets"),
        }
        dataset = load_dataset(
            **{key: value for key, value in kwargs.items() if value is not None}
        )
        split_sizes = {
            split: len(split_dataset)
            for split, split_dataset in dataset.items()
        }
        print(f"[{mode}] {label}: {split_sizes}", flush=True)


if __name__ == "__main__":
    main()
