#!/usr/bin/env python3
"""Download and preprocess datasets used by src/data.

Examples:
    python src/data/download_dataset.py --dataset wikitext
    python src/data/download_dataset.py --dataset redpajama --datasets-dir /path/to/datasets --num-proc 16
    python src/data/download_dataset.py --list
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, Optional


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
DEFAULT_DATASETS_DIR = REPO_ROOT.parent / "dataset"
DEFAULT_HF_CACHE_DIR = DEFAULT_DATASETS_DIR / ".hf_cache"

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    loader: Callable[[str, int], object]
    description: str
    large: bool = False
    note: Optional[str] = None


def _wikitext(datasets_dir: str, num_proc: int) -> object:
    from data.wikitext import get_wikitext_data

    return get_wikitext_data(datasets_dir)


def _shakespeare_char(datasets_dir: str, num_proc: int) -> object:
    from data.shakespeare import get_shakespeare_data

    return get_shakespeare_data(datasets_dir)


def _arxiv2000(datasets_dir: str, num_proc: int) -> object:
    from data.arxiv import get_arxiv_2000

    return get_arxiv_2000(datasets_dir)


def _arxiv(datasets_dir: str, num_proc: int) -> object:
    from data.arxiv import get_arxiv_full

    return get_arxiv_full(datasets_dir)


def _openwebtext2(datasets_dir: str, num_proc: int) -> object:
    from data.openwebtext2 import get_openwebtext2_data

    return get_openwebtext2_data(datasets_dir, num_proc=num_proc)


def _redpajama(datasets_dir: str, num_proc: int) -> object:
    from data.redpajama import get_redpajama_data

    return get_redpajama_data(datasets_dir, num_proc=num_proc)


def _redpajamav2(datasets_dir: str, num_proc: int) -> object:
    from data.redpajama import get_redpajamav2_data

    return get_redpajamav2_data(datasets_dir, num_proc=num_proc)


def _slimpajama(datasets_dir: str, num_proc: int) -> object:
    from data.slimpajama import get_slimpajama_data

    return get_slimpajama_data(datasets_dir, num_proc=num_proc)


def _slimpajama_chunk1(datasets_dir: str, num_proc: int) -> object:
    from data.slimpajama import get_slimpajama_chunk1

    return get_slimpajama_chunk1(datasets_dir, num_proc=num_proc)


def _c4(datasets_dir: str, num_proc: int) -> object:
    from data.c4 import get_c4_data

    return get_c4_data(datasets_dir, num_proc=num_proc)


DATASETS: Dict[str, DatasetSpec] = {
    "wikitext": DatasetSpec(
        "wikitext",
        _wikitext,
        "Salesforce/wikitext wikitext-103-raw-v1, GPT-2 tokenized.",
    ),
    "shakespeare-char": DatasetSpec(
        "shakespeare-char",
        _shakespeare_char,
        "Tiny Shakespeare, character tokenized.",
    ),
    "arxiv2000": DatasetSpec(
        "arxiv2000",
        _arxiv2000,
        "KDD Cup hep-th arXiv year 2000, converted with pandoc.",
        note="Requires pandoc on PATH.",
    ),
    "arxiv": DatasetSpec(
        "arxiv",
        _arxiv,
        "KDD Cup hep-th arXiv years 1993-2003, converted with pandoc.",
        large=True,
        note="Requires pandoc on PATH.",
    ),
    "openwebtext2": DatasetSpec(
        "openwebtext2",
        _openwebtext2,
        "the_pile_openwebtext2, GPT-2 tokenized.",
        large=True,
    ),
    "redpajama": DatasetSpec(
        "redpajama",
        _redpajama,
        "togethercomputer/RedPajama-Data-1T-Sample, GPT-2 tokenized.",
        large=True,
    ),
    "redpajamav2": DatasetSpec(
        "redpajamav2",
        _redpajamav2,
        "togethercomputer/RedPajama-Data-V2 sample, GPT-2 tokenized.",
        large=True,
    ),
    "slimpajama": DatasetSpec(
        "slimpajama",
        _slimpajama,
        "DKYoon/SlimPajama-6B, GPT-2 tokenized.",
        large=True,
    ),
    "slimpajama_chunk1": DatasetSpec(
        "slimpajama_chunk1",
        _slimpajama_chunk1,
        "cerebras/SlimPajama-627B train/chunk1, GPT-2 tokenized.",
        large=True,
    ),
    "c4": DatasetSpec(
        "c4",
        _c4,
        "allenai/c4 en, LLaMA-2 tokenizer.",
        large=True,
        note="Requires Hugging Face access to meta-llama/Llama-2-7b-hf.",
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and tokenize datasets defined in src/data."
    )
    parser.add_argument(
        "--dataset",
        choices=sorted(DATASETS) + ["all"],
        help="Dataset to prepare. Use 'all' to run every registered dataset.",
    )
    parser.add_argument(
        "--datasets-dir",
        type=Path,
        default=DEFAULT_DATASETS_DIR,
        help=f"Directory for processed dataset files. Default: {DEFAULT_DATASETS_DIR}",
    )
    parser.add_argument(
        "--num-proc",
        type=int,
        default=40,
        help="Number of processes used by Hugging Face datasets.map where supported.",
    )
    parser.add_argument(
        "--hf-cache-dir",
        type=Path,
        default=DEFAULT_HF_CACHE_DIR,
        help=f"Hugging Face cache directory. Default: {DEFAULT_HF_CACHE_DIR}",
    )
    parser.add_argument(
        "--include-large",
        action="store_true",
        help="Required with --dataset all to include large datasets.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List supported datasets and exit.",
    )
    return parser.parse_args()


def configure_hf_cache(cache_dir: Optional[Path]) -> None:
    if cache_dir is None:
        return
    cache_dir = cache_dir.expanduser().resolve()
    datasets_cache = cache_dir / "datasets"
    os.environ["HF_HOME"] = str(cache_dir)
    os.environ["HF_DATASETS_CACHE"] = str(datasets_cache)
    cache_dir.mkdir(parents=True, exist_ok=True)
    datasets_cache.mkdir(parents=True, exist_ok=True)


def selected_specs(dataset: str, include_large: bool) -> Iterable[DatasetSpec]:
    if dataset != "all":
        return [DATASETS[dataset]]
    specs = list(DATASETS.values())
    if include_large:
        return specs
    return [spec for spec in specs if not spec.large]


def describe_output(value: object) -> str:
    if isinstance(value, dict):
        lines = []
        for split, item in value.items():
            lines.append(f"  {split}: {describe_output(item).strip()}")
        return "\n".join(lines)

    path = None
    if isinstance(value, (str, Path)):
        path = Path(value)
    elif hasattr(value, "filename"):
        path = Path(getattr(value, "filename"))

    if path is not None:
        size = ""
        if path.exists():
            size = f", {path.stat().st_size / (1024 ** 2):.1f} MiB"
        return f"{path}{size}"

    shape = getattr(value, "shape", None)
    dtype = getattr(value, "dtype", None)
    if shape is not None and dtype is not None:
        return f"array shape={shape}, dtype={dtype}"
    return repr(value)


def print_dataset_list() -> None:
    print("Supported datasets:")
    for name in sorted(DATASETS):
        spec = DATASETS[name]
        size = "large" if spec.large else "small"
        note = f" Note: {spec.note}" if spec.note else ""
        print(f"  {name:18} [{size}] {spec.description}{note}")


def main() -> int:
    args = parse_args()

    if args.list:
        print_dataset_list()
        return 0

    if args.dataset is None:
        print("error: --dataset is required unless --list is used", file=sys.stderr)
        return 2

    if args.dataset == "all" and not args.include_large:
        print(
            "Preparing only small datasets for --dataset all. "
            "Pass --include-large to include large datasets."
        )

    if args.num_proc < 1:
        print("error: --num-proc must be >= 1", file=sys.stderr)
        return 2

    datasets_dir = args.datasets_dir.expanduser().resolve()
    datasets_dir.mkdir(parents=True, exist_ok=True)
    configure_hf_cache(args.hf_cache_dir)

    print(f"Datasets dir: {datasets_dir}")
    if args.hf_cache_dir is not None:
        print(f"Hugging Face cache: {args.hf_cache_dir.expanduser().resolve()}")

    for spec in selected_specs(args.dataset, args.include_large):
        print(f"\n==> Preparing {spec.name}")
        if spec.note:
            print(f"Note: {spec.note}")
        output = spec.loader(str(datasets_dir), args.num_proc)
        print(describe_output(output))

    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
