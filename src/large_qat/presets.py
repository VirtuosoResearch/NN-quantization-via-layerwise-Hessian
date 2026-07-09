from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class LargeModelPreset:
    name: str
    model_name_or_path: str


LARGE_MODEL_PRESETS: Dict[str, LargeModelPreset] = {
    "llama-3-1b": LargeModelPreset("llama-3-1b", "meta-llama/Llama-3.2-1B"),
    "llama-3-3b": LargeModelPreset("llama-3-3b", "meta-llama/Llama-3.2-3B"),
    "qwen-3-1.7b": LargeModelPreset("qwen-3-1.7b", "Qwen/Qwen3-1.7B"),
    "qwen-3-0.6b": LargeModelPreset("qwen-3-0.6b", "Qwen/Qwen3-0.6B"),
}

PAPER_LARGE_MODEL_PRESETS: Tuple[str, ...] = tuple(LARGE_MODEL_PRESETS)

FINEWEB_EDU_DATASET = "HuggingFaceFW/fineweb-edu"
FINEWEB_EDU_CONFIG = None

PAPER_TRAIN_TOKENS = 20_000_000_000
PAPER_MAX_STEPS = 240_000

DOWNSTREAM_EVAL_TASKS: Tuple[str, ...] = (
    "wikitext",
    "arc_easy",
    "arc_challenge",
    "boolq",
    "piqa",
    "social_iqa",
    "hellaswag",
    "openbookqa",
    "winogrande",
)
